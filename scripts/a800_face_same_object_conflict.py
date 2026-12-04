"""Replay strong co-affirmations on a single visual fixation without querying Qwen."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logit

from flex_uda.active.query_entailment import describe
from scripts import a800_face_wrong_side_null as previous
from scripts.a800_face_latest_count_identity import visible_age
from scripts.a800_face_paid_semantic_contrast import AXES, antagonists

NAME = 'face_same_object_conflict_20261204'
OUT = Path('/dev/shm') / NAME
PUBLIC, run, formal = previous.PUBLIC, previous.run, previous.formal
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
read, write, sha, pinned, verified = previous.read, previous.write, previous.sha, previous.pinned, previous.verified
CORE = ('CONFLICT', 'RECURSIVE', 'SHAM')
ARMS = (*CORE, 'CONFLICT_AT_HOLD', 'HOLD_AT_CONFLICT', 'RECURSIVE_AT_HOLD', 'HOLD_AT_RECURSIVE')
LIMIT = float(np.log(2.))


def relation_axes(episodes):
    tags = [describe(e['query_text']) for e in episodes]
    info = antagonists(episodes)
    result = {}
    for q, enemies in info.items():
        row = {}
        for r in enemies:
            diff = tags[q] ^ tags[r]
            for i, pair in enumerate(AXES):
                if diff == set(pair):
                    row[r] = i
        if row:
            result[q] = row
    return result


def exclusive_gap(p, alternate):
    return float(logit(np.clip(p, 1e-6, 1 - 1e-6)) - logit(np.clip(alternate, 1e-6, 1 - 1e-6)))


def feedback_weight(archive, track):
    past = [values for k, values in archive.items() if k != track]
    if len(past) < 8:
        return None
    return min(1., max(0., sum(x for x, _ in past) / (1. + sum(y for _, y in past))))


def root_lock(obs, shape, paid, ttl):
    by_track = defaultdict(list)
    for col, (_, tr) in enumerate(obs):
        by_track[int(tr)].append(col)
    history = defaultdict(list)
    for t, q, k, *rest in paid:
        history[q, k].append(t)
    lock = np.zeros(shape, bool)
    age = visible_age(obs)
    for (q, k), visits in history.items():
        idx = by_track[k]
        frames = obs[idx, 0]
        stamps = np.sort(visits)
        lookup = np.searchsorted(stamps, frames, side='right') - 1
        last = stamps[np.maximum(lookup, 0)]
        lock[q, idx] = (lookup >= 0) & (frames - last < ttl) & (last >= frames - age[idx])
    return lock


def react(obs, paid, peers, relation, ttl):
    # Each peer row retains its own original visual slot coordinates.
    root = {(t, q, k): (view, p) for t, q, k, view, p in paid}
    roots = defaultdict(list)
    for t, q, k, view, p in paid:
        roots[t].append((q, k, view, p))
    slots = defaultdict(list)
    for row in peers:
        slots[row['t']].append(row)
    archive = defaultdict(dict)
    pending = {}
    result = {a: {} for a in CORE}
    stat = Counter()
    audit = []
    age = visible_age(obs)
    for t, cols in run.gaze.by_frame(obs).items():
        if t not in roots:
            continue
        current = {int(obs[c, 1]): int(c) for c in cols}
        deposit = {}
        for row in slots[t]:
            q0, track = row['q'], row['track']
            view, p0 = root[t, q0, track]
            dist = {q0: p0}
            dist.update({q: p for q, _, p in row['probabilities']})
            ordered = sorted(dist)
            pos = {q: j for j, q in enumerate(ordered)}
            for q, _, p in row['probabilities']:
                if p < .9:
                    continue
                stat['positive_peers'] += 1
                enemies = relation.get(q, {})
                legal = sorted(enemies.keys() & dist.keys())
                if not legal:
                    continue
                stat['co_observed_relation'] += 1
                other = max(legal, key=lambda member: (dist[member], -member))
                alt = dist[other]
                family = enemies[other]
                sham = next((r for r in ordered[pos[q] + 1:] + ordered[:pos[q]] if r not in enemies), None)
                flags = []
                address = t, q, track
                if sham is not None and dist[sham] >= .9 and exclusive_gap(p, dist[sham]) < LIMIT:
                    result['SHAM'][address] = .5
                    stat['sham_declines'] += 1
                    flags.append('SHAM')
                if alt >= .9:
                    stat['strong_conflict'] += 1
                    if exclusive_gap(p, alt) < LIMIT:
                        result['CONFLICT'][address] = .5
                        flags.append('CONFLICT')
                        stat['fixed_declines'] += 1
                        w = feedback_weight(archive[view, family], track)
                        stat['feedback_supported'] += w is not None
                        if w is not None and w > .5:
                            result['RECURSIVE'][address] = .5
                            stat['feedback_declines'] += 1
                            flags.append('RECURSIVE')
                        deposit[q, track] = (t, view, family, p)
                audit.append([q, other, current[track], p, alt, flags, family])
        # Use the current paid answer only to evaluate a prior prediction.
        for q, track, _, measured in roots[t]:
            old = pending.pop((q, track), None)
            if old is None:
                continue
            f, view, family, p = old
            if t - f >= ttl or t - f > age[current[track]]:
                continue
            stat['verification_events'] += 1
            if track not in archive[view, family]:
                archive[view, family][track] = ((p - .5) * (p - measured), (p - .5)**2)
                stat['verification_unique'] += 1
                stat['direct_brier_sum'] += (p - measured)**2
                stat['abstain_brier_sum'] += (.5 - measured)**2
        pending.update(deposit)
    return result, dict(stat), audit


def calibrate(obs, margin, root, hold, paid, peers, relation, target):
    ttl = run.archive.FPS[target]
    reactions, stats, audit = react(obs, paid, peers, relation, ttl)
    unchanged, base_prob = formal.held(obs, margin, root, paid, peers, target)
    np.testing.assert_array_equal(unchanged, hold)
    if not any(reactions.values()):
        return {a: hold for a in ARMS}, stats, audit
    lock = root_lock(obs, root.shape, paid, ttl)
    results = {}
    original_order = run.controls.wide_order(hold, margin, base_prob, obs)
    for arm in CORE:
        if reactions[arm]:
            replacement = previous.overwrite(peers, reactions[arm])
            decoded, probabilities = formal.held(obs, margin, root, paid, replacement, target)
            mask = np.where(lock, hold, decoded)
            assert not (mask & ~hold).any()
            results[arm] = mask
            if arm != 'SHAM':
                order = run.controls.wide_order(mask, margin, np.where(lock, base_prob, probabilities), obs)
                results[arm + '_AT_HOLD'] = run.controls.project(order, hold, lock, obs)
                results['HOLD_AT_' + arm] = run.controls.project(original_order, mask, lock, obs)
        else:
            results[arm] = hold
            if arm != 'SHAM':
                results[arm + '_AT_HOLD'] = results['HOLD_AT_' + arm] = hold
    for mask in results.values():
        np.testing.assert_array_equal(mask[lock], hold[lock])
    return {a: results[a] for a in ARMS}, stats, audit


def contract():
    obs = np.array([(t, k) for t in range(4) for k in (7, 8)])
    paid = [(0, 0, 7, 'CROP', .95), (1, 1, 7, 'CROP', .05)]
    peers = [dict(t=0, q=0, track=7, probabilities=[(1, '', .96), (2, '', .94)])]
    root = np.zeros((3, len(obs)), bool)
    margin = np.zeros_like(root, float)
    hold, _ = formal.held(obs, margin, root, paid, peers, 'KITTI-V2')
    relation = {1: {0: 0}}
    r, stats, audit = calibrate(obs, margin, root, hold, paid, peers, relation, 'KITTI-V2')
    assert hold.sum() == 5 and r['CONFLICT'].sum() == 4
    assert r['CONFLICT_AT_HOLD'].sum() == hold.sum() and r['RECURSIVE'].sum() == hold.sum()
    assert stats['verification_unique'] == 1 and stats['fixed_declines'] == 1
    json.dumps(audit)
    near = {i: (.3, .2) for i in range(9)}
    assert feedback_weight(near, 1) > .5 and feedback_weight({i: (.3, .2) for i in range(8)}, 1) is None
    assert exclusive_gap(.95, .94) < LIMIT < exclusive_gap(.99, .94)
    print('PASS same-slot relation, prequential feedback, root protection and exact count swaps', flush=True)


def one(job):
    guard = run.gaze.generation_guard()
    began = perf_counter()
    pin, ctx = job
    old = verified(pin)
    key = old['key']
    folder = OUT / 'predictions' / key
    marker = folder / 'sealed.json'
    if marker.exists():
        z = read(marker)
        assert z['parent'] == pin[1] and not z['GT_open_attempts']
        assert all(z['pins'][a] == sha(run.official.stamp_for(t)) for a, t in z['tasks'].items())
        assert not guard
        return pinned(marker)
    cfg = ctx['registry']['units'][key]
    _, source, slots = run.addresses(cfg)
    _, _, _, target, md, obs, _, margin = run.archive.bank(source['unit'])
    tasks = {a: old['tasks'][a] for a in ('BASE', 'ACTIVE_ROOT', 'ACTIVE_HOLD')}
    hold, root = [run.official.fair.source_mask(tasks[a], old['pins'][a], md) for a in
                  ('ACTIVE_HOLD', 'ACTIVE_ROOT')]
    path = formal.crossed.PREVIOUS / 'evidence' / key / 'sealed.json'
    row = verified((str(path), ctx['evidence']['units'][str(path)]))
    data = path.with_name('scores.npz')
    assert sha(data) == row['scores'] and not row['GT_open_attempts']
    with np.load(data, allow_pickle=False) as z:
        book, paid, peers = formal.pilot.make_book(slots['ACTIVE'], z['ACTIVE'], z['ACTIVE_frontier'],
                                                   cfg['pin']['case'], md)
    relation = relation_axes(md['episodes'])
    output, stats, audit = calibrate(obs, margin, root, hold, paid, peers, relation, target)
    mid = (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    use = obs[:, 0] <= mid
    prefix, _, _ = calibrate(obs[use], margin[:, use], root[:, use], hold[:, use],
                             [a for a in paid if a[0] <= mid], [a for a in peers if a['t'] <= mid],
                             relation, target)
    card = dict(unit=dict(case=cfg['pin']['case']), baseline_sha=old['pins']['BASE'])
    tracked = []
    for arm, mask in output.items():
        np.testing.assert_array_equal(prefix[arm], mask[:, use])
        copy = next((label for label in tracked if np.array_equal(output[label], mask)), None)
        if np.array_equal(mask, hold):
            tasks[arm] = tasks['ACTIVE_HOLD']
        elif copy:
            tasks[arm] = tasks[copy]
        else:
            tasks[arm] = run.official.compact.save_mask(folder / arm, md, mask.ravel(), card, arm, tasks['BASE'])
        tracked.append(arm)
    file = folder / 'audit.json'
    write(file, audit)
    assert len(book) == cfg['pin']['calls'] and not guard
    details = dict(stats=stats, queries_with_relations=len(relation), prefix=True, seconds=perf_counter()-began,
                   edited={a: int((m != hold).sum()) for a, m in output.items()})
    return run.official.seal(folder, dict(key=key, tasks=tasks, audit=details, observations=pinned(file), parent=pin[1]))


def generate():
    guard = run.gaze.generation_guard()
    contract()
    began = perf_counter()
    references = [formal.OUT / 'before_GT.json', formal.crossed.OUT / 'registration.json',
                  formal.crossed.PREVIOUS / 'evidence_all.json', PROTOCOL]
    old, registration, evidence = [read(s) for s in references[:3]]
    assert len(old['units']) == len(evidence['units']) == 148 and not old['GT_open_attempts'] and not evidence['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(one, [(a, dict(registry=registration, evidence=evidence)) for a in old['units'].items()]))
    assert len(units) == 148 and not guard
    write(OUT / 'before_GT.json', dict(units=units, sources=dict(map(pinned, references)),
                                     GT_open_attempts=0, seconds=perf_counter()-began,
                                     totals=dict(n_queries=3506, calls=14038, tokens=2422554, replies=146857,
                                                 GPU_calls=0, future_frames=0)))
    print('SEALED 148', flush=True)


def audit_offline(item):
    from scripts.a800_face_proxy_risk import truth

    unit = verified(item)
    d, v = unit['key'].split('/')
    events = verified(unit['observations'])
    if not events:
        return unit['key'], {}
    md = run.gaze.subset_metadata(run.gaze.PAIRS[d][1], v)
    y = truth(md, run.gaze.PAIRS[d][1], v)
    events_by_stratum = defaultdict(Counter)
    for q, opposite, col, p, alt, actions, family in events:
        groups = ['all']
        if alt >= .9:
            groups += ['conflict', str(family)]
        groups.extend(actions)
        for g in groups:
            events_by_stratum[g].update(n=1, matched=bool(y[q, col]), both=bool(y[q, col] and y[opposite, col]))
    old = run.official.fair.source_mask(unit['tasks']['ACTIVE_HOLD'], unit['pins']['ACTIVE_HOLD'], md)
    edits = {}
    for a in ARMS:
        new = run.official.fair.source_mask(unit['tasks'][a], unit['pins'][a], md)
        plus, minus = new & ~old, old & ~new
        edits[a] = [int(z.sum()) for z in (plus & y, minus & y, plus & ~y, minus & ~y)]
    return unit['key'], dict(events={k: dict(v) for k, v in events_by_stratum.items()}, edits=edits)


def evaluate():
    lock = OUT / 'before_GT.json'
    master = read(lock)
    order = [verified(r)['key'] for r in read(formal.previous.OUT / 'before_GT.json')['units'].items()]
    assert len(master['units']) == 148 and not master['GT_open_attempts'] and not master['totals']['future_frames']
    contrasts = [(a, 'ACTIVE_HOLD') for a in CORE] + [
        pair for a in ('CONFLICT', 'RECURSIVE') for pair in
        ((a, 'SHAM'), (a + '_AT_HOLD', 'ACTIVE_HOLD'), (a, 'HOLD_AT_' + a))]
    r = run.official.evaluate(OUT, methods=ARMS, expected_units=148, comparisons=contrasts, unit_order=order,
                              aggregate_existing=(OUT / 'official_receipts.json').exists())
    native = r['metrics']['native']
    old = read(PUBLIC / (formal.NAME + '.json'))['scores']['metrics']['native']
    assert all(old[d][k]['HOTA'] == u[k]['HOTA'] for d,u in native.items() for k in
               ('BASE', 'ACTIVE_ROOT', 'ACTIVE_HOLD'))
    macro = {a: float(np.mean([v[a]['HOTA'] for v in native.values()])) for a in next(iter(native.values()))}
    gate = {}
    for a in ('CONFLICT', 'RECURSIVE'):
        values = {d: v[a]['HOTA'] - v['ACTIVE_HOLD']['HOTA'] for d, v in native.items()}
        rank = [native[d][a + '_AT_HOLD']['HOTA'] > native[d]['ACTIVE_HOLD']['HOTA']
                and native[d][a]['HOTA'] > native[d]['HOLD_AT_' + a]['HOTA'] for d in ('C2', 'C5')]
        gate[a] = dict(kitti=all(values[d] >= .15 for d in ('C2', 'C5')),
                       sports=all(values[d] >= 0 for d in ('C3', 'C4')), rank=all(rank),
                       sham=macro[a] > macro['SHAM'])
    with ProcessPoolExecutor(8) as pool:
        evidence = dict(pool.map(audit_offline, master['units'].items()))
    write(OUT / 'report.json', dict(scores=r, attribution=evidence, gate=gate, macro=macro))
    print('CONTRADICTION RESULT', macro, gate, flush=True)


REVIEW_MODES = ('EXACT', 'QUERY_VIEW', 'VIEW_ONLY', 'ANY_SLOT')


def schedule_reviews(obs, paid, released, ttl):
    age = visible_age(obs)
    roots, arrivals = defaultdict(list), defaultdict(list)
    for t, q, track, view, _ in paid:
        roots[t].append((q, track, view))
    for t, q, track, view, family in released:
        arrivals[t].append((t, q, track, view, family))
    groups = {arm: {} for arm in REVIEW_MODES}
    history = {arm: [] for arm in REVIEW_MODES}
    seen = set()
    for t, ix in run.gaze.by_frame(obs).items():
        current = {int(obs[i, 1]): int(age[i]) for i in ix}
        old_slots = roots[t]
        locked = {(q, track) for q, track, _ in old_slots}
        for arm, pending in groups.items():
            for key, record in list(pending.items()):
                if key[1] not in current or t - record[0] >= ttl or t - record[0] > current[key[1]]:
                    del pending[key]
            for slot, (q, track, view) in enumerate(old_slots):
                for (x, k), (prior, targetq, targetk, targetview, family) in pending.items():
                    assert (x, k) == (targetq, targetk)
                    if (x, k) in locked and (x, k) != (q, track):
                        continue
                    if arm == 'EXACT' and (q, track) != (x, k):
                        continue
                    if arm == 'QUERY_VIEW' and (q != x or view != targetview):
                        continue
                    if arm == 'VIEW_ONLY' and view != targetview:
                        continue
                    history[arm].append((int(t), slot, int(prior), x, k, targetview, family,
                                         (q, track) != (x, k)))
                    del pending[x, k]
                    break
        for event in sorted(arrivals[t]):
            key = event[1:3]
            if key not in seen:
                seen.add(key)
                for available in groups.values():
                    available[key] = event
    return history, len(seen)


def review_unit(task):
    guard = run.gaze.generation_guard()
    pin, registry = task
    unit = verified(pin)
    key = unit['key']
    records = [row for row in verified(unit['observations']) if 'CONFLICT' in row[5]]
    if not records:
        assert not guard
        return key, dict(proposals=0, arms={a: {} for a in REVIEW_MODES})
    _, source, slots = run.addresses(registry['units'][key])
    _, _, _, target, _, obs, _, _ = run.archive.bank(source['unit'])
    slot = slots['ACTIVE']
    peer_view = {(t, q, k): view for t, _, k, view, others in slot for q in others}
    paid = [(t, q, k, view, None) for t, q, k, view, _ in slot]
    releases = []
    for q, _, c, _, _, _, family in records:
        t, track = map(int, obs[c])
        releases.append((t, q, track, peer_view[t, q, track], family))
    ttl = run.archive.FPS[target]
    result, n = schedule_reviews(obs, paid, releases, ttl)
    mid = (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    prefix, _ = schedule_reviews(obs[obs[:, 0] <= mid], [x for x in paid if x[0] <= mid],
                                 [x for x in releases if x[0] <= mid], ttl)
    assert not guard
    stats = {}
    for arm, rows in result.items():
        assert prefix[arm] == [entry for entry in rows if entry[0] <= mid]
        strata = defaultdict(set)
        for _, _, _, _, track, view, family, _ in rows:
            strata[view, family].add(track)
        stats[arm] = dict(scheduled=len(rows), retarget=sum(x[-1] for x in rows),
                          largest_id_stratum=max(map(len, strata.values()), default=0))
    return key, dict(proposals=n, arms=stats)


def review_capacity():
    guard = run.gaze.generation_guard()
    protocol = PUBLIC / (NAME + '_REVIEW_PROTOCOL.md')
    p = OUT / 'before_GT.json'
    stack = read(p)
    assert all(sha(Path(f)) == h for f, h in stack['sources'].items())
    registry = read(formal.crossed.OUT / 'registration.json')
    with ProcessPoolExecutor(12) as pool:
        rows = dict(pool.map(review_unit, [(pin, registry) for pin in stack['units'].items()]))
    assert len(rows) == 148 and not guard
    write(OUT / 'review_capacity.json', dict(units=rows, GT_open_attempts=0,
                                             observations=pinned(p), protocol=pinned(protocol)))
    for d in run.gaze.PAIRS:
        part = [r for u,r in rows.items() if u.startswith(d + '/')]
        print(d, sum(r['proposals'] for r in part),
              [sum(r['arms'][a].get('scheduled', 0) for r in part) for a in REVIEW_MODES],
              [max(r['arms'][a].get('largest_id_stratum', 0) for r in part) for a in REVIEW_MODES],flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'generate', 'evaluate', 'review_capacity'))
    globals()[parser.parse_args().step]()
