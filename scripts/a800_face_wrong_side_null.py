"""Calibrate positive CROP peer propagation against geometric negative controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from scripts import a800_face_kitti_ego_axis as axis
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates

NAME = 'face_wrong_side_null_20261204'
OUT = Path('/dev/shm') / NAME
PUBLIC, run, formal = axis.PUBLIC, axis.run, axis.formal
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
METHODS = ('GEOMETRY', 'PREFIX', 'FIXED', 'SHAM')
ARMS = (*METHODS, 'PREFIX_AT_HOLD', 'HOLD_AT_PREFIX')
read, write, sha, pinned, verified = axis.read, axis.write, axis.sha, axis.pinned, axis.verified


def tail(history, track, p):
    other = [value for identity, value in history.items() if identity != track]
    if len(other) < 12:
        return None
    return (1 + sum(value >= p for value in other)) / (1 + len(other))


def bands(margins, types):
    bins = np.zeros_like(margins, dtype=np.int8)
    for kind in (1, 2):
        j = types == kind
        count = int(j.sum())
        if count:
            ranks = rankdata(margins[:, j], axis=1, method='average')
            bins[:, j] = np.minimum(2, ((ranks - .5) * (3. / count)).astype(np.int8))
    return bins


def strict_half(boxes, width):
    return np.where(boxes[:, 0] + boxes[:, 2] <= .45 * width, -1,
                    np.where(boxes[:, 0] >= .55 * width, 1, 0))


def classify(obs, margins, types, sides, routes, categories, paid, peers):
    grouped = defaultdict(list)
    for t, q, track, view, p in paid:
        grouped[t].append((q, track, view, p, True))
    views = {(t, q, track): view for t, q, track, view, _ in paid}
    for row in peers:
        t, root, track = row['t'], row['q'], row['track']
        view = views[t, root, track]
        for q, _, p in row['probabilities']:
            grouped[t].append((q, track, view, p, False))
    negative, comparison = defaultdict(dict), defaultdict(dict)
    result = {arm: {} for arm in METHODS}
    audits, counts = [], Counter()
    for t, ix in run.gaze.by_frame(obs).items():
        events = grouped.get(t)
        if not events:
            continue
        local = {int(obs[i, 1]): (j, int(i)) for j, i in enumerate(ix)}
        strata = bands(margins[:, ix], types[ix])
        deposit = []
        for q, track, view, p, root in events:
            offset, col = local[track]
            category = categories[q]
            if category not in (1, 2) or types[col] != category:
                continue
            s = (view, category, int(strata[q, offset]))
            route_type, desired = routes.get(q, (0, 0))
            side = int(sides[col])
            physical = int(desired) * side if route_type == category else 0
            if physical:
                deposit.append((physical, s, track, p))
                counts['geometry_null' if physical == -1 else 'geometry_same_side'] += 1
            if root or p < .9:
                if physical == -1:
                    audits.append([q, col, p, physical, root, False, None, None, []])
                continue

            empirical = tail(negative[s], track, p)
            sham = tail(comparison[s], track, p)
            reject = []
            for arm, rejected in (
                ('GEOMETRY', physical == -1),
                ('PREFIX', physical == -1 or (empirical is not None and empirical > .10)),
                ('FIXED', physical == -1 or (empirical is not None and p < .98)),
                ('SHAM', physical == -1 or (sham is not None and sham > .10)),
            ):
                if rejected:
                    result[arm][t, q, track] = .5
                    counts[arm + '_rejected'] += 1
                    reject.append(arm)
            counts['eligible_peer_yes'] += 1
            counts['prefix_support'] += empirical is not None
            counts['sham_support'] += sham is not None
            audits.append([q, col, p, physical, False, True, empirical, sham, reject])
        for sign, stratum, track, p in deposit:
            bank = negative if sign == -1 else comparison
            bank[stratum].setdefault(track, p)
    counts['prefix_bank_id_strata'] = sum(map(len, negative.values()))
    counts['sham_bank_id_strata'] = sum(map(len, comparison.values()))
    return result, dict(counts), audits


def overwrite(peers, reactions):
    return [
        dict(row, probabilities=[(q, key, reactions.get((row['t'], q, row['track']), p))
                                 for q, key, p in row['probabilities']])
        for row in peers
    ]


def calibrate(obs, margin, types, sides, routes, categories, root, hold, paid, peers, analysis=True):
    reactions, counts, audit = classify(obs, margin, types, sides, routes, categories, paid, peers)
    locked = axis.mask_locked(obs, len(root), paid, [])
    base_again, prior_p = formal.held(obs, margin, root, paid, peers, 'KITTI-V2')
    np.testing.assert_array_equal(base_again, hold)
    result, p = {}, {}
    for arm in METHODS:
        raw, values = formal.held(obs, margin, root, paid, overwrite(peers, reactions[arm]), 'KITTI-V2')
        result[arm] = np.where(locked, hold, raw)
        p[arm] = np.where(locked, prior_p, values)
        assert not (result[arm] & ~hold).any()
    end, end_p = result['PREFIX'], p['PREFIX']
    p0 = run.controls.wide_order(hold, margin, prior_p, obs)
    p1 = run.controls.wide_order(end, margin, end_p, obs)
    result['PREFIX_AT_HOLD'] = run.controls.project(p1, hold, locked, obs)
    result['HOLD_AT_PREFIX'] = run.controls.project(p0, end, locked, obs)
    for mask in result.values():
        np.testing.assert_array_equal(mask[locked], hold[locked])
    counts['locked'] = int(locked.sum())
    return result, counts, audit if analysis else None


def contract():
    history = {i: .8 for i in range(13)}
    assert tail(history, 0, .9) == 1. / 13
    history[10] = .99
    assert tail(history, 0, .9) == 2. / 13
    assert tail(dict(list(history.items())[:12]), 0, .9) is None
    obs = np.array([[0, 7], [0, 8], [1, 7], [1, 8], [2, 7]])
    margin = np.zeros((2, len(obs)))
    root = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 1, 0]], dtype=bool)
    paid = [(0, 0, 7, 'CLIP', .9), (1, 0, 8, 'CLIP', .1)]
    peers = [dict(t=0, q=0, track=7, probabilities=[(1, '', .95)]),
             dict(t=1, q=0, track=8, probabilities=[(1, '', .05)])]
    hold, _ = formal.held(obs, margin, root, paid, peers, 'KITTI-V2')
    output, counts, audit = calibrate(obs, margin, np.ones(len(obs), int), -np.ones(len(obs), int),
                                  {1: (np.int64(1), np.int64(1))}, [1, 1], root, hold, paid, peers)
    json.dumps(audit)
    assert counts['GEOMETRY_rejected'] == 1 and counts['prefix_support'] == 0
    assert not output['GEOMETRY'].any() and hold[1, :].sum() == 3
    assert output['PREFIX_AT_HOLD'].sum() == hold.sum() and output['HOLD_AT_PREFIX'].sum() == 0
    np.testing.assert_array_equal(strict_half(np.array([[10., 0, 25., 8], [57, 0, 10, 10],
                                                        [41, 0, 8, 8]]), 100), [-1, 1, 0])
    print('PASS chronological negative controls, leave-track-out ranks, positive-only rejection and paired counts',
          flush=True)


def one(job):
    guard = run.gaze.generation_guard()
    started = perf_counter()
    (f, h), context = job
    old = verified((f, h))
    key = old['key']
    direction, v = key.split('/')
    cfg = context['registry']['units'][key]
    target = cfg['pin']['case']['target']
    folder = OUT / 'predictions' / key
    tasks = {k: old['tasks'][k] for k in ('BASE', 'ACTIVE_ROOT', 'ACTIVE_HOLD')}
    if target != 'KITTI-V2':
        tasks.update({a: tasks['ACTIVE_HOLD'] for a in ARMS})
        marker = folder / 'sealed.json'
        if marker.is_file():
            stamp = read(marker)
            assert stamp['key'] == key and stamp['tasks'] == tasks and not stamp['GT_open_attempts']
            assert all(stamp['pins'][a] == sha(run.official.stamp_for(t)) for a, t in tasks.items())
            assert not guard
            return pinned(marker)
        assert not guard
        return run.official.seal(folder, dict(key=key, tasks=tasks, audit={'reused': True}))
    _, source, slots = run.addresses(cfg)
    _, _, _, actual_target, md, obs, _, margin = run.archive.bank(source['unit'])
    assert actual_target == target
    hold = run.official.fair.source_mask(tasks['ACTIVE_HOLD'], old['pins']['ACTIVE_HOLD'], md)
    root = run.official.fair.source_mask(tasks['ACTIVE_ROOT'], old['pins']['ACTIVE_ROOT'], md)
    events = formal.crossed.PREVIOUS / 'evidence' / key / 'sealed.json'
    evidence = verified((str(events), context['evidence']['units'][str(events)]))
    scores = events.with_name('scores.npz')
    assert sha(scores) == evidence['scores'] and not evidence['GT_open_attempts']
    with np.load(scores, allow_pickle=False) as z:
        book, paid, peers = formal.pilot.make_book(slots['ACTIVE'], z['ACTIVE'], z['ACTIVE_frontier'],
                                                   cfg['pin']['case'], md)
    bank = md['videos'][v]
    types, _ = typed_candidates(bank)
    frames = Path(bank['image_root'])
    first = frames / f'{obs[0, 0]:06d}.png'
    with Image.open(first) as im:
        w = im.width
    first_pin = pinned(first)
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']], float)
    sides = strict_half(boxes, w)
    texts = [x['query_text'] for x in md['episodes']]
    routes = {q: pair[:2] for q, pair in axis.side_routes(texts).items()}
    categories = [intent(text)[0] for text in texts]

    result, stats, audits = calibrate(obs, margin, types, sides, routes, categories, root, hold, paid, peers)
    cut = (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    at = obs[:, 0] <= cut
    prefix, _, _ = calibrate(obs[at], margin[:, at], types[at], sides[at], routes, categories, root[:, at],
                            hold[:, at], [a for a in paid if a[0] <= cut], [a for a in peers if a['t'] <= cut],
                            analysis=False)
    card = dict(unit=dict(case=cfg['pin']['case']), baseline_sha=old['pins']['BASE'])
    tested = []
    for arm, prediction in result.items():
        np.testing.assert_array_equal(prefix[arm], prediction[:, at])
        duplicate = next((key for key in tested if np.array_equal(result[key], prediction)), None)
        if np.array_equal(prediction, hold):
            tasks[arm] = tasks['ACTIVE_HOLD']
        elif duplicate:
            tasks[arm] = tasks[duplicate]
        else:
            tasks[arm] = run.official.compact.save_mask(folder / arm, md, prediction.ravel(),
                                                      card, arm, tasks['BASE'])
        tested.append(arm)
    f = folder / 'audit.json'
    write(f, audits)
    assert not guard and len(book) == cfg['pin']['calls']
    return run.official.seal(folder, dict(key=key, tasks=tasks, source=h, first_image=first_pin, audit_file=pinned(f),
                                        audit=dict(stats=stats, prefix=True, routes=len(routes),
                                                   changed={a: int((p != hold).sum()) for a, p in result.items()},
                                                   seconds=perf_counter()-started)))


def generate():
    guard = run.gaze.generation_guard()
    contract()
    start = perf_counter()
    paths = [formal.OUT / 'before_GT.json', formal.crossed.OUT / 'registration.json',
             formal.crossed.PREVIOUS / 'evidence_all.json', PROTOCOL]
    a, r, ev = [read(p) for p in paths[:3]]
    assert len(a['units']) == len(ev['units']) == 148 and not a['GT_open_attempts'] and not ev['GT_open_attempts']
    context = dict(registry=r, evidence=ev)
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(one, [(pin, context) for pin in a['units'].items()]))
    assert len(units) == 148 and not guard
    write(OUT / 'before_GT.json', dict(units=units, sources=dict(map(pinned, paths)),
                                     seconds=perf_counter()-start, GT_open_attempts=0,
                                     totals=dict(n_queries=3506, calls=14038, tokens=2422554, replies=146857,
                                                 GPU_calls=0, future_frames=0)))
    print('SEALED 148', flush=True)


def audit_offline(master):
    from scripts.a800_face_proxy_risk import truth

    report = {}
    for pin in master['units'].items():
        unit = verified(pin)
        d, v = unit['key'].split('/')
        if d not in ('C2', 'C5'):
            continue
        md = run.gaze.subset_metadata('KITTI-V2', v)
        expected = truth(md, 'KITTI-V2', v)
        details = defaultdict(Counter)
        for q, c, p, side, root, main, empirical, sham, rejected in verified(unit['audit_file']):
            matched = bool(expected[q, c])
            if side == -1:
                details['negative_controls'].update(n=1, matched=matched, yes=p >= .9)
            if not main:
                continue
            for group, selected in (
                ('eligible_peer_yes', True), ('prefix_supported', empirical is not None),
                ('geometry_rejected', 'GEOMETRY' in rejected), ('prefix_rejected', 'PREFIX' in rejected),
                ('prefix_rejected_beyond_geometry', 'PREFIX' in rejected and 'GEOMETRY' not in rejected),
                ('fixed_rejected', 'FIXED' in rejected), ('sham_rejected', 'SHAM' in rejected),
            ):
                if selected:
                    details[group].update(n=1, matched=matched)
        old = run.official.fair.source_mask(unit['tasks']['ACTIVE_HOLD'], unit['pins']['ACTIVE_HOLD'], md)
        effects = {}
        for arm in ARMS:
            got = run.official.fair.source_mask(unit['tasks'][arm], unit['pins'][arm], md)
            plus, minus = got & ~old, old & ~got
            effects[arm] = [int(mask.sum()) for mask in (plus & expected, minus & expected,
                                                       plus & ~expected, minus & ~expected)]
        report[unit['key']] = dict(events={k: dict(v) for k, v in details.items()}, edits=effects)
    return report


def evaluate():
    p = OUT / 'before_GT.json'
    master = read(p)
    assert not master['GT_open_attempts'] and not master['totals']['future_frames']
    order = [verified(r)['key'] for r in read(formal.previous.OUT / 'before_GT.json')['units'].items()]
    pairs = (('PREFIX', 'ACTIVE_HOLD'), ('PREFIX', 'GEOMETRY'), ('PREFIX', 'FIXED'), ('PREFIX', 'SHAM'),
             ('PREFIX_AT_HOLD', 'ACTIVE_HOLD'), ('PREFIX', 'HOLD_AT_PREFIX'))
    t = OUT / 'official_receipts.json'
    metrics = run.official.evaluate(OUT, methods=ARMS, expected_units=148, comparisons=pairs,
                                    unit_order=order, aggregate_existing=t.exists())
    n = metrics['metrics']['native']
    reference = read(PUBLIC / (formal.NAME + '.json'))['scores']['metrics']['native']
    assert all(n[d][a]['HOTA'] == reference[d][a]['HOTA'] for a in ('BASE', 'ACTIVE_ROOT', 'ACTIVE_HOLD') for d in n)
    gates = {}
    for d in ('C2', 'C5'):
        z = n[d]
        get = lambda arm: z[arm]['HOTA']
        gates[d] = dict(native=get('PREFIX') - max(get('ACTIVE_HOLD'), get('GEOMETRY')) >= .15,
                        fixed=get('PREFIX_AT_HOLD') > get('ACTIVE_HOLD') and get('PREFIX') > get('HOLD_AT_PREFIX'))
    macro = {a: float(np.mean([z[a]['HOTA'] for z in n.values()])) for a in (*ARMS, 'BASE', 'ACTIVE_ROOT', 'ACTIVE_HOLD')}
    write(OUT / 'report.json', dict(scores=metrics, attribution=audit_offline(master), gates=gates, macro=macro))
    print('NULL RESULT', macro, gates, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().step]()
