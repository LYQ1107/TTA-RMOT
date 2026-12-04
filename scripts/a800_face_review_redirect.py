"""Measure ideal support reachable by spending the same causal review credits."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts import a800_face_disagreement_review as review

OUT = review.OUT.with_name(review.OUT.name + '_redirect')
PROTOCOL = OUT / 'PROTOCOL.md'
METHODS = ('SLOT_GUIDE', 'SLOT_RANDOM', 'BANK_GUIDE', 'BANK_RANDOM')
ORACLES = ('ORIGINAL', *METHODS)
gaze, run = review.gaze, review.run
read, write, pin, verify, sha = review.read, review.write, review.pin, review.verify, review.sha


def observe(key, obs, anchor, second, raw, types, query_types, rewards, roots, ttl, mode):
    support = np.zeros_like(anchor)
    schedule = []
    live = {}
    previous = {}
    old_t = None
    balance = 0
    deferred = mode.startswith('BANK')
    random = mode.endswith('RANDOM')
    for time, columns in gaze.by_frame(obs).items():
        now = {int(obs[j, 1]): int(j) for j in columns}
        consecutive = old_t == time - 1
        original = roots.get(time, {})
        live = {a: t for a, t in live.items()
                if consecutive and a[1] in now and time - t < ttl and a not in original}
        balance = (balance if deferred else 0) + rewards.get(time, 0)
        available = min(2, balance) if deferred else balance
        if consecutive and available:
            previous_indices = np.array(list(previous.values()), dtype=int)
            options = []
            for track in now.keys() & previous.keys():
                j = previous[track]
                possible = np.flatnonzero((anchor[:, j] ^ second[:, j]) & (query_types == types[j]))
                same = previous_indices[types[previous_indices] == types[j]]
                for q in possible:
                    q = int(q)
                    pair = (q, track)
                    if pair in live or pair in original:
                        continue
                    if random:
                        digest = sha256(f'{key}/{time}/{track}/{q}/redirection-0'.encode()).digest()
                        priority = int.from_bytes(digest[:8], 'big')
                    else:
                        rank = (.5 + (raw[q, same] < raw[q, j]).sum()) / len(same)
                        priority = -(rank if second[q, j] else 1 - rank)
                    options.append((priority, track, q))
            selected = set()
            for _, track, q in sorted(options):
                if track in selected:
                    continue
                selected.add(track)
                live[q, track] = int(time)
                schedule.append((int(time), q, track))
                balance -= 1
                if len(selected) == available:
                    break
        for q, track in live:
            j = now[track]
            support[q, j] = anchor[q, j] != second[q, j]
        previous, old_t = now, time
    return support, schedule


def contract():
    obs = np.array([[1, 1], [1, 2], [2, 1], [2, 2], [3, 1], [3, 2], [4, 1], [5, 2]])
    anchor = np.zeros((1, len(obs)), dtype=bool)
    alt = ~anchor
    raw = np.arange(len(obs)).reshape(anchor.shape)
    types = np.ones(len(obs))
    scope, rows = observe('test', obs, anchor, alt, raw, types, [1], {1: 1, 3: 2},
                          {3: {(0, 2): .95}}, 3, 'BANK_GUIDE')
    assert rows == [(2, 0, 2), (3, 0, 1)]
    np.testing.assert_array_equal(scope[0], [0, 0, 0, 1, 1, 0, 1, 0])
    for cut in (2, 3):
        head = obs[:, 0] <= cut
        x, dates = observe('test', obs[head], anchor[:, head], alt[:, head], raw[:, head],
                           types[head], [1], {1: 1, 3: 2}, {3: {(0, 2): .95}}, 3, 'BANK_GUIDE')
        assert dates == [r for r in rows if r[0] <= cut]
        np.testing.assert_array_equal(x, scope[:, head])


def prepare_one(args):
    guard = gaze.generation_guard()
    key, packed, original = args
    r = verify(packed)
    old = verify(original)
    spec = verify(r['plan'])
    d, v = key.split('/')
    assert old['key'] == r['key'] == spec['key'] and not old['GT_open_attempts']
    composite = verify(spec['composite'])
    target, md, base, alternative, source = review.bank(key, composite, spec['source'])
    obs = np.asarray(md['videos'][v]['observations'])
    raw = review.atoms.margin_cube(target, gaze.PAIRS[d][0], md, v)
    if target == 'KITTI-V2':
        kinds = review.native.clock.KINDS.typed_candidates(md['videos'][v])[0]
        qt = np.array([review.native.clock.KINDS.intent(p['query_text'])[0] for p in md['episodes']])
    else:
        kinds, qt = np.ones(len(obs)), np.ones(len(md['episodes']))
    roots = review.original_replies(source, md)
    tape = verify(r['data'])
    credit = {a['frame']: len(a['rows']['GUIDED']['results']) for a in tape}
    credit = {t: n for t, n in credit.items() if n}
    assert sum(credit.values()) == r['fees'].get('questions', 0)
    maximum = sum(credit.values())
    valid = {}
    history = {}
    limit = obs[:, 0] <= (obs[0, 0] + obs[-1, 0]) // 2
    stats = {}
    fps = review.archive.FPS[target]
    roots_at = {t: {int(r['track_id']) for r in requests} for t, requests in source['requests'].items()}
    for arm in METHODS:
        tracks, positions = observe(key, obs, base, alternative, raw, kinds, qt, credit, roots, 10 * fps, arm)
        prefix, head = observe(key, obs[limit], base[:, limit], alternative[:, limit], raw[:, limit],
                               kinds[limit], qt, credit, roots, 10 * fps, arm)
        np.testing.assert_array_equal(tracks[:, limit], prefix)
        boundary = max(obs[limit, 0])
        assert [x for x in positions if x[0] <= boundary] == head
        assert len(positions) <= maximum
        history[arm] = positions
        valid[arm] = np.packbits(tracks.ravel())
        stats[arm] = dict(allocated=maximum, spent=len(positions), untouched_clock=sum(t not in credit for t, _, _ in positions),
                          outside_tracks=sum(k not in roots_at.get(t, ()) for t, _, k in positions),
                          supported_rows=int(tracks.sum()))
    path, h = old['audit']['support']
    assert sha(Path(path)) == h
    with np.load(path) as original_scope:
        assert tuple(original_scope['shape']) == base.shape
        valid['ORIGINAL'] = original_scope['GUIDED']
    where = OUT / 'registered' / key
    where.mkdir(parents=True, exist_ok=True)
    payload = where / 'support.npz'
    np.savez_compressed(payload, **valid, shape=base.shape)
    dest = where / 'scope.json'
    assert not guard
    write(dest, dict(key=key, prediction=original, scope=pin(payload), queries=base.shape[0],
                     history=history, stats=stats, GT_open_attempts=0))
    return key, pin(dest)


def prepare():
    start = perf_counter()
    guard = gaze.generation_guard()
    contract()
    old = review.OUT / 'tracking/before_GT.json'
    evidence = review.OUT / 'evidence.json'
    index = review.indexed(old)
    ordered = read(evidence)
    assert len(index) == len(ordered['units']) == 148 and not ordered['GT_open_attempts']
    with ProcessPoolExecutor(14) as pool:
        result = dict(pool.map(prepare_one, [(k, p, index[k]) for k, p in ordered['units'].items()]))
    assert not guard and sum(verify(p)['queries'] for p in result.values()) == 3506
    assert sum(verify(p)['stats']['SLOT_GUIDE']['allocated'] for p in result.values()) == 2482
    write(OUT / 'before_GT.json', dict(units=result, pins=dict(map(pin, (evidence, old, PROTOCOL))),
                                        GT_open_attempts=0, seconds=perf_counter() - start))
    print('SEALED ALL 148 CAUSAL REDIRECTIONS', flush=True)


def label_one(item):
    from scripts.a800_face_proxy_risk import truth

    unit = verify(item)
    prev = verify(unit['prediction'])
    key = unit['key']
    assert not unit['GT_open_attempts']
    d, v = key.split('/')
    model, target = gaze.PAIRS[d]
    md = gaze.subset_metadata(target, v)
    parent, fingerprint = prev['tasks']['BASE'], prev['pins']['BASE']
    base = run.official.fair.source_mask(parent, fingerprint, md)
    y = truth(md, target, v)
    src, digest = unit['scope']
    assert sha(Path(src)) == digest
    false, missed = base & ~y, y & ~base
    tasks, pins = dict(BASE=parent), dict(BASE=fingerprint)
    counts = dict(base_missed=int(missed.sum()), base_wrong=int(false.sum()))
    content = {}
    with np.load(src) as scope:
        assert tuple(scope['shape']) == base.shape
        for mode in ORACLES:
            rows = np.unpackbits(scope[mode], count=base.size).reshape(base.shape).astype(bool)
            counts[mode] = dict(unit['stats'].get(mode, {}), missed=int((rows & missed).sum()),
                                wrong=int((rows & false).sum()))
            modified = np.where(rows, y, base)
            mask_hash = sha256(np.packbits(modified.ravel())).digest()
            if np.array_equal(modified, base):
                tasks[mode], pins[mode] = parent, fingerprint
                continue
            if mask_hash in content:
                tasks[mode], pins[mode] = content[mask_hash]
                continue
            folder = OUT / 'oracle' / key / mode
            gaze.seal_mask(folder, md, modified.ravel(), target=target, model=model, method=mode,
                           GT_open_attempts=len(md['episodes']), status='SEALED_ORACLE_AFTER_GT',
                           extra=dict(offline_oracle_uses_GT=True, sealed_scope=item[1]))
            tasks[mode] = dict(folder=str(folder), method=mode, pair=d, video=v)
            pins[mode] = sha(folder / 'predictions_seal.json')
            content[mask_hash] = tasks[mode], pins[mode]
    path = OUT / 'oracle' / key / 'seal.json'
    write(path, dict(key=key, tasks=tasks, pins=pins, counts=counts, oracle=True))
    return key, pin(path)


def diagnose():
    start = perf_counter()
    path = OUT / 'before_GT.json'
    registered = read(path)
    assert not registered['GT_open_attempts'] and len(registered['units']) == 148
    assert all(sha(Path(f)) == s for f, s in registered['pins'].items())
    with ProcessPoolExecutor(14) as pool:
        verified = dict(pool.map(label_one, registered['units'].values()))
    write(OUT / 'before_eval.json', dict(units=verified, source=pin(path), offline_oracle_uses_GT=True,
                                         seconds=perf_counter() - start))
    print('SEALED DIAGNOSTIC MASKS', flush=True)


def evaluate():
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    start = perf_counter()
    manifest = OUT / 'before_eval.json'
    sealed = read(manifest)
    assert not verify(sealed['source'])['GT_open_attempts']
    units = {k: verify(s) for k, s in sealed['units'].items()}
    old = read(review.OUT / 'RESULT.json')
    unseen, previous = {}, {}
    for x in units.values():
        assert x['oracle']
        for m, t in x['tasks'].items():
            assert sha(run.official.stamp_for(t)) == x['pins'][m]
            p = Path(t['folder'])
            if p.is_relative_to(OUT):
                unseen[p] = t
            else:
                previous[p] = t
    with ProcessPoolExecutor(24) as pool:
        products = list(pool.map(uncached_oracle, unseen.values()))
    scores, stats = {}, {}
    with TemporaryDirectory(prefix='face-redirect-', dir='/dev/shm') as folder:
        frozen = {}
        for p, t in previous.items():
            anchor = run.official.stamp_for(t)
            item = run.official.compact.rehydrate(t, Path(folder) / sha(anchor)[:16])
            if anchor.name == 'packed.json':
                assert run.official.context.balance.restore_official(t, item)
            frozen[p] = item
        for d in gaze.PAIRS:
            subset = [x for k, x in units.items() if k.startswith(d + '/')]
            scored = {}
            stats[d] = pack = {'base_missed': sum(x['counts']['base_missed'] for x in subset),
                               'base_wrong': sum(x['counts']['base_wrong'] for x in subset)}
            for name in ('BASE', *ORACLES):
                inputs = [frozen.get(Path(x['tasks'][name]['folder']), x['tasks'][name]) for x in subset]
                scored[name], _, err = result(inputs)
                assert err == 0.
                if name != 'BASE':
                    totals = Counter()
                    for x in subset:
                        totals.update(x['counts'][name])
                    pack[name] = totals
            assert abs(scored['BASE']['HOTA'] - old['score']['metrics']['native'][d]['BASE']['HOTA']) < 1e-10
            scores[d] = scored
    macro = {m: float(np.mean([row[m]['HOTA'] for row in scores.values()])) for m in ('BASE', *ORACLES)}
    write(OUT / 'RESULT.json', dict(scores=scores, macro=macro, counts=stats, source=pin(manifest),
                                     official={p: sha(Path(p) / 'official_completion.json') for p in products},
                                     GT_open_attempts_scope=0, offline_oracle_uses_GT=True,
                                     exact_recompute_error=0.0, seconds=perf_counter() - start))
    print('IDEAL REDIRECTION CAPACITY', macro, flush=True)


if __name__ == '__main__':
    cmd = ArgumentParser()
    cmd.add_argument('phase')
    globals()[cmd.parse_args().phase]()
