"""Conserve membership decisions in a causal audit of paid-glance transfer."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_paid_panel_transfer as transfer

OUT = Path('/dev/shm/face_transfer_propagation_20261204')
PARENT = transfer.OUT
gaze, official = transfer.gaze, transfer.official
read, write, verify, pin, sha = transfer.read, transfer.write, transfer.verify, transfer.pin, transfer.sha
KINDS = ('POINT', 'LOCAL2', 'LOCAL10', 'PAIR', 'LOCAL2_AT_DEBIT', 'BALANCED_AT_BASE')
METHODS = ('DEBIT', 'RANK', 'RANDOM', 'RANK_AT_BASE', *(
    f'{arm}_{kind}' for arm in transfer.ARMS for kind in KINDS))
SCOPE = {1: 'CURRENT', 2: 'WITHIN_2S', 3: 'WITHIN_10S', 4: 'OTHER'}


def bounded_pair(base, proposal, raw, ids):
    result = base.copy()
    eligible = np.flatnonzero((base != proposal).any(axis=1))
    for q in eligible:
        into = np.flatnonzero(~base[q] & proposal[q])
        out = np.flatnonzero(base[q] & ~proposal[q])
        count = min(len(into), len(out))
        if not count:
            continue
        enters = into[np.lexsort((ids[into], -raw[q, into]))[:count]]
        leaves = out[np.lexsort((ids[out], raw[q, out]))[:count]]
        result[q, enters] = True
        result[q, leaves] = False
    assert np.array_equal(result.sum(1), base.sum(1))
    return result


def direct_support(obs, kinds, roots, paid, supplements, moves, arm, fps, shape):
    age = np.zeros(shape, np.uint8)
    signs = np.zeros(shape, np.int8)
    clock = defaultdict(dict)
    prev_frame = None
    previous = {}
    for t, cols in gaze.by_frame(obs).items():
        here = {int(obs[j, 1]): int(j) for j in cols}
        live = {track for track, j in here.items() if
                track in previous and kinds[j] == kinds[previous[track]]} if prev_frame == t - 1 else set()
        transfer.current.expire(clock, live, t, 10 * fps)
        unmodified = list(roots.get(t, {}).keys())
        if t not in moves:
            unmodified.extend((q, track) for q, track, _ in paid.get(t, ()))
            if t in supplements:
                r = supplements[t]
                unmodified.extend((q, r['k']) for q in r['whole'])
        for q, track in unmodified:
            if track in clock:
                clock[track].pop(q, None)
        if t in moves:
            r = moves[t][arm]
            track = r['k']
            assert here[track] == r['index']
            for label in ('root', 'whole'):
                for q, p in zip(r[label], r[label + '_scores'], strict=True):
                    s = 1 if p >= .90 else -1 if p <= .10 else 0
                    if s:
                        clock[track][q] = (t, s)
                    else:
                        clock[track].pop(q, None)
        for track, stamp in clock.items():
            j = here[track]
            for q, (old_t, s) in stamp.items():
                lag = t - old_t
                assert 0 <= lag < 10 * fps
                age[q, j] = 1 if lag == 0 else 2 if lag <= 2 * fps else 3
                signs[q, j] = s
        previous, prev_frame = here, t
    return age, signs


def project(obs, raw, kinds, base, debit, native, roots, paid, supplements, moves, arm, fps):
    age, signs = direct_support(obs, kinds, roots, paid, supplements, moves, arm, fps, debit.shape)
    change = native.astype(np.int8) - debit.astype(np.int8)
    consistent = (change != 0) & (change == signs)
    tags = np.where(change == 0, 0, np.where(consistent, age, 4)).astype(np.uint8)
    assert int((tags != 0).sum()) == int((change != 0).sum())
    point = np.where(tags == 1, native, debit)
    local2 = np.where((tags == 1) | (tags == 2), native, debit)
    local10 = np.where((tags > 0) & (tags <= 3), native, debit)
    pair = debit.copy()
    balanced = base.copy()
    for cols in gaze.by_frame(obs).values():
        ids = obs[cols, 1]
        d, l, b, p = debit[:, cols], local2[:, cols], base[:, cols], native[:, cols]
        pair[:, cols] = bounded_pair(d, l, raw[:, cols], ids)
        balanced[:, cols] = bounded_pair(b, p, raw[:, cols], ids)
    assert not ((pair != debit) & (pair != local2)).any()
    methods = dict(POINT=point, LOCAL2=local2, LOCAL10=local10, PAIR=pair,
                   LOCAL2_AT_DEBIT=pair, BALANCED_AT_BASE=balanced)
    return methods, tags


def contract():
    base = np.array([[True, False, False], [True, False, False]])
    proposal = np.array([[True, True, False], [False, True, True]])
    raw = np.array([[.3, .7, .8], [.1, .3, .3]])
    got = bounded_pair(base, proposal, raw, np.array([4, 9, 7]))
    np.testing.assert_array_equal(got, [[True, False, False], [False, False, True]])
    obs = np.array([[t, 7] for t in (0, 1, 2, 3, 4, 6, 7, 8)])
    event = dict(k=7, index=0, root=[0, 1], whole=[], root_scores=[.99, .01], whole_scores=[])
    repeat = dict(event, index=6, root_scores=[.99, .5])
    moves = {0: {'RANK': event}, 7: {'RANK': repeat}}
    age, sign = direct_support(obs, np.array([1, 1, 1, 1, 1, 1, 1, 2]), {2:{(0,7): .9}},
                               {}, {}, moves, 'RANK', 1, (2, len(obs)))
    np.testing.assert_array_equal(age, [[1, 2, 0, 0, 0, 0, 1, 0], [1, 2, 2, 3, 3, 0, 0, 0]])
    np.testing.assert_array_equal(sign[:, 0], [1, -1])
    print('PASS balanced capacity, certainty, own-track lifetime, interruption and prefix', flush=True)


def unit(stamp):
    guard = gaze.generation_guard()
    z = verify(stamp)
    assert not z['GT_open_attempts'] and z['audit']['prefix']
    key = z['key']
    d, v, folder = key[:2], key.split('/')[1], OUT/'tracking'/'masks'/key
    tasks = {m:z['tasks'][m] for m in ('BASE', 'DEBIT', 'RANK', 'RANDOM', 'RANK_AT_BASE')}
    context = None
    if d in ('C2', 'C5'):
        src = z['audit']['source']
        _, _, _, target, _, md, obs, raw, kinds, roots, paid, fps, supplements = transfer.follow.prev.audit.inputs(src)
        assert target == 'KITTI-V2'
        masks = {m:official.fair.source_mask(tasks[m], z['pins'][m], md) for m in ('BASE', 'DEBIT', *transfer.ARMS)}
        marker = z['audit']['answers']
        moves = {r['frame']:r for r in verify(verify(marker)['data'])} if marker else {}
        if marker:
            assert verify(verify(marker)['plan'])['source'] == src
        stop = int((obs[:, 0].min() + obs[:, 0].max()) // 2)
        half = obs[:, 0] <= stop
        note = {}
        doc = dict(unit=dict(case=dict(pair=d,evaluated_video=v)), baseline_sha=z['pins']['DEBIT'])
        for arm in transfer.ARMS:
            fixed, tags = project(obs, raw, kinds, masks['BASE'], masks['DEBIT'], masks[arm], roots,
                                     paid, supplements, moves, arm, fps)
            check, part = project(obs[half], raw[:, half], kinds[half], masks['BASE'][:, half],
                                  masks['DEBIT'][:, half], masks[arm][:, half], roots,
                                  paid, supplements, moves, arm, fps)
            np.testing.assert_array_equal(part, tags[:, half])
            note[arm] = tags
            for name, mat in fixed.items():
                np.testing.assert_array_equal(mat[:, half], check[name])
                ref = 'BASE' if name == 'BALANCED_AT_BASE' else 'DEBIT'
                m = f'{arm}_{name}'
                if name == 'LOCAL2_AT_DEBIT':
                    tasks[m] = tasks[f'{arm}_PAIR']
                else:
                    tasks[m] = tasks[ref] if np.array_equal(mat, masks[ref]) else official.compact.save_mask(
                        folder/m, md, mat.ravel(), doc, m, tasks[ref])
        path = folder/'support.npz'
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **note)
        context = pin(path)
    else:
        for arm in transfer.ARMS:
            tasks.update({f'{arm}_{kind}':tasks['BASE'] for kind in KINDS})
    assert not guard
    return official.seal(folder, dict(key=key, tasks=tasks, audit=dict(counts={}, costs={}, source=stamp,
                                                                      support=context, prefix=True)))


def generate():
    start = perf_counter()
    contract()
    q = PARENT/'tracking'/'before_GT.json'
    p = read(q)
    assert not p['GT_open_attempts'] and len(p['units']) == 148
    assert all(sha(Path(f)) == h for f, h in p['sources'].items())
    with ProcessPoolExecutor(10) as pool:
        records = dict(pool.map(unit, p['units'].items()))
    assert len(records) == 148
    write(OUT/'tracking'/'before_GT.json', dict(units=records, GT_open_attempts=0,
          totals=dict(videos=148, queries=3506), seconds=perf_counter()-start,
          sources=dict(map(pin, (q, PARENT/'RESULT.json', OUT/'PROTOCOL.md')))))
    print('EVIDENCE SCOPE MASKS SEALED', len(records), flush=True)


def compare(before, after, y, group=None):
    if group is None:
        group = True
    gained = ~before & after & group
    lost = before & ~after & group
    return dict(gained_true=int((gained & y).sum()), lost_true=int((lost & y).sum()),
                gained_false=int((gained & ~y).sum()), lost_false=int((lost & ~y).sum()))


def diagnose(stamp):
    from scripts.a800_face_proxy_risk import truth

    z = verify(stamp)
    key = z['key']
    d, v = key.split('/')
    md = gaze.subset_metadata('KITTI-V2', v)
    y = truth(md, 'KITTI-V2', v)
    masks = {m:official.fair.source_mask(z['tasks'][m], z['pins'][m], md) for m in ('BASE', *METHODS)}
    path, h = z['audit']['support']
    assert sha(Path(path)) == h
    with np.load(path) as regions:
        types = {a:{name:compare(masks['DEBIT'], masks[a], y, regions[a] == i)
                    for i, name in SCOPE.items()} for a in transfer.ARMS}
    for a, groups in types.items():
        merged = sum((Counter(x) for x in groups.values()), Counter())
        assert dict(merged) == {k:v for k,v in compare(masks['DEBIT'], masks[a], y).items() if v}
    return key, dict(scope=types,
        shifts={m:compare(masks['BASE'], masks[m], y) for m in METHODS},
        against_debit={m:compare(masks['DEBIT'], masks[m], y) for m in METHODS},
        alias=all(z['tasks'][f'{a}_PAIR'] == z['tasks'][f'{a}_LOCAL2_AT_DEBIT'] for a in transfer.ARMS))


def evaluate():
    start = perf_counter()
    dest = OUT/'tracking'
    src = dest/'before_GT.json'
    p = read(src)
    assert not p['GT_open_attempts'] and all(sha(Path(f)) == h for f, h in p['sources'].items())
    report = official.evaluate(dest, methods=METHODS, expected_units=148, comparisons=[
          *((m,'BASE') for m in METHODS), *((m,'DEBIT') for m in METHODS if m != 'DEBIT'),
          ('RANK_BALANCED_AT_BASE','RANK_AT_BASE')], aggregate_existing=(dest/'official_receipts.json').exists())
    scores = report['metrics']['native']
    means = {m: float(np.mean([a[m]['HOTA'] for a in scores.values()])) for m in ('BASE', *METHODS)}
    expected = read(PARENT/'RESULT.json')['means']
    assert all(abs(means[m] - expected[m]) < 1e-10 for m in ('BASE', 'DEBIT', 'RANK', 'RANDOM', 'RANK_AT_BASE'))
    receipts = list(p['units'].items())
    kitti = [r for r in receipts if verify(r)['key'][:2] in ('C2', 'C5')]
    assert len(kitti) == 8
    with ProcessPoolExecutor(8) as pool:
        detail = dict(pool.map(diagnose, kitti))
    assert len(detail) == 8 and all(r['alias'] for r in detail.values())
    passed = {name:(means[name]-means['BASE'] >= .10 and
                    all(scores[d][name]['HOTA'] > scores[d]['BASE']['HOTA'] for d in ('C2', 'C5')))
                    for name in ('RANK_LOCAL2','RANK_PAIR')}
    write(OUT/'RESULT.json', dict(means=means, official=report, passed=passed, detail=detail,
          sources=dict(map(pin, (src, dest/'official_receipts.json', OUT/'PROTOCOL.md'))),
          teacher_calls=0, gpu_calls=0, seconds=perf_counter()-start))
    print('EVIDENCE SCOPE TRACKING', means, 'PASS', passed, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('generate','evaluate'))
    a = p.parse_args()
    globals()[a.stage]()
