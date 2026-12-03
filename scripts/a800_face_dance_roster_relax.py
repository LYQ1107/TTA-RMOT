"""Recover causal pre-roster ranks and test a symmetric bounded switching cost."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_association_slices as slices
from scripts import a800_face_dance_order_evidence as order
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_dance_roster_relax_20261203'
OUT = slices.OUT.with_name(NAME)
ARMS = ('OPEN', 'SOFT', 'HYSTERESIS')
gaze, read, sha, write = order.gaze, order.read, order.sha, order.write


def rank_without_boundary(obs, h100, native):
    ranks = {name: np.empty_like(h100) for name in ARMS}
    state, last = {}, None
    for frame, ix in gaze.by_frame(obs).items():
        ids = obs[ix, 1]
        own = native[:, ix]
        raw = h100[:, ix] + 2 * len(ix) * (~own)
        np.testing.assert_array_equal(np.sort(raw, axis=1),
                                      np.broadcast_to(-np.arange(len(ix))[::-1], raw.shape))
        previous = np.zeros_like(own)
        if last == frame - 1:
            for j, track in enumerate(ids):
                if track in state:
                    previous[:, j] = state[track]
        soft = raw + own
        current = soft + 2 * previous
        ranks['OPEN'][:, ix] = raw
        for name, scores in (('SOFT', soft), ('HYSTERESIS', current)):
            permutation = np.lexsort((-raw, -own.astype(int), -scores), axis=1)
            rank = np.argsort(permutation, axis=1)
            ranks[name][:, ix] = -rank
            if name == 'HYSTERESIS':
                selection = rank < own.sum(axis=1, keepdims=True)
                state = {track: selection[:, j] for j, track in enumerate(ids)}
        last = frame
    return ranks


def contract():
    obs = np.array([[1, 1], [1, 2], [2, 1], [2, 2], [4, 1], [4, 2]])
    h100 = np.array([[0, -5, -4, -1, -4, -1]])
    own = h100 >= -1
    x = rank_without_boundary(obs, h100, own)
    np.testing.assert_array_equal(x['OPEN'], [[0, -1, 0, -1, 0, -1]])
    a = rank_without_boundary(obs[:4], h100[:, :4], own[:, :4])
    for name in ARMS:
        np.testing.assert_array_equal(x[name][:, :4], a[name])
    assert x['HYSTERESIS'][0, 2] > x['HYSTERESIS'][0, 3]
    assert x['HYSTERESIS'][0, 4] < x['HYSTERESIS'][0, 5]


def generate_one(item):
    guard = gaze.generation_guard()
    path, digest = item
    pin = Path(path)
    assert sha(pin) == digest
    old = read(pin)
    assert not old['GT_open_attempts']
    d, v = (old['old']['P'][k] for k in ('pair', 'video'))
    root = OUT / d / v
    meta = gaze.subset_metadata('Dance', v)
    obs = np.asarray(meta['videos'][v]['observations'])
    keep = obs[:, 0] <= (obs[0, 0] + obs[-1, 0]) // 2
    rank = pin.parent / 'rank.npz'
    assert sha(rank) == old['data']
    ranks, rosters = defaultdict(dict), {}
    with np.load(rank) as data:
        for source in order.SOURCES:
            native = gaze.mask_from_seal(Path(old['old'][source]['folder']), meta)
            rosters[source] = native
            output = rank_without_boundary(obs, data[source], native)
            prefix = rank_without_boundary(obs[keep], data[source][:, keep], native[:, keep])
            for arm in ARMS:
                np.testing.assert_array_equal(output[arm][:, keep], prefix[arm])
                ranks[arm][source] = output[arm]
    tasks, files = {}, {}
    comparisons = [(key, key) for key in order.SOURCES]
    comparisons += [(a, b) for k in order.fair.WITH_SIDE for a, b in (('P', k), (k, 'P'))]
    frames = gaze.by_frame(obs)
    for arm, data in ranks.items():
        for a, b in comparisons:
            label = f'{arm}_{a}_AT_{b}'
            mask = order.fair.project_framewise(data[a], rosters[b], obs)
            for ix in frames.values():
                np.testing.assert_array_equal(mask[:, ix].sum(axis=1), rosters[b][:, ix].sum(axis=1))
            out = root / label
            gaze.seal_mask(out, meta, mask.ravel(), target='Dance', model=gaze.PAIRS[d][0],
                           method=label, GT_open_attempts=0)
            files[label] = sha(out / 'predictions_seal.json')
            tasks[label] = dict(pair=d, video=v, method=label, folder=str(out))
    receipt = root / 'sealed.json'
    assert not guard
    write(receipt, dict(tasks=tasks, seals=files, source={path: digest}, GT_open_attempts=0))
    return str(receipt), sha(receipt)


def generate():
    guard = gaze.generation_guard()
    contract()
    p, source = order.references(slices.PARENT)
    start = perf_counter()
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(generate_one, source['units'].items()))
    assert len(units) == 50 and not guard
    write(OUT / 'before_GT.json', dict(units=units, source={str(p): sha(p)},
          seconds=perf_counter() - start, GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    before = OUT / 'before_GT.json'
    plan = read(before)
    assert not plan['GT_open_attempts']
    assert all(sha(Path(path)) == digest for path, digest in (plan['units'] | plan['source']).items())
    runs, jobs = defaultdict(lambda: defaultdict(list)), []
    for p in map(Path, plan['units']):
        z = read(p)
        name, expected = next(iter(z['source'].items()))
        assert sha(Path(name)) == expected and not z['GT_open_attempts']
        prior = read(Path(name))
        for a, t in z['tasks'].items():
            assert sha(Path(t['folder']) / 'predictions_seal.json') == z['seals'][a]
            jobs.append(t)
            runs[t['pair']][a].append(t)
        for a, t in prior['old'].items():
            if a in order.SOURCES:
                runs[t['pair']][a].append(t)
        for a, t in prior['tasks'].items():
            runs[t['pair']][f'H100_{a}'].append(t)
    assert len(jobs) == 1050
    evaluate_many(jobs, max_workers=20, use_cache=False)
    receipts = {}
    for task in jobs:
        path = Path(task['folder']) / 'official_completion.json'
        z = read(path)
        assert z['status'] == 'PASS' and z['prediction_seal_sha256'] == sha(path.parent / 'predictions_seal.json')
        assert z['detailed_sha256'] == sha(path.parent / 'results/pedestrian_detailed.csv')
        receipts[str(path)] = sha(path)
    official = OUT / 'official_receipts.json'
    write(official, dict(source=sha(before), receipts=receipts))
    rows, tests, values = [], [], {}
    for d, by_method in sorted(runs.items()):
        stats, per = {}, defaultdict(dict)
        for name, tasks in by_method.items():
            m, videos, e = result(tasks)
            assert len(videos) == 25 and e == 0
            stats[name] = m
            for v, x in videos.items():
                per[v][name] = x
            rows.append([d, name, *[m[k] for k in ('HOTA', 'DetA', 'AssA', 'IDF1', 'rows')]])
        decisions, effects = {}, {}
        for arm in ARMS:
            own = f'{arm}_P_AT_P'
            compare = [(own, 'P')]
            for k in order.fair.WITH_SIDE:
                a = f'{arm}_P_AT_{k}'
                compare.extend(((a, f'{arm}_{k}_AT_{k}'), (own, f'{arm}_{k}_AT_P')))
            decisions[arm] = stats[own]['HOTA'] >= stats['P']['HOTA'] and all(
                stats[a]['HOTA'] > stats[b]['HOTA'] for a, b in compare[1:])
            if arm == 'HYSTERESIS':
                compare += [(own, 'SOFT_P_AT_P')]
                compare += [(f'{arm}_P_AT_{k}', f'SOFT_P_AT_{k}') for k in order.fair.WITH_SIDE]
            for a, b in compare:
                effect = order.dual.parent.archive.intervals(per, a, b, False)
                effects[f'{a} minus {b}'] = effect
                tests.append([d, a, b, effect['delta'], ci(effect['ci95'])])
        values[d] = dict(metrics=stats, effects=effects, gate=decisions)
    combined = {m: all(z['gate'][m] for z in values.values()) for m in ARMS}
    write(PUBLIC / f'{NAME}.json', dict(values=values, gate=combined, source=sha(before), official=sha(official)))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# Dance 固定人数的名单边界与连续选择',
        f'两向共同晋级判定为 {combined}。每个方法保持自身固定人数，评测包含自身名单和双向人数互换。',
        table(['方向', '方法', 'HOTA', 'DetA', 'AssA', 'IDF1', '行数'], rows),
        table(['方向', '新读出', '参照', 'HOTA 差', '95% 视频区间'], tests),
        '1,050 份名单先通过逐帧人数及半视频前缀验证，再独立官评。'
        '生成 GT 打开、GPU 与教师调用均为零，官方聚合误差为 0。全部 50 个方向–视频均为 DEV。',
        '[预登记](face_dance_roster_relax_20261203_PROTOCOL.md)',
    )) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('contract', 'generate', 'report'))
    globals()[parser.parse_args().action]()
