"""Use contemporaneous peer comparisons to preserve fixed-count identity rankings."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_association_slices as slices
from scripts import a800_face_dance_order_evidence as order
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_dance_pair_memory_20261203'
OUT = slices.OUT.with_name(NAME)
KINDS = ('SCALAR', 'PAIR', 'PAIR_QUALITY')
DECAY = np.exp(-np.log(2.) / 20)
gaze, read, sha, write = order.gaze, order.read, order.sha, order.write


def visibility(box):
    xy = box[:, :2]
    far = xy + box[:, 2:]
    delta = np.maximum(0., np.minimum(far[:, None], far[None]) - np.maximum(xy[:, None], xy[None]))
    overlap = delta.prod(axis=-1) / box[:, 2:].prod(axis=1)[:, None]
    return np.maximum(.25, 1. - np.max(overlap * (far[:, None, 1] < far[None, :, 1]), axis=1))


def filtered(obs, boxes, original):
    out = {key: np.empty_like(original) for key in KINDS}
    old_ids, last = {}, None
    for frame, ix in gaze.by_frame(obs).items():
        ids = obs[ix, 1]
        local = original[:, ix]
        scalar = np.argsort(np.argsort(local, axis=1, kind='stable'), axis=1, kind='stable')
        scalar = (scalar + .5) / len(ix)
        comparison = np.sign(local[:, :, None] - local[:, None, :]).astype(float)
        pair, visible = comparison.copy(), comparison.copy()
        if last == frame - 1:
            f = [i for i, track in enumerate(ids) if track in old_ids]
            b = [old_ids[ids[i]] for i in f]
            if f:
                scalar[:, f] += DECAY * (old_scalar[:, b] - scalar[:, f])
                frow, fcol = np.ix_(f, f)
                brow, bcol = np.ix_(b, b)
                pair[:, frow, fcol] += DECAY * (old_pair[:, brow, bcol] - pair[:, frow, fcol])
                seen = visibility(boxes[ix])[f]
                decay = 1. - (1. - DECAY) * np.minimum(seen[:, None], seen[None, :])
                visible[:, frow, fcol] += decay * (old_visible[:, brow, bcol] - visible[:, frow, fcol])
        for key, score in zip(KINDS, (scalar, pair.mean(2), visible.mean(2)), strict=True):
            out[key][:, ix] = -np.argsort(np.lexsort((-local, -score), axis=1), axis=1)
        old_scalar, old_pair, old_visible = scalar, pair, visible
        old_ids = {track: i for i, track in enumerate(ids)}
        last = frame
    return out


def contract():
    obs = np.array([[1, 1], [1, 2], [2, 1], [2, 2], [2, 3], [4, 1], [4, 2]])
    box = np.tile((0., 0., 10., 10.), (len(obs), 1))
    box[1, 1] = 4.
    np.testing.assert_allclose(visibility(box[:2]), [.4, 1.])
    ranks = np.array([[10., 9., 2., 3., 4., 8., 10.]])
    full = filtered(obs, box, ranks)
    short = filtered(obs[:5], box[:5], ranks[:, :5])
    for key in KINDS:
        np.testing.assert_array_equal(full[key][:, :5], short[key])
        assert full[key][0, 2] > full[key][0, 3]
        assert full[key][0, 5] < full[key][0, 6]


def generate_one(args):
    guard = gaze.generation_guard()
    path, digest = args
    pin = Path(path)
    assert sha(pin) == digest
    old = read(pin)
    assert not old['GT_open_attempts']
    direction, video = (old['old']['P'][k] for k in ('pair', 'video'))
    dest = OUT / direction / video
    meta = gaze.subset_metadata('Dance', video)
    bank = meta['videos'][video]
    obs = np.asarray(bank['observations'])
    box = np.array([line.split(',')[2:6] for line in bank['lines']], dtype=float)
    keep = obs[:, 0] <= (obs[0, 0] + obs[-1, 0]) // 2
    rank = pin.parent / 'rank.npz'
    assert sha(rank) == old['data']
    native, ordered = {}, {kind: {} for kind in KINDS}
    with np.load(rank) as data:
        for key in order.SOURCES:
            native[key] = gaze.mask_from_seal(Path(old['old'][key]['folder']), meta)
            results = filtered(obs, box, data[key])
            prefix = filtered(obs[keep], box[keep], data[key][:, keep])
            for kind, values in results.items():
                np.testing.assert_array_equal(values[:, keep], prefix[kind])
                ordered[kind][key] = order.fair.order_at_own_count(values, native[key], obs)
    tasks, seals = {}, {}
    for kind, ranks in ordered.items():
        for k in order.fair.WITH_SIDE:
            for a, b in (('P', k), (k, 'P')):
                label = f'{kind}_{a}_AT_{b}'
                mask = order.fair.project_framewise(ranks[a], native[b], obs)
                folder = dest / label
                gaze.seal_mask(folder, meta, mask.ravel(), target='Dance', model=gaze.PAIRS[direction][0],
                               method=label, GT_open_attempts=0)
                seals[label] = sha(folder / 'predictions_seal.json')
                tasks[label] = dict(pair=direction, video=video, method=label, folder=str(folder))
    receipt = dest / 'sealed.json'
    assert not guard
    write(receipt, dict(tasks=tasks, seals=seals, source={str(pin): digest}, GT_open_attempts=0))
    return str(receipt), sha(receipt)


def generate():
    guard = gaze.generation_guard()
    contract()
    pin, source = order.references(slices.PARENT)
    start = perf_counter()
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(generate_one, source['units'].items()))
    assert not guard and len(units) == 50
    write(OUT / 'before_GT.json', dict(units=units, source={str(pin): sha(pin)},
          seconds=perf_counter() - start, GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    seal = OUT / 'before_GT.json'
    master = read(seal)
    assert not master['GT_open_attempts']
    assert all(sha(Path(p)) == h for p, h in (master['units'] | master['source']).items())
    groups = defaultdict(list)
    tasks = []
    for p in master['units']:
        z = read(Path(p))
        path, expected = next(iter(z['source'].items()))
        assert sha(Path(path)) == expected and not z['GT_open_attempts']
        for name, task in z['tasks'].items():
            assert sha(Path(task['folder']) / 'predictions_seal.json') == z['seals'][name]
            tasks.append(task)
        old = read(Path(path))
        groups[old['old']['P']['pair']].append((z['tasks'], old))
    assert len(tasks) == 600
    evaluate_many(tasks, max_workers=20, use_cache=False)
    receipts = {}
    for t in tasks:
        path = Path(t['folder']) / 'official_completion.json'
        x = read(path)
        assert x['status'] == 'PASS' and x['prediction_seal_sha256'] == sha(path.parent / 'predictions_seal.json')
        assert x['detailed_sha256'] == sha(path.parent / 'results/pedestrian_detailed.csv')
        receipts[str(path)] = sha(path)
    write(OUT / 'official_receipts.json', dict(source=sha(seal), receipts=receipts))
    stats, comparisons, checks, rows = {}, {}, {}, []
    for d, group in sorted(groups.items()):
        bins = defaultdict(list)
        for current, old in group:
            for name, task in current.items():
                bins[name].append(task)
            for name, task in old['tasks'].items():
                bins[f'H100_{name}'].append(task)
            for key in order.SOURCES:
                bins[key].append(old['old'][key])
        results, videos = {}, defaultdict(dict)
        for name, ts in bins.items():
            metrics, per, error = result(ts)
            assert len(per) == 25 and error == 0
            results[name] = metrics
            for video, entries in per.items():
                videos[video][name] = entries
        effects, gate = {}, defaultdict(list)
        for kind in ('H100', *KINDS):
            for control in order.fair.WITH_SIDE:
                swap = f'P_AT_{control}'
                a = f'{kind}_{swap}'
                b = f'{kind}_{control}_AT_P'
                pairs = [(a, control), ('P', b)]
                if kind in ('PAIR', 'PAIR_QUALITY'):
                    pairs += [(a, f'H100_{swap}'), (a, f'SCALAR_{swap}')]
                for x, y in pairs:
                    paired = order.dual.parent.archive.intervals(videos, x, y, False)
                    effects[f'{x} minus {y}'] = paired
                    if kind in ('PAIR', 'PAIR_QUALITY'):
                        gate[kind].append(paired['delta'] > 0)
                    rows.append([d, x, y, paired['delta'], results[x]['AssA'] - results[y]['AssA'],
                                 ci(paired['ci95'])])
        stats[d], comparisons[d] = results, effects
        checks[d] = {kind: all(passes) for kind, passes in gate.items()}
    write(PUBLIC / f'{NAME}.json', dict(seal=sha(seal), official=sha(OUT / 'official_receipts.json'),
          stats=stats, comparisons=comparisons, gate=checks, generation_seconds=master['seconds']))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# Dance 固定人数下的同场身份记忆',
        f'两向晋级逐格结果为 {checks}。同一规则应用于主法和两个同提示对照，再互换逐帧逐句人数。',
        table(['方向', '方法', '参照', 'HOTA 差', 'AssA 差', '95% 视频区间'], rows),
        '两向各 25 个 DEV 视频、600 套新名单。先封存，再独立官评。'
        '官方统计复算差为 0，每视频通过因果前缀核查。'
        '生成阶段 GT 打开 0 次，新增教师和 GPU 调用均为 0。',
        '[预登记](face_dance_pair_memory_20261203_PROTOCOL.md) · [机器表](face_dance_pair_memory_20261203.json)',
    )) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('contract', 'generate', 'report'))
    globals()[parser.parse_args().action]()
