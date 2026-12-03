"""Locate selection interruptions using sealed, equal-count Dance predictions."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_order_evidence as order
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_dance_association_slices_20261203'
PARENT = order.OUT.with_name('face_dance_temporal_rank_20261203_H100')
OUT = order.OUT.with_name(NAME)
gaze, read, sha, write = order.gaze, order.read, order.sha, order.write
SLICES = ('ALL', 'SHORT_OCCLUDED', 'SHORT_CLEAR', 'OTHER_OCCLUDED', 'OTHER_CLEAR',
          'FIRST_SEEN', 'LONG_RETURN')
STATS = ('rows', 'gt', 'face_only_tp', 'control_only_tp', 'face_only_unmatched',
         'control_only_unmatched', 'adjacent_gt', 'face_breaks', 'control_breaks',
         'face_resumes', 'control_resumes')


def geometry(obs, boxes):
    covered = np.zeros(len(obs), dtype=bool)
    short = np.zeros_like(covered)
    first = np.zeros_like(covered)
    long = np.zeros_like(covered)
    previous = np.full(len(obs), -1, dtype=np.int64)
    last_row, short_return = {}, {}
    for frame, ix in gaze.by_frame(obs).items():
        xy = boxes[ix, :2]
        far = xy + boxes[ix, 2:]
        delta = np.maximum(0., np.minimum(far[:, None], far[None]) -
                           np.maximum(xy[:, None], xy[None]))
        overlap = delta.prod(axis=-1)
        foreground = far[:, None, 1] < far[None, :, 1]
        area = boxes[ix, 2:].prod(axis=1)
        covered[ix] = np.any(foreground & (overlap >= .30 * area[:, None]), axis=1)
        for i in ix:
            track = obs[i, 1]
            prev = last_row.get(track)
            if prev is None:
                first[i] = True
            else:
                missing = int(frame - obs[prev, 0] - 1)
                if not missing:
                    previous[i] = prev
                elif missing <= 10:
                    short_return[track] = frame
                else:
                    long[i] = True
                    short_return.pop(track, None)
            if track in short_return:
                short[i] = frame - short_return[track] < 20
            last_row[track] = i
    bits = np.stack((np.ones_like(covered), short & covered, short & ~covered,
                     ~short & covered, ~short & ~covered, first, long))
    assert np.all(bits[1:5].sum(axis=0) == 1)
    return bits, previous


def contract():
    obs = np.array([[1, 1], [1, 2], [2, 2], [4, 1], [4, 2], [5, 1], [25, 1]])
    boxes = np.array([[0, 0, 10, 10], [0, 4, 10, 10], [0, 4, 10, 10],
                      [0, 0, 10, 10], [0, 4, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]])
    bits, past = geometry(obs, boxes)
    np.testing.assert_array_equal(np.flatnonzero(bits[1]), [3])
    np.testing.assert_array_equal(np.flatnonzero(bits[2]), [4, 5])
    np.testing.assert_array_equal(np.flatnonzero(bits[5]), [0, 1])
    np.testing.assert_array_equal(np.flatnonzero(bits[6]), [6])
    np.testing.assert_array_equal(past, [-1, -1, 1, -1, -1, 3, -1])
    part, adj = geometry(obs[:5], boxes[:5])
    np.testing.assert_array_equal(part, bits[:, :5])
    np.testing.assert_array_equal(adj, past[:5])


def seal_one(item):
    guard = gaze.generation_guard()
    path, expected = item
    file = Path(path)
    assert sha(file) == expected
    unit = read(file)
    assert not unit['GT_open_attempts']
    direction, video = (unit['old']['P'][k] for k in ('pair', 'video'))
    meta = gaze.subset_metadata('Dance', video)
    bank = meta['videos'][video]
    obs = np.asarray(bank['observations'])
    boxes = np.array([line.split(',')[2:6] for line in bank['lines']], dtype=float)
    assert np.all(boxes[:, 2:] > 0)
    bits, previous = geometry(obs, boxes)
    endpoints = (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    keep = obs[:, 0] <= endpoints
    early, prior = geometry(obs[keep], boxes[keep])
    np.testing.assert_array_equal(early, bits[:, keep])
    np.testing.assert_array_equal(prior, previous[keep])
    folder = OUT / direction / video
    folder.mkdir(parents=True, exist_ok=True)
    arrays = folder / 'geometry.npz'
    np.savez_compressed(arrays, bits=bits, previous=previous)
    recipes = {}
    for control in order.fair.WITH_SIDE:
        name = f'P_AT_{control}'
        task = unit['tasks'][name]
        refs = {label: x for label, x in (('FACE', task), ('CONTROL', unit['old'][control]))}
        masks = {}
        for label, ref in refs.items():
            dest = Path(ref['folder'])
            prediction = dest / 'predictions_seal.json'
            if label == 'FACE':
                assert sha(prediction) == unit['receipts'][name]
            gaze.verify_predictions(dest)
            masks[label] = dict(ref=ref, sha=sha(prediction))
        recipes[control] = masks
    assert not guard
    receipt = folder / 'sealed.json'
    write(receipt, dict(pair=direction, video=video, source={path: expected}, geometry=sha(arrays),
                        predictions=recipes, GT_open_attempts=0, prefix_frame=endpoints))
    return str(receipt), sha(receipt)


def seal():
    guard = gaze.generation_guard()
    contract()
    pin, data = order.references(PARENT)
    start = perf_counter()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(seal_one, data['units'].items()))
    assert len(units) == 50 and not guard
    write(OUT / 'before_GT.json', dict(units=units, source={str(pin): sha(pin)},
          seconds=perf_counter() - start, GT_open_attempts=0))


def measure_one(item):
    from scripts.a800_face_proxy_risk import truth

    path, expected = item
    pin = Path(path)
    assert sha(pin) == expected
    z = read(pin)
    arrays = pin.parent / 'geometry.npz'
    assert not z['GT_open_attempts'] and sha(arrays) == z['geometry']
    with np.load(arrays) as data:
        bits, prev = data['bits'], data['previous']
    v = z['video']
    meta = gaze.subset_metadata('Dance', v)
    labels = truth(meta, 'Dance', v)
    obs = np.asarray(meta['videos'][v]['observations'])
    adjacent = prev != -1
    link = labels & labels[:, prev] & adjacent
    res = {}
    for control, values in z['predictions'].items():
        face, other = tuple(
            gaze.mask_from_seal(Path(values[k]['ref']['folder']), meta) for k in ('FACE', 'CONTROL'))
        assert all(sha(Path(x['ref']['folder']) / 'predictions_seal.json') == x['sha']
                   for x in values.values())
        for idx in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(face[:, idx].sum(1), other[:, idx].sum(1))
        extra = face & ~other
        lost = other & ~face
        keys = [np.ones_like(labels), labels, extra & labels, lost & labels,
                extra & ~labels, lost & ~labels, link, link & face[:, prev] & ~face,
                link & other[:, prev] & ~other, link & ~face[:, prev] & face,
                link & ~other[:, prev] & other]
        res[control] = np.stack([bits @ mask.sum(axis=0) for mask in keys], axis=1).tolist()
    return dict(pair=z['pair'], video=v, measures=res)


def report():
    start = perf_counter()
    seal_path = OUT / 'before_GT.json'
    master = read(seal_path)
    assert not master['GT_open_attempts'] and len(master['units']) == 50
    assert all(sha(Path(p)) == h for p, h in master['source'].items())
    with ProcessPoolExecutor(8) as pool:
        measured = list(pool.map(measure_one, master['units'].items()))
    rows, totals = [], {}
    for d in ('C1', 'C6'):
        group = sorted((z for z in measured if z['pair'] == d), key=lambda z: z['video'])
        rng = np.random.RandomState(0)
        n = len(group)
        assert n == 25
        sampled = rng.randint(n, size=(2000, n))
        totals[d] = {}
        for control in order.fair.WITH_SIDE:
            per_video = np.stack([z['measures'][control] for z in group])
            total = per_video.sum(axis=0)
            boot = per_video[sampled].sum(1)
            tp_ci = np.quantile(boot[:, :, 2] - boot[:, :, 3], (.025, .975), axis=0).T
            breaks_ci = np.quantile(boot[:, :, 7] - boot[:, :, 8], (.025, .975), axis=0).T
            totals[d][control] = {}
            for k, name in enumerate(SLICES):
                s = dict(zip(STATS, map(int, total[k]), strict=True))
                totals[d][control][name] = dict(s, delta_tp_ci=tp_ci[k].tolist(),
                                               delta_break_ci=breaks_ci[k].tolist())
                rows.append([d, control, name, s['gt'], s['face_only_tp'], s['control_only_tp'],
                             ci(tp_ci[k].tolist()), s['adjacent_gt'], s['face_breaks'], s['control_breaks'],
                             ci(breaks_ci[k].tolist())])
    write(PUBLIC / f'{NAME}.json', dict(seal=sha(seal_path), gt_free_geometry_seconds=master['seconds'],
          evaluation_seconds=perf_counter() - start, totals=totals, videos=measured))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# Dance 固定人数下的选择与身份连续性',
        '【GT，仅诊断】C1/C6 各 25 个 DEV 视频。两种同提示控制分别提供逐帧逐句人数，'
        '主方法使用 H100 封存的排序。逐个候选位置用原封存一对一匹配记录标记。'
        '相邻两帧均有同一固定 MOT ID 真实匹配时，统计选择从有到无的中断。'
        '每组差值为主方法减对照，区间按视频成对重抽 2,000 次。',
        table(['方向', '人数来自', '切面', '匹配行', '主法独有 TP', '对照独有 TP',
               'TP 差区间', '相邻匹配对', '主法中断', '对照中断', '中断差区间'], rows),
        '前四个分层切面合计为 ALL。首次出现和长断帧另列，与其它切面相交。'
        '遮挡由框重叠及底边位置近似。选择中断按固定候选 ID 计，官方 AssA 另用全视频匹配。',
        '生成切面打开 GT 0 次，独立的诊断程序才载入原真值匹配。没有新增 GPU、教师调用或预测。',
        '[预登记](face_dance_association_slices_20261203_PROTOCOL.md) · '
        '[逐视频统计](face_dance_association_slices_20261203.json)',
    )) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('contract', 'seal', 'report'))
    globals()[parser.parse_args().action]()
