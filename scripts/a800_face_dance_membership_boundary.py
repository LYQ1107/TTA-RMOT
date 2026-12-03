"""Audit which fixed-count interruptions can change inside a preserved native roster."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_association_slices as slices
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth

NAME = 'face_dance_membership_boundary_20261203'
gaze, read, sha, write = slices.gaze, slices.read, slices.sha, slices.write
FIELDS = ('observed', 'zero_capacity', 'priority_blocked', 'individually_repairable',
          'minimum_priority', 'minimum_unrestricted')


def classify(selection, native, labels, past, frames):
    incumbents = labels & labels[:, past] & (past >= 0) & selection[:, past]
    breaks = incumbents & ~selection
    counts = np.zeros(len(FIELDS), dtype=np.int64)
    for ix in frames.values():
        k = selection[:, ix].sum(axis=1)
        old = native[:, ix]
        positive = np.minimum(k, old.sum(axis=1))
        negative = k - positive
        incumbent = incumbents[:, ix]
        changes = breaks[:, ix]
        assert not ((selection[:, ix] & ~old).sum(axis=1) > negative).any()
        blocked = ~old & (negative[:, None] == 0)
        zero = k[:, None] == 0
        minimum = np.maximum((incumbent & old).sum(axis=1) - positive, 0)
        minimum += np.maximum((incumbent & ~old).sum(axis=1) - negative, 0)
        free = np.maximum(incumbent.sum(axis=1) - k, 0)
        observed = changes.sum(axis=1)
        assert np.all(free <= minimum) and np.all(minimum <= observed)
        stats = np.stack((observed, (changes & zero).sum(axis=1),
                          (changes & blocked & ~zero).sum(axis=1),
                          (changes & ~blocked & ~zero).sum(axis=1), minimum, free), axis=1)
        counts += stats.sum(axis=0)
    assert counts[0] == counts[1:4].sum()
    return counts.tolist()


def measure(item):
    path, digest = item
    pin = Path(path)
    assert sha(pin) == digest
    z = read(pin)
    assert not z['GT_open_attempts']
    src, original = next(iter(z['source'].items()))
    assert sha(Path(src)) == original
    baseline = read(Path(src))
    native_file = Path(baseline['old']['P']['folder'])
    gaze.verify_predictions(native_file)
    d, v = z['pair'], z['video']
    meta = gaze.subset_metadata('Dance', v)
    obs = np.asarray(meta['videos'][v]['observations'])
    frames = gaze.by_frame(obs)
    native = gaze.mask_from_seal(native_file, meta)
    geo = pin.parent / 'geometry.npz'
    assert sha(geo) == z['geometry']
    with np.load(geo) as data:
        previous = data['previous']
    labels = truth(meta, 'Dance', v)
    out = {}
    for control, values in z['predictions'].items():
        face, other = values['FACE'], values['CONTROL']
        folder = Path(face['ref']['folder'])
        assert sha(folder / 'predictions_seal.json') == face['sha']
        current = gaze.mask_from_seal(folder, meta)
        folder = Path(other['ref']['folder'])
        assert sha(folder / 'predictions_seal.json') == other['sha']
        roster = gaze.mask_from_seal(folder, meta)
        assert all(np.array_equal(current[:, i].sum(1), roster[:, i].sum(1)) for i in frames.values())
        out[control] = classify(current, native, labels, previous, frames)
    return dict(pair=d, video=v, counts=out)


def report():
    start = perf_counter()
    path = slices.OUT / 'before_GT.json'
    source = read(path)
    assert not source['GT_open_attempts'] and len(source['units']) == 50
    with ProcessPoolExecutor(8) as pool:
        videos = list(pool.map(measure, source['units'].items()))
    from scripts.a800_face_dance_order_evidence import fair

    values, rows = {}, []
    for d in ('C1', 'C6'):
        values[d] = {}
        for k in fair.WITH_SIDE:
            x = [v['counts'][k] for v in sorted(videos, key=lambda v: v['video']) if v['pair'] == d]
            total = np.sum(x, axis=0)
            values[d][k] = dict(zip(FIELDS, total.tolist(), strict=True))
            rows.append([d, k, *total.tolist()])
    write(PUBLIC / f'{NAME}.json', dict(seal=sha(path), videos=videos,
          totals=values, seconds=perf_counter() - start))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# 原生名单边界对 Dance 连续排序的限制',
        '【GT，仅诊断】沿用 50 个方向–视频封存的 H100 排序及同人数控制。'
        '在一对相邻真匹配中，上帧已选、本帧未选即为中断。'
        '本帧保留原生名单的优先级时，原选中和原未选中分别有固定容量。'
        '先统计逐候选是否进入可选集合，再检查整帧是否能同时保留全部真匹配的前帧已选轨迹。',
        table(['方向', '人数参照', '中断', '本帧人数为零', '单个被原生优先挡住',
               '单个具备入选资格', '固定优先的最少中断', '仅固定人数的最少中断'], rows),
        '这里的最少值以真实匹配为参照，只固定每一步既有前帧名单。'
        '它衡量名单优先级怎样限制单步读出，并未生成新轨迹预测或重新计算 HOTA。'
        '没有教师调用和模型运行。GT 使用已封存的一对一匹配。',
    )) + '\n')


if __name__ == '__main__':
    report()
