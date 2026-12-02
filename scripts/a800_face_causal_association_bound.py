"""Post-seal HOTA bounds for the current F25 readout and fixed MOT proposals."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts import a800_face_causal_pareto as run
from scripts.a800_face_causal_pareto_counts import reference_order
from scripts.a800_face_measurement_tables import table

NAME = 'face_causal_association_bound_20261202'
OUT = run.OUT.parent / NAME
read, sha, write = run.read, run.sha, run.write
ALPHA = np.arange(1, 20, dtype=float) / 20


def concentrated_mass(groups, capacities, union, freq):
    order = np.lexsort((-capacities, groups))
    g, caps = groups[order], capacities[order]
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    cumulative = np.r_[0, np.cumsum(caps)]
    offsets = np.repeat(cumulative[starts], np.diff(np.r_[starts, len(caps)]))
    prefix = cumulative[:-1] - offsets
    assigned = np.clip(union[g] - prefix, 0, caps)
    return float(np.sum(assigned ** 2 / freq[g]))


def exclusive_mass(rows, cols, frames, weights, image_width):
    row_best = np.zeros(len(frames))
    np.maximum.at(row_best, rows, weights)
    potential = float(row_best.sum())
    edge_frame = frames[rows]
    keys, count = np.unique(edge_frame * image_width + cols, return_counts=True)
    conflicts = np.unique(keys[count > 1] // image_width)
    start = np.searchsorted(edge_frame, conflicts, side='left')
    end = np.searchsorted(edge_frame, conflicts, side='right')
    for begin, stop in zip(start, end, strict=True):
        edge_slice = slice(begin, stop)
        present, local = np.unique(rows[edge_slice], return_inverse=True)
        costs = np.zeros((len(present), image_width))
        costs[local, cols[edge_slice]] = weights[edge_slice]
        i, j = linear_sum_assignment(costs, maximize=True)
        potential -= float(row_best[present].sum() - costs[i, j].sum())
    return potential


def masses(rows, cols, frames, gt_id, track, freq, image_width, n_tracks):
    if not len(rows):
        return 0., 0.
    ids = gt_id[rows]
    keys, inverse, sizes = np.unique(ids * n_tracks + track, return_inverse=True, return_counts=True)
    covered = np.bincount(gt_id[np.unique(rows)], minlength=len(freq))
    a = concentrated_mass(keys // n_tracks, sizes, covered, freq)
    b = exclusive_mass(rows, cols, frames, sizes[inverse] / freq[ids], image_width)
    return a, b


def episode_bound(gt, pad, boxes, tracks):
    if not len(gt):
        return np.zeros((2, len(ALPHA)))
    gt = gt[np.argsort(gt[:, 0], kind='stable')]
    frames = gt[:, 0].astype(int)
    _, ids = np.unique(gt[:, 1], return_inverse=True)
    freq = np.bincount(ids)
    box = gt[:, None, 2:6]
    candidates = pad[frames]
    prop = boxes[candidates]
    lo = np.maximum(box[..., :2], prop[..., :2])
    hi = np.minimum(box[..., :2] + box[..., 2:], prop[..., :2] + prop[..., 2:])
    intersect = np.maximum(0, hi - lo).prod(2)
    area = box[..., 2:].prod(2) + prop[..., 2:].prod(2)
    iou = intersect / np.maximum(area - intersect, np.finfo(float).tiny)
    row, col = np.nonzero(iou >= ALPHA[0] - 1e-9)
    values = iou[row, col]
    track = tracks[candidates[row, col]]
    n_tracks = int(tracks.max()) + 1
    result = []
    for alpha in ALPHA:
        use = values >= alpha - 1e-9
        result.append(masses(row[use], col[use], frames, ids, track[use], freq, pad.shape[1], n_tracks))
    return np.asarray(result).T


def contract():
    rng = np.random.RandomState(0)
    frames = np.repeat(np.arange(3), 2)
    ids = np.tile([0, 1], 3)
    freq = np.bincount(ids)
    for _ in range(75):
        edges = rng.rand(6, 3) < .45
        r, c = np.nonzero(edges)
        bounds = masses(r, c, frames, ids, c, freq, 3, 3)
        exact = 0.
        for allocation in product(*(tuple(np.flatnonzero(e)) + (-1,) for e in edges)):
            assignment = np.asarray(allocation)
            observed = assignment >= 0
            if np.unique(frames[observed] * 3 + assignment[observed]).size != observed.sum():
                continue
            matches = np.bincount(ids[observed] * 3 + assignment[observed], minlength=6).reshape(2, 3)
            exact = max(exact, np.sum(matches ** 2 / freq[:, None]))
        assert min(bounds) + 1e-10 >= exact
    np.testing.assert_allclose(concentrated_mass(np.array([0, 0]), np.array([3, 3]),
                                                np.array([5]), np.array([5])), 2.6)
    np.testing.assert_allclose(exclusive_mass(np.array([0, 1]), np.array([0, 0]),
                                              np.array([1, 1]), np.array([1., .8]), 1), 1.)
    print('PASS 75 exhaustively matched graphs, overlapping fragments and same-frame collisions', flush=True)


def seal_unit(job):
    u, pin = job
    c = u['case']
    d, v = c['pair'], c['evaluated_video']
    dest = OUT / 'rank' / d / v
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / 'sealed.json'
    if receipt.exists():
        s = read(receipt)
        assert s['input'] == pin and not s['GT_open_attempts']
        assert sha(dest / 'order.npy') == s['rank_sha']
        return str(receipt), sha(receipt)
    guard = run.gaze.generation_guard()
    _, _, scores, _, task = reference_order(u, 'F25', pin)
    np.save(dest / 'order.npy', scores)
    assert not guard
    write(receipt, dict(task=task, input=pin, rank_sha=sha(dest / 'order.npy'),
                        GT_open_attempts=0, new_teacher_calls=0))
    return str(receipt), sha(receipt)


def seal():
    start = perf_counter()
    source = run.OUT / 'before_GT.json'
    s = read(source)
    assert not s['GT_open_attempts'] and len(s['units']) == 740
    plan = read(run.OUT / 'plan.json')
    assert not plan['GT_open_attempts'] and len(plan['units']) == 148
    jobs = [(u, s['units'][str(run.OUT / 'units' / 'F25' / u['case']['pair'] / u['case']['evaluated_video'])])
            for u in plan['units']]
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(seal_unit, jobs))
    assert len(units) == 148
    write(OUT / 'before_GT.json', dict(source=sha(source), units=units, GT_open_attempts=0,
                                      seconds=perf_counter()-start))
    print('SEALED', len(units), 'causal rank files', flush=True)


def evaluate_unit(item):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_mot_hota_bound import GRID, episode

    path, pin = item
    receipt = Path(path)
    s = read(receipt)
    assert sha(receipt) == pin and not s['GT_open_attempts']
    task = s['task']
    d, v = task['pair'], task['video']
    target = run.gaze.PAIRS[d][1]
    folder = Path(task['folder'])
    done = read(folder / 'official_completion.json')
    assert done['prediction_seal_sha256'] == sha(folder / 'predictions_seal.json')
    assert done['status'] == 'PASS'
    md = run.gaze.subset_metadata(target, v)
    bank = md['videos'][v]
    rows = np.asarray([[float(x) for x in text.split(',')[:6]] for text in bank['lines']])
    frame = rows[:, 0].astype(int)
    _, indices = np.unique(rows[:, 1], return_inverse=True)
    n_frames = max(int(frame.max()), max(e['frame_count'] for e in md['episodes'])) + 1
    width = np.bincount(frame).max()
    pad = np.full((n_frames, width), len(frame), dtype=int)
    for f, ix in run.gaze.by_frame(rows[:, :2]).items():
        assert len(np.unique(indices[ix])) == len(ix)
        pad[int(f), :len(ix)] = ix
    boxes = np.vstack((rows[:, 2:6], np.zeros(4)))
    tracks = np.r_[indices, indices.max() + 1]
    score_file = receipt.with_name('order.npy')
    assert sha(score_file) == s['rank_sha']
    scores = np.load(score_file, mmap_mode='r')
    assert scores.shape == (len(md['episodes']), len(frame))
    curve = np.zeros((len(ALPHA), len(GRID)))
    bounds = np.zeros((2, len(ALPHA)))
    gt_count = 0
    gt_dir = gt_root(target) / 'gt_template' / v
    for q, row in enumerate(md['episodes']):
        gt_file = gt_dir / row['expression_id'] / 'gt.txt'
        text = gt_file.read_text().strip()
        if not text:
            continue
        raw = np.array([[float(x) for x in l.split(',')[:8]] for l in text.splitlines()])
        keep = (raw[:, 6].astype(int) != 0) & (raw[:, 7].astype(int) == 1)
        ignored = np.bincount(raw[~keep, 0].astype(int), minlength=n_frames)
        gd = raw[keep]
        curve += episode(gd, ignored, pad, boxes, tracks, np.r_[scores[q], -np.inf])
        bounds += episode_bound(gd, pad, boxes, tracks)
        gt_count += int(keep.sum())
    assert gt_count == int(done['metrics']['GT_Dets'])
    return d, gt_count, len(md['episodes']), curve, bounds


def evaluate():
    from scripts.a800_face_mot_hota_bound import certificate

    start = perf_counter()
    source = OUT / 'before_GT.json'
    s = read(source)
    assert not s['GT_open_attempts'] and s['source'] == sha(run.OUT / 'before_GT.json')
    assert len(s['units']) == 148
    assert all(sha(Path(p)) == h for p, h in s['units'].items())
    stats = defaultdict(lambda: dict(gt=0, episodes=0, curve=0, bounds=0))
    with ProcessPoolExecutor(12) as pool:
        for d, gt, episodes, curve, bounds in pool.map(evaluate_unit, s['units'].items()):
            x = stats[d]
            x['gt'] += gt
            x['episodes'] += episodes
            x['curve'] += curve
            x['bounds'] += bounds
    assert sum(x['episodes'] for x in stats.values()) == 3506
    prior = read(run.PUBLIC / 'face_count_ceiling_20261201.json')
    official = read(run.PUBLIC / (run.NAME + '.json'))
    rows, deltas = [], []
    result = {}
    for d, x in sorted(stats.items()):
        cert = certificate(x['curve'], x['gt'])
        historical = prior['directions'][d]
        assert abs(cert['any_selection_HOTA_upper']
                   - historical['certificate']['any_selection_HOTA_upper']) < 1e-7
        rb = np.minimum(1., x['bounds'] / x['gt'] + 1e-10)
        free = np.minimum(cert['any_ratio_upper'], rb.min(0))
        prefix = np.minimum(cert['prefix_ratio_upper'], free)
        value = lambda r: float(100 * np.sqrt(r).mean())
        u, v = value(free), value(prefix)
        f25 = official['results']['F25'][d]['metrics']['HOTA']
        assert u + 1e-7 >= v and v + 1e-7 >= f25
        comparisons = {k: [v-z['baseline'], u-z['baseline']] for k, z in historical['limits'].items()}
        rows.append([d, f25, cert['any_selection_HOTA_upper'], value(rb[0]), value(rb[1]), u, v])
        deltas.append([d, *(a for k in ('25/SINGLE', '25/BEST', '100/SINGLE', '100/BEST')
                             for a in comparisons[k])])
        result[d] = dict(f25=f25, fixed_mot_upper=u, current_order_upper=v, reference=historical['limits'],
                         delta=comparisons, prefix_ratio=prefix.tolist(), free_ratio=free.tolist(),
                         concentration_ratio=rb[0].tolist(), exclusive_ratio=rb[1].tolist(), old=cert)
    for values in (rows, deltas):
        values.append(['宏平均', *np.mean([v[1:] for v in values], axis=0).tolist()])
    elapsed = perf_counter() - start
    write(run.PUBLIC / (NAME + '.json'), dict(
        generation_seal=sha(source), GT_open_attempts_in_generation=0, new_GPU_calls=0,
        new_teacher_calls=0, directions=result, summary=rows, comparator_deltas=deltas,
        generation_seconds=s['seconds'], evaluation_seconds=elapsed,
    ))
    string = lambda values: [[r[0], *(f'{v:.3f}' for v in r[1:])] for r in values]
    (run.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# 当前逐帧方法的固定 MOT 关联上限',
        '【ORACLE，仅诊断】6 个方向、148 个方向–视频、3,506 个表达。'
        '全量复现 25% 档现行名单，连续顺序的原人数投影逐行一致。',
        table(['方向', '25% 官评', '旧任意成员上界', '轨迹浓度约束', '帧内互斥约束', '新任意成员上界',
               '只变人数的上界'], string(rows)),
        '## 相对各历史普通蒸馏对照的增益上界',
        table(['方向', '25% 单框／只人数', '25% 单框／任意', '25% 最强／只人数', '25% 最强／任意',
               '满量单框／只人数', '满量单框／任意', '满量最强／只人数', '满量最强／任意'], string(deltas)),
        '所有上界都允许离线使用真值、忽略部分误检并放松跨轨迹冲突。它们给出在固定候选和 ID 下'
        '不可能超过的数值，不能作为任何因果方法的性能。主策略的真实 25% 评分与 148 个已封存预测保持一致。',
        f"全部分数先在无 GT 下封存，随后用独立进程读取官方 GT。CPU 预测重放 {s['seconds']:.2f} 秒，"
        f"离线分析 {elapsed:.2f} 秒。新增 GPU 和教师调用均为零。",
        '[定义和证明](face_causal_association_bound_20261202_PROTOCOL.md) · '
        '[六向精确结果](face_causal_association_bound_20261202.json) · '
        '[主方法全量评测](face_causal_pareto_20261202_REPORT.md)',
    )) + '\n')
    print(rows, deltas, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'seal', 'evaluate'))
    globals()[parser.parse_args().phase]()
