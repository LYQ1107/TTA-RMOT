"""Measure causal background compensation on the existing KITTI candidate bank."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image
from scipy.stats import rankdata

from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata,
)

NAME = 'face_road_motion_20261202'
OUT = PRIOR.parent / NAME
LAGS = (1, 3, 7)
METRICS = ('raw_1', 'raw_multi', 'full_1', 'full_multi', 'road_center_multi', 'road_foot_multi')
MOTION = re.compile(r'\b(?:move[sd]?|moving|movement|motion|walk(?:s|ing|ed)?|walking|'
                    r'run(?:s|ning)?|ran|driv(?:e[sn]?|ing)|drove)\b')
STILL = re.compile(r'\b(?:stationary|park(?:s|ed|ing)?|stand(?:s|ing)?|stood|stopp(?:ed|ing)|still)\b')
DIRECTION = re.compile(r'\b(?:opposite|contrary|reverse|same direction|parallel|turn\w*|oncoming|'
                       r'leftward|rightward|towards? us|towards? (?:the|our) camera)\b')


def in_background(points, boxes):
    keep = np.ones(len(points), bool)
    for x1, y1, x2, y2 in boxes:
        keep &= ~((points[:, 0] >= x1-2) & (points[:, 0] <= x2+2) &
                  (points[:, 1] >= y1-2) & (points[:, 1] <= y2+2))
    return keep


def reference(previous, current, old_boxes, new_boxes, road):
    height, width = previous.shape
    mask = np.full((height, width), 255, np.uint8)
    lower = height // 2 if road else 0
    mask[:lower] = 0
    for a, b, c, d in old_boxes.astype(int):
        mask[max(b-2, 0):min(d+3, height), max(a-2, 0):min(c+3, width)] = 0
    old = cv2.goodFeaturesToTrack(previous, 200, .01, 6, mask=mask)
    if old is None or len(old) < 20:
        return None, np.nan
    new, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, old, None,
                                           winSize=(15, 15), maxLevel=3)
    a, b = old.reshape(-1, 2), new.reshape(-1, 2)
    good = status.ravel().astype(bool) & in_background(b, new_boxes)
    good &= (b[:, 0] >= 0) & (b[:, 0] < width) & (b[:, 1] >= lower) & (b[:, 1] < height)
    held = np.arange(len(a)) % 5 == 0
    train, probe = good & ~held, good & held
    if train.sum() < 8 or probe.sum() < 4:
        return None, np.nan
    homography, inliers = cv2.findHomography(a[train], b[train], cv2.RANSAC, 1.5)
    if homography is None or inliers.sum() < 8:
        return None, np.nan
    estimated = cv2.perspectiveTransform(a[probe, None, :], homography)[:, 0]
    error = float(np.median(np.linalg.norm(estimated-b[probe], axis=1)))
    return (homography if error <= 1.5 else None), error


def project(point, homography):
    result = homography @ np.r_[point, 1.]
    return result[:2] / result[2] if abs(result[2]) > 1e-12 else np.full(2, np.nan)


def measure(obs, boxes, image_root, cutoff):
    @lru_cache(maxsize=8)
    def gray(frame):
        with Image.open(image_root / f'{frame:06d}.png') as image:
            return cv2.resize(np.asarray(image.convert('L')), None, fx=.5, fy=.5,
                              interpolation=cv2.INTER_AREA)

    boxes = boxes / 2.
    centers = (boxes[:, :2]+boxes[:, 2:])*.5
    feet = np.column_stack((centers[:, 0], boxes[:, 3]))
    scale = np.maximum(9., np.linalg.norm(boxes[:, 2:]-boxes[:, :2], axis=1))
    slots = np.full((4, len(LAGS), len(obs)), np.nan)
    frames = defaultdict(dict)
    for i, (frame, track) in enumerate(obs):
        if frame <= cutoff:
            frames[int(frame)][int(track)] = i
    diagnostics = []
    for now, current in sorted(frames.items()):
        for l, lag in enumerate(LAGS):
            then = now-lag
            old = frames.get(then)
            if not old or not (common := current.keys() & old.keys()):
                continue
            a, b = gray(then), gray(now)
            before, after = boxes[list(old.values())], boxes[list(current.values())]
            full, full_error = reference(a, b, before, after, False)
            road, road_error = reference(a, b, before, after, True)
            diagnostics.append((now, lag, full_error, road_error))
            for track in sorted(common):
                i, j = current[track], old[track]
                factor = scale[i]*lag
                slots[0, l, i] = np.linalg.norm(centers[i]-centers[j])/factor
                for m, h, points in ((1, full, centers), (2, road, centers), (3, road, feet)):
                    if h is not None:
                        slots[m, l, i] = np.linalg.norm(points[i]-project(points[j], h))/factor
    multi = np.ma.median(np.ma.masked_invalid(slots), axis=1).filled(np.nan)
    multi[np.isfinite(slots).sum(axis=1) < 2] = np.nan
    return np.stack((slots[0, 0], multi[0], slots[1, 0], *multi[1:])), np.asarray(diagnostics)


def query_group(text):
    category, _ = intent(text)
    move, still = bool(MOTION.search(text.lower())), bool(STILL.search(text.lower()))
    if DIRECTION.search(text.lower()) and category:
        return 'direction', category
    if not category or move == still:
        return 'other', category
    return ('moving' if move else 'still'), category


def generate_video(case):
    guard = generation_guard()
    start = time.perf_counter()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    video = case['evaluated_video']
    md = subset_metadata('KITTI-V2', video)
    bank = md['videos'][video]
    types, _ = typed_candidates(bank)
    obs = np.asarray(bank['observations'])
    boxes = np.array([r.split(',')[2:6] for r in bank['lines']], float)
    boxes[:, 2:] += boxes[:, :2]
    root = Path(bank['image_root'])
    path = Path(case['temporal_queries'])
    assert file_sha(path) == case['temporal_queries_sha256']
    queries = read(path)['queries']
    assert [q['query_id'] for q in queries] == [e['expression_id'] for e in md['episodes']]
    last = int(obs[:, 0].max())
    cut = (int(obs[:, 0].min())+last)//2
    all_values, fit = measure(obs, boxes, root, last)
    cv2.setRNGSeed(0)
    prefix, _ = measure(obs, boxes, root, cut)
    np.testing.assert_array_equal(all_values[:, obs[:, 0] <= cut], prefix[:, obs[:, 0] <= cut])
    folder = OUT / video
    folder.mkdir(parents=True, exist_ok=True)
    evidence = folder/'evidence.npz'
    np.savez_compressed(evidence, obs=obs, types=types, scores=all_values, fits=fit)
    pin = folder/'seal.json'
    assert not guard
    atomic_json(pin, dict(sha=file_sha(evidence), queries=[query_group(q['query_text']) for q in queries],
                          query_sha=file_sha(path), prefix_end=cut, gt=len(guard),
                          elapsed_cpu_worker_seconds=time.perf_counter()-start))
    return str(pin), file_sha(pin)


def generate():
    cases = [c for c in cohort('full') if c['pair'] == 'C2']
    assert len(cases) == 4
    with ProcessPoolExecutor(4) as pool:
        pins = dict(pool.map(generate_video, cases))
    atomic_json(OUT/'before_GT.json', dict(pins=pins, gt=0, teacher_calls=0, GPU=0, metrics=METRICS))


def compare(labels, scores):
    positive = int(labels.sum())
    if not 0 < positive < len(labels):
        return None
    ranks = rankdata(scores, axis=1)
    return (ranks[:, labels].sum(1)-positive*(positive+1)*.5)/(positive*(len(labels)-positive))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    index = OUT/'before_GT.json'
    receipt = read(index)
    assert receipt['gt'] == 0 and len(receipt['pins']) == 4
    rows, quality, gate = [], {}, {}
    for name, sha in sorted(receipt['pins'].items()):
        pin = Path(name)
        assert file_sha(pin) == sha
        seal = read(pin)
        path = pin.with_name('evidence.npz')
        assert seal['gt'] == 0 and file_sha(path) == seal['sha']
        with np.load(path) as arrays:
            obs, types, scores, fits = (arrays[k] for k in ('obs', 'types', 'scores', 'fits'))
        v = pin.parent.name
        labels = truth(subset_metadata('KITTI-V2', v), 'KITTI-V2', v)
        by_frame = defaultdict(list)
        for j, f in enumerate(obs[:, 0]):
            by_frame[int(f)].append(j)
        fit_counts = {}
        for i, n in enumerate(('full', 'road'), 2):
            values = fits[:, i]
            fit_counts[n] = dict(attempts=len(values), evaluated=int(np.isfinite(values).sum()),
                                 accepted=int((values <= 1.5).sum()), median_px=float(np.nanmedian(values)))
        quality[v] = dict(fits=fit_counts, seconds=seal['elapsed_cpu_worker_seconds'])
        groups = {'moving': [], 'still': []}
        for motion in ('moving', 'still'):
            possible = tested = supported = 0
            for q, (tag, category) in enumerate(seal['queries']):
                if tag != motion:
                    continue
                sign = 1 if motion == 'moving' else -1
                tested += 1
                for ids in by_frame.values():
                    relevant = np.asarray(ids)[types[ids] == category]
                    if not (0 < labels[q, relevant].sum() < len(relevant)):
                        continue
                    possible += 1
                    eligible = relevant[np.isfinite(scores[:, relevant]).all(0)]
                    res = compare(labels[q, eligible], sign*scores[:, eligible])
                    if res is not None:
                        groups[motion].append(res)
                        supported += 1
            avg = (np.mean(groups[motion], 0).tolist() if supported else [None]*len(METRICS))
            rows.append([v, motion, tested, possible, supported, *avg])
        union = groups['moving']+groups['still']
        if union:
            a = np.mean(union, 0).tolist()
            gate[v] = dict(road_foot_minus_full_1=a[-1]-a[2], jointly_defined=len(union))
        else:
            gate[v] = dict(road_foot_minus_full_1=None, jointly_defined=0)
        quality[v]['directions_excluded'] = sum(name == 'direction' for name, _ in seal['queries'])
    positives = sum(x['jointly_defined'] and x['road_foot_minus_full_1'] > 0 for x in gate.values())
    atomic_json(PUBLIC/(NAME+'.json'), dict(rows=rows, fields=METRICS, quality=quality, seal=file_sha(index),
                                          per_video_gate=gate, gate_pass=positives>=3, gt_generation=0))
    printable = [[x if x is not None else 'NA' for x in row] for row in rows]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# KITTI 因果道路补偿的信号检验',
        '四个视频均属 DEV。先封存全量无标签证据，随后复用独立的官方一对一匹配。'
        '前 1、3、7 帧直接估计各间隔的参考变换，使用至少两个有效尺度的中位数。'
        '论文采用连续帧变换累积，本实验固定比较直接间隔，并包括同一 LK/RANSAC 框架下的全图单尺度对照。'
        '标签带有颜色与方位等条件，只能说明合法候选的指代排序信号。',
        table(['视频', '语言组', '表达', '可比前候选单元', '共同支持单元', *METRICS], printable),
        table(['视频', '全图通过/尝试', '道路通过/尝试', '道路底边 − 全图单尺度', '共同支持', 'CPU 工作者秒（含前缀复算）'],
              [[v, *[f"{q['fits'][k]['accepted']}/{q['fits'][k]['attempts']}" for k in ('full', 'road')],
                gate[v]['road_foot_minus_full_1'], gate[v]['jointly_defined'], q['seconds']] for v, q in quality.items()]),
        f'按视频统计，底边多尺度在 {positives}/4 视频优于全图单尺度。预登记门槛 {"通过" if positives>=3 else "未通过"}。'
        '零新教师调用，零 GPU，全部视频前缀逐项一致，生成 GT 打开数为 0。这里没有生成新的 RMOT 预测或 HOTA 成绩。',
        '[论文与事前口径](face_literature_and_motion_protocol_20261202.md)',
    ))+'\n')
    print(rows, quality, gate, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('generate', 'evaluate'))
    globals()[cli.parse_args().phase]()
