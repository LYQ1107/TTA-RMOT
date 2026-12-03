"""Measure causal foreground scale against a static road hypothesis on fixed KITTI MOT."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.stats import rankdata

from flex_uda.a100.runtime import relocate
from scripts import a800_face_entry_budget as archive
from scripts import a800_face_kitti_epipolar_motion as lk
from scripts import a800_face_road_motion as road
from scripts.a800_face_kitti_foreground_flow import exclusive
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_observable_clock import blocks

NAME = 'face_kitti_projective_scale_20261203'
OUT = archive.OUT.with_name(NAME)
PUBLIC = archive.full.run.PUBLIC
LAGS = (3, 7)
FOCAL_RATIOS = (.5, .6, .7)
METRICS = ('RAW_FOOT', 'ROAD_FOOT', 'RAW_SCALE', 'DEPTH_SCALE', 'JOINT')
DIRECTIONS = {'C2', 'C5'}
gaze, sha, read, write = archive.gaze, archive.sha, archive.read, archive.write


def camera(shape, focal_ratio):
    height, width = shape
    focal = width * focal_ratio
    return np.array([[focal, 0., width/2], [0., focal, height/2], [0., 0., 1.]])


def depth_change(homography, feet, shape):
    """Log of static projected magnification, using the plane-induced homography scale."""
    xyz = np.column_stack((feet, np.ones(len(feet))))
    denominators = xyz @ homography[2]
    readings = []
    for ratio in FOCAL_RATIOS:
        k = camera(shape, ratio)
        metric = np.linalg.solve(k, homography @ k)
        scale = np.linalg.svd(metric, compute_uv=False)[1]
        if np.linalg.det(metric) < 0:
            scale *= -1
        depth_ratio = denominators / scale
        readings.append(-np.log(np.where(depth_ratio > 0, depth_ratio, np.nan)))
    readings = np.asarray(readings)
    predicted = np.median(readings, axis=0)
    predicted[np.ptp(readings, axis=0) > .03] = np.nan
    return predicted


def optical_change(old, new):
    if len(old) < 6:
        return np.nan
    i, j = np.triu_indices(len(old), k=1)
    previous = np.linalg.norm(old[i] - old[j], axis=1)
    current = np.linalg.norm(new[i] - new[j], axis=1)
    good = (previous >= 5) & (current > 0)
    if good.sum() < 8:
        return np.nan
    changes = np.log(current[good] / previous[good])
    typical = float(np.median(changes))
    return typical if np.median(np.abs(changes - typical)) <= .04 else np.nan


def background(src, dst, valid, boxes, half_height):
    valid = valid & (src[:, 1] >= half_height) & (dst[:, 1] >= half_height)
    valid &= road.in_background(src, boxes)
    src, dst = src[valid], dst[valid]
    return lk.fit(src, dst, False)


def measure(obs, raw_boxes, image_root, cutoff):
    image_pins = {}

    @lru_cache(maxsize=9)
    def gray(frame):
        path = image_root / f'{frame:06d}.png'
        if frame not in image_pins:
            image_pins[frame] = sha(path)
        with Image.open(path) as img:
            return cv2.resize(np.asarray(img.convert('L')), None, fx=.5, fy=.5,
                              interpolation=cv2.INTER_AREA)

    boxes = raw_boxes * .5
    feet = np.c_[boxes[:, [0, 2]].mean(1), boxes[:, 3]]
    box_scale = np.maximum(9., np.linalg.norm(boxes[:, 2:] - boxes[:, :2], axis=1))
    _, _, entered = blocks(obs)
    frames = {frame: {int(obs[i, 1]): i for i in ix} for frame, ix in gaze.by_frame(obs).items() if frame <= cutoff}
    scores = np.full((len(LAGS), len(METRICS), len(obs)), np.nan)
    counts = np.zeros((len(LAGS), 4), dtype=int)
    for frame, present in frames.items():
        for lag_index, lag in enumerate(LAGS):
            past = frames.get(frame - lag, {})
            common = [track for track in sorted(present.keys() & past.keys())
                      if entered[present[track]] <= frame - lag]
            if not common:
                continue
            counts[lag_index, 0] += len(common)
            a, b = gray(frame - lag), gray(frame)
            old_rows, new_rows = list(past.values()), list(present.values())
            first, last = [past[t] for t in common], [present[t] for t in common]
            src, edges = lk.features(a, boxes, old_rows, first)
            if src is None:
                continue
            dst, okay = lk.flow(a, b, src)
            okay &= lk.inside(dst, np.array([0, 0, b.shape[1]-1, b.shape[0]-1]))
            count = edges[1]
            okay[:count] &= road.in_background(dst[:count], boxes[new_rows])
            plane = background(src[:count], dst[:count], okay[:count], boxes[old_rows], a.shape[0]//2)
            if plane is None:
                continue
            counts[lag_index, 1] += len(common)
            depth = depth_change(plane, feet[first], a.shape)
            expected = cv2.perspectiveTransform(feet[first, None, :], plane)[:, 0]
            old_pos = {idx: k for k, idx in enumerate(old_rows)}
            new_pos = {idx: k for k, idx in enumerate(new_rows)}
            for j, (before, after) in enumerate(zip(first, last, strict=True)):
                if not np.isfinite(depth[j]) or not np.isfinite(expected[j]).all():
                    continue
                counts[lag_index, 2] += 1
                sl = slice(edges[j+1], edges[j+2])
                old, new = src[sl], dst[sl]
                keep = okay[sl] & exclusive(old, boxes[old_rows], old_pos[before])
                keep &= exclusive(new, boxes[new_rows], new_pos[after])
                scale = optical_change(old[keep], new[keep])
                if not np.isfinite(scale):
                    continue
                counts[lag_index, 3] += 1
                raw = np.linalg.norm(feet[after] - feet[before]) / (box_scale[after] * lag)
                proj = np.linalg.norm(feet[after] - expected[j]) / (box_scale[after] * lag)
                delta = abs(scale - depth[j]) / lag
                scores[lag_index, :, after] = [raw, proj, abs(scale)/lag, delta, proj + delta]
    return scores.mean(axis=0), counts, image_pins


def contract():
    shape = (192, 624)
    feet = np.array([[320., 145.], [360., 180.]])
    identity = np.eye(3)
    np.testing.assert_allclose(depth_change(identity, feet, shape), [0, 0], atol=1e-12)
    # A static plane translated along the optical axis has singular values .8, 1, 1.
    k = camera(shape, .6)
    projection = k @ np.diag([1., 1., .8]) @ np.linalg.inv(k)
    np.testing.assert_allclose(depth_change(projection, feet, shape), -np.log(.8), atol=1e-12)
    np.testing.assert_allclose(depth_change(-7*projection, feet, shape), -np.log(.8), atol=1e-12)
    x = np.array([[0., 0.], [8., 0.], [16., 0.], [0., 8.], [8., 8.], [16., 8.]])
    np.testing.assert_allclose(optical_change(x, x/.8 + [8., -12.]), -np.log(.8), atol=1e-12)
    np.testing.assert_allclose(optical_change(x, x + [8., -12.]), 0., atol=1e-12)
    assert np.isnan(optical_change(x[:5], x[:5]))
    assert np.isnan(optical_change(x, x * [1., 2.]))
    assert auroc(np.array([False, True]), np.array([[1., 2.], [1., 1.]])).tolist() == [1., .5]
    print('PASS projective depth and scale, abstention and tied AUROC', flush=True)


def video(job):
    vid, plan_pins = job
    guard = gaze.generation_guard()
    cv2.setNumThreads(1)
    start = perf_counter()
    md = gaze.subset_metadata('KITTI-V2', vid)
    data = md['videos'][vid]
    obs = np.asarray(data['observations'])
    types, tracker = typed_candidates(data)
    boxes = np.array([line.split(',')[2:6] for line in data['lines']], dtype=float)
    boxes[:, 2:] += boxes[:, :2]
    image_root = relocate(data['image_root'])
    end = int(obs[:, 0].max())
    cut = (int(obs[:, 0].min()) + end)//2
    cv2.setRNGSeed(0)
    scores, counts, images = measure(obs, boxes, image_root, end)
    measurement_seconds = perf_counter() - start
    cv2.setRNGSeed(0)
    prefix = obs[:, 0] <= cut
    short, _, short_images = measure(obs[prefix], boxes[prefix], image_root, cut)
    np.testing.assert_array_equal(scores[:, prefix], short)
    assert all(t <= cut and images[t] == h for t, h in short_images.items())
    eligible = np.isfinite(scores).all(0)
    assert np.array_equal(eligible, np.isfinite(scores).any(0))
    selected = {}
    for path, h in plan_pins:
        plan = read(Path(path))
        assert sha(Path(path)) == h and not plan['GT_open_attempts']
        direction, name, _, _, metadata, old_obs, _, _ = archive.bank(plan['unit'])
        assert name == vid and metadata['episodes'] == md['episodes']
        np.testing.assert_array_equal(old_obs, obs)
        selected[direction] = dict(path=path, sha=h, calls=plan['unit']['calls'], tokens=plan['unit']['tokens'])
    groups = [road.query_group(q['query_text']) for q in md['episodes']]
    assert len(selected) == 2 and not guard
    folder = OUT / vid
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'values.npz'
    np.savez_compressed(path, obs=obs, types=types, scores=scores)
    seal = folder / 'seal.json'
    write(seal, dict(path=str(path), sha=sha(path), plans=selected, tracker=tracker,
                     episodes=len(groups), groups=groups, image_sha256=images, prefix_to=cut,
                     candidates=len(obs), support=int(eligible.sum()), support_by_lag=counts.tolist(),
                     measurement_seconds=measurement_seconds, audited_seconds=perf_counter()-start,
                     GT_open_attempts=len(guard)))
    print(f'SEALED {vid}: {eligible.sum()}/{len(obs)} candidate observations', flush=True)
    return str(seal), sha(seal)


def generate():
    contract()
    start = perf_counter()
    guard = gaze.generation_guard()
    parent = archive.OUT / 'before_GT.json'
    original = read(parent)
    assert not original['GT_open_attempts'] and len(original['plans']) == 148
    videos = defaultdict(list)
    for path, pin in sorted(original['plans'].items()):
        loc = Path(path)
        if loc.parent.name in DIRECTIONS:
            videos[loc.stem].append((path, pin))
    assert len(videos) == 4 and all(len(x) == 2 for x in videos.values())
    with ProcessPoolExecutor(4) as pool:
        units = dict(pool.map(video, videos.items()))
    assert not guard and len(units) == 4
    write(OUT/'before_GT.json', dict(source_sha=sha(parent), units=units, GT_open_attempts=len(guard),
                                    new_teacher_calls=0, gpu_hours=0, wall_seconds=perf_counter()-start))


def auroc(y, scores):
    positive = int(y.sum())
    if 0 < positive < len(y):
        ranks = rankdata(scores, axis=1)
        return (ranks[:, y].sum(1) - positive*(positive+1)/2)/(positive*(len(y)-positive))
    return None


def summary(stats):
    if not stats:
        return dict(eligible=0, auroc=None)
    return dict(eligible=len(stats), auroc=dict(zip(METRICS, np.mean(stats, axis=0).tolist(), strict=True)))


def analysis_video(pin, digest):
    from scripts.a800_face_proxy_risk import truth

    assert sha(pin) == digest
    z = read(pin)
    assert not z['GT_open_attempts'] and sha(Path(z['path'])) == z['sha']
    with np.load(z['path']) as data:
        obs, types, scores = (data[key] for key in ('obs', 'types', 'scores'))
    name = pin.parent.name
    md = gaze.subset_metadata('KITTI-V2', name)
    np.testing.assert_array_equal(obs, md['videos'][name]['observations'])
    assert [list(road.query_group(q['query_text'])) for q in md['episodes']] == z['groups']
    y = truth(md, 'KITTI-V2', name)
    eligible = np.isfinite(scores).all(0)
    frames = gaze.by_frame(obs)
    order = defaultdict(list)
    possible = defaultdict(int)
    for q, (kind, category) in enumerate(z['groups']):
        if kind not in ('moving', 'still') or category not in (1, 2):
            continue
        sign = 1 if kind == 'moving' else -1
        tags = ('all', kind, f'{kind}/{category}')
        for ix in frames.values():
            domain = ix[types[ix] == category]
            actual = y[q, domain]
            if not 0 < actual.sum() < len(actual):
                continue
            for tag in tags:
                possible[tag] += 1
            common = domain[eligible[domain]]
            auc = auroc(y[q, common], sign*scores[:, common])
            if auc is not None:
                for tag in tags:
                    order[tag].append(auc)
    details = {tag: dict(possible=n, **summary(order[tag])) for tag, n in sorted(possible.items())}
    seen = set()
    paid = defaultdict(list)
    lookup = {tuple(r): i for i, r in enumerate(obs)}
    for direction, source in sorted(z['plans'].items()):
        path = Path(source['path'])
        assert sha(path) == source['sha']
        for frame, q, tr, _, probability in read(path)['paid']:
            kind, category = z['groups'][q]
            index = lookup[frame, tr]
            if kind not in ('moving', 'still') or category != types[index]:
                continue
            address = (frame, q, tr)
            for group in [direction] + (['deduplicated'] if address not in seen else []):
                sign = 1 if kind == 'moving' else -1
                paid[group].append([float(y[q, index]), probability, *list(sign*scores[:, index])])
            seen.add(address)
    return name, dict(candidates=z['candidates'], support=z['support'], detail=details,
                      receipts=z['plans'], counts=z['support_by_lag'], seconds=z['measurement_seconds']), paid


def evaluate():
    start = perf_counter()
    index = OUT/'before_GT.json'
    receipt = read(index)
    assert not receipt['GT_open_attempts'] and len(receipt['units']) == 4
    assert receipt['source_sha'] == sha(archive.OUT/'before_GT.json')
    for path, digest in receipt['units'].items():
        assert sha(Path(path)) == digest
    videos, calls = {}, defaultdict(list)
    for path, digest in sorted(receipt['units'].items()):
        name, stats, paid = analysis_video(Path(path), digest)
        videos[name] = stats
        for group, rows in paid.items():
            calls[group].extend(rows)
    paid_auc = {}
    for tag, rows in calls.items():
        data = np.asarray(rows)
        clip = data[np.isfinite(data).all(1)]
        auc = auroc(clip[:, 0].astype(bool), clip[:, 1:].T)
        paid_auc[tag] = dict(addresses=len(data), supported=len(clip), true=int(clip[:, 0].sum()),
                             auroc=None if auc is None else dict(zip(('TEACHER', *METRICS), auc.tolist(), strict=True)))
    totals = [x['detail']['all'] for x in videos.values()]
    coverage = sum(x['eligible'] for x in totals)/sum(x['possible'] for x in totals)
    avgs = {key: float(np.mean([d['auroc'][key] for d in totals if d['auroc']])) for key in METRICS}
    focus = videos['0019']['detail']['all']
    gates = dict(coverage=coverage >= .10, focus_lists=focus['eligible'] >= 100,
                 overall_gain=avgs['JOINT']-avgs['ROAD_FOOT'] >= .03,
                 focus_gain=bool(focus['auroc'] and focus['auroc']['JOINT']-focus['auroc']['ROAD_FOOT'] >= .02))
    write(PUBLIC / f'{NAME}.json', dict(seal=str(index), seal_sha=sha(index), videos=videos,
          eligible=sum(x['eligible'] for x in totals), possible=sum(x['possible'] for x in totals),
          coverage=coverage, macro_video_auroc=avgs, gates=gates, pass_gate=all(gates.values()),
          paid_auc=paid_auc, generation_seconds=receipt['wall_seconds'], evaluation_seconds=perf_counter()-start,
          generation_GT_open_attempts=0, new_teacher_calls=0, gpu_hours=0))
    print(f'CPU diagnostic gate {gates}', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().stage]()
