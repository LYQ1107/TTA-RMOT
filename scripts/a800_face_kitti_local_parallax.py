"""Test local causal background displacement at fixed observation and roster budgets."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.stats import rankdata

from scripts import a800_face_kitti_epipolar_motion as lk
from scripts import a800_face_kitti_foreground_flow as foreground
from scripts import a800_face_kitti_spatial_scope as parent
from scripts import a800_face_road_motion as road
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_observable_clock import blocks
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_local_parallax_20261203'
OUT = parent.OUT.with_name(NAME)
gaze, read, sha, write = parent.gaze, parent.read, parent.sha, parent.write
ARMS = ('GLOBAL', 'LOCAL', 'DUAL', 'FIXED_BLEND', 'ONLINE_BLEND')
LAGS = (3, 7)


def local_flow(points, delta, foot, radii):
    offsets = (points - foot) / radii
    distance = np.square(offsets).sum(axis=1)
    neighbors = np.argsort(distance, kind='stable')[:48]
    use = neighbors[distance[neighbors] <= 4.]
    if len(use) < 16:
        return None
    holdout = np.arange(len(use)) % 4 == 0
    train, test = use[~holdout], use[holdout]
    polygon = cv2.convexHull(offsets[train].astype(np.float32))
    if cv2.pointPolygonTest(polygon, (0., 0.), False) < 0:
        return None
    matrix = np.column_stack((np.ones(len(points)), offsets))
    spatial = np.exp(-.5 * distance[train])
    weight = spatial.copy()
    for _ in range(5):
        factor = np.sqrt(weight[:, None])
        fit, _, rank, _ = np.linalg.lstsq(matrix[train] * factor, delta[train] * factor, rcond=None)
        if rank < 3:
            return None
        errors = np.linalg.norm(delta[train] - matrix[train] @ fit, axis=1)
        width = max(.35, 1.5 * float(np.median(errors)))
        weight = spatial * np.minimum(1., width / np.maximum(errors, 1e-10))
    loss = np.median(np.linalg.norm(delta[test] - matrix[test] @ fit, axis=1))
    if loss > 1.5:
        return None
    return fit, float(loss)


def pixels(before, boxes):
    floor = boxes.copy()
    floor[:, 1] = .40 * boxes[:, 1] + .60 * boxes[:, 3]
    return foreground.windows(before, floor)


def measure(obs, boxes, images, cutoff):
    @lru_cache(maxsize=9)
    def gray(t):
        with Image.open(images / f'{t:06d}.png') as image:
            return cv2.resize(np.asarray(image.convert('L')), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)

    boxes = boxes * .5
    feet = np.c_[boxes[:, [0, 2]].mean(1), boxes[:, 3]]
    norm = np.maximum(9., np.linalg.norm(boxes[:, 2:] - boxes[:, :2], axis=1))
    _, _, entered = blocks(obs)
    frames = {f: {int(obs[i, 1]): i for i in ix} for f, ix in gaze.by_frame(obs).items() if f <= cutoff}
    measured = np.full((len(LAGS), 3, len(obs)), np.nan)
    support = np.zeros((len(LAGS), 4, len(obs)), dtype=bool)
    errors = np.full((len(LAGS), len(obs)), np.nan)
    for t, now in frames.items():
        for r, lag in enumerate(LAGS):
            earlier = frames.get(t - lag, {})
            visible = [k for k in now if k in earlier and entered[now[k]] <= t - lag]
            if not visible:
                continue
            old_ids, new_ids = np.asarray(list(earlier.values())), np.asarray(list(now.values()))
            first, last = np.asarray([earlier[k] for k in visible]), np.asarray([now[k] for k in visible])
            support[r, 0, last] = True
            a, b = gray(t - lag), gray(t)
            height, width = a.shape
            mask = np.zeros_like(a)
            mask[height // 2:] = 255
            for x0, y0, x1, y1 in boxes[old_ids].astype(int):
                mask[max(y0 - 2, 0):min(y1 + 3, height), max(x0 - 2, 0):min(x1 + 3, width)] = 0
            bg = cv2.goodFeaturesToTrack(a, 280, .01, 4, mask=mask)
            if bg is None or len(bg) < 16:
                continue
            bg = bg[:, 0]
            fg, owner = pixels(a, boxes[first])
            before_idx = {i: j for j, i in enumerate(old_ids)}
            after_idx = {i: j for j, i in enumerate(new_ids)}
            old_selector = np.asarray([before_idx[i] for i in first])
            new_selector = np.asarray([after_idx[i] for i in last])
            n = len(bg)
            src = np.concatenate((bg, fg))
            dst, good = lk.flow(a, b, src)
            good &= ((dst >= [0, 0]) & (dst < [width, height])).all(1)
            free = good[:n] & (dst[:n, 1] >= height // 2) & road.in_background(dst[:n], boxes[new_ids])
            points, next_points = src[:n][free], dst[:n][free]
            if len(points) < 16:
                continue
            homography = lk.fit(points, next_points, False)
            if homography is None:
                continue
            support[r, 1, last] = True
            paired = (good[n:] & foreground.exclusive(src[n:], boxes[old_ids], old_selector[owner])
                      & foreground.exclusive(dst[n:], boxes[new_ids], new_selector[owner]))
            motion = dst[n:] - src[n:]
            global_foot = cv2.perspectiveTransform(feet[first, None, :], homography)[:, 0]
            for j, i in enumerate(last):
                if not np.isfinite(global_foot[j]).all():
                    continue
                radii = np.maximum([32., 14.], (boxes[first[j], 2:] - boxes[first[j], :2]) * [1.5, .5])
                ref = local_flow(points, next_points - points, feet[first[j]], radii)
                if ref is None:
                    continue
                support[r, 2, i] = True
                fit, error = ref
                part = paired & (owner == j)
                if part.sum() < 3:
                    continue
                loc = (src[n:][part] - feet[first[j]]) / radii
                expected = np.column_stack((np.ones(len(loc)), loc)) @ fit
                residual = np.median(motion[part] - expected, axis=0)
                local_foot = feet[i] - feet[first[j]] - fit[0]
                separate = [np.linalg.norm(feet[i] - global_foot[j]), np.linalg.norm(local_foot),
                            .5 * (np.linalg.norm(local_foot) + np.linalg.norm(residual))]
                measured[r, :, i] = np.asarray(separate) / (norm[i] * lag)
                errors[r, i] = error
                support[r, 3, i] = True
    complete = support[:, 3].all(axis=0)
    scores = np.full((3, len(obs)), np.nan)
    scores[:, complete] = measured[:, :, complete].mean(axis=0)
    return scores, support, errors


def query_routes(texts):
    signatures = list(map(predicate, texts))
    groups = defaultdict(list)
    for i, tag in enumerate(signatures):
        if tag:
            groups[tag].append(i)
    routes, hold = {}, {}
    for q, (text, tag) in enumerate(zip(texts, signatures, strict=True)):
        kind, category = road.query_group(text)
        if not tag or kind not in ('moving', 'still') or category not in (1, 2):
            continue
        motion = 'moving' if kind == 'moving' else 'stationary'
        if motion not in tag:
            continue
        residual = tag - {motion}
        noun = {'vehicle', 'car'} if category == 1 else {'person'}
        pure = not (residual - noun)
        sibling = () if pure else groups.get(residual)
        if pure or sibling:
            routes[q] = (kind, category, tuple(sibling), pure)
        hold[q] = kind
    return routes, hold


def mixed_scores(scores, weight):
    g, a, f = scores
    return dict(GLOBAL=g, LOCAL=a, DUAL=f, FIXED_BLEND=.5 * (g + f),
                ONLINE_BLEND=(1. - weight) * g + weight * f)


def decode(obs, base, scores, types, routes, events, locked):
    output = {arm: base.copy() for arm in ARMS}
    proper = {c: np.array([.5, 1.]) for c in (1, 2)}
    seen = set()
    cost = Counter()
    summary = []
    valid = np.isfinite(scores).all(0)
    for frame, ix in gaze.by_frame(obs).items():
        weights = {c: float(np.clip(s[0] / s[1], 0., 1.)) for c, s in proper.items()}
        eligible = {c: valid[ix] & (types[ix] == c) for c in proper}
        percentile = np.full((3, len(ix)), np.nan)
        for c, mask in eligible.items():
            if mask.sum() >= 2:
                percentile[:, mask] = (rankdata(scores[:, ix[mask]], axis=1) - .5) / mask.sum()
        predictions = {c: mixed_scores(percentile, weights[c]) for c in proper}
        ids = obs[ix, 1]
        for q, (kind, c, siblings, pure) in routes.items():
            subset = eligible[c] & ~locked[q, ix]
            if siblings:
                subset &= base[np.ix_(siblings, ix)].all(0)
            pool = np.flatnonzero(subset)
            n = int(base[q, ix[pool]].sum())
            if n == 0 or n == len(pool):
                continue
            cost['eligible_lists'] += 1
            cost['pure_lists'] += int(pure)
            sign = 1 if kind == 'moving' else -1
            for arm, scores_q in predictions[c].items():
                ordered = np.lexsort((ids[pool], ~base[q, ix[pool]], -sign * scores_q[pool]))
                output[arm][q, ix[pool]] = False
                output[arm][q, ix[pool[ordered[:n]]]] = True
        lookup = {int(tr): j for j, tr in enumerate(ids)}
        for q, tr, y in events.get(frame, ()):
            if q not in routes or not routes[q][-1] or tr in seen:
                continue
            kind, c, _, _ = routes[q]
            j = lookup[tr]
            if not eligible[c][j] or not np.isfinite(percentile[0, j]):
                continue
            g, _, f = percentile[:, j]
            target = y if kind == 'moving' else 1. - y
            slope = f - g
            proper[c] += [slope * (target - g), slope**2]
            for label, x in (('fixed', .5), ('online', weights[c])):
                cost[label + '_brier'] += float((g + x * slope - target)**2)
            seen.add(tr)
            cost[f'held_out_{c}'] += 1
            summary.append([int(frame), int(tr), c, weights[c], float(target), float(g), float(f)])
        for candidate in output.values():
            np.testing.assert_array_equal(candidate[:, ix].sum(1), base[:, ix].sum(1))
    for candidate in output.values():
        np.testing.assert_array_equal(candidate[locked], base[locked])
    return output, dict(cost), summary


def contract():
    points = np.array([(x, y) for x in range(-4, 5) for y in (-3, -1, 1, 3)], float)
    delta = np.c_[3. + .2 * points[:, 0], -1. + .3 * points[:, 1]]
    fit, error = local_flow(points, delta, np.zeros(2), np.array([5., 5.]))
    np.testing.assert_allclose(fit[0], [3., -1.], atol=1e-12)
    assert error < 1e-12
    assert local_flow(points, delta, np.array([5., 0.]), np.array([5., 5.])) is None
    routes, _ = query_routes(['moving cars', 'parked cars', 'red cars', 'moving red cars',
                              'cars in the opposite direction'])
    assert set(routes) == {0, 1, 3} and routes[3][2] == (2,)
    obs = np.array([[1, 1], [1, 2], [2, 1], [2, 2]])
    base = np.array([[True, False, True, False]] * 5)
    scores = np.array([[2., 1., 2., 1.], [1., 2., 1., 2.], [1., 2., 1., 2.]])
    mask = np.zeros_like(base)
    mask[1, 0] = True
    events = {1: [(0, 2, 1.)], 2: [(0, 2, 1.)]}
    output, count, values = decode(obs, base, scores, np.ones(4, int), routes, events, mask)
    assert not output['LOCAL'][0, 0] and output['LOCAL'][0, 1]
    assert output['LOCAL'][1, 0] and output['LOCAL'][3, 0] and count['held_out_1'] == 1
    half = decode(obs[:2], base[:, :2], scores[:, :2], np.ones(2, int), routes,
                  {1: events[1]}, mask[:, :2])
    for key in ARMS:
        np.testing.assert_array_equal(half[0][key], output[key][:, :2])
    assert half[2] == values
    print('PASS affine fit, convex support, sibling constraints, fixed counts, causal scoring', flush=True)


def measure_one(video):
    guard = gaze.generation_guard()
    start = perf_counter()
    bank = gaze.subset_metadata('KITTI-V2', video)['videos'][video]
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([line.split(',')[2:6] for line in bank['lines']], float)
    boxes[:, 2:] += boxes[:, :2]
    root = OUT / 'sensors' / video
    pin = root / 'seal.json'
    values = root / 'flows.npz'
    if pin.exists():
        receipt = read(pin)
        assert sha(values) == receipt['file'] and not receipt['GT_open_attempts']
        return str(pin), sha(pin)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    mid = (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    inputs = obs, boxes, Path(bank['image_root'])
    whole = measure(*inputs, int(obs[-1, 0]))
    full_seconds = perf_counter() - start
    cv2.setRNGSeed(0)
    prefix = measure(*inputs, mid)
    visible = obs[:, 0] <= mid
    for a, b in zip(whole, prefix, strict=True):
        np.testing.assert_array_equal(a[..., visible], b[..., visible])
    score, support, error = whole
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(values, obs=obs, score=score, support=support, error=error)
    assert not guard
    write(pin, dict(video=video, rows=len(obs), valid=int(np.isfinite(score[0]).sum()), file=sha(values),
                    support=support.sum(axis=2).tolist(), seconds=full_seconds,
                    checked_seconds=perf_counter() - start, prefix=mid, GT_open_attempts=0))
    print('SENSOR', video, len(obs), int(np.isfinite(score[0]).sum()), round(full_seconds, 3), flush=True)
    return str(pin), sha(pin)


def generate_one(item):
    guard = gaze.generation_guard()
    job, ps = item
    d, v, md, base = parent.formal(job)
    record = Path(ps[0])
    assert sha(record) == ps[1]
    sensor = read(record)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    file = record.with_name('flows.npz')
    assert not sensor['GT_open_attempts'] and sha(file) == sensor['file']
    with np.load(file) as z:
        np.testing.assert_array_equal(z['obs'], obs)
        scores = z['score']
    types = road.typed_candidates(bank)[0]
    book = Path(job['book'])
    assert sha(book) == job['inputs'][str(book)]
    raw = read(book)
    assert len(raw) == job['calls'] and all(max(r['causal_frames']) <= r['frame_id'] for r in raw)
    ids = {q['expression_id']: i for i, q in enumerate(md['episodes'])}
    events = defaultdict(list)
    ledger = []
    for r in raw:
        f, q, tr = r['frame_id'], ids[r['query_id']], r['track_id']
        events[f].append((q, tr, r['probability']))
        ledger.append((f, q, tr))
    locked = lock_rows(obs, base.shape, ledger)
    routes, axes = query_routes([q['query_text'] for q in md['episodes']])
    output, stats, calibrations = decode(obs, base, scores, types, routes, events, locked)
    p = sensor['prefix']
    cut = obs[:, 0] <= p
    prefix_lock = lock_rows(obs[cut], base[:, cut].shape, [r for r in ledger if r[0] <= p])
    np.testing.assert_array_equal(prefix_lock, locked[:, cut])
    past, _, checks = decode(obs[cut], base[:, cut], scores[:, cut], types[cut], routes,
                             {f: r for f, r in events.items() if f <= p}, prefix_lock)
    assert checks == [m for m in calibrations if m[0] <= p]
    tasks = {'BASE': dict(job['formal'], method='BASE')}
    pins = {'BASE': job['formal_sha']}
    root = OUT / 'units' / d / v
    for arm, matrix in output.items():
        np.testing.assert_array_equal(matrix[:, cut], past[arm])
        dest = root / arm
        gaze.seal_mask(dest, md, matrix.ravel(), target='KITTI-V2', model=gaze.PAIRS[d][0],
                       method=arm, GT_open_attempts=0)
        tasks[arm] = dict(pair=d, video=v, method=arm, folder=str(dest))
        pins[arm] = sha(dest / 'predictions_seal.json')
    assert not guard
    target = root / 'sealed.json'
    write(target, dict(tasks=tasks, receipts=pins, sensor={str(record): ps[1]},
           ledger={str(book): sha(book)}, calls=len(raw), stats=stats, calibrations=calibrations,
           supported_queries=len(routes), query_scope={q: [*v] for q, v in routes.items()},
           motion_queries=axes, GT_open_attempts=0))
    return str(target), sha(target)


def generate():
    guard = gaze.generation_guard()
    contract()
    plan = parent.source.official_parent.OUT / 'comparison_plan.json'
    previous = OUT / 'before_GT.json'
    if previous.is_file():
        saved = read(previous)
        assert saved['source'] == sha(plan) and not saved['GT_open_attempts']
        assert all(sha(Path(p)) == h for p, h in (saved['units'] | saved['sensors']).items())
        return
    jobs = [z for z in read(plan)['rows'] if z['case']['pair'] in ('C2', 'C5')]
    videos = sorted({z['case']['evaluated_video'] for z in jobs})
    assert len(jobs) == 8 and len(videos) == 4
    start = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        sensors = dict(pool.map(measure_one, videos))
    by_vid = {Path(f).parent.name: (f, h) for f, h in sensors.items()}
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate_one, [(job, by_vid[job['case']['evaluated_video']]) for job in jobs]))
    assert not guard and len(units) == 8
    write(OUT / 'before_GT.json', dict(units=units, sensors=sensors, source=sha(plan),
          protocol=sha(parent.PUBLIC / (NAME + '_PROTOCOL.md')), GT_open_attempts=0,
          seconds=perf_counter() - start))
    print('SEALED', len(units), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'generate'))
    globals()[parser.parse_args().phase]()
