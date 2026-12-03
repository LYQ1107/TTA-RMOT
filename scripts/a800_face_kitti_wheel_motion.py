"""Measure a positive, car-body-referenced rotational witness on fixed MOT tracks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_kitti_ego_axis as axis
from scripts import a800_face_causal_duplicate_audit as confusions
from scripts import a800_face_road_motion as road
from scripts.a800_face_kitti_epipolar_motion import flow
from scripts.a800_face_kitti_tracker_type import typed_candidates

NAME = 'face_kitti_wheel_motion_20261204'
OUT = Path('/dev/shm') / NAME
DOCS = axis.PUBLIC
PROTOCOL = DOCS / f'{NAME}_PROTOCOL.md'
VIDEOS = ('0005', '0011', '0013', '0019')
HEIGHT = 64
ANGLES = np.arange(48) * 2 * np.pi / 48
RAYS = np.vstack((np.cos(ANGLES), np.sin(ANGLES))).astype(np.float32)
SHIFTS = np.arange(-12, 13)
INDEX = (np.arange(48)[None, :] - SHIFTS[:, None]) % 48
SENSORS = ('ROTATION', 'PHOTOMETRIC', 'SHAM_ROTATION')


def normalized(frame, box, others, width):
    image_h, image_w = frame.shape
    x, y, r, b = box
    h, w = b - y, r - x
    if h < 32 or w / h < 1.2:
        return None
    visible = max(0, min(r, image_w) - max(0, x)) * max(0, min(b, image_h) - max(0, y))
    if visible < .90 * h * w:
        return None
    scale = h / HEIGHT
    left = (x + r) / 2 - width * scale / 2
    transform = np.array([[scale, 0., left], [0., scale, y]])
    crop = cv2.warpAffine(frame, transform, (width, HEIGHT),
                          flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    ox = left + np.arange(width) * scale
    oy = y + np.arange(HEIGHT) * scale
    valid = ((ox >= max(0, x)) & (ox < min(r, image_w)))[None, :] & (
        (oy >= max(0, y)) & (oy < min(b, image_h)))[:, None]
    for a, c, e, f in others:
        valid &= ~(((ox >= a) & (ox < e))[None, :] & ((oy >= c) & (oy < f))[:, None])
    return crop, valid


def samples(gray, centers, radii):
    # rows are circles, columns are ordered angles
    x, y = np.moveaxis(centers[:, :, None] + radii[:, None, None] * RAYS[None], 1, 0)
    return cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)


def wheels(gray, valid):
    width = gray.shape[1]
    yy, xx, rr = np.meshgrid(np.arange(43, 55, 2), np.arange(round(.14 * width), round(.86 * width), 2),
                             np.arange(4, 11, 2), indexing='ij')
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    r = rr.ravel()
    inside = samples(valid.astype(np.float32), xy, r * 1.18).min(axis=1) > .95
    inner = samples(gray, xy, r * .77)
    outer = samples(gray, xy, r * 1.18)
    edge = outer.astype(float) - inner
    # A dark rim with outward brightening through multiple viewing angles.
    strength = np.median(edge, axis=1)
    pass_edge = (strength >= 6.) & ((edge > 3).mean(axis=1) >= .60) & inside
    candidates = np.flatnonzero(pass_edge)
    chosen = []
    for j in candidates[np.argsort(-strength[candidates], kind='stable')]:
        if all(np.linalg.norm(xy[j] - xy[k]) >= r[j] + r[k] for k in chosen):
            chosen.append(j)
        if len(chosen) == 2:
            break
    return [(xy[j], int(r[j])) for j in chosen]


def body_map(earlier, current):
    past, past_valid = earlier
    now, now_valid = current
    body = past_valid.copy()
    body[:12] = False
    body[36:] = False
    corners = cv2.goodFeaturesToTrack(past, 45, .012, 3, mask=body.astype(np.uint8) * 255)
    if corners is None:
        return None
    x = corners[:, 0]
    y, good = flow(past, now, x)
    rounded = np.rint(y).astype(int)
    iy = np.clip(rounded[:, 1], 0, HEIGHT - 1)
    ix = np.clip(rounded[:, 0], 0, now.shape[1] - 1)
    good &= (rounded[:, 0] == ix) & (rounded[:, 1] == iy) & now_valid[iy, ix]
    x, y = x[good], y[good]
    if len(x) < 12:
        return None
    probe = np.arange(len(x)) % 4 == 0
    cv2.setRNGSeed(0)
    a, inliers = cv2.estimateAffinePartial2D(x[~probe], y[~probe], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5, maxIters=60)
    if a is None or inliers.sum() < 7:
        return None
    error = np.linalg.norm(x[probe] @ a[:, :2].T + a[:, 2] - y[probe], axis=1)
    if np.median(error) > 1.5:
        return None
    frame_size = now.shape[::-1]
    valid = cv2.warpAffine(past_valid.astype(np.uint8), a, frame_size, flags=cv2.INTER_NEAREST) > 0
    return cv2.warpAffine(past, a, frame_size), valid & now_valid


def angular_signature(gray, valid, center, radius):
    centers = np.tile(center, (3, 1))
    support = samples(valid.astype(np.float32), centers, radius * np.array([.35, .55, .72]))
    if support.min() < .95:
        return None
    pix = samples(gray, centers, radius * np.array([.35, .55, .72])).astype(float)
    std = pix.std(axis=1, keepdims=True)
    if std.min() < 3:
        return None
    return (pix - pix.mean(axis=1, keepdims=True)) / std


def rotation(past, now):
    # Fit on the inner/outer rings, then verify on the middle ring.
    fit = (past[[0, 2]][:, INDEX] * now[[0, 2], None, :]).mean(axis=(0, 2))
    k = int(np.lexsort((SHIFTS, np.abs(SHIFTS), -fit))[0])
    middle = past[1, INDEX] @ now[1] / len(ANGLES)
    gain = middle[k] - middle[12]
    separation = fit[k] - fit[np.abs(SHIFTS - SHIFTS[k]) >= 2].max()
    return int(SHIFTS[k]), float(gain), float(middle[k]), float(separation), float(1 - middle[12])


def assess_center(images, center, radius):
    states = [angular_signature(p, mask, center, radius) for p, mask in images]
    if any(s is None for s in states):
        return None
    one, two = [rotation(past, states[0]) for past in states[1:]]
    coherent = (min(abs(one[0]), abs(two[0])) >= 2 and one[0] * two[0] > 0 and
                min(one[1], two[1]) >= .12 and min(one[2], two[2]) >= .65 and
                min(one[3], two[3]) >= .03)
    return dict(score=min(one[1], two[1]) if coherent else 0.,
                photometric=(one[4] + two[4]) / 2, angular=(one, two))


def candidate(frames, boxes, others):
    width = int(round((boxes[0][2] - boxes[0][0]) / (boxes[0][3] - boxes[0][1]) * HEIGHT))
    views = [normalized(frame, box, other, width) for frame, box, other in zip(frames, boxes, others, strict=True)]
    if any(view is None for view in views):
        return (), 'size'
    chosen = wheels(*views[0])
    if not chosen:
        return (), 'rim'
    aligned = [body_map(past, views[0]) for past in views[1:]]
    if any(a is None for a in aligned):
        return (), 'body'
    observations = []
    for center, radius in chosen:
        wheel = assess_center([views[0], *aligned], center, radius)
        if wheel is None:
            continue
        sham = assess_center([views[0], *aligned], center - np.array([0, HEIGHT / 2]), radius)
        observations.append((wheel, sham))
    return observations, 'end'


def contract():
    cv2.setNumThreads(1)
    angular = np.random.RandomState(0).normal(size=(3, 48))
    angular = (angular - angular.mean(axis=1, keepdims=True)) / angular.std(axis=1, keepdims=True)
    shift, gain, peak, _, _ = rotation(angular, np.roll(angular, 4, axis=1))
    assert shift == 4 and gain > .5 and np.isclose(peak, 1.)
    shift, gain, peak, _, _ = rotation(angular, angular)
    assert shift == 0 and gain == 0 and np.isclose(peak, 1.)
    flat = np.full((HEIGHT, 88), 64, np.uint8)
    assert angular_signature(flat, np.ones_like(flat, bool), np.array([40, 45]), 8) is None
    image = np.random.RandomState(1).randint(0, 255, (HEIGHT, 100), dtype=np.uint8)
    affine = np.array([[1., 0., 2.], [0., 1., 3.]])
    moved = cv2.warpAffine(image, affine, (100, HEIGHT), borderMode=cv2.BORDER_REFLECT)
    interior = np.zeros_like(image, bool)
    interior[7:-7, 7:-7] = True
    restored = body_map((image, interior), (moved, interior))
    roi = np.s_[18:52, 12:-12]
    assert restored is not None and np.mean(abs(restored[0][roi].astype(float) - moved[roi])) < 4.
    assert not wheels(flat, np.ones_like(flat, bool))
    print('PASS textured rotation, static texture, body translation and missing wheel', flush=True)


def scan(video, bank, stop):
    obs = np.asarray(bank['observations'])
    boxes = np.array([r.split(',')[2:6] for r in bank['lines']], float)
    boxes[:, 2:] += boxes[:, :2]
    kinds, _ = typed_candidates(bank)
    frames = {int(f): {int(obs[i, 1]): int(i) for i in ix}
              for f, ix in axis.run.gaze.by_frame(obs).items() if f <= stop}
    hashes = {}
    path = Path(bank['image_root'])

    @lru_cache(maxsize=4)
    def gray(f):
        b = path / f'{f:06d}.png'
        data = b.read_bytes()
        hashes[str(b)] = axis.sha256(data).hexdigest()
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)

    counts = Counter()
    # Wheel-only evidence is preserved even if its separate control is unavailable.
    signal = np.full((len(obs), len(SENSORS) + 1), np.nan)
    for f, current in sorted(frames.items()):
        past = [frames.get(f - lag, {}) for lag in (0, 1, 2)]
        for track, c in current.items():
            if kinds[c] != 1:
                continue
            counts['vehicle'] += 1
            if not all(track in p for p in past):
                continue
            counts['continuous'] += 1
            rows = [p[track] for p in past]
            w, h = boxes[c, 2:] - boxes[c, :2]
            if h < 32 or w / h < 1.2:
                counts['size'] += 1
                continue
            neighbours = [boxes[[j for k, j in p.items() if k != track]] for p in past]
            obs_pair, reason = candidate([gray(f - lag) for lag in (0, 1, 2)], boxes[rows], neighbours)
            counts[reason] += 1
            if not obs_pair:
                continue
            counts['wheel_texture'] += 1
            counts['wheel_strong'] += int(any(wheel['score'] > 0 for wheel, _ in obs_pair))
            signal[c, -1] = max(wheel['score'] for wheel, _ in obs_pair)
            common = [(wheel, sham) for wheel, sham in obs_pair if sham is not None]
            if common:
                signal[c, :len(SENSORS)] = [max(w['score'] for w, _ in common), max(w['photometric'] for w, _ in common),
                             max(s['score'] for _, s in common)]
    return signal, obs, kinds, hashes, dict(counts)


def measure(video):
    guard = axis.run.gaze.generation_guard()
    cv2.setNumThreads(1)
    began = perf_counter()
    md = axis.run.gaze.subset_metadata('KITTI-V2', video)
    bank = md['videos'][video]
    last = max(o[0] for o in bank['observations'])
    mid = (last + min(o[0] for o in bank['observations'])) // 2
    all_values, obs, kinds, hashes, counts = scan(video, bank, last)
    prefix, _, _, _, _ = scan(video, bank, mid)
    np.testing.assert_array_equal(all_values[obs[:, 0] <= mid], prefix[obs[:, 0] <= mid])
    root = OUT / 'sensors' / video
    root.mkdir(parents=True, exist_ok=True)
    payload = root / 'witness.npz'
    np.savez_compressed(payload, obs=obs, kinds=kinds, scores=all_values)
    stamp = root / 'sealed.json'
    assert not guard
    axis.write(stamp, dict(video=video, data=axis.pinned(payload), images=hashes, counts=counts,
                           GT_open_attempts=0, prefix=mid, seconds=perf_counter()-began))
    print(video, 'complete', counts, flush=True)
    return axis.pinned(stamp)


def generate():
    guard = axis.run.gaze.generation_guard()
    contract()
    with ProcessPoolExecutor(4) as pool:
        sensors = list(pool.map(measure, VIDEOS))
    parent = axis.formal.OUT / 'before_GT.json'
    anchor = axis.read(parent)
    registry = axis.crossed.OUT / 'registration.json'
    assert len(anchor['units']) == 148 and not anchor['GT_open_attempts'] and not guard
    axis.write(OUT / 'before_GT.json', dict(sensors=sensors, parent=axis.pinned(parent),
                                           registry=axis.pinned(registry), protocol=axis.pinned(PROTOCOL),
                                           GT_open_attempts=0, future_frames=0))


def auc(values, truth):
    order = rankdata(values, axis=0)
    n = truth.sum()
    return (order[truth].sum(axis=0) - n * (n + 1.) / 2) / (n * ((~truth).sum()))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    master = axis.read(OUT / 'before_GT.json')
    assert master['GT_open_attempts'] == master['future_frames'] == 0
    parent = axis.verified(master['parent'])
    assert master['protocol'] == list(axis.pinned(PROTOCOL))
    registry = axis.verified(master['registry'])
    archived = {a['key']: a for a in [axis.verified(v) for v in parent['units'].items()]
                if a['key'].split('/')[0] in ('C2', 'C5')}
    # Previously sealed labels are read in this offline process only.
    diagnosis = confusions.OUT / 'diagnosis.json'
    failures = axis.read(diagnosis)
    result = {}
    for pin in master['sensors']:
        receipt = axis.verified(pin)
        v = receipt['video']
        path, checksum = receipt['data']
        assert axis.sha(Path(path)) == checksum and not receipt['GT_open_attempts']
        with np.load(path, allow_pickle=False) as source:
            obs, kinds, scores = (source[name] for name in ('obs', 'kinds', 'scores'))
        md = axis.run.gaze.subset_metadata('KITTI-V2', v)
        y = truth(md, 'KITTI-V2', v)
        scores, wheel_only = scores[:, :len(SENSORS)], scores[:, -1]
        supported = np.isfinite(scores).all(axis=1)
        address = {tuple(row): j for j, row in enumerate(obs)}
        reach = {}
        totals = defaultdict(dict)
        for d in ('C2', 'C5'):
            k = f'{d}/{v}'
            assert archived[k]['GT_open_attempts'] == 0
            _, bank_source, _ = axis.run.addresses(registry['units'][k])
            _, _, _, _, _, checked_obs, _, margins = axis.run.archive.bank(bank_source['unit'])
            np.testing.assert_array_equal(obs, checked_obs)
            family = [road.query_group(e['query_text']) for e in md['episodes']]
            reach[d] = {}
            for category in ('MATCH', 'OTHER'):
                samples = [address[row['t'], row['k']] for row in failures['causes'][k]['samples']
                           if row['kind'] == category and family[row['q']][1] == 1
                           and family[row['q']][0] in ('moving', 'still')]
                reach[d][category] = dict(total=len(samples), observed=int(np.isfinite(wheel_only[samples]).sum()),
                                          strong=int((wheel_only[samples] > 0).sum()))
            for tag in ('moving', 'still'):
                qids = [j for j, t in enumerate(family) if t == (tag, 1)]
                total = 0
                rocs = []
                for ix in axis.run.gaze.by_frame(obs).values():
                    cols = ix[kinds[ix] == 1]
                    choice = cols[supported[cols]]
                    factor = 1 if tag == 'moving' else -1
                    for q in qids:
                        positive = y[q, cols]
                        total += int(positive.any() and not positive.all())
                        subset = y[q, choice]
                        if subset.any() and not subset.all():
                            values = np.column_stack((factor * scores[choice], margins[q, choice]))
                            rocs.append(auc(values, subset))
                n = len(rocs)
                totals[d][tag] = dict(total=total, common=n, sum_auc=np.sum(rocs, axis=0).tolist()
                                      if n else [0.] * (len(SENSORS) + 1))
        result[v] = dict(counts=receipt['counts'], seconds=receipt['seconds'],
                         common_observations=int(supported.sum()), metrics=totals, error_sample=reach)
    mixed = [row for a in result.values() for d in a['metrics'].values() for row in d.values()]
    common, total = [sum(row[k] for row in mixed) for k in ('common', 'total')]
    mean = np.sum([row['sum_auc'] for row in mixed], axis=0) / common if common else None
    checks = dict(coverage=common >= 400 and common >= .10 * total and common > 0,
                  strong=sum(a['counts'].get('wheel_strong', 0) > 0 for a in result.values()) >= 3,
                  ranking=bool(mean is not None and mean[0] >= max(mean[1:]) + .03))
    axis.write(OUT / 'scored.json', dict(by_video=result, sensor_order=[*SENSORS, 'FROZEN_MARGIN'],
                                       common=common, total=total, auc=mean.tolist() if mean is not None else None,
                                       gates=checks, promoted=all(checks.values()),
                                       offline_error_source=axis.pinned(diagnosis),
                                       seal=axis.pinned(OUT / 'before_GT.json')))
    print('WHEEL', common, total, mean, checks, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().step]()
