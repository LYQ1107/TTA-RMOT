"""Compare causal three-view structure consistency with paired KITTI motion cues."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_kitti_epipolar_motion as paired
from scripts.a800_face_measurement_tables import table

common = paired.prior
NAME = 'face_kitti_three_view_20261203'
OUT = paired.OUT.with_name(NAME)
METRICS = ('RAW', 'HOMOGRAPHY', 'EPIPOLAR', 'THREE_VIEW')


def homogeneous(points):
    return np.column_stack((points, np.ones(len(points))))


def camera_pair(fundamental):
    fundamental = fundamental / np.linalg.norm(fundamental)
    _, _, v = np.linalg.svd(fundamental.T)
    x, y, z = epipole = v[-1]
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3, 4), np.column_stack((skew @ fundamental, epipole))


def triangulate(camera0, camera1, a, b):
    return cv2.triangulatePoints(camera0, camera1, a.astype(float).T, b.astype(float).T).T


def project(camera, coordinates):
    rays = coordinates @ camera.T
    return np.divide(rays[:, :2], rays[:, 2, None], out=np.full((len(rays), 2), np.nan),
                     where=np.abs(rays[:, 2, None]) > 1e-10)


def reproject_fit(points, labels):
    zeros = np.zeros_like(points)
    design = np.concatenate([np.c_[points, zeros, -labels[:, :1] * points],
                             np.c_[zeros, points, -labels[:, 1:] * points]])
    _, singular, vector = np.linalg.svd(design, full_matrices=False)
    if singular[-2] <= 1e-7 * singular[0]:
        return None
    return vector[-1].reshape(3, 4)


def fit_three(a, b, c, scale, centre):
    held = np.arange(len(a)) % 5 == 0
    if held.sum() < 12:
        return None, None
    fundamental, mask = cv2.findFundamentalMat(a[~held], b[~held], cv2.FM_RANSAC, 1., .999)
    if fundamental is None or fundamental.shape != (3, 3) or int(mask.sum()) < 24:
        return None, None
    norm_to_pixel = np.array([[scale, 0, centre[0]], [0, scale, centre[1]], [0, 0, 1.]])
    first, second = camera_pair(norm_to_pixel.T @ fundamental @ norm_to_pixel)
    points = triangulate(first, second, (a-centre)/scale, (b-centre)/scale)
    targets = (c-centre)/scale
    fit_ids = np.flatnonzero(~held)[mask.ravel().astype(bool)]
    selected = fit_ids
    for _ in range(3):
        last = reproject_fit(points[selected], targets[selected])
        if last is None:
            return None, None
        residual = np.linalg.norm(project(last, points[fit_ids])-targets[fit_ids], axis=1)
        selected = fit_ids[np.argsort(residual, kind='stable')[:max(24, len(fit_ids)*4//5)]]
    error = scale*np.linalg.norm(project(last, points[held])-targets[held], axis=1)
    if not np.isfinite(error).all():
        return None, None
    quality = np.quantile(error, [.5, .9])
    return ((first, second, last) if (quality <= [1.5, 3.]).all() else None), quality


def measure(obs, boxes, root, end):
    @lru_cache(maxsize=7)
    def gray(frame):
        with Image.open(root / f'{frame:06d}.png') as im:
            return cv2.resize(np.asarray(im.convert('L')), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)

    frames = defaultdict(dict)
    for i, (f, track) in enumerate(obs):
        if f <= end:
            frames[int(f)][int(track)] = i
    scores = np.full((len(METRICS), len(obs)), np.nan)
    fit_rows = []
    for f, now in sorted(frames.items()):
        old, mid = frames.get(f-6, {}), frames.get(f-3, {})
        retained = sorted(now.keys() & old.keys() & mid.keys())
        if not retained:
            continue
        first, second, third = (gray(t) for t in (f-6, f-3, f))
        centre = np.asarray(first.shape[::-1])/2
        scale = float(centre.max())
        source, edges = paired.features(first, boxes, list(old.values()), [old[i] for i in retained])
        if source is None:
            fit_rows.append((f, 0, False, False, np.nan, np.nan))
            continue
        intermediate, good = paired.flow(first, second, source)
        dest = np.full_like(source, np.nan)
        last_good = np.zeros(len(source), bool)
        if good.any():
            dest[good], last_good[good] = paired.flow(second, third, intermediate[good])
        nbg = edges[1]
        bg = last_good[:nbg].copy()
        for coordinates, frame in ((intermediate, mid), (dest, now)):
            xy = coordinates[:nbg]
            bg &= common.in_background(xy, boxes[list(frame.values())])
            bg &= paired.inside(xy, np.r_[0, 0, centre*2-1])
        a, b, c = (arr[:nbg][bg] for arr in (source, intermediate, dest))
        triplet, quality = fit_three(a, b, c, scale, centre)
        # The same supported backgrounds and physical points feed all methods.
        homography = paired.fit(a, c, False)
        fundamental = paired.fit(a, c, True)
        pair_ok = homography is not None and fundamental is not None
        fit_rows.append((f, len(a), triplet is not None, pair_ok,
                         *(quality if quality is not None else (np.nan, np.nan))))
        if triplet is None or not pair_ok:
            continue
        for j, tr in enumerate(retained):
            slot = slice(edges[j+1], edges[j+2])
            i = now[tr]
            good = last_good[slot] & paired.inside(intermediate[slot], boxes[mid[tr]])
            good &= paired.inside(dest[slot], boxes[i])
            if good.sum() < 3:
                continue
            a, b, c = (arr[slot][good] for arr in (source, intermediate, dest))
            points = triangulate(*triplet[:2], (a-centre)/scale, (b-centre)/scale)
            reprojection = project(triplet[2], points)*scale+centre
            error = np.array([np.linalg.norm(c-a, axis=1), paired.residuals(a,c,homography,False),
                              paired.residuals(a,c,fundamental,True), np.linalg.norm(c-reprojection, axis=1)])
            finite = np.isfinite(error).all(axis=0)
            if finite.sum() >= 3:
                scores[:, i] = np.median(error[:, finite], axis=1)/max(9., np.linalg.norm(boxes[i, 2:]-boxes[i, :2]))
    return scores, np.asarray(fit_rows)


def contract():
    rng = np.random.RandomState(0)
    cloud = homogeneous(np.c_[rng.uniform(-2, 2, (144, 2)), rng.uniform(3, 9, 144)])
    x, y, z = (np.eye(3, 4) for _ in range(3))
    y[0, 3], z[0, 3] = .4, .8
    centre, scale = np.array([300., 110.]), 300.
    a, b, c = (project(p, cloud)*scale+centre for p in (x,y,z))
    triple, error = fit_three(a, b, c, scale, centre)
    assert triple is not None and error[1] < 1e-3
    recovered = project(triple[2], triangulate(*triple[:2], (a-centre)/scale, (b-centre)/scale))*scale+centre
    np.testing.assert_allclose(recovered, c, atol=1e-3, rtol=0)
    displacement = np.array([8., 0.])
    fundamental = np.array([[0.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    np.testing.assert_allclose(paired.residuals(a,c+displacement,fundamental,True),0.,atol=1e-10)
    assert np.linalg.norm(recovered-c-displacement, axis=1).min() > 7.99
    print('PASS still-scene reprojection and independently moving point along the epipolar line', flush=True)


def prepare(case):
    guard = common.generation_guard()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    start = perf_counter()
    vid = case['evaluated_video']
    md = common.subset_metadata(paired.LABEL, vid)
    bank = md['videos'][vid]
    obs = np.asarray(bank['observations'])
    boxes = np.array([line.split(',')[2:6] for line in bank['lines']], float)/2.
    boxes[:, 2:] += boxes[:, :2]
    end = int(obs[:, 0].max())
    cut = (end+int(obs[:, 0].min()))//2
    root = Path(bank['image_root'])
    full, quality = measure(obs, boxes, root, end)
    cv2.setRNGSeed(0)
    prefix, prefix_quality = measure(obs, boxes, root, cut)
    np.testing.assert_array_equal(full[:, obs[:, 0] <= cut], prefix[:, obs[:, 0] <= cut])
    np.testing.assert_array_equal(quality[quality[:, 0] <= cut], prefix_quality)
    text_path = Path(case['temporal_queries'])
    assert common.file_sha(text_path) == case['temporal_queries_sha256']
    queries = common.read(text_path)['queries']
    assert [r['query_id'] for r in queries] == [r['expression_id'] for r in md['episodes']]
    folder = OUT / vid
    folder.mkdir(parents=True, exist_ok=True)
    data = folder/'evidence.npz'
    np.savez_compressed(data, observations=obs, scores=full, quality=quality,
                        types=common.typed_candidates(bank)[0])
    assert not guard
    pin = folder/'seal.json'
    common.atomic_json(pin, dict(data_sha=common.file_sha(data), query_sha=common.file_sha(text_path),
                                 queries=[common.query_group(r['query_text']) for r in queries],
                                 GT_open_attempts=0, prefix_end=cut, seconds=perf_counter()-start))
    print(vid, np.isfinite(full).all(0).sum(), 'supported candidate rows', flush=True)
    return str(pin), common.file_sha(pin)


def generate():
    guard = common.generation_guard()
    cases = [x for x in common.cohort('full') if x['pair'] == 'C2']
    assert len(cases) == 4
    with ProcessPoolExecutor(4) as pool:
        units = dict(pool.map(prepare, cases))
    assert not guard
    common.atomic_json(OUT/'before_GT.json', dict(units=units, teacher_calls=0, gpu_hours=0,
                                                 GT_open_attempts=0, metrics=METRICS))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    master = OUT/'before_GT.json'
    receipt = common.read(master)
    assert len(receipt['units']) == 4 and not receipt['GT_open_attempts']
    rows, fit_by_video = [], {}
    passing = dict(moving=0, still=0)
    for location, digest in sorted(receipt['units'].items()):
        f = Path(location)
        assert common.file_sha(f) == digest
        content = common.read(f)
        data = f.with_name('evidence.npz')
        assert common.file_sha(data) == content['data_sha'] and not content['GT_open_attempts']
        vid = f.parent.name
        with np.load(data) as bank:
            obs, scores, quality, types = (bank[k] for k in ('observations','scores','quality','types'))
        available = np.isfinite(scores).all(0)
        y = truth(common.subset_metadata(paired.LABEL, vid), paired.LABEL, vid)
        frames = defaultdict(list)
        for i, (frame, _) in enumerate(obs):
            frames[int(frame)].append(i)
        frames = [np.asarray(x) for x in frames.values()]
        fit_by_video[vid] = dict(observations=len(obs), supported=int(available.sum()), triples=len(quality),
                                 triple_fits=int(quality[:, 2].sum()), pair_fits=int(quality[:, 3].sum()),
                                 seconds=content['seconds'])
        for group in passing:
            total = 0
            aucs = []
            for q, (tag, category) in enumerate(content['queries']):
                if tag != group:
                    continue
                for members in frames:
                    same = members[types[members] == category]
                    if 0 < y[q, same].sum() < len(same):
                        total += 1
                        ids = same[available[same]]
                        values = common.compare(y[q, ids], (1 if group == 'moving' else -1)*scores[:, ids])
                        if values is not None:
                            aucs.append(values)
            auc = np.mean(aucs, axis=0).tolist() if aucs else [None]*len(METRICS)
            ok = bool(aucs and len(aucs) >= .2*total and auc[-1]-max(auc[:-1]) >= .03)
            passing[group] += ok
            rows.append([vid, group, total, len(aucs), *auc, ok])
    decision = any(n >= 3 for n in passing.values())
    report = common.PUBLIC/NAME
    common.atomic_json(report.with_suffix('.json'), dict(rows=rows, fit_by_video=fit_by_video,
                       gate=decision, winning_videos=passing, seal_sha=common.file_sha(master),
                       generation_GT_open_attempts=0))
    def view(x):
        return '—' if x is None else '是' if x is True else '否' if x is False else f'{x:.4f}' if isinstance(x,float) else x
    header = ['视频','语义','可比较句–帧','共同支持',*METRICS,'通过']
    summary = table(header, [[view(x) for x in r] for r in rows])
    fits = table(['视频','观测','支持观测','尝试三帧','三帧通过留出','两帧通过留出','CPU 工作秒'],
                 [[v, row['observations'], row['supported'], row['triples'], row['triple_fits'],
                   row['pair_fits'], f"{row['seconds']:.1f}"] for v, row in fit_by_video.items()])
    report.with_suffix('.md').write_text(
        f'# KITTI 三帧静态结构一致性\n\n预登记门槛{"通过" if decision else "未通过"}。'
        f'动和静各有 {passing["moving"]} 和 {passing["still"]} 个视频达到覆盖与排序改善门槛。\n\n'
        f'{summary}\n\n{fits}\n\n'
        '只用三个当前及历史 RGB 时刻和已有候选，不更换跟踪器。生成零 GT 打开尝试，预封存且前缀逐元素一致。'
        '零新教师与 GPU 调用。指标是共同支持上的同帧 AUROC，仍使用 GT 离线判定。 '
        f'[预登记]({NAME}_PROTOCOL.md)\n', encoding='utf-8')
    print('gating', passing, decision, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().phase]()
