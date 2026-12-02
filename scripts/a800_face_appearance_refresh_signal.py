"""Screen causal appearance-change cues against archived DINO drift."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from flex_uda.active.color_cohort import PART_DIM, part_histograms
from scripts import a800_face_appearance_refresh as replay
from scripts.a800_face_deferred_gaze import box_overlap
from scripts.a800_face_measurement_tables import table

NAME = 'face_appearance_refresh_signal_20261202'
THUMBNAIL = 'face_appearance_thumbnail_20261202'
PCD = 'face_appearance_refresh_signal_pcd_20261202'


def thumbnail_histograms(image_root, target, obs, boxes):
    hist = np.zeros((len(obs), 3, PART_DIM), np.float32)
    seconds = dict(read=0.0, descriptor=0.0)
    extension = '.jpg' if target == 'SportsMOT' else '.png'
    for frame, ids in replay.gaze.by_frame(obs).items():
        start = perf_counter()
        with Image.open(Path(image_root) / f'{frame:06d}{extension}') as handle:
            image = handle.convert('RGB')
        seconds['read'] += perf_counter() - start
        start = perf_counter()
        for i in ids:
            x, y, w, h = boxes[i]
            left, top = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
            right, bottom = min(image.width, int(np.ceil(x+w))), min(image.height, int(np.ceil(y+h)))
            if right > left and bottom > top:
                with image.crop((left, top, right, bottom)) as roi:
                    with roi.resize((24, 24), Image.Resampling.BOX) as reduced:
                        hist[i] = part_histograms(reduced, (0, 0, 24, 24))
        image.close()
        seconds['descriptor'] += perf_counter() - start
    return hist, seconds


def colour_change(hist, valid, rows, old):
    parts = valid[rows] & valid[old]
    part_distance = .5 * ((np.sqrt(hist[rows]) - np.sqrt(hist[old])) ** 2).sum(axis=2)
    distance = np.sqrt((part_distance * parts).sum(axis=1) / np.maximum(parts.sum(axis=1), 1))
    return distance, int((~parts.any(axis=1)).sum())


def evaluate_direction(direction, video, thumbnail=False, canonical=False):
    target = replay.gaze.PAIRS[direction][1]
    folder = replay.raw.OUT / 'units' / direction / 'KD_RGB_DINO'
    receipt_path = folder / 'sealed.json'
    receipt = replay.read(receipt_path)
    assert receipt['video'] == video and not receipt['GT_open_attempts']
    arrays = {}
    for key in ('observations', 'features', 'valid', 'histograms', 'valid_parts'):
        path = folder / (key + '.npy')
        assert replay.sha(path) == receipt['hashes'][path.name]
        arrays[key] = np.load(path)
    obs = arrays['observations']
    feature_pin = replay.sha(receipt_path)
    if canonical:
        pcd = replay.gaze.INPUT / 'student' / direction / target / video
        pins = replay.read(pcd / 'sealed.json')
        for key in ('features', 'valid', 'observations'):
            path = pcd / (key+'.npy')
            assert replay.sha(path) == pins[path.name]
            arrays[key] = np.load(path)
        np.testing.assert_array_equal(obs, arrays['observations'])
        feature_pin = replay.sha(pcd / 'sealed.json')
    bank = replay.gaze.metadata(target)['videos'][video]
    np.testing.assert_array_equal(obs, bank['observations'])
    box = np.array([row.split(',')[2:6] for row in bank['lines']], dtype=float)
    fps = {'Dance': 20, 'KITTI-V2': 10, 'SportsMOT': 25}[target]
    index = replay.addresses(obs, box, fps, 'EVENT')
    assert np.array_equal(obs[:, 1], obs[index, 1])
    assert (obs[index, 0] <= obs[:, 0]).all()
    rows = np.flatnonzero((index != np.arange(len(index))) & arrays['valid'] & arrays['valid'][index])
    old = index[rows]
    a, b = (arrays['features'][i].astype(float) for i in (rows, old))
    drift = 1 - np.einsum('ij,ij->i', a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    assert len(rows) > 1 and np.isfinite(drift).all()

    past, now = box[old], box[rows]
    distance = np.linalg.norm(now[:, :2] + .5 * now[:, 2:] - past[:, :2] - .5 * past[:, 2:], axis=1)
    age = (obs[rows, 0] - obs[old, 0]) / ((fps + 1) // 2)
    ratio = np.maximum(now[:, 2:].prod(1), 1) / np.maximum(past[:, 2:].prod(1), 1)
    geometry = np.maximum.reduce([age, distance / np.maximum(.5 * np.linalg.norm(past[:, 2:], axis=1), 1e-8),
                                  abs(np.log(ratio)) / np.log(1.5)])

    overlap = np.empty(len(obs))
    for ids in replay.gaze.by_frame(obs).values():
        overlap[ids] = box_overlap(box[ids])
    occlusion = np.maximum(0, overlap[rows] - overlap[old])
    rgb, missing = colour_change(arrays['histograms'], arrays['valid_parts'], rows, old)
    scores = dict(GEOMETRY=geometry, RGB=rgb, OVERLAP=occlusion)
    scores['JOINT'] = np.mean([rankdata(z) / len(rows) for z in scores.values()], axis=0)
    seconds = None
    if thumbnail:
        hist, seconds = thumbnail_histograms(bank['image_root'], target, obs, box)
        scores['SMALL_RGB'], missing_small = colour_change(hist, hist.sum(2)>0, rows, old)
        seconds.update(no_common_colour=missing_small, old_decode_seconds=receipt['decode_seconds'],
                       old_crop_hist_seconds=receipt['crop_hist_seconds'])
    k = (len(rows) + 9) // 10
    large = np.zeros(len(rows), dtype=bool)
    large[np.argsort(-drift, kind='stable')[:k]] = True
    outcomes = {}
    for method, score in scores.items():
        rank = rankdata(score)
        auc = (rank[large].sum() - k * (k + 1) / 2) / (k * (len(rows) - k))
        chosen = np.argsort(-score, kind='stable')[:k]
        outcomes[method] = dict(auroc=float(auc), recall_at_10pct=float(large[chosen].mean()))
    return dict(direction=direction, video=video, candidate_rows=len(obs), reused_valid=len(rows),
                large_drifts=k, drift_p50_p90=np.quantile(drift, [.5, .9]).tolist(),
                no_common_colour=missing, methods=outcomes, thumbnail=seconds,
                feature_kind='FLEXHOOK_PCD_QUERY_MEAN' if canonical else 'DINO',
                feature_manifest_sha256=feature_pin,
                input_receipt=str(receipt_path), input_receipt_sha256=replay.sha(receipt_path))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--thumbnail', action='store_true')
    parser.add_argument('--pcd', action='store_true')
    args = parser.parse_args()
    thumbnail = args.thumbnail or args.pcd
    name = PCD if args.pcd else THUMBNAIL if thumbnail else NAME
    start = perf_counter()
    guard = replay.gaze.generation_guard()
    if thumbnail:
        directions, videos = zip(*replay.cold.WATCH)
        with ProcessPoolExecutor(3) as workers:
            results = list(workers.map(evaluate_direction, directions, videos, [True]*len(directions), [args.pcd]*len(directions)))
    else:
        results = [evaluate_direction(d, v) for d, v in replay.cold.WATCH]
    assert not guard
    if args.pcd:
        passed = None
    elif thumbnail:
        passed = all(r['methods']['SMALL_RGB']['auroc'] >= r['methods']['RGB']['auroc'] - .05
                     and r['methods']['SMALL_RGB']['auroc'] > r['methods']['GEOMETRY']['auroc']
                     for r in results)
    else:
        passed = all(r['methods']['JOINT'][k] > r['methods']['GEOMETRY'][k]
                     for r in results for k in r['methods']['JOINT'])
    record = dict(units=results, passed=passed, GT_open_attempts=0, teacher_calls=0,
                  GPU_hours=0, wall_seconds=perf_counter() - start)
    out = replay.cold.primary.PUBLIC
    replay.write(out / (name + '.json'), record)
    rows = [[r['direction'], r['video'], r['reused_valid'], r['large_drifts'], m,
             f"{v['auroc']:.3f}", f"{v['recall_at_10pct']:.3f}"]
            for r in results for m, v in r['methods'].items()]
    doc = '# 当前像素能否发现外观记忆失效\n\n'
    doc += table(['方向', '视频', '有效复用候选', '大漂移', '信号', 'AUROC', '前 10% 召回'], rows)
    if args.pcd:
        doc += '\n\n漂移参照取正式 PCD 句均值。这个表只对齐前后两类外观信号，不参与方法晋级。'
    else:
        doc += f'\n\n三段共同筛查条件{"通过" if passed else "未通过"}。'
    doc += '各视频只分析原 EVENT 规则准备复用的候选。0 GPU、0 新教师、0 GT。'
    doc += f' [事前口径]({name}_PROTOCOL.md)\n'
    if thumbnail:
        times = [[r['direction'], *(f"{r['thumbnail'][k]:.3f}" for k in
                   ('read','descriptor','old_decode_seconds','old_crop_hist_seconds'))]
                 for r in results]
        doc += '\n' + table(['方向','原帧读取秒','24×24 CPU 描述秒','历史原帧读取秒','历史全尺寸裁剪及颜色秒'], times)
        doc += '\n\n两次运行的系统缓存和共享负载可不同。旧列含 DINO 输入处理。此处未实测跨 GPU 价格或端到端加速。\n'

    (out / (name + '.md')).write_text(doc, encoding='utf-8')
    print(rows, flush=True)


if __name__ == '__main__':
    main()
