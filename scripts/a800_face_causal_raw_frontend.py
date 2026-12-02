"""Time and verify fresh image-to-input stages without modifying sealed FACE inputs."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter, time_ns

import numpy as np
from PIL import Image

from scripts import a800_face_causal_cold as cold
from scripts.a100_dino_appearance_collect import input_arrays
from scripts.a800_face_measurement_tables import table

NAME = 'face_causal_raw_frontend_20261202'
OUT = cold.OUT.parent / NAME
PARTS = ('SOURCE', 'FACE_RGB', 'KD_RGB_DINO')
FLEXHOOK = Path('/data2/user/FlexHook-TTA/vendor/FlexHook')
gaze, read, sha, write = cold.gaze, cold.read, cold.sha, cold.write


def start_cuda():
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    import torch
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def export_source(direction, video, dest):
    from flex_uda.a100.runtime import load_student
    from scripts import multidomain_kitti_scores, multidomain_sports_smoke
    from scripts.presence_export_target import export_video

    start = perf_counter()
    # The A800 snapshot has only TrackEval locally. Read the original code from
    # its existing checkout and direct all generated files to the new run root.
    sys.dont_write_bytecode = True
    assert (FLEXHOOK / 'config.py').is_file()
    multidomain_kitti_scores.VENDOR = FLEXHOOK
    multidomain_sports_smoke.VENDOR = FLEXHOOK
    vendor_config = sha(FLEXHOOK / 'config.py')
    torch = start_cuda()
    model_name, target = gaze.PAIRS[direction]
    metadata = gaze.metadata(target)
    frames = sorted({int(f) for f, _ in metadata['videos'][video]['observations']})
    load_at = perf_counter()
    model, tokenizer, transform, loaded = load_student(dest / 'load', torch.device('cuda:0'),
                                                        model_name=model_name, target=target)
    versions = tuple(p._version for p in model.parameters())
    load_seconds = perf_counter() - load_at
    assert not any(p.requires_grad for p in model.parameters())
    exported = export_video(model, tokenizer, transform, torch.device('cuda:0'), metadata, video,
                            target, model_name, dest, None, False, frame_ids=frames)
    torch.cuda.synchronize()
    timed = perf_counter() - start
    assert tuple(p._version for p in model.parameters()) == versions
    return dict(seconds=timed, load_seconds=load_seconds, export_seconds=exported['wall_seconds'],
                frames=len(frames), elements=exported['candidate_query_rows'],
                checkpoint=loaded, vendor=str(FLEXHOOK), vendor_config_sha256=vendor_config,
                asset=exported['path'], hashes=exported['files_sha256'],
                peak_gpu_bytes=torch.cuda.max_memory_allocated())


def export_face_rgb(direction, video, dest):
    from scripts import a800_face_chromatic as colours

    target = gaze.PAIRS[direction][1]
    # Isolate this process's exporter root. The original measurements stay untouched.
    colours.OUT = dest
    begin = perf_counter()
    exposures = colours.extract((target, video))
    seconds = perf_counter() - begin
    asset = dest / 'measurements' / target / video
    ref = read(asset / 'sealed.json')
    assert exposures == ref['exposures'] and sha(asset / 'measurements.npz') == ref['sha']
    return dict(seconds=seconds, exposures=exposures, frames=ref['frames'], elements=ref['observations'],
                asset=str(asset), hashes={'measurements.npz': ref['sha']}, peak_gpu_bytes=0)


def export_kd_appearance(direction, video, dest):
    from flex_uda.active.color_cohort import part_histograms
    from flex_uda.active.frozen_appearance import WEIGHT, crop_tensor, load_model

    begin = perf_counter()
    torch = start_cuda()
    target = gaze.PAIRS[direction][1]
    bank, obs, boxes = input_arrays(target, video)
    asset = read(cold.primary.PUBLIC / 'query_independent_DINO_asset_verification_20261125.json')
    load_at = perf_counter()
    weight_hash = sha(WEIGHT)
    assert weight_hash == asset['weight_sha256']
    model = load_model('cuda')
    versions = tuple(p._version for p in model.parameters())
    torch.cuda.synchronize()
    load_seconds = perf_counter() - load_at
    assert not any(p.requires_grad for p in model.parameters())
    dino = np.zeros((len(obs), 768), dtype=np.float32)
    dino_valid = np.zeros(len(obs), dtype=bool)
    rgb = np.empty((len(obs), 3, 104), dtype=np.float32)
    frame_cost = [0., 0., 0.]
    groups = gaze.by_frame(obs)
    suffix = 'jpg' if target == 'SportsMOT' else 'png'
    for frame, ix in groups.items():
        path = Path(bank['image_root']) / f'{frame:06d}.{suffix}'
        start = perf_counter()
        with Image.open(path) as handle:
            image = handle.convert('RGB')
        frame_cost[0] += perf_counter() - start
        start = perf_counter()
        packed, ids = [], []
        for row in ix:
            rgb[row] = part_histograms(image, boxes[row]).astype(np.float32)
            tensor = crop_tensor(image, boxes[row])
            if tensor is not None:
                packed.append(tensor)
                ids.append(row)
        image.close()
        frame_cost[1] += perf_counter() - start
        start = perf_counter()
        for first in range(0, len(ids), 32):
            part = slice(first, first + 32)
            with torch.inference_mode():
                vectors = model(torch.stack(packed[part]).cuda()).cpu().float().numpy()
            dino[ids[part]] = vectors
            dino_valid[ids[part]] = True
        frame_cost[2] += perf_counter() - start
    assert np.isfinite(dino).all() and np.isfinite(rgb).all()
    assert tuple(p._version for p in model.parameters()) == versions
    arrays = {'features.npy': dino, 'valid.npy': dino_valid, 'histograms.npy': rgb,
              'valid_parts.npy': rgb.sum(2) > 0, 'observations.npy': obs}
    for basename, array in arrays.items():
        np.save(dest / basename, array)
    hashes = {k: sha(dest / k) for k in arrays}
    return dict(seconds=perf_counter() - begin, load_seconds=load_seconds, frames=len(groups),
                elements=len(obs), decode_seconds=frame_cost[0], crop_hist_seconds=frame_cost[1],
                forward_seconds=frame_cost[2], hashes=hashes, asset=str(dest), weight_sha256=weight_hash,
                peak_gpu_bytes=torch.cuda.max_memory_allocated())


def run_part(direction, name):
    guard = gaze.generation_guard()
    video = dict(cold.WATCH)[direction]
    dest = OUT / 'units' / direction / name
    dest.mkdir(exist_ok=False, parents=True)
    function = dict(SOURCE=export_source, FACE_RGB=export_face_rgb, KD_RGB_DINO=export_kd_appearance)[name]
    result = function(direction, video, dest)
    assert not guard
    write(dest / 'sealed.json', dict(result, direction=direction, video=video, phase=name,
                                    GT_open_attempts=0, teacher_calls=0))
    print(direction, name, round(result['seconds'], 3), flush=True)


def launch():
    guard = gaze.generation_guard()
    cards_path = cold.OUT / 'admission.json'
    source = cold.OUT / 'before_GT.json'
    assert len(read(source)['units']) == 15
    plan = read(cards_path)['cards']
    write(OUT / 'admission.json', dict(cold_plan=sha(cards_path), cold_predictions=sha(source),
                                     cards=plan, snapshots=cold.snapshot()))

    def video(item):
        d, index = item
        receipts = {}
        for name in PARTS:
            dest = OUT / 'units' / d / name
            r = dest / 'sealed.json'
            timing = dest.with_suffix('.wall.json')
            if r.exists() and timing.exists():
                receipts[str(dest)] = sha(r)
                continue
            if dest.exists():
                dest.rename(dest.with_name(f'{name}_incomplete_{time_ns()}'))
            before = cold.snapshot()[index]
            assert cold.admitted(before), before
            log = OUT / 'units' / d / f'{name}.log'
            log.parent.mkdir(exist_ok=True, parents=True)
            start = perf_counter()
            with log.open('a') as fd:
                subprocess.run([sys.executable, '-u', '-m', 'scripts.a800_face_causal_raw_frontend',
                                'part', d, name], stdout=fd, stderr=subprocess.STDOUT, check=True,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES='' if name == 'FACE_RGB' else index))
            elapsed = perf_counter() - start
            write(timing, dict(subprocess_seconds=elapsed, before=before, after=cold.snapshot()[index]))
            receipts[str(dest)] = sha(r)
        return receipts

    with ThreadPoolExecutor(3) as pool:
        refs = {k: v for job in pool.map(video, plan.items()) for k, v in job.items()}
    assert len(refs) == 9 and not guard
    write(OUT / 'before_compare.json', dict(units=refs, GT_open_attempts=0,
          prepared_student_run=sha(source), admission=sha(OUT / 'admission.json')))


def compare_arrays(a, b):
    assert a.shape == b.shape
    per_row_a = a.reshape(len(a), -1)
    per_row_b = b.reshape(len(b), -1)
    absolute = maximum = 0.
    changed = exact_rows = sign_flips = 0
    for start in range(0, len(a), 16384):
        part = slice(start, start+16384)
        x, y = per_row_a[part], per_row_b[part]
        equal = x == y
        exact_rows += int(equal.all(axis=1).sum())
        changed += int((~equal).sum())
        sign_flips += int(((x > 0) != (y > 0)).sum())
        delta = np.abs(x.astype(np.float32) - y.astype(np.float32))
        absolute += float(delta.sum(dtype=np.float64))
        maximum = max(maximum, float(delta.max(initial=0)))
    return dict(rows=len(a), exact_rows=exact_rows, changed_elements=changed,
                maximum_absolute_error=maximum, mean_absolute_error=absolute/a.size, sign_flips=sign_flips)


def parity(direction, video, parts):
    from flex_uda.active.joint_observation_inputs import use_verified_local_features
    from flex_uda.active import observation_learning_inputs
    from scripts.a100_dense_rgb_collect import OUT as RGB
    from scripts.a800_face_chromatic import OUT as CHROME
    from scripts.a800_face_frame_appearance import OUT as DINO

    def array(path, key):
        return np.load(path / key, mmap_mode='r')

    model, target = gaze.PAIRS[direction]
    use_verified_local_features()
    case = gaze.metadata(target)
    obs = np.asarray(case['videos'][video]['observations'])
    src = Path(parts['SOURCE']['asset'])
    old_path = observation_learning_inputs.HISTORY / 'features' / target / model / 'videos' / video
    np.testing.assert_array_equal(array(src, 'index.npy'), array(old_path, 'index.npy'))
    q = [e for e in case['episodes'] if e['video_id'] == video]
    np.testing.assert_array_equal(array(src, 'observations.npy'), obs)
    native = gaze.margin_bank(target, model)
    official = np.concatenate([native[e['start']:e['stop']] for e in q])
    pcd = compare_arrays(array(src, 'pcd.npy'), array(old_path, 'pcd.npy'))
    margins = compare_arrays(array(src, 'margin.npy'), official)
    appearance = Path(parts['KD_RGB_DINO']['asset'])
    np.testing.assert_array_equal(array(appearance, 'observations.npy'), obs)
    dino_path = DINO / target / video
    rgb_path = RGB / target / video
    np.testing.assert_array_equal(array(appearance, 'valid.npy'), array(dino_path, 'valid.npy'))
    np.testing.assert_array_equal(array(appearance, 'valid_parts.npy'), array(rgb_path, 'valid_parts.npy'))
    dino = compare_arrays(array(appearance, 'features.npy'), array(dino_path, 'features.npy'))
    rgb = compare_arrays(array(appearance, 'histograms.npy'), array(rgb_path, 'histograms.npy'))
    chromatic = Path(parts['FACE_RGB']['asset']) / 'measurements.npz'
    old_rgb = CHROME / 'measurements' / target / video / 'measurements.npz'
    with np.load(chromatic) as new_file, np.load(old_rgb) as old_file:
        for k in ('obs', 'index', 'times'):
            np.testing.assert_array_equal(new_file[k], old_file[k])
        geom = compare_arrays(new_file['hist'], old_file['hist'])
    return dict(pcd=pcd, margin=margins, dino=dino, rgb=rgb, face_colour=geom)


def report():
    guard = gaze.generation_guard()
    p = OUT / 'before_compare.json'
    phase = read(p)
    matches = read(cold.primary.PUBLIC / (cold.NAME + '.json'))
    assert len(phase['units']) == 9 and not phase['GT_open_attempts']
    costs, rows, extra, states = {}, [], [], {}
    for d, v in cold.WATCH:
        parts = {}
        for part in PARTS:
            folder = OUT / 'units' / d / part
            source = folder / 'sealed.json'
            z = read(source)
            assert sha(source) == phase['units'][str(folder)] and not z['GT_open_attempts']
            assert all(sha(Path(z['asset']) / name) == h for name, h in z['hashes'].items())
            parts[part] = dict(z, wall=read(folder.with_suffix('.wall.json')))
        states[d] = parity(d, v, parts)
        base = matches['results'][d]
        t = {k: x['seconds'] for k, x in parts.items()}
        parts['serial'] = {}
        for arm, prediction in base.items():
            items = ('SOURCE', 'FACE_RGB' if arm in cold.primary.TAGS else 'KD_RGB_DINO')
            parts['serial'][arm] = sum(t[k] for k in items) + prediction['wall']['wall_seconds']
        x = parts['serial']
        costs[d] = parts
        rows.append([d, *(f'{t[k]:.3f}' for k in PARTS), *(f'{x[k]:.3f}' for k in cold.ARMS)])
        for arm in cold.ARMS[:3]:
            extra.append([d, arm, f"{x['FULL_SINGLE']/x[arm]:.3f}", f"{x['FULL_FACE']/x[arm]:.3f}"])
    assert not guard
    check = [[d, key, z['rows'], z['exact_rows'], f"{z['maximum_absolute_error']:.7g}", z['sign_flips']]
             for d, kinds in states.items() for key, z in kinds.items()]
    write(cold.primary.PUBLIC / (NAME + '.json'), dict(results=costs, parity=states, seal=sha(p),
          timing='same A800, measured separate parts, serial reconstruction', GT_open_attempts=0, teacher_calls=0))
    (cold.primary.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# 三域从原图重建严格逐帧前端',
        '原候选固定。各阶段冷重建与已发布方法计时使用同视频、同一物理 A800。'
        '新输入另存，生成 GT 打开 0，新增 Qwen 调用 0。',
        table(['方向','源特征秒','FACE 颜色秒','KD RGB/DINO 秒', *cold.ARMS], rows),
        '各方法列是重新提取所需前端与先前独立方法的串行组合估计。'
        'DINO 只算入 KD。严谨端到端验收仍需要整个流程在一个计时边界中运行且实际消费新特征。',
        table(['方向','模式','相对单框倍率估计','相对双视野倍率估计'], extra),
        table(['方向','资产','行数','精确行','最大绝对差','符号变化元素'], check),
        '源分数比较以现行锁定的官方 margin 为参考。任何存在数值差异的资产均单列，'
        '现行准备输入测速与新特征从未混合用于正式精度。',
        '[登记](face_causal_raw_frontend_20261202_PROTOCOL.md) · '
        '[实测机器表](face_causal_raw_frontend_20261202.json) · '
        '[已准备输入测速](face_causal_cold_20261202.md)',
    ))+'\n')
    print(rows, extra, check, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('launch','part','report'))
    p.add_argument('direction', nargs='?')
    p.add_argument('phase', nargs='?', choices=PARTS)
    options = p.parse_args()
    if options.action == 'part':
        run_part(options.direction, options.phase)
    else:
        globals()[options.action]()
