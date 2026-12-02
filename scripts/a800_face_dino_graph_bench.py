"""Paired exact DINO appearance timing on three physical A800 GPUs."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter, time_ns

from scripts import a800_face_causal_raw_frontend as raw
from scripts.a800_face_measurement_tables import table

NAME = 'face_dino_graph_20261202'
OUT = raw.OUT.with_name(NAME)
CARDS = {'C1': '2', 'C2': '7', 'C3': '4'}
MODES = ('EAGER', 'GRAPH')


def single(direction, mode, folder):
    guard = raw.gaze.generation_guard()
    video = dict(raw.cold.WATCH)[direction]
    receipt = raw.export_kd_appearance(direction, video, folder,
                                      include_histograms=False, cuda_graph=mode == 'GRAPH')
    source = raw.OUT / 'units' / direction / 'KD_RGB_DINO/sealed.json'
    reference = raw.read(source)
    assert not guard and set(receipt['hashes']) == {'features.npy', 'valid.npy', 'observations.npy'}
    exact = all(reference['hashes'][k] == h for k, h in receipt['hashes'].items())
    raw.write(folder / 'sealed.json', dict(receipt, direction=direction, video=video, mode=mode,
              byte_exact=exact, reference_sha256=raw.sha(source), GT_open_attempts=0, teacher_calls=0))
    print(direction, mode, exact, round(receipt['seconds'], 3), receipt['graph'], flush=True)


def run_direction(item):
    index, (direction, gpu) = item
    receipts = {}
    order = MODES if index % 2 == 0 else MODES[::-1]
    for mode in order:
        folder = OUT / direction / mode
        clock = folder / 'wall.json'
        if clock.is_file():
            row = raw.read(clock)
            assert row['receipt'] == raw.sha(folder / 'sealed.json')
        else:
            if folder.exists():
                folder.rename(folder.with_name(f'{mode}_incomplete_{time_ns()}'))
            folder.mkdir(parents=True)
            before = raw.cold.snapshot()[gpu]
            assert raw.cold.admitted(before), before
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1',
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            cmd = [sys.executable, '-u', '-m', 'scripts.a800_face_dino_graph_bench', 'single',
                   direction, mode, str(folder)]
            start = perf_counter()
            with (folder / 'run.log').open('x') as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            row = dict(seconds=perf_counter() - start, before=before, after=raw.cold.snapshot()[gpu],
                       receipt=raw.sha(folder / 'sealed.json'))
            raw.write(clock, row)
        receipts[mode] = dict(wall=row, **raw.read(folder / 'sealed.json'))
    return direction, receipts


def run():
    with ThreadPoolExecutor(len(CARDS)) as pool:
        results = dict(pool.map(run_direction, enumerate(CARDS.items())))
    raw.write(OUT / 'sealed.json', dict(results=results))
    rows = []
    for direction, pair in results.items():
        eager, graph = (pair[mode] for mode in MODES)
        assert eager['byte_exact']
        rows.append([direction, graph['video'], CARDS[direction], graph['elements'],
                     eager['wall']['seconds'], graph['wall']['seconds'],
                     eager['forward_seconds'], graph['forward_seconds'], graph['graph']['seconds'],
                     eager['wall']['seconds'] / graph['wall']['seconds'], graph['byte_exact'],
                     graph['peak_gpu_bytes'] / 2**30])
    p = raw.cold.primary.PUBLIC
    raw.write(p / (NAME + '.json'), dict(results=results, seal=raw.sha(OUT / 'sealed.json')))
    (p / (NAME + '.md')).write_text('\n\n'.join((
        '# 冻结 DINO 同卡 CUDA Graph 配对',
        '各视频以独立进程从主机加载模型和图像，逐帧使用相同裁剪、同一批大小和 FP32。'
        '计入首次捕获、暖机、加载、图像处理和读写。已存在八卡蒸馏在这些卡上正常共用。'
        '新教师调用和生成 GT 打开均为 0。',
        table(['方向','视频','GPU','候选行','EAGER 秒','GRAPH 秒','原前向秒','新前向秒',
               '捕获秒','阶段倍率','文件逐位一致','峰值 GiB'], rows),
        '这组只测 DINO 外观阶段。整体端到端和联合部件精度仍按既有封存定义。',
        '[事前注册](' + NAME + '_PROTOCOL.md)',
    )) + '\n', encoding='utf-8')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'single'))
    parser.add_argument('direction', nargs='?', choices=tuple(CARDS))
    parser.add_argument('mode', nargs='?', choices=MODES)
    parser.add_argument('folder', nargs='?', type=Path)
    args = parser.parse_args()
    if args.action == 'single':
        single(args.direction, args.mode, args.folder)
    else:
        run()


if __name__ == '__main__':
    main()
