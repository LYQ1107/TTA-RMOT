"""Time three frozen FACE modes and two full KD modes, pixels to sealed masks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, time_ns
from unittest.mock import patch

import numpy as np

from scripts import a800_face_causal_raw_frontend as raw
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_raw_margin_replay import VideoMargins

NAME = 'face_causal_raw_joined_20261202'
cold, gaze, read, sha, write = raw.cold, raw.gaze, raw.read, raw.sha, raw.write
OUT = cold.OUT.parent / NAME
CARDS = {'C1': '0', 'C2': '3', 'C3': '5'}
MODULE = 'scripts.a800_face_raw_joined'


def dest_for(direction, mode):
    return OUT / 'units' / direction / mode


def appearance(direction, mode):
    guard = gaze.generation_guard()
    base = dest_for(direction, mode)
    video = dict(cold.WATCH)[direction]
    face = mode in cold.primary.TAGS
    folder = base / 'appearance'
    folder.mkdir()
    features = raw.export_kd_appearance(direction, video, folder, include_histograms=not face)
    ref = read(raw.OUT / 'units' / direction / 'KD_RGB_DINO/sealed.json')
    assert all(ref['hashes'][k] == h for k, h in features['hashes'].items())
    if face:
        sparse = raw.export_face_rgb(direction, video, base / 'sparse')
        ref = read(raw.OUT / 'units' / direction / 'FACE_RGB/sealed.json')
        assert sparse['hashes'] == ref['hashes']
        features['sparse_colour'] = sparse
    if face and direction == 'C3':
        from scripts import a800_face_team_side_diagnostic as side

        folder = base / 'side'
        with patch.object(side, 'OUT', folder):
            pin, digest = side.evidence(cold.benchmark_input(direction)['case'])
        assert sha(Path(pin)) == digest
        write(folder / 'before_GT.json', dict(outputs={pin: digest}, gt=0))
        features['side_seal'] = digest
    assert not guard
    write(base / 'appearance.json', dict(GT_open_attempts=0, **features))


def arm(direction, mode, *, held_margin=None, owner=None, readout=None):
    from flex_uda.active.causal_full_features import CausalFullFeatures
    from scripts import a800_face_chromatic as colour
    from scripts import a800_face_prefix_pilot as stream

    cold.OUT = OUT
    base = dest_for(direction, mode)
    source = read(base / 'source/sealed.json')
    applied = read(base / 'appearance.json')
    assert not source['GT_open_attempts'] and not applied['GT_open_attempts']
    reference = read(raw.OUT / 'units' / direction / 'SOURCE/sealed.json')
    if held_margin is None:
        assert source['hashes'] == reference['hashes']
    else:
        assert source['student4'] and mode in cold.primary.TAGS
    folder = Path(source['asset'])
    features = Path(applied['asset'])
    pair = gaze.PAIRS[direction]
    if mode in cold.primary.TAGS:
        video = dict(cold.WATCH)[direction]
        student = base / 'student' / direction / pair[1] / video
        student.parent.mkdir(parents=True,exist_ok=True)
        if student.is_symlink():
            assert student.resolve()==features.resolve()
        else:
            student.symlink_to(features, target_is_directory=True)
        episodes = [e for e in gaze.metadata(pair[1])['episodes'] if e['video_id'] == video]
        fresh = VideoMargins(episodes, np.load(held_margin or folder / 'margin.npy', mmap_mode='r'))

        def margin(target, name):
            assert (name, target) == pair
            return fresh

        def native(d, v, md):
            assert (d, v) == (direction, video)
            return np.stack([fresh[q['start']:q['stop']] for q in episodes])

        with (
            patch.object(gaze, 'INPUT', base),
            patch.object(gaze, 'margin_bank', margin),
            patch.object(stream, 'margin_bank', margin),
            patch.object(stream, 'frame_one_pcd', partial(stream.frame_one_pcd, path=folder)),
            patch.object(colour, 'OUT', base / 'sparse'),
            patch.object(cold.primary, 'native_scores', native),
            patch.object(cold.primary, 'SIGNALS', base / 'side'),
        ):
            cold.arm(direction, mode, owner=owner, readout=readout)
    else:
        def raw_features(d, v):
            out = CausalFullFeatures(d, v, pcd_folder=folder, appearance_folder=features)
            out.appearance_pin = sha(features / 'features.npy')
            return out

        with patch.object(cold.kd, 'FrameFeatures', raw_features):
            cold.arm(direction, mode, owner=owner, readout=readout)


def run_video(job, *, modes=cold.ARMS, source_args=(), module=MODULE, process_env=None,
              overlap_model_load=False):
    order, (direction, gpu) = job
    paths = {}
    video = dict(cold.WATCH)[direction]
    for mode in modes[order:] + modes[:order]:
        base = dest_for(direction, mode)
        clock = base / 'wall.json'
        if clock.exists():
            previous = read(clock)
            assert previous['unit'] == sha(base / 'sealed.json')
            paths[str(base)] = previous['unit']
            continue
        if base.exists():
            base.rename(base.with_name(f'{mode}_incomplete_{time_ns()}'))
        base.mkdir(parents=True)
        before = cold.snapshot()[gpu]
        assert cold.admitted(before), before
        if overlap_model_load:
            assert int(before['memory.free']) >= 45*1024, before
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        env.update(process_env or {})
        source_path = base / 'source'
        compat = Path(__file__).resolve().parents[1] / 'compat'
        source_env = dict(env, PYTHONPATH=os.pathsep.join((str(compat), raw.SOURCE_PYDEPS)))
        commands = (
            ('source', raw.SOURCE_PYTHON, ['scripts.a800_face_raw_source', direction, video,
                                         str(source_path), '--packed-transfer', *source_args], source_env),
            ('appearance', sys.executable, [module, 'appearance', direction, mode], env),
            ('method', sys.executable, [module, 'arm', direction, mode], env),
        )
        wall_start = perf_counter()
        stages = {}
        def run_stages(steps):
            for phase, python, args, phase_env in steps:
                stage_start = perf_counter()
                with (base / f'{phase}.log').open('x') as log:
                    subprocess.run([python, '-u', '-m', *args], env=phase_env, check=True,
                                   stdout=log, stderr=subprocess.STDOUT)
                stages[phase] = perf_counter() - stage_start
        load = None
        if overlap_model_load:
            _, python, args, phase_env = commands[-1]
            with (base/'method.log').open('x') as log:
                with subprocess.Popen([python,'-u','-m',*args,'--preload'],env=phase_env,
                                      stdin=subprocess.PIPE, stdout=log,stderr=subprocess.STDOUT) as child:
                    # Close the pipe on upstream errors so the child never waits on a broken run.
                    try:
                        run_stages(commands[:2])
                        released = perf_counter()
                        child.stdin.write(b'sealed\n')
                        child.stdin.flush()
                    finally:
                        child.stdin.close()
                    code = child.wait()
                    if code:
                        raise subprocess.CalledProcessError(code, child.args)
                    stages['method'] = perf_counter()-released
            load = read(base/'preload.json')
            assert not load['GT_open_attempts'] and not load['visual_inputs']
        else:
            run_stages(commands)
        wall = perf_counter() - wall_start
        record = read(base / 'sealed.json')
        assert not record['GT_open_attempts'] and not record['teacher']['cache_hits']
        if load is not None:
            assert load['weight_sha256'] == record['teacher']['teacher_weight_sha256']
        paths[str(base)] = sha(base / 'sealed.json')
        write(clock, dict(wall_seconds=wall, stages=stages, before=before, after=cold.snapshot()[gpu],
                          unit=paths[str(base)], fresh_source=sha(source_path / 'sealed.json'),
                          fresh_appearance=sha(base / 'appearance.json'),
                          preload=load))
        print(direction, mode, 'GPU', gpu, round(wall, 3), flush=True)
    return paths


def launch(directions=None):
    guard = gaze.generation_guard()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(i, item) for i, item in enumerate(CARDS.items()) if not directions or item[0] in directions]
    with ThreadPoolExecutor(len(jobs)) as pool:
        units = {k: v for block in pool.map(run_video, jobs) for k, v in block.items()}
    assert not guard and len(units) == 5 * len(jobs)
    if len(units) == 15:
        write(OUT / 'before_GT.json', dict(GT_open_attempts=0, units=units,
              tasks=[read(Path(p) / 'sealed.json')['task'] for p in units]))


def report():
    seal = OUT / 'before_GT.json'
    parent = read(seal)
    assert not parent['GT_open_attempts'] and len(parent['units']) == 15
    official = gaze.official_part(seal, OUT / 'official.json')['official']
    rows, ratios, records = [], [], {}
    for direction, video in cold.WATCH:
        by = {}
        requests = {}
        for mode in cold.ARMS:
            base = dest_for(direction, mode)
            wall, receipt = read(base / 'wall.json'), read(base / 'sealed.json')
            assert sha(base / 'sealed.json') == parent['units'][str(base)] == wall['unit']
            assert sha(base / 'appearance.json') == wall['fresh_appearance']
            assert sha(base / 'source/sealed.json') == wall['fresh_source']
            assert wall['before']['index'] == wall['after']['index'] == CARDS[direction]
            assert not receipt['GT_open_attempts'] and receipt['teacher']['cache_hits'] == 0
            answers = base / 'answers.json'
            assert sha(answers) == receipt['answers_sha']
            if mode in cold.ARMS[-2:]:
                assert receipt['optimizer']['steps'] == 4800
                requests[mode] = [a['request'] for a in read(answers)]
            metrics, _, error = cold.result([receipt['task']])
            assert error <= 1e-9
            by[mode] = dict(wall=wall, receipt=receipt, metrics=metrics)
            rows.append([direction, video, CARDS[direction], mode,
                         *(round(wall['stages'][phase], 3) for phase in ('source','appearance','method')),
                         round(wall['wall_seconds'], 3), receipt['calls'], round(metrics['HOTA'], 6)])
        assert requests['FULL_SINGLE'] == requests['FULL_FACE']
        records[direction] = by
        for mode in cold.ARMS[:3]:
            current = by[mode]['wall']['wall_seconds']
            ratios.append([direction, mode, *(round(by[n]['wall']['wall_seconds']/current, 4)
                                             for n in cold.ARMS[-2:])])
    hits = sum(r >= 2 for row in ratios for r in row[2:])
    write(cold.primary.PUBLIC / (NAME + '.json'), dict(seal=sha(seal), official=official, by=records, ratios=ratios,
                                                ratios_at_least_2x=hits, uniform_request_addresses_equal=True))
    (cold.primary.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# 同卡从原图到封存的独立冷启动',
        '三段固定视频每段五臂，同视频同物理 A800，所有臂现场抽取源特征和自身外观特征，'
        'Qwen 零缓存，生成 GT 打开 0。计入全部三个子进程的启动与关停。'
        '同机器正常共享蒸馏负载，文件页缓存未做系统级清空。',
        table(['方向','视频','GPU','臂','源秒','外观秒','方法秒','端到端秒','教师调用','HOTA'],rows),
        table(['方向','方法','相较满预算单框','相较满预算双视野'],ratios),
        f'18 个端到端墙钟倍率中，{hits} 个达到 2 倍。两个满预算对照在同视频逐步使用相同的查询地址，均执行 4,800 步。',
        '此表基于三段 DEV 视频，分别核对官方 TrackEval 复算。等墙钟精度及六方向公平统计另计。'
    )) + '\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'appearance', 'arm', 'report'))
    parser.add_argument('direction', nargs='?', choices=tuple(CARDS))
    parser.add_argument('mode', nargs='?', choices=cold.ARMS)
    parser.add_argument('--directions', nargs='+', choices=tuple(CARDS))
    args = parser.parse_args()
    if args.action == 'launch':
        launch(args.directions)
    elif args.action == 'report':
        report()
    else:
        globals()[args.action](args.direction, args.mode)


if __name__ == '__main__':
    main()
