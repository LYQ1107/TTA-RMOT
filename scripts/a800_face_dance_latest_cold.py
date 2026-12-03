"""Measure the current Dance readouts and full-budget controls from raw pixels."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from flex_uda.teacher import peripheral_foveal_views as visual
from scripts import a800_face_dance_dual_readout as dual
from scripts import a800_face_dance_factored_fair as fair
from scripts import a800_face_raw_reuse as raw
from scripts.a800_face_measurement_tables import table

NAME = 'face_dance_latest_cold_20261203'
OUT = raw.OUT.with_name(NAME)
MODES = ('F25', 'FULL_SINGLE', 'F15', 'FULL_STATE', 'EARLY', 'FULL_FACE')
ACTIVE = ('F25', 'F15', 'EARLY')
CONTROLS = ('FULL_SINGLE', 'FULL_FACE', 'FULL_STATE')
joined, cold, gaze = raw.joined, raw.cold, raw.gaze
read, write, sha = raw.read, raw.write, raw.sha


def unit(direction):
    return cold.benchmark_input(direction, admission_root=OUT)


def current_readout(u, tag, dest, *, teacher):
    case = u['case']
    meta = gaze.subset_metadata('Dance', case['evaluated_video'])
    start_tail = []
    stream = gaze.stream

    def mark_stream_end(*args, **kwargs):
        value = stream(*args, **kwargs)
        start_tail.append(perf_counter())
        return value

    with patch.object(gaze, 'stream', mark_stream_end):
        _, masks, answers, observed, fit = dual.consume(case, dest, teacher, meta, tag=tag)
    observed.update(closure_seconds=perf_counter() - start_tail[0], fit=fit)
    return masks['RSI_ANY'], answers, observed, 0


def full_state(direction, mode, *, owner, readout):
    import torch

    assert mode == 'FULL_STATE' and readout is None
    guard = gaze.generation_guard()
    dest = joined.dest_for(direction, mode)
    u = unit(direction)
    case = u['case']
    video = case['evaluated_video']
    meta = gaze.subset_metadata('Dance', video)
    cap, reference = cold.kd.reference(u, 'FULL')
    _, masks, answers, cost, fitted = fair.score_controls(case, 'FULL', cap, None, owner, meta, False)
    torch.cuda.synchronize()
    model = owner.client.close()
    assert model['backend_unmodified'] and model['teacher_weight_sha256'] == visual.EXPECTED_WEIGHT_SHA
    assert model['cache_hits'] == 0 and not guard
    tasks = []
    for name, mask in masks.items():
        path = dest / name
        method = f'{mode}_{name}'
        gaze.seal_mask(path, meta, mask.ravel(), target='Dance', model=gaze.PAIRS[direction][0],
                       method=method, GT_open_attempts=0)
        gaze.verify_predictions(path)
        tasks.append(dict(pair=direction, video=video, method=method, folder=str(path)))
    write(dest / 'answers.json', answers)
    write(dest / 'batches.json', owner.batches)
    assert not guard
    write(dest / 'sealed.json', dict(task=tasks[0], tasks=tasks, calls=cap, teacher=model,
          GT_open_attempts=0, answers_sha=sha(dest / 'answers.json'),
          cost=dict(cost, max_batch=max(len(r['keys']) for r in owner.batches),
                    fit_seconds=fitted['cost']['fit_seconds']),
          optimizer=dict(steps=fitted['steps'], width=9352, budget_sha=reference,
                         appearance_sha=fitted['appearance_sha'])))


def arm(direction, mode, preload):
    guard = gaze.generation_guard()
    cold.kd.configure()
    start = perf_counter()
    dest = joined.dest_for(direction, mode)
    cache = dest / 'untouched_answers.sqlite'
    assert not cache.exists()
    with (patch.object(visual, 'PeripheralFovealTeacher', raw.IncrementalTeacher),
          patch.object(cold.kd, 'PeripheralFovealTeacher', raw.IncrementalTeacher),
          patch.object(cold.kd, 'PairedViews', raw.SingleCropIndex())):
        if mode == 'FULL_STATE':
            owner = fair.UniformTeacher(cache)
        elif mode in ACTIVE:
            owner = dual.DualTeacher(cache)
            video = unit(direction)['case']['evaluated_video']
            owner.begin('DUAL', gaze.subset_metadata('Dance', video)['episodes'])
        else:
            owner = cold.kd.CurrentFrameTeacher(cache)
            owner.client = raw.IncrementalTeacher(cold.kd.ROOT, [], cache, pf_mode='FACE_V6')
        assert not guard and not owner.client.backend.calls
        if preload:
            write(dest / 'preload.json', dict(wall_seconds=perf_counter() - start, visual_inputs=0,
                  GT_open_attempts=0, wait_started=perf_counter(),
                  weight_sha256=owner.client.backend.weight_sha))
            if sys.stdin.readline() != 'sealed\n':
                raise RuntimeError('Source or appearance extraction did not finish')
        if mode == 'FULL_STATE':
            with patch.object(cold, 'arm', full_state):
                joined.arm(direction, mode, owner=owner)
        elif mode in ACTIVE:
            with patch.object(cold.primary, 'replay_case', current_readout):
                joined.arm(direction, mode, owner=owner)
        else:
            joined.arm(direction, mode, owner=owner)
    assert not guard


def prefix(direction, mode, *, owner=None, readout=None):
    guard = gaze.generation_guard()
    case = unit(direction)['case']
    dest = joined.dest_for(direction, mode)
    meta = gaze.subset_metadata('Dance', case['evaluated_video'])
    frame = np.asarray(meta['videos'][case['evaluated_video']]['observations'])[:, 0]
    cut = int((frame.min() + frame.max()) // 2)
    answers, batches = [read(dest / name) for name in ('answers.json', 'batches.json')]
    _, masks, actual, _, _ = dual.consume(case, dest, None, meta, journal=answers, batches=batches,
                                         cutoff=cut, tag=mode)
    full = gaze.mask_from_seal(dest / 'predictions', meta)
    np.testing.assert_array_equal(full[:, frame <= cut], masks['RSI_ANY'])
    assert not actual and not guard
    write(dest / 'prefix.json', dict(frame=cut, rows=int((frame <= cut).sum()), exact=True,
          prediction=sha(dest / 'predictions/predictions_seal.json'), GT_open_attempts=0))


def launch(card):
    guard = gaze.generation_guard()
    graph = read(cold.primary.PUBLIC / 'face_visual_backbone_graph_20261202.json')
    assert graph['passed'] and not graph['GT_open_attempts']
    out = OUT / 'admission.json'
    if out.exists():
        assert read(out)['card'] == card
    else:
        snapshot = cold.snapshot()[card]
        assert not snapshot['jobs'] and cold.admitted(snapshot)
        write(out, dict(card=card, snapshot=snapshot, plan=sha(cold.primary.OUT / 'plan.json')))
    paths = joined.run_video((0, ('C1', card)), modes=MODES,
                             source_args=('--reuse-language', '--graph-decode', '--graph-visual'),
                             module='scripts.a800_face_dance_latest_cold', overlap_model_load=True)
    for mode in ACTIVE:
        dest = joined.dest_for('C1', mode)
        if not (dest / 'prefix.json').exists():
            import os
            import subprocess

            subprocess.run([sys.executable, '-m', 'scripts.a800_face_dance_latest_cold', 'prefix', 'C1', mode],
                           check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    tasks = []
    units = {}
    for name, digest in paths.items():
        pin = Path(name) / 'sealed.json'
        assert sha(pin) == digest
        units[str(pin)] = digest
        record = read(pin)
        tasks.extend(record.get('tasks', [record['task']]))
    assert not guard and len(tasks) == 9
    write(OUT / 'before_GT.json', dict(units=units, tasks=tasks, GT_open_attempts=0,
          prefixes={str(p): sha(p) for mode in ACTIVE
                    for p in [joined.dest_for('C1', mode) / 'prefix.json']}))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    seal = OUT / 'before_GT.json'
    pins = read(seal)
    assert not pins['GT_open_attempts']
    assert all(sha(Path(p)) == h for p, h in (pins['units'] | pins['prefixes']).items())
    evaluate_many(pins['tasks'], max_workers=6, use_cache=False)
    receipts = {}
    for t in pins['tasks']:
        path = Path(t['folder']) / 'official_completion.json'
        r = read(path)
        assert r['status'] == 'PASS' and r['prediction_seal_sha256'] == sha(path.parent / 'predictions_seal.json')
        assert r['detailed_sha256'] == sha(path.parent / 'results/pedestrian_detailed.csv')
        receipts[str(path)] = sha(path)
    write(OUT / 'official_receipts.json', dict(source=sha(seal), receipts=receipts))
    measured, requests, rows = {}, {}, []
    for mode in MODES:
        root = joined.dest_for('C1', mode)
        record, wall = [read(root / f'{name}.json') for name in ('sealed', 'wall')]
        assert sha(root / 'answers.json') == record['answers_sha']
        assert not record['teacher']['cache_hits'] and record['cost']['max_batch'] <= 4
        assert wall['before']['index'] == wall['after']['index'] == read(OUT / 'admission.json')['card']
        answers = read(root / 'answers.json')
        assert all(max(a['causal_frames']) <= (a.get('request') or a)['frame_id'] for a in answers)
        if mode in CONTROLS:
            requests[mode] = [a['request'] for a in answers]
            assert record['optimizer']['steps'] == 4800
            adapt = record['cost']['fit_seconds']
        else:
            adapt = record['observed']['adapt_and_emit_sec'] + record['observed']['closure_seconds']
        metrics = {}
        for task in record.get('tasks', [record['task']]):
            values, _, error = cold.result([task])
            assert error == 0
            metrics[task['method']] = values
        measured[mode] = dict(wall=wall, receipt=record, metrics=metrics, adapt=adapt)
        for name, values in metrics.items():
            rows.append([name, record['calls'], record['cost'].get('side_calls', 0), adapt,
                         wall['wall_seconds'], values['HOTA']])
    assert requests['FULL_SINGLE'] == requests['FULL_FACE'] == requests['FULL_STATE']
    speed = [[mode, *(measured[p]['wall']['wall_seconds'] / measured[mode]['wall']['wall_seconds']
                      for p in CONTROLS)] for mode in ACTIVE]
    u = unit('C1')
    old, task, actions, _ = fair.originals('C1', u['case']['evaluated_video'], read(dual.OUT / 'before_GT.json'))
    root = joined.dest_for('C1', 'F25')
    meta = gaze.subset_metadata('Dance', task['video'])
    current = gaze.mask_from_seal(root / 'predictions', meta)
    previous = gaze.mask_from_seal(Path(task['folder']), meta)
    keys = ('frame_id', 'query_id', 'track_id', 'key', 'probability')
    replay = read(root / 'answers.json')
    parity = dict(reference_calls=old['calls'], current_calls=len(replay),
                  answer_signature=[tuple(a[k] for k in keys) for a in replay] ==
                                   [tuple(a[k] for k in keys) for a in actions],
                  added=int((current & ~previous).sum()), removed=int((previous & ~current).sum()))
    write(cold.primary.PUBLIC / (NAME + '.json'), dict(seal=sha(seal), measured=measured,
          speed=speed, parity=parity, official=sha(OUT / 'official_receipts.json')))
    (cold.primary.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# Dance 最新双读出原图冷启动',
        f'C1/dancetrack0004 六个顺序独立运行，物理 GPU {read(OUT / "admission.json")["card"]}。'
        '测时含新进程、原图特征提取、冻结权重加载、全部教师调用、学习、发出预测和封存。'
        '每臂缓存命中 0、GT 打开 0、批量最多 4。OS 页缓存保留。'
        '三个满预算对照使用相同查询地址、9,352 维和 4,800 步。FULL_STATE 四行共用一次拟合。',
        table(['方法', '视觉编码', '旁证调用', '适配／拟合秒', '墙钟秒', 'HOTA'], rows),
        table(['主方法', *CONTROLS], speed),
        f'F25 与原封存比较，问答签名一致为 {parity["answer_signature"]}，'
        f'新增 {parity["added"]} 行、删除 {parity["removed"]} 行。'
        '三档主方法在计时后完成半视频前缀逐行复核。9 个名单通过独立官评复算。',
        '这一复测覆盖 Dance 的一段 DEV 视频。KITTI 和 SportsMOT 继续引用各自旧读出的同卡原图记录。',
    )) + '\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'arm', 'appearance', 'prefix', 'report'))
    parser.add_argument('direction', nargs='?', choices=('C1',))
    parser.add_argument('mode', nargs='?', choices=MODES)
    parser.add_argument('--gpu')
    parser.add_argument('--preload', action='store_true')
    args = parser.parse_args()
    joined.OUT = cold.OUT = OUT
    if args.action == 'launch':
        launch(args.gpu)
    elif args.action == 'report':
        report()
    elif args.action == 'arm':
        arm(args.direction, args.mode, args.preload)
    elif args.action == 'appearance':
        raw.canonical.appearance(args.direction, args.mode)
    else:
        with patch.object(cold, 'arm', prefix):
            joined.arm(args.direction, args.mode)


if __name__ == '__main__':
    main()
