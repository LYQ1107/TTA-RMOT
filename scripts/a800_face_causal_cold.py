"""Same-device, fresh-process timing for the current strictly causal FACE arms."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import os
import subprocess
import sys
from time import perf_counter, time_ns
from types import SimpleNamespace

from scripts import a800_face_causal_pareto as primary
from scripts import a800_face_causal_pareto_kd as kd
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table

NAME = 'face_causal_cold_20261202'
OUT = primary.OUT.parent / NAME
WATCH = primary.CASES[:3]
ARMS = ('F15', 'F25', 'EARLY', 'FULL_SINGLE', 'FULL_FACE')
gaze, read, sha, write = primary.gaze, primary.read, primary.sha, primary.write


def smi(key, fields):
    fields = tuple(fields.split(','))
    command = ['nvidia-smi', f'--query-{key}={",".join(fields)}', '--format=csv,noheader,nounits']
    raw = subprocess.check_output(command, text=True)
    return [dict(zip(fields, (x.strip() for x in row), strict=True))
            for row in csv.reader(raw.splitlines()) if row]


def snapshot():
    data = smi('gpu', 'index,uuid,name,memory.free,utilization.gpu,clocks.sm,clocks.mem')
    jobs = smi('compute-apps', 'gpu_uuid,pid,used_gpu_memory')
    per_gpu = {}
    for row in data:
        per_gpu[row['index']] = dict(row, jobs=[item for item in jobs if item['gpu_uuid'] == row['uuid']])
    return per_gpu


def queue_worker(pid):
    try:
        args = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError):
        return False
    return b'scripts.a800_face_causal_pareto_kd' in args and b'worker' in args


def admitted(row):
    return ('A800' in row['name'] and int(row['memory.free']) >= 30*1024
            and all(queue_worker(x['pid']) for x in row['jobs']))


def benchmark_input(direction, admission_root=OUT):
    v = dict(WATCH)[direction]
    card = read(admission_root / 'admission.json')
    assert card['plan'] == sha(primary.OUT / 'plan.json')
    plan = read(primary.OUT / 'plan.json')
    return next(u for u in plan['units'] if
                (u['case']['pair'], u['case']['evaluated_video']) == (direction, v))


def schur_timer(tally, events):
    import torch
    from flex_uda.active.schur_fixation import SchurStream

    original = SchurStream.append

    def timed(self, *args, **kwargs):
        cuda = self.device.type == 'cuda'
        start_event = end_event = None
        if cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        t0 = perf_counter()
        value = original(self, *args, **kwargs)
        tally['append_host_seconds'] += perf_counter()-t0
        tally['append_updates'] += 1
        if cuda:
            end_event.record()
            events.append((start_event, end_event))
        return value

    SchurStream.append = timed


def arm(d, name, *, owner=None, readout=None):
    import torch
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

    begin = perf_counter()
    guard = gaze.generation_guard()
    if owner is None:
        kd.configure()
    u = benchmark_input(d)
    c = u['case']
    v, target = c['evaluated_video'], c['target']
    dest = OUT / 'units' / d / name
    dest.mkdir(exist_ok=True, parents=True)
    cache = dest / 'untouched_answers.sqlite'
    if owner is None:
        assert not cache.exists(), 'Each timing arm requires its own fresh answer cache'
    else:
        assert owner.cache_path == cache and not owner.client.backend.calls
    tally, events = Counter(), []
    if name in primary.TAGS:
        schur_timer(tally, events)
        teacher = owner if owner is not None else gaze.MeteredTeacher(cache)
        teacher.start()
        predicted, answers, observed, skipped = primary.replay_case(u, name, dest, teacher=teacher)
        assert len(answers) == observed['actual_calls'] == teacher.usage['calls']
        assert all(not a['cache_hit'] and max(a['causal_frames']) <= a['frame_id'] for a in answers)
        calls = len(answers)
        cost = dict(teacher.usage, max_batch=max(len(x['keys']) for x in teacher.batches))
        write(dest / 'batches.json', teacher.batches)
        kd_state = None
        owner = teacher
    else:
        owner = owner if owner is not None else kd.CurrentFrameTeacher(cache)
        teacher = owner if name == 'FULL_FACE' else kd.CurrentSingleTeacher(owner)
        groups = []

        def request(spec, queries):
            groups.append(len(queries))
            return teacher.ask(spec, queries)

        cap, reference = kd.reference(u, 'FULL')
        scores, _, answers, state = kd.scores(c, 'FULL', cap, SimpleNamespace(ask=request))
        predicted = scores > 0
        assert state['steps'] == 4800 and len(answers) == cap
        calls = cap
        cost = dict(state['cost'], max_batch=max(groups))
        assert cost['samples'] == cap == sum(groups)
        kd_state = dict(steps=state['steps'], width=9352, budget_sha=reference,
                        appearance_sha=state['appearance_sha'])
        observed, skipped = None, 0
    torch.cuda.synchronize()
    tally['append_cuda_seconds'] = sum(a.elapsed_time(b) for a, b in events) / 1000
    assert owner.client is not None
    model = owner.client.close()
    assert model['teacher_weight_sha256'] == EXPECTED_WEIGHT_SHA and model['backend_unmodified']
    assert model['cache_hits'] == 0 and not guard
    meta = gaze.subset_metadata(target, v)
    readout_receipt = {}
    if readout is not None:
        predicted, measurement = readout(meta, v, name, dest, predicted, answers)
        readout_receipt['readout'] = measurement
    output = dest / 'predictions'
    gaze.seal_mask(output, meta, predicted.ravel(), target=target, model=gaze.PAIRS[d][0],
                   method=name, GT_open_attempts=len(guard))
    receipt = gaze.verify_predictions(output)
    af = dest / 'answers.json'
    write(af, answers)
    assert not guard
    write(dest / 'sealed.json', dict(task=dict(pair=d, video=v, method=name, folder=str(output)),
          GT_open_attempts=0, calls=calls, answers_sha=sha(af), cost=cost, teacher=model,
          optimizer=kd_state, skip=skipped, observed=observed, schur=dict(tally),
          process_inner_seconds=perf_counter()-begin, prior_rows=receipt['prediction_rows'],
          **readout_receipt))
    print(d, name, calls, round(perf_counter()-begin, 3), flush=True)


def launch():
    guard = gaze.generation_guard()
    master = primary.OUT / 'before_GT.json'
    assert not read(master)['GT_open_attempts']
    candidates = snapshot()
    p = OUT / 'admission.json'
    if not p.exists():
        cards = sorted((row for row in candidates.values() if admitted(row)),
                       key=lambda row: (int(row['utilization.gpu']), -int(row['memory.free']), int(row['index'])))
        assert len(cards) >= 3
        plan = {pair: row['index'] for (pair, _), row in zip(WATCH, cards[:3], strict=True)}
        write(p, dict(cards=plan, plan=sha(primary.OUT / 'plan.json'), source=sha(master), snapshot=candidates))
    a = read(p)
    assert a['source'] == sha(master)
    plan = a['cards']

    def video(item):
        number, (d, index) = item
        order = ARMS[number:] + ARMS[:number]
        result_rows = {}
        for name in order:
            dest = OUT / 'units' / d / name
            if (dest / 'wall.json').exists() and (dest / 'sealed.json').exists():
                result_rows[str(dest)] = sha(dest / 'sealed.json')
                continue
            if dest.exists():
                dest.rename(dest.with_name(f'{name}_incomplete_{time_ns()}'))
            dest.mkdir(parents=True, exist_ok=True)
            log = dest / 'process.log'
            before = snapshot()[index]
            assert admitted(before), before
            t0 = perf_counter()
            with log.open('w') as handle:
                subprocess.run([sys.executable, '-u', '-m', 'scripts.a800_face_causal_cold', 'arm', d, name],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=index),
                               stdout=handle, stderr=subprocess.STDOUT, check=True)
            wall = perf_counter()-t0
            after = snapshot()[index]
            elapsed = dest / 'wall.json'
            assert (dest / 'sealed.json').is_file()
            write(elapsed, dict(wall_seconds=wall, before=before, after=after))
            print('TIMED', d, name, round(wall, 3), 'GPU', index, flush=True)
            result_rows[str(dest)] = sha(dest / 'sealed.json')
        return result_rows

    with ThreadPoolExecutor(3) as pool:
        rows = {k: v for job in pool.map(video, enumerate(plan.items())) for k, v in job.items()}
    assert len(rows) == 15 and not guard
    tasks = [read(Path(p) / 'sealed.json')['task'] for p in rows]
    write(OUT / 'before_GT.json', dict(units=rows, GT_open_attempts=0, tasks=tasks, plan=sha(p)))


def report():
    f = OUT / 'before_GT.json'
    x = read(f)
    assert not x['GT_open_attempts'] and len(x['units']) == len(x['tasks']) == 15
    official = gaze.official_part(f, OUT / 'official.json')['official']
    rows, speed, reproducibility, records = [], [], [], {}
    original = read(primary.OUT / 'before_GT.json')
    ratios = []
    for d, v in WATCH:
        by = {}
        loaded = benchmark_input(d)
        target = loaded['case']['target']
        meta = gaze.subset_metadata(target, v)
        uniform_addresses = {}
        for name in ARMS:
            dest = OUT / 'units' / d / name
            p = dest / 'sealed.json'
            assert sha(p) == x['units'][str(dest)]
            row = read(p)
            cost = row['cost']
            wall = read(dest / 'wall.json')
            metrics, _, error = result([row['task']])
            assert error <= 1e-9 and sha(dest / 'answers.json') == row['answers_sha']
            if row['optimizer']:
                assert row['optimizer']['steps'] == 4800
                adapt = cost['fit_seconds']
                uniform_addresses[name] = [a['request'] for a in read(dest / 'answers.json')]
                reference = None
            else:
                adapt = row['observed']['adapt_and_emit_sec']
                full = primary.OUT / 'units' / name / d / v
                assert sha(full / 'sealed.json') == original['units'][str(full)]
                registered = read(full / 'sealed.json')
                old = gaze.mask_from_seal(Path(registered['task']['folder']), meta)
                new = gaze.mask_from_seal(Path(row['task']['folder']), meta)
                book = Path(loaded['book']) if name == 'F25' else full / 'actions.json'
                assert sha(book) == registered['book']
                keys = ('query_id', 'frame_id', 'track_id')
                ids = lambda path: [tuple(a[k] for k in keys) for a in read(path)]
                reference = dict(registered_calls=registered['calls'],
                                 exact_addresses=ids(book) == ids(dest / 'answers.json'),
                                 added=int((new & ~old).sum()), removed=int((old & ~new).sum()))
                reproducibility.append([d, name, row['calls'], reference['registered_calls'],
                                        '是' if reference['exact_addresses'] else '否',
                                        reference['added'], reference['removed']])
            by[name] = dict(row, wall=wall, metrics=metrics, recalc_error=error, adapt_seconds=adapt,
                            primary_reference=reference)
        assert uniform_addresses['FULL_SINGLE'] == uniform_addresses['FULL_FACE']
        for name, a in by.items():
            t = a['wall']['wall_seconds']
            c = a['cost']
            rows.append([d, a['wall']['before']['index'], name, a['calls'],
                         c.get('tokens',c.get('visual_tokens',0)), f'{a["adapt_seconds"]:.3f}',
                         f'{a["schur"]["append_host_seconds"]:.3f}' if name in primary.TAGS else '—',
                         f'{a["teacher"]["model_load_seconds"]:.3f}', f'{t:.3f}',
                         f'{a["teacher"]["peak_allocated_bytes"]/2**30:.3f}', f'{a["metrics"]["HOTA"]:.5f}'])
            if name in primary.TAGS:
                baseline = [by[k]['wall']['wall_seconds'] for k in ('FULL_SINGLE', 'FULL_FACE')]
                ratios.extend(b/t for b in baseline)
                common_limit = min(b-2*t for b in baseline)
                speed.append([d, name, *(f'{b/t:.3f}' for b in baseline), f'{common_limit:.3f}'])
                a['shared_frontend_limit_for_2x_seconds'] = common_limit
        records[d] = by
    write(primary.PUBLIC / (NAME + '.json'), dict(results=records, seal=sha(f), official=official,
          shared_device=True, GT_open_attempts=0, prepared_student_inputs=True,
          speed_range=[min(ratios), max(ratios)]))
    (primary.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# 严格逐帧 FACE 与普通 KD 的同卡冷启动',
        '三个固定视频，15 套从空答复开始的候选跟踪。每个视频五臂在同一物理 A800，'
        '测时范围含新进程、冻结教师加载、真实像素处理、适配、输出和验签。'
        '每帧允许的教师批量上限 4，答复缓存命中 0；生成打开 GT 次数 0。'
        '普通 KD 共 4,800 步，使用 9,352 维。GPU 同时承载原公平对照队列。',
        table(['方向', 'GPU', '方法', '问答', '视觉 token', '适配与读出/拟合秒', 'Schur 更新 CPU 秒',
               '加载秒', '总墙钟秒', '峰值 GiB', '单视频 HOTA'], rows),
        f'从已准备输入开始的 18 组倍率范围为 **{min(ratios):.3f}×–{max(ratios):.3f}×**。',
        table(['方向','主方法','相对满预算单框倍率','相对满预算双视野倍率',
               '两对照均维持 2 倍时允许的共同前端秒数'], speed),
        '共同前端秒数上限按 min(T_KD − 2 T_FACE) 算出，表示往两侧加相同开销时的敏感性。',
        table(['方向', '模式', '本轮调用', '对应正式调用', '地址顺序一致', '增加行', '删除行'],
              reproducibility),
        '两种满额 KD 的问题、帧和候选身份逐条相同。主方法的冷启动试验对照相同视频的完全封存输出。',
        'FACE 适配与读出列包含逐帧更新、后验和排序。Schur 列只单独计算实际解析增量，'
        '机器表另有 CUDA 事件时间和原同卡进程。KD 拟合列按实际调用后的训练时间累计。'
        '共享进程、短时外部负载和 OS 页缓存都会影响测出的倍率。'
        '原始固定 MOT、FlexHook 与 DINO 输入事先已准备，独享复核和严格等墙钟对照仍未完成。',
        '[计时登记](face_causal_cold_20261202_PROTOCOL.md) · [机器表](face_causal_cold_20261202.json)',
    ))+'\n')
    print(rows, speed, flush=True)


def divergence():
    import numpy as np

    guard = gaze.generation_guard()
    u = benchmark_input('C2')
    root = OUT / 'units' / 'C2' / 'F25'
    old = read(Path(u['book']))
    new = read(root / 'answers.json')
    keys = ('query_id', 'frame_id', 'track_id')

    def slots(a):
        return tuple(a[k] for k in keys)

    k = next(i for i, (a, b) in enumerate(zip(old, new, strict=True)) if slots(a) != slots(b))
    deltas = np.array([b['probability']-a['probability'] for a, b in zip(old[:k], new[:k], strict=True)])
    changed_keys = sum(a['key'] != b['key'] for a, b in zip(old[:k], new[:k], strict=True))
    frame = old[k]['frame_id']
    root = OUT / 'divergence_replay'
    meta = gaze.subset_metadata('KITTI-V2', '0005')
    for name, book, task in [('archive', old, u['parent']),
                             ('cold', new, read(OUT / 'units/C2/F25/sealed.json')['task'])]:
        dest = root / name
        dest.mkdir(parents=True, exist_ok=True)
        m, spent, stats, _ = primary.replay_case(u, 'F25', dest, journal=book)
        assert not spent and stats['actual_calls'] == len(book)
        np.testing.assert_array_equal(m, gaze.mask_from_seal(Path(task['folder']), meta))

    class ObservedNextFrame(Exception):
        pass

    early = [a for a in old if a['frame_id'] < frame]
    assert [slots(a) for a in early] == [slots(a) for a in new[:len(early)]]
    edited = [dict(a, probability=b['probability']) for a, b in zip(early, new[:len(early)], strict=True)]

    def read_next(answers):
        source = {slots(a): a for a in answers}

        def ask(_, reqs):
            if reqs[0]['frame_id'] == frame:
                raise ObservedNextFrame([slots(r) for r in reqs])
            return [dict(yes_probability=a['probability'], request_id=a['key'],
                         cache_hit=False, clip=dict(causal_frames=a['causal_frames']))
                    for a in (source[slots(r)] for r in reqs)]

        try:
            primary.replay_case(u, 'F25', root, teacher=SimpleNamespace(ask=ask))
        except ObservedNextFrame as answer:
            return answer.args[0]
        raise AssertionError('Expected a choice at the first divergent frame')

    oracle_old, oracle_edited = read_next(early), read_next(edited)
    assert oracle_old == [slots(a) for a in old if a['frame_id'] == frame]
    assert oracle_edited == [slots(a) for a in new if a['frame_id'] == frame]
    assert not guard
    write(primary.PUBLIC / (NAME + '_F25_divergence.json'), dict(
        pair='C2', video='0005', common_prefix_calls=k, first_divergent_frame=frame,
        prior_key_changes=changed_keys, prior_probability_changes=int(np.count_nonzero(deltas)),
        prior_max_abs_probability_delta=float(np.abs(deltas).max(initial=0)),
        original_next=oracle_old, single_prefix_edit_next=oracle_edited,
        seed_answers=[dict(request=slots(a), old=a['probability'], new=b['probability'],
                           identical_request_key=a['key'] == b['key'])
                      for a, b in zip(old[:k], new[:k], strict=True)],
        source_book_sha=u['book_sha'], cold_book_sha=sha(OUT / 'units/C2/F25/answers.json'),
        archive_journal_prediction_exact=True, cold_journal_prediction_exact=True,
        GT_open_attempts=0, new_teacher_calls=0,
    ))
    print('PASS exact replay under both ledgers and observed first-frame selection change', flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('launch','arm','report','divergence'))
    p.add_argument('direction', nargs='?')
    p.add_argument('method', nargs='?', choices=ARMS)
    options = p.parse_args()
    if options.action == 'arm':
        arm(options.direction, options.method)
    else:
        globals()[options.action]()
