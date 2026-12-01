"""Measure full KITTI tracking under equal-token first-observation substitutions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.a800_face_disagreement_gaze import typed_output
from scripts.a800_face_first_identity_fresh import ARMS, OUT as FRESH
from scripts.a800_face_kitti_type_transfer import (
    EDGE, INPUT, KEYS, TARGET, LockedType, Reader, address, official_part,
    student_features, subset_metadata, typed_candidates, verify_predictions,
)
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, seal_mask,
)
from scripts.a800_face_generic_reassign import stream

NAME = 'face_first_identity_tracking_20261202'
OUT = FRESH.parent / NAME
DIRECTIONS = ('C2', 'C5')


def journals(old, schedule, measurements):
    plans = {entry['frame']: entry for entry in schedule}
    answers = {entry['frame']: entry['tracks'] for entry in measurements}
    assert len(plans) == len(schedule) == len(answers) and plans.keys() == answers.keys()
    batches = defaultdict(list)
    for item in old:
        batches[item['frame_id']].append(item)
    result = {arm: [] for arm in ARMS}
    counts = Counter(scheduled=len(plans), collisions=0, physical_tokens=0, used=0)
    changed = dict.fromkeys(ARMS, 0)
    for frame, batch in sorted(batches.items()):
        replacements = {}
        if frame in plans:
            plan = plans[frame]
            original = dict(plan['req'], track_id=plan['chosen']['ORIGINAL'])
            slot, = [i for i, item in enumerate(batch) if address(item) == address(original)]
            identities = {address(a) for i, a in enumerate(batch) if i != slot}
            candidates = {arm: dict(original, track_id=plan['chosen'][arm]) for arm in ARMS}
            evidence = {arm: answers[frame][str(req['track_id'])] for arm, req in candidates.items()}
            tokens, = set(a['visual_tokens'] for a in evidence.values())
            if any(address(req) in identities for req in candidates.values()):
                counts['collisions'] += 1
            else:
                counts.update(used=1, physical_tokens=tokens)
                for arm, a in evidence.items():
                    assert not a['cache_hit'] and max(a['clip']['causal_frames']) <= frame
                    changed[arm] += candidates[arm]['track_id'] != original['track_id']
                    replacements[arm] = dict(candidates[arm], probability=a['yes_probability'],
                                             key=a['request_id'], cache_hit=True,
                                             causal_frames=a['clip']['causal_frames'])
        for arm in ARMS:
            result[arm].extend([replacements[arm] if arm in replacements and i == slot else item
                                for i, item in enumerate(batch)])
    assert counts['collisions'] + counts['used'] == counts['scheduled']
    assert all(len(log) == len(old) for log in result.values())
    return result, dict(counts), changed


def contract():
    base = dict(zip(KEYS, (TARGET, 'v', 'q', 'text', 1, 2, 'CROP'), strict=True))
    old = [dict(base, probability=.3), dict(base, track_id=9, probability=.1)]
    anchor = dict(frame=1, req={k: v for k, v in base.items() if k != 'track_id'},
                  chosen=dict(ORIGINAL=2, RANDOM=9, PREFIX=5))
    answers = dict(frame=1, tracks={str(k): dict(visual_tokens=12, yes_probability=.8,
                   request_id=str(k), cache_hit=False, clip=dict(causal_frames=[1])) for k in (2, 5, 9)})
    log, stats, changed = journals(old, [anchor], [answers])
    assert all(v == old for v in log.values()) and stats['collisions'] == 1
    log, stats, changed = journals(old[:1], [anchor], [answers])
    assert changed == dict(ORIGINAL=0, RANDOM=1, PREFIX=1) and stats['physical_tokens'] == 12
    assert [log[arm][0]['track_id'] for arm in ARMS] == [2, 9, 5]


def unit(case):
    guard = generation_guard()
    start = perf_counter()
    direction, video = case['pair'], case['evaluated_video']
    dest = OUT / direction / video
    stamp = dest / 'sealed.json'
    if stamp.exists():
        sealed = read(stamp)
        assert not sealed['gt'] and all(file_sha(dest / p) == h for p, h in sealed['journals'].items())
        for task in sealed['tasks']:
            folder = Path(task['folder'])
            assert file_sha(folder / 'predictions_seal.json') == sealed['predictions'][task['method']]
            verify_predictions(folder)
        return str(dest), file_sha(stamp), sealed['tasks']

    dest.mkdir(parents=True, exist_ok=True)
    book = FRESH / 'live' / direction / video
    plan = FRESH / 'schedule' / direction / (video + '.json')
    seal = book / 'sealed.json'
    source = read(FRESH / 'before_GT.json')
    assert not source['gt'] and source['units'][str(book)] == file_sha(seal)
    assert source['registry'] == file_sha(FRESH / 'registered.json')
    assert read(FRESH / 'registered.json')['units'][str(plan)] == file_sha(plan)
    sealed = read(seal)
    assert not sealed['gt'] and sealed['plan'] == file_sha(plan)
    assert sealed['output'] == file_sha(book / 'answers.json')
    history = EDGE / 'RSI' / direction / video
    old = history / 'actions.json'
    assert read(EDGE / 'full_before_eval.json')['units'][str(history)] == file_sha(history / 'sealed.json')
    assert not read(history / 'sealed.json')['GT_open_attempts']
    assert read(history / 'sealed.json')['files'][old.name] == file_sha(old) == read(plan)['past']
    records = read(old)
    assert all(max(row['causal_frames']) <= row['frame_id'] for row in records)
    logs, counts, changed = journals(records, read(plan)['schedule'], read(book / 'answers.json'))

    feature_seal = INPUT / 'student' / direction / TARGET / video / 'sealed.json'
    assert feature_seal.is_file()
    student_features(case)
    md = subset_metadata(TARGET, video)
    bank = md['videos'][video]
    obs = np.asarray(bank['observations'])
    ids = [x['expression_id'] for x in md['episodes']]
    texts = [x['query_text'] for x in read(Path(case['temporal_queries']))['queries']]
    types, _ = typed_candidates(bank)
    with Image.open(Path(bank['image_root']) / f'{obs[0,0]:06d}.png') as first:
        bank['width'] = first.width
    checked_through = int((obs[:, 0].min() + obs[:, 0].max()) // 2)
    tasks, books, predictions, timings = [], {}, {}, {}
    for arm, log in logs.items():
        def decode(cut=None):
            agents = []

            def make(*args):
                agent = LockedType(*args, reader=Reader(case), dest=dest, video=video,
                                   ids=ids, answers=log, drop=set())
                agents.append(agent)
                return agent

            values = {}
            _, _, stats = stream(case, None, dest, journal=log, cutoff=cut, ranker_class=make,
                                 feature_root=INPUT / 'student' / direction, external_budget=False,
                                 extra_readouts=values)
            assert stats['actual_calls'] == sum(cut is None or a['frame_id'] <= cut for a in log)
            return typed_output(case, md, obs, types, texts, agents[-1], values['LEARNED'], cut)

        before = perf_counter()
        pred = decode()
        timings[arm] = perf_counter() - before
        np.testing.assert_array_equal(pred[:, obs[:, 0] <= checked_through], decode(checked_through))
        assert not guard
        folder = dest / arm
        seal_mask(folder, md, pred.ravel(), target=TARGET, model=PAIRS[direction][0],
                  method=arm, GT_open_attempts=len(guard))
        verify_predictions(folder)
        predictions[arm] = file_sha(folder / 'predictions_seal.json')
        tasks.append(dict(pair=direction, video=video, method=arm, folder=str(folder)))
        path = dest / (arm + '_answers.json')
        atomic_json(path, log)
        books[path.name] = file_sha(path)
    assert not guard
    atomic_json(stamp, dict(tasks=tasks, journals=books, predictions=predictions, gt=0,
                             logical=len(records), counts=counts, changed=changed, seconds=perf_counter()-start,
                             decode_seconds=timings, prefix_through=checked_through, inputs=[file_sha(p) for p in (seal, plan, old)]))
    print(direction, video, counts, round(perf_counter()-start, 2), flush=True)
    return str(dest), file_sha(stamp), tasks


def generate():
    start = perf_counter()
    contract()
    guard = generation_guard()
    work = [c for c in cohort('full') if c['pair'] in DIRECTIONS]
    assert len(work) == 8
    with ProcessPoolExecutor(8) as workers:
        units = list(workers.map(unit, work))
    assert not guard
    atomic_json(OUT / 'before_GT.json', dict(gt=0, units={p: h for p, h, _ in units},
                tasks=[t for _, _, tasks in units for t in tasks], generation_seconds=perf_counter()-start))


def result(tasks):
    out = metrics(tasks)
    tp, fp, fn = np.zeros((3, 19))
    count = 0
    for task in tasks:
        folder = Path(task['folder'])
        with (folder / 'results' / 'pedestrian_detailed.csv').open() as f:
            for row in csv.DictReader(f):
                if row['seq'] != 'COMBINED':
                    tp += [float(row[f'HOTA_TP___{k}']) for k in range(5, 100, 5)]
                    fp += [float(row[f'HOTA_FP___{k}']) for k in range(5, 100, 5)]
                    fn += [float(row[f'HOTA_FN___{k}']) for k in range(5, 100, 5)]
        count += verify_predictions(folder)['prediction_rows']
    return dict(out, DetRe=float(100 * np.mean(tp / np.maximum(tp+fn, 1))), rows=count,
                TP50=int(tp[9]), FP50=int(fp[9]), FN50=int(fn[9]))


def report():
    pin = OUT / 'before_GT.json'
    master = read(pin)
    official = read(OUT / 'official.json')
    assert not master['gt'] and official['seal'] == file_sha(pin)
    assert all(file_sha(Path(path) / 'sealed.json') == h for path, h in master['units'].items())
    data, summary_rows, cost_rows, per_video = {}, [], [], []
    columns = ('HOTA', 'DetA', 'DetRe', 'AssA', 'IDF1', 'IDSW', 'rows', 'TP50', 'FP50', 'FN50')
    for direction in DIRECTIONS:
        units = [read(Path(path) / 'sealed.json') for path in master['units'] if Path(path).parent.name == direction]
        counters = Counter()
        for u in units:
            counters.update(u['counts'])
        scores = {}
        for arm in ARMS:
            tasks = [t for t in master['tasks'] if t['pair'] == direction and t['method'] == arm]
            assert len(tasks) == 4
            scores[arm] = result(tasks)
            summary_rows.append([direction, arm, *[scores[arm][k] for k in columns]])
            cost_rows.append([direction, arm, counters['scheduled'], counters['collisions'], counters['used'],
                              sum(u['changed'][arm] for u in units), sum(u['logical'] for u in units),
                              counters['physical_tokens'], sum(u['decode_seconds'][arm] for u in units)])
            for task in tasks:
                video = result([task])
                per_video.append([direction, task['video'], arm, *[video[k] for k in columns]])
        data[direction] = scores
    passed = all(scores['PREFIX']['HOTA'] > max(scores['ORIGINAL']['HOTA'], scores['RANDOM']['HOTA'])
                 and scores['PREFIX']['DetRe'] >= scores['ORIGINAL']['DetRe'] for scores in data.values())
    atomic_json(PUBLIC / (NAME + '.json'), dict(metrics=data, passed=passed, by_video=per_video,
              metric_names=columns, cost=cost_rows, receipt=str(pin), seal=file_sha(pin), GT_open_attempts=0,
              generation_seconds=master['generation_seconds'], official=official['official']))
    comparisons = []
    for direction, arms in data.items():
        original, history = arms['ORIGINAL'], arms['PREFIX']
        h, recall = (history[k] - original[k] for k in ('HOTA', 'DetRe'))
        tp, fp = (history[k] - original[k] for k in ('TP50', 'FP50'))
        comparisons.append(f'{direction} 的 PREFIX 相对 ORIGINAL 为 {h:+.4f} HOTA、{recall:+.4f} DetRe，'
                           f'TP50 变化 {tp:+,}、FP50 变化 {fp:+,}。')
    paragraphs = ['# KITTI 首问身份回放的完整跟踪结果', ' '.join(comparisons),
        f'原时钟条件回放的晋级门槛{"通过" if passed else "未通过"}。C2、C5 各覆盖完整四个 KITTI 开发视频。'
        '全部预测封存后执行官方 TrackEval，HOTA 与另一条 TP 加权聚合路径一致。固定时钟可继承旧回答带来的调度影响。'
        '本轮回放没有新增教师前向或 GPU 算时。',
        table(['方向', '臂', *columns], summary_rows),
        table(['方向', '臂', '登记槽', '共同跳过', '实测回复替代槽', '实际换人槽', '全流逻辑问数', '替代槽实际视觉 token', 'CPU 解码累计秒'], cost_rows),
        table(['方向', '视频', '臂', *columns], per_video),
        'TP50、FP50、FN50 是官方 HOTA 在 0.5 匹配阈值下的计数。替代槽使用新探针真实等费回答。'
        '调用数包含未修改的原流共享问答。四段开发录像只给点估计。各臂的前半段预测逐候选通过截断流复算。'
        '此次回放不改变六方向正式结果。',
        '[预登记](face_first_identity_tracking_protocol_20261202.md) · [机器表](face_first_identity_tracking_20261202.json)']
    (PUBLIC / (NAME + '.md')).write_text('\n\n'.join(paragraphs) + '\n')
    print(summary_rows, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'generate', 'official', 'report'))
    phase = parser.parse_args().phase
    if phase == 'official':
        official_part(OUT / 'before_GT.json', OUT / 'official.json')
    else:
        globals()[phase]()
