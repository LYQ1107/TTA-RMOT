"""Audit physical measurements, shared archived draws, and consumed F25 answers."""
from collections import Counter, defaultdict
from pathlib import Path

from scripts import a800_face_causal_pareto as run
from scripts.a800_face_boundary_witness import teacher_files
from scripts.a800_face_identity_edge import PRIOR
from scripts.a800_face_measurement_tables import table

NAME = 'face_f25_ledger_provenance_20261202'
gaze, read, sha, write = run.gaze, run.read, run.sha, run.write


def by_frame(actions):
    frames = defaultdict(list)
    for a in actions:
        assert max(a['causal_frames']) <= a['frame_id']
        frames[a['frame_id']].append(a)
    return frames


def frozen_batch(directory, hashes, frame):
    name = str(frame) + '.json'
    f = directory / name
    assert sha(f) == hashes[name]
    x = read(f)
    assert x['frame'] == frame and len(x['answers']) == len(x['reqs'])
    return x


def historical_resolution(source, record, d, v, journal):
    baseline_dir = PRIOR / 'ORIGINAL' / d / v
    if not (baseline_dir / 'sealed.json').is_file():
        baseline_dir = source.parents[2] / 'PARENT' / d / v
    old_dir, old_hashes = teacher_files(baseline_dir)
    physical = record['fresh_files']
    scopes = Counter()
    first_change = None
    for frame, actions in by_frame(journal).items():
        old = frozen_batch(old_dir, old_hashes, frame)
        ids = ('target', 'video_id', 'query_id', 'query_text', 'track_id', 'frame_id', 'view')

        def address(x):
            return tuple(x[k] for k in ids)

        prior = {address(q): a for q, a in zip(old['reqs'], old['answers'], strict=True)}
        if f'{frame}.json' in physical:
            batch = frozen_batch(source / 'fresh' / 'batches', physical, frame)
            assert [address(x) for x in batch['reqs']] == [address(a) for a in actions]
            draws = batch['answers']
        else:
            assert [address(x) for x in old['reqs']] == [address(a) for a in actions]
            draws = [None] * len(actions)
        for action, draw in zip(actions, draws, strict=True):
            key = address(action)
            previous = prior.get(key)
            scopes['total'] += 1
            if previous is not None:
                assert previous['request_id'] == action['key']
                assert previous['yes_probability'] == action['probability']
            if draw is None:
                assert previous is not None
                scopes['borrowed_complete_batch'] += 1
                continue
            assert draw['request_id'] == action['key']
            scopes['has_measured_answer'] += 1
            if previous is not None:
                scopes['retained_common_draw'] += 1
                old_p, raw_p = action['probability'], draw['yes_probability']
                if old_p != raw_p:
                    scopes['different_measured_prob'] += 1
                    if (old_p > .5) != (raw_p > .5):
                        scopes['strict_yes_change'] += 1
                    if (old_p >= .5) != (raw_p >= .5):
                        scopes['weak_yes_change'] += 1
                    if first_change is None:
                        first_change = dict(frame=frame, request=key, key=action['key'], consumed=old_p,
                                            measured=raw_p, predecessor_batch_sha=old_hashes[f'{frame}.json'],
                                            measured_batch_sha=physical[f'{frame}.json'])
            else:
                assert action['probability'] == draw['yes_probability']
    assert scopes['retained_common_draw'] == record['cost'].get('common_fixed', 0)
    assert scopes['borrowed_complete_batch'] == record['cost'].get('borrowed_full_batch', 0)
    return scopes, first_change


def main():
    guard = gaze.generation_guard()
    source = run.OUT / 'before_GT.json'
    r = read(source)
    assert not r['GT_open_attempts'] and r['coverage']['F25']['calls'] == 14038
    plan = run.OUT / 'plan.json'
    assert sha(plan) == r['plan']
    outputs = defaultdict(Counter)
    units = []
    for u in read(plan)['units']:
        c = u['case']
        d, v = c['pair'], c['evaluated_video']
        book = Path(u['book'])
        assert sha(book) == u['book_sha']
        own = run.OUT / 'units' / 'F25' / d / v
        assert sha(own / 'sealed.json') == r['units'][str(own)]
        data = read(book)
        receipt = read(book.parent / 'sealed.json')
        if c['target'] == 'SportsMOT':
            assert receipt['cost']['calls'] == len(data)
            batch_path = book.parent / 'batches.json'
            assert sha(batch_path) == receipt['files']['batches.json']
            measurements = read(batch_path)
            assert [k for b in measurements for k in b['keys']] == [a['key'] for a in data]
            counts = Counter(total=len(data), has_measured_answer=len(data), fresh_video_stream=1)
            detail = None
        else:
            counts, detail = historical_resolution(book.parent, receipt, d, v, data)
        outputs[d].update(counts)
        units.append(dict(direction=d, video=v, book=str(book), book_sha=sha(book),
                          counts=counts, first_change=detail))
    summary = sum(outputs.values(), Counter())
    assert summary['total'] == 14038 and len(units) == 148 and not guard
    example = next(u for u in units if (u['direction'], u['video']) == ('C2', '0005'))
    assert example['first_change']['frame'] == 0
    assert example['first_change']['consumed'] == .4375 and example['first_change']['measured'] == .5
    historical = Path(example['book']).parent
    first = frozen_batch(historical / 'fresh' / 'batches', read(historical / 'sealed.json')['fresh_files'], 0)
    fresh = read(run.OUT.parent / 'face_causal_cold_20261202' / 'units/C2/F25/batches.json')[0]
    assert first['logits'] == fresh['logits']
    assert [a['request_id'] for a in first['answers']] == fresh['keys']
    keys = ('total', 'has_measured_answer', 'retained_common_draw', 'borrowed_complete_batch',
            'different_measured_prob', 'strict_yes_change', 'weak_yes_change')
    write(run.PUBLIC / (NAME + '.json'), dict(plan=sha(plan), source=sha(source), units=units,
          by_direction=outputs, total=summary, exact_C2_first_batch_logits=first['logits'],
          new_Qwen_calls=0, GT_open_attempts=0))
    (run.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# F25 已封存输出用了哪些教师答复',
        '148 个方向–视频、14,038 条有效问答。按原收据核对当前读出实际消费的软答、'
        '前序同地址抽样以及每次独立实测。SportsMOT 完整直接消费当期结果。'
        'Dance 和 KITTI 的历史成对控制借用相同刺激的前序抽样，'
        '需要给出独立冷启动与同抽样对照的不同口径。',
        table(['方向','实际消费','有同轮实测记录','共享抽样覆盖','整批借用','原值与实测不同',
               '严格大于 .5 改判','大于等于 .5 改判'],
              [[d, *(z[k] for k in keys)] for d, z in sorted(outputs.items())]
              + [['合计', *(summary[k] for k in keys)]]),
        'C2/0005 的第一个原始 BF16 输出两次均为相同的 Yes/No logits [28.375, 28.375]。'
        '历史成对控制随后换回同地址的前序抽样 .4375，现行独立冷启动消费实测 .5。'
        '因此在该样本上已经定位到抽样对照规则，而无需假定 GPU 算子产生了两套 logits。'
        '共同随机抽样用于历史配对归因，逐帧独立试验用其自己的真实答复。',
        '本表核对既有收据，未生成新跟踪预测。两种口径的精度要分别保留。'
        '有实测记录表示可核对该轮返回，不表示所有共同问题都用这轮记录用于适配。',
        '[逐视频机器表](face_f25_ledger_provenance_20261202.json) · '
        '[冷启动复现](face_causal_cold_20261202.md)',
    ))+'\n')
    print(dict(summary), flush=True)


if __name__ == '__main__':
    main()
