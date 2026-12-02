"""Attribute fixed-candidate errors on the sealed five-budget FACE curve."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv

import numpy as np

from scripts import a800_face_causal_pareto as run
from scripts.a800_face_current_capacity import counts
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_proxy_risk import truth

NAME = 'face_causal_budget_error_20261202'
read, sha, write = run.read, run.sha, run.write
FIELDS = ('calls', 'address_hits', 'repeated_calls', 'gt_rows', 'matched', 'unavailable',
          'paid_no', 'free_count', 'free_sort', 'insufficient_frame', 'insufficient_sequence',
          'false_positive', 'paid_yes', 'free_excess', 'empty_pred_rows')


def paid_coverage(actions, query, observations, labels):
    tracks = defaultdict(list)
    addresses = {}
    for col, (frame, track) in enumerate(observations):
        tracks[track].append(col)
        addresses[frame, track] = col
    first = {}
    hits = 0
    for answer in actions:
        frame, track = answer['frame_id'], answer['track_id']
        q = query[answer['query_id']]
        assert max(answer['causal_frames']) <= frame
        key = q, track
        first[key] = min(first.get(key, frame), frame)
        hits += int(labels[q, addresses[frame, track]])
    cover = np.zeros_like(labels)
    for (q, track), frame in first.items():
        cols = np.asarray(tracks[track])
        cover[q, cols] = observations[cols, 0] >= frame
    return cover, hits, len(actions) - len(first)


def gt_totals(dest):
    official = read(dest / 'official_completion.json')
    detailed = dest / 'results/pedestrian_detailed.csv'
    assert official['status'] == 'PASS'
    assert official['prediction_seal_sha256'] == sha(dest / 'predictions_seal.json')
    assert official['detailed_sha256'] == sha(detailed)
    with detailed.open() as handle:
        return {row['seq'].split('+', 1)[1]:
                round(float(row['HOTA_TP___50']) + float(row['HOTA_FN___50']))
                for row in csv.DictReader(handle) if row['seq'] != 'COMBINED'}


def unit(job):
    case, inputs = job
    d, t, v = case['pair'], case['target'], case['evaluated_video']
    md = run.gaze.subset_metadata(t, v)
    observations = np.asarray(md['videos'][v]['observations'])
    ids = [e['expression_id'] for e in md['episodes']]
    query = {q: i for i, q in enumerate(ids)}
    labels = truth(md, t, v)
    all_stats = {}
    official_totals = None
    for tag, (task, book, expected_calls) in inputs.items():
        dest = Path(task['folder'])
        totals = gt_totals(dest)
        assert set(totals) == set(ids)
        if official_totals is None:
            official_totals = totals
        assert official_totals == totals
        actions = read(book)
        assert len(actions) == expected_calls
        cover, hits, repeats = paid_coverage(actions, query, observations, labels)
        mask = run.gaze.mask_from_seal(dest, md)
        stat = counts(np.array([totals[q] for q in ids]), labels, mask, cover, observations)
        all_stats[tag] = dict(stat, calls=len(actions), address_hits=hits, repeated_calls=repeats)
    assert len({(r['gt_rows'], r['available'], r['unavailable']) for r in all_stats.values()}) == 1
    return d, v, all_stats


def sealed_jobs(source):
    official = read(run.OUT / 'official.json')
    digest = sha(source)
    seal = read(source)
    assert not seal['GT_open_attempts'] and len(seal['units']) == len(seal['tasks']) == 740
    assert official['seal'] == digest
    assert official['official']['status'] == 'PASS_FAST_BATCH_OFFICIAL_EVALUATION'
    plan = read(run.OUT / 'plan.json')
    assert len(plan['units']) == 148 and not plan['GT_open_attempts']
    jobs = []
    for u in plan['units']:
        case = u['case']
        d, v = case['pair'], case['evaluated_video']
        inputs = {}
        for tag in run.TAGS:
            root = run.OUT / 'units' / tag / d / v
            receipt = root / 'sealed.json'
            assert seal['units'][str(root)] == sha(receipt)
            row = read(receipt)
            assert row['input'] == u['parent_sha'] and not row['GT_open_attempts']
            book = Path(u['book']) if tag == 'F25' else root / 'actions.json'
            assert sha(book) == row['book']
            inputs[tag] = (row['task'], book, row['calls'])
        jobs.append((case, inputs))
    return jobs


def main():
    source = run.OUT / 'before_GT.json'
    jobs = sealed_jobs(source)
    with ProcessPoolExecutor(10) as pool:
        units = list(pool.map(unit, jobs))
    totals = {tag: defaultdict(Counter) for tag in run.TAGS}
    for d, _, tags in units:
        for tag, stat in tags.items():
            totals[tag][d].update(stat)
    macro = {tag: sum(totals[tag].values(), Counter()) for tag in run.TAGS}
    formal = read(run.PUBLIC / (run.NAME + '.json'))
    assert all(s['queries'] == 3506 and s['calls'] == formal['coverage'][tag]['calls']
               for tag, s in macro.items())
    deltas = {tag: {d: {f: r[f]-totals['F25'][d][f] for f in FIELDS}
                    for d, r in pairs.items()} for tag, pairs in totals.items()}
    write(run.PUBLIC / (NAME + '.json'), dict(
        mode='POST_SEAL_ORACLE_DIAGNOSTIC', source=sha(source), units=len(units),
        queries=3506, teacher_calls=0, gpu_calls=0, totals=totals,
        all_directions=macro, versus_f25=deltas,
    ))
    rows = [[tag, *(f'{s[f]:,}' for f in FIELDS)] for tag, s in macro.items()]
    labels = ['预算', '问答', '命中真地址', '重复问', 'GT 行', '已匹配', '候选缺失',
              '已问仍漏', '未问且人数不足', '未问且可换回', '人数不足且帧为空', '人数不足且整句为空',
              '未匹配预测', '已问误选', '未问多选', '空句预测行']
    fields = ('address_hits', 'matched', 'paid_no', 'free_count', 'free_sort', 'false_positive',
              'empty_pred_rows')
    change_rows = [[tag, d, *(f'{r[f]:+,}' for f in fields)]
                   for tag, pairs in deltas.items() if tag != 'F25' for d, r in sorted(pairs.items())]
    f10, f25 = macro['F10'], macro['F25']
    count_share = f25['free_count'] / (f25['free_count'] + f25['free_sort'])
    (run.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# 逐帧五档预算的候选误差归因',
        '【ORACLE，仅诊断】148 个方向–视频、3,506 条表达。五档生成和官评均已经完成。'
        '每个方向分别统计，同一目标域的真值行会计入两个方向。'
        '以下是固定 IoU 0.5 匹配集合上的计数，不能替代 TrackEval 重配后的 TP 或 HOTA。',
        f"从 25% 降到 10%，已匹配少 {f25['matched']-f10['matched']:,} 行。"
        f"未问轨迹中，名单人数不足多 {f10['free_count']-f25['free_count']:,} 行，"
        f"同人数可换回的遗漏多 {f10['free_sort']-f25['free_sort']:,} 行。"
        f"25% 档仍有 {count_share:.1%} 的未问真候选遗漏受人数限制，"
        f"另有 {f25['unavailable']:,} 个官方真值行在固定候选库中缺失。"
        '后续同预算检验应区分增加有效名单名额和在相同名额里换人。',
        table(labels, rows),
        '## 相对 25% 的计数变化',
        table(['预算', '方向', '命中真地址', '已匹配', '已问仍漏', '未问且人数不足',
               '未问且可换回', '未匹配预测', '空句预测行'], change_rows),
        '“真地址”表示该帧被问候选在固定匹配中为真，和 Yes/No 的正确率无关。'
        '从首次回答帧起，对应的句子与预测 ID 被计为已问。两档的问答地址随策略变化，'
        '分组计数也会随之变化，差值不代表受控的单因素效应。新增教师及 GPU 调用均为 0。',
        '[登记](face_causal_budget_error_20261202_PROTOCOL.md) · '
        '[逐方向机器数据](face_causal_budget_error_20261202.json) · '
        '[五档官方报告](face_causal_pareto_20261202_REPORT.md)',
    )) + '\n')
    print({tag: {f: vals[f] for f in FIELDS} for tag, vals in macro.items()}, flush=True)


if __name__ == '__main__':
    main()
