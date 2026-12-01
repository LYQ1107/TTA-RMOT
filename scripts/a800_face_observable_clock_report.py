"""Aggregate the sealed fixed-clock counterfactuals using official TrackEval."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from scripts.a800_face_observable_clock import MODES, OUT, PAIRS, TRACK_NOW, atomic_json, file_sha, read
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stream25_report import hota

NAME = 'face_observable_clock_20261201'
DELTA = (('MATCH_FREE','MATCH_NOW'), ('PAID_NOW','PAID_REAL'), ('RANK_DISAGREE','UNIFORM'),
         ('RANK_DISAGREE','PAID_NOW'), ('MATCH_NOW','PAID_NOW'))


def official(tasks):
    """Read only checked vendor sufficient statistics, including the offline arms."""
    stats = np.zeros((2, 19))
    for task in tasks:
        path = Path(task['folder'])
        detail = path/'results/pedestrian_detailed.csv'
        assert file_sha(detail) == read(path/'official_completion.json')['detailed_sha256']
        with detail.open() as src:
            for row in csv.DictReader(src):
                if row['seq'] == 'COMBINED':
                    continue
                assoc, tp, fp, fn = [[float(row[f'{k}___{a}']) for a in range(5,100,5)]
                                     for k in ('AssA','HOTA_TP','HOTA_FP','HOTA_FN')]
                tp = np.array(tp)
                stats[0] += tp*assoc
                stats[1] += tp+fp+fn
    return stats


def bootstrap(tasks, pair):
    if PAIRS[pair][1] == 'KITTI-V2':
        return {}
    cluster = defaultdict(lambda: defaultdict(list))
    for task in tasks:
        key = task['video'].rsplit('_c',1)[0]
        cluster[task['method']][key].append(task)
    groups = sorted(cluster[MODES[0]])
    draws = np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
    values = {}
    for mode in MODES:
        sufficient = np.array([official(cluster[mode][g]) for g in groups])
        values[mode] = hota(sufficient[draws].sum(1))
    return {f'{a}-{b}': np.percentile(values[a]-values[b], [2.5,97.5]).tolist() for a,b in DELTA}


def gap_decomposition(scores):
    index = OUT/'whole_track.json'
    evaluations = OUT/'whole_track_official.json'
    if not evaluations.is_file():
        return None, []
    task_list, receipt = read(index), read(evaluations)
    assert task_list['source'] == file_sha(OUT/'oracle_seal.json')
    assert receipt['source'] == file_sha(index)
    previous = read(PUBLIC/'face_fixed_clock_matching_20261201.json')
    stats = {}
    rows = []
    for pair in PAIRS:
        this = [t for t in task_list['tasks'] if t['pair'] == pair]
        cost = Counter()
        for t in this:
            path = Path(t['folder'])
            assert task_list['units'][str(path)] == file_sha(path/'sealed.json')
            assert receipt['units'][str(path)] == file_sha(path/'official_completion.json')
            r = read(path/'sealed.json')
            assert r['prediction'] == file_sha(path/'predictions_seal.json')
            cost.update({k:r[k] for k in ('active','paid','gain','free_gain')})
        whole = full_metrics(this)
        whole['vendor_error'] = abs(aggregates(this)-whole['HOTA'])
        assert whole['vendor_error'] < 1e-10
        modes = scores[pair]['metrics']
        previous_score = previous['directions'][pair]['metrics']['HOTA']
        rows.append([pair, modes['MATCH_FREE']['HOTA'], modes['MATCH_NOW']['HOTA'],
                     previous_score, whole['HOTA'], whole['HOTA']-modes['MATCH_NOW']['HOTA'],
                     previous_score-whole['HOTA']])
        stats[pair] = dict(metrics=whole, cost=cost)
    rows.append(['等权宏平均',*np.mean([r[1:] for r in rows],axis=0).tolist()])
    return dict(scores=stats, mean=rows[-1], source=file_sha(evaluations)), rows


def main():
    plan = OUT/'before_oracle.json'
    oracle = OUT/'oracle_seal.json'
    evaluated = OUT/'official.json'
    valid, post, evaluated_json = read(plan), read(oracle), read(evaluated)
    assert valid['gt'] == 0 and len(valid['units']) == 148 and valid['queries'] == 3506
    assert valid['budget'] == 14038 and post['source'] == file_sha(plan)
    assert evaluated_json['source'] == file_sha(oracle)
    history = read(PUBLIC/'face_track_allocation_20261201.json')['directions']
    by = defaultdict(lambda: defaultdict(list))
    missed = defaultdict(Counter)
    clocks = defaultdict(Counter)
    unit_detail = {}
    for t in post['tasks']:
        path = Path(t['folder'])
        assert evaluated_json['units'][str(path)] == file_sha(path/'official_completion.json')
        by[t['pair']][t['method']].append(t)
    for name, sha in post['units'].items():
        path = Path(name)
        assert file_sha(path/'sealed.json') == sha
        record = read(path/'sealed.json')
        assert file_sha(path/'assignments.json') == record['assignment_sha']
        d = path.parent.name
        missed[d].update(record['missed'])
        clocks[d].update(units=1,queries=record['sequences'],
                         seconds=record['seconds'],slots=record['stats']['PAID_REAL']['paid'])
        unit_detail[d+'/'+path.name] = record['stats']
    assert sum(x['slots'] for x in clocks.values()) == valid['budget']
    scores = {}
    for d in PAIRS:
        tasks = by[d]
        assert set(tasks) == set(MODES)
        rows = {}
        for mode in MODES:
            metrics = full_metrics(tasks[mode])
            replicate = float(hota(official(tasks[mode])))
            vendor = aggregates(tasks[mode])
            metrics.update(recompute_error=abs(replicate-metrics['HOTA']),
                           vendor_error=abs(vendor-metrics['HOTA']))
            assert max(metrics['recompute_error'],metrics['vendor_error']) < 1e-10
            rows[mode] = metrics
        scores[d] = dict(metrics=rows, times=clocks[d], missed=missed[d],
                         interval=bootstrap([x for y in tasks.values() for x in y],d),
                         old={name:history[d]['metrics'][name]['HOTA'] for name in ('PARENT','LAST')},
                         full_single=history[d]['full'])
    title = []
    statistics, causes, changes = [], [], []
    for d in PAIRS:
        y = scores[d]
        x = {m:a['HOTA'] for m,a in y['metrics'].items()}
        title.append([d,y['times']['units'],y['times']['slots'],y['old']['PARENT'],y['old']['LAST'],*[x[m] for m in MODES],
                      y['full_single']])
        for a,b in DELTA:
            diff = x[a]-x[b]
            changes.append([d,f'{a} − {b}',diff,ci(y['interval'].get(f'{a}-{b}'))])
        m = y['missed']
        a,b,c = (m[k] for k in ('missed_before_slot','missed_possible_but_unpurchased','missed_after_address_purchased'))
        assert a+b+c == m['base_missed']
        causes.append([d,m['base_missed'],a,b,c,m['first_no'],m['first_no_then_yes'],
                       m['first_no_then_yes']/max(m['first_no'],1)])
        for mode in MODES:
            s = Counter()
            for k,v in unit_detail.items():
                if k.startswith(d+'/'):
                    s.update(v[mode])
            m = y['metrics'][mode]
            statistics.append([d,mode,*[m[k] for k in ('DetA','AssA','IDF1','IDSW')],
                               *[s[k] for k in ('active','first','covered','recovered','lost','added_fp','removed_fp','gain')]])
    means = np.mean([x[3:] for x in title],axis=0).tolist()
    macro = dict(zip(('PARENT','LAST',*MODES,'FULL_SINGLE'),means,strict=True))
    improvement = {d: s['metrics']['RANK_DISAGREE']['HOTA']-s['metrics']['PAID_NOW']['HOTA'] for d,s in scores.items()}
    passed = (sum(x>0 for x in improvement.values())>=3 and macro['RANK_DISAGREE']-macro['PAID_NOW']>=.5
              and any(improvement[d]>0 for d in ('C3','C4')) and macro['RANK_DISAGREE']>macro['UNIFORM'])
    wall = dict(oracle_build=oracle.stat().st_mtime-plan.stat().st_mtime,
                official_evaluation=evaluated.stat().st_mtime-oracle.stat().st_mtime)
    gap, gap_rows = gap_decomposition(scores)
    lines = [
        '# 固定原注视时刻，在可见位置读到正确回答能修复多少',
        f'共 {sum(s["units"] for s in clocks.values())} 个方向–视频、{valid["queries"]:,} 个表达；每臂最多 {valid["budget"]:,} 个同帧名额。'
        f'允许未来决定常数的 MATCH_FREE 为 {macro["MATCH_FREE"]:.3f} HOTA，限于当前真值的 MATCH_NOW 为 {macro["MATCH_NOW"]:.3f}。'
        f'真实教师同段保持为 {macro["PAID_REAL"]:.3f}，原位置完美当前教师为 {macro["PAID_NOW"]:.3f}。',
        f'固定地址、完美当前回答的 RANK_DISAGREE 为 {macro["RANK_DISAGREE"]:.3f}，'
        f'较原地址 {macro["RANK_DISAGREE"]-macro["PAID_NOW"]:+.3f}，较同费均匀 {macro["RANK_DISAGREE"]-macro["UNIFORM"]:+.3f}。'
        f'新选址的真实复测门槛{"通过" if passed else "未通过"}。',
        table(['方向','单元','名额','底表','原跨间隔刷新','原问答同段刷新','原地址当前真值','未来常数匹配','当前真值匹配',
               '均匀加当前真值','排序分歧加当前真值','满费单框'],title+[['等权宏平均',148,14038,*means]]),
        '除底表、原跨间隔刷新和原问答同段刷新外，所有分数均使用离线真值。'
        '两种最大权匹配优化成员错误。表中 HOTA 为这两个构造的官方实评值。',
        '## 原底表的漏检覆盖',
        table(['方向','底表 GT 漏选','本段还未见付费时刻','见过可付费时刻但未问这个对','已问这个对','初问 No 的对','初问 No 后出现 Yes','比例'],causes),
        '## 逐方向指标和改动',
        table(['方向','臂','DetA','AssA','IDF1','IDSW','写入名额','首次覆盖对','覆盖候选行','新增匹配','丢失匹配','新增误选','删除误选','净减成员错误'],statistics),
        '## 配对差异',
        table(['方向','比较','HOTA 差','视频聚类 95% CI'],changes),
        '生成阶段在半段重放逐校核选址和预算，GT 打开 0、GPU 和新教师调用 0。'
        f'顺序执行期间，选址封存到离线预测封存相隔 {wall["oracle_build"]:.1f} 秒，'
        f'离线预测封存到全部官方评测回执相隔 {wall["official_evaluation"]:.1f} 秒。'
        'Sports 按原视频、Dance 按视频聚类，2,000 次与 seed 0。KITTI 报点估计。'
        '已冻结的旧观察者使用旧问答流，替代地址不会改变旧流的后续反馈；这个条件实验检验地址信号。'
        '官方 19 阈值 TP 加权复算与官方 combine_sequences 比较见机器记录。'
        '[预注册](face_observable_clock_protocol_20261201.md) · [全部数值和哈希](face_observable_clock_20261201.json)',
    ]
    if gap_rows:
        lines.extend([
            '## 事后归因，记忆是否跨断帧有效',
            table(['方向','连续段未来答','连续段当前答','整 ID 未来答','整 ID 当前答','当前答案跨断帧收益','整 ID 内使用未来值的差'],gap_rows),
            '2×2 比较沿用相同固定付费时钟。整 ID 设定可跨空档保留证据，每个表达与物理 ID 组合最多购买一次。连续段设定在空档后清除证据且重置购买限制。表中全部四列使用离线 GT 优化选址。'
            '两个整 ID 对照匹配相同的成员错误目标，结果仍以完整 TrackEval 计量。'
        ])
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    atomic_json(PUBLIC/(NAME+'.json'),dict(scores=scores,macro=macro,passed=passed,pairs=improvement,
                   gt_generation=0,new_teacher=0,wall=wall,gap_decomposition=gap,official=file_sha(evaluated),source=file_sha(plan),unit_count=len(unit_detail)))
    print(macro, passed,flush=True)


if __name__ == '__main__':
    main()
