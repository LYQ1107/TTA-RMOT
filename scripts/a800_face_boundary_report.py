"""Evaluate the two sealed, equal-cost streams and which unasked identities benefited."""
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.a800_face_boundary_witness import ARMS, MODES, OUT, PAIRS, sample, study, verify
from scripts.a800_face_count_witness import PUBLIC, atomic_json, file_sha, read
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_shared_scene_report import CONTROLS, KD, KD100, metrics, task


def evidence(folder, target, video):
    seal = verify(folder)
    truth = Truth(target, video)
    result = Counter({k: seal[k] for k in (
        'calls','wall','fit','replaced','supports','witnessed','informative','admits','episodes')})
    result.update(seal['cost'])
    if seal['borrowed']:
        result['journal_replay'] = seal['calls']
    routes = read(folder/'routes.json')
    result['replaced_globally_new'] = sum(r['replaced'] and r['new_global'] for r in routes)
    for trial in read(folder/'validations.json'):
        gt = truth.matches(trial['q'], trial['frame'])
        gain = sum(int(r['new'] == (r['track'] in gt)) - int(r['old'] == (r['track'] in gt))
                   for r in trial['other'])
        result['unasked_always'] += gain
        result['unasked_validated'] += gain * int(trial['admit'])
        product = gain * trial['gain']
        result['testable_signs'] += int(product != 0)
        result['correct_signs'] += int(product > 0)
    assert result['journal_replay'] + result['borrowed_full_batch'] + result['restored'] + result['new_physical'] == result['calls']
    return result


def main():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    import time
    start = time.perf_counter()
    master = read(OUT/'before_eval.json')
    assert (len(master['units']), len(master['tasks'])) == (32, 128)
    for path, sha in master['units'].items():
        folder = Path(path)
        assert file_sha(folder/'sealed.json') == sha
        verify(folder)
    jobs = evaluate_many(master['tasks'], max_workers=10)
    atomic_json(OUT/'official_eval.json', jobs)
    counts = {}
    for c in study():
        p, v = c['pair'], c['evaluated_video']
        for arm in ARMS:
            counts[arm+'/'+p+'/'+v] = evidence(OUT/arm/p/v, c['target'], v)
    results = {}
    outcome = []
    contrast = []
    evidence_rows = []
    cost_rows = []
    for scope, data, pairs in [('先导',sample(),PAIRS), ('KITTI全部',study(),('C2','C5'))]:
        for p in pairs:
            videos = sorted(c['evaluated_video'] for c in data if c['pair']==p)
            assert len(videos) == (2 if scope=='先导' else 4)
            raw = {a:{m:metrics([task(OUT/a/p/v,m) for v in videos]) for m in MODES} for a in ARMS}
            controls = {}
            for tag,kind in CONTROLS.items():
                controls['25_'+tag] = metrics([task(KD/'units'/p/v,'FIXED4800_'+kind+'_MATCH25') for v in videos])
                if tag != 'POOLED':
                    controls['100_'+tag] = metrics([task(KD100/'units'/p/v,'FIXED4800_'+kind+'_FULL') for v in videos])
            totals = {}
            for arm in ARMS:
                total = Counter()
                for v in videos:
                    total.update(counts[arm+'/'+p+'/'+v])
                totals[arm] = total
                h = raw[arm]['VALIDATED']
                outcome.append([scope,p,arm,*[raw[arm][m]['HOTA'] for m in MODES],h['DetA'],h['AssA'],h['IDF1']])
                evidence_rows.append([scope,p,arm,*[total[k] for k in ('replaced','replaced_globally_new','supports','witnessed','informative','admits','unasked_always','unasked_validated','correct_signs','testable_signs')]])
                cost_rows.append([scope,p,arm,*[total[k] for k in ('calls','journal_replay','borrowed_full_batch','restored','new_physical','common_fixed','forward_s','fit','wall')]])
            assert totals['ORIGINAL']['calls']==totals['BOUNDARY']['calls']
            b, o = raw['BOUNDARY'],raw['ORIGINAL']
            s = b['VALIDATED']['HOTA']
            row = [scope,p,s,s-o['VALIDATED']['HOTA'],b['BASE']['HOTA']-o['BASE']['HOTA'],
                   s-b['BASE']['HOTA'],s-b['DELAY']['HOTA'],
                   s-max(controls['25_'+tag]['HOTA'] for tag in CONTROLS),
                   s-controls['100_SINGLE']['HOTA'],s-controls['100_FACE']['HOTA']]
            contrast.append(row)
            results[scope+'/'+p] = dict(videos=videos, metrics=raw, controls=controls, totals=totals, contrast=row[2:])
    mean = np.mean([r[2:] for r in contrast if r[0]=='先导'], axis=0).tolist()
    totals = {a:Counter() for a in ARMS}
    for key,n in counts.items():
        totals[key.split('/',1)[0]].update(n)
    name = 'face_boundary_witness_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=results,means=mean,units=counts,totals=totals,
                before_eval_sha=file_sha(OUT/'before_eval.json'),official=jobs,archive=str(OUT),
                eval_seconds=time.perf_counter()-start))
    doc = ['# 在相同预算下主动看两种人数预测有分歧的轨迹',
           f'每个方向的两个先导视频经官方 TrackEval 合并，再对六方向等权。定向注视结合复核后的 HOTA 为 {mean[0]:.3f}，相对原选题与相同复核为 {mean[1]:+.3f}，相对同次定向注视但只用原视觉读出为 {mean[3]:+.3f}。',
           table(['范围','方向','定向并复核','相对原选题并复核','只换选题的差','同选题复核贡献','相对无条件采纳','相对最强同费','相对满费单框','相对满费双视野'],contrast+[['先导','六方向等权',*mean]]),
           '## 原始指标',table(['范围','方向','实问策略','原视觉','立即采纳','等到验证均采纳','仅证据改善才采纳','DetA','AssA','IDF1'],outcome),
           '## 谁受益于复核',table(['范围','方向','实问策略','替换名额','其中全视频新身份','提议','验证批','有区分力','采纳','总采纳对未问人净值','按证据采纳对未问人净值','同号数','符号可辨数'],evidence_rows),
           '净值按验证帧上其他尚未据同句询问的候选计数。符号命中只在教师对两方案损失有差且其他人的正确决策净变化为非零时计算。相邻帧的教师误差可能相关。',
           '## 成本与复现',table(['范围','方向','实问策略','部署逻辑调用','原始日志复用','相同整批复用','恢复','实际新增前向样本','其中对齐共用回答','实测教师秒','适配与输出秒','实验墙钟秒'],cost_rows),
           '两策略逐帧付费时钟与每帧批大小一致。一个视频同时出现在先导行与 KITTI 全部行时，只在机器汇总中计费一次。已封存的完全相同输入可复用；新买整批中未改动的输入沿用原软答以控制抽样差异。这里的实验墙钟包含复用收益，冷启动部署速度须独立实测。',
           '只用冻结学生的 PCD 外观及原冻结 Qwen 教师。所有单元在预测封存后独立评测，生成进程 GT 打开为零。KITTI 两个方向分别覆盖全部四个视频；另外四个方向为先导，Sports 的两段来自同一原视频。全部数据为开发域。',
           '[预注册](face_boundary_witness_protocol_20261201.md) · [逐单元数据与封存摘要](face_boundary_witness_20261201.json)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(doc)+'\n')
    print(mean, totals,flush=True)


if __name__=='__main__':
    main()
