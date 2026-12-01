"""Independent official evaluation and attribution after all three arms are sealed."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from scripts.a800_face_query_allocation import OUT, EDGE, ARMS, PAIRS, study, cases, verify, file_sha, read, atomic_json
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_shared_scene_report import PUBLIC, KD, KD100, CONTROLS, metrics, task
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_report import hota,official
from scripts.a800_face_delayed_diagnose import Truth


def check_events(folder, truth):
    events = read(folder/'events.json')
    stats = Counter()
    for e in events:
        ticket = read(folder/'nominations'/f"{e['frame']}.json")
        assert all(e[k]==v for k,v in ticket.items())
        stats.update(trials=1,edge=int(e['edge']),different=int((e['draw']<.5)!=e['edge']))
        stats[e['status']] += 1
        action = 'edge' if e['edge'] else 'parent'
        stats[action+'_trials'] += 1
        stats[action+'_assigned_ipw'] += 1/e['propensity']
        if e['status']!='observed':
            continue
        locked = read(folder/'forecasts'/f"{e['audit_frame']}.json")
        assert e['frame']<e['audit_frame'] and 'answer' not in locked
        assert all(e[k]==v for k,v in locked.items())
        label = int(e['track'] in truth.matches(e['q'],e['audit_frame']))
        gt_gain = (e['before']-label)**2 - (e['after']-label)**2
        gain = (e['before']-e['answer'])**2 - (e['after']-e['answer'])**2
        assert abs(gain-e['gain'])<1e-12
        scale = 100/e['tokens_per_question']
        stats[action+'_teacher_ipw'] += e['reward']/e['propensity']
        stats[action+'_oracle_ipw'] += float(np.clip(gt_gain*scale,-1,1))/e['propensity']
        stats.update(teacher=gain,oracle=gt_gain,informative=int(gain*gt_gain!=0),agree=int(gain*gt_gain>0),
                     physical=int(e['distinct']),displaced=int(e['displaced']),reward=e['reward'])
    return stats


def report(scope):
    seal = OUT/(scope+'_seal.json')
    master = read(seal)
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    receipt = official_part(seal,OUT/(scope+'_official.json'))
    data = study() if scope=='panel' else cases()
    arms = ARMS
    main,cost,diagnostic,cirows,official_rows,trial_values = [],[],[],[],[],[]
    results = {}
    for p in PAIRS:
        vids = sorted(c['evaluated_video'] for c in data if c['pair']==p)
        tasks = {a:[task(OUT/a/p/v,a) for v in vids] for a in arms}
        tasks['ORIGINAL'] = [task(EDGE/'PARENT'/p/v,'BASE') for v in vids]
        tasks['LAST'] = [task(EDGE/'RSI'/p/v,'LEARNED') for v in vids]
        for name,k in CONTROLS.items():
            tasks['25_'+name] = [task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
            if name!='POOLED':
                tasks['100_'+name] = [task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
        values = {s:metrics(t) for s,t in tasks.items()}
        h = {a:z['HOTA'] for a,z in values.items()}
        row = [p,len(vids),h['ORIGINAL'],h['LAST'],*[h[a] for a in arms],h['LEARN']-h['FIXED'],h['LEARN']-h['ORIGINAL'],
               h['LEARN']-max(h['25_'+n] for n in CONTROLS),h['LEARN']-h['100_SINGLE'],h['LEARN']-h['100_FACE']]
        main.append(row)
        truth = {v:Truth(PAIRS[p][1],v) for v in vids}
        counts = {}
        for a in arms:
            z = Counter()
            for v in vids:
                folder = OUT/a/p/v
                s = verify(folder)
                z.update(s['cost'])
                z.update({k:s[k] for k in ('calls','fit','wall','episodes')})
                z.update(check_events(folder,truth[v]))
            counts[a] = dict(z)
            if a!='NO_AUDIT':
                trial_values.append([p,a,z['trials'],z['edge_trials'],z['parent_trials'],
                    *[(z['edge_'+k+'_ipw']-z['parent_'+k+'_ipw'])/max(1,z['trials']) for k in ('teacher','oracle')]])
            cost.append([p,a,*[z[k] for k in ('episodes','calls','tokens','borrowed_full_batch','restored','new_physical','forward_s','fit','wall')]])
            n = z['observed']
            diagnostic.append([p,a,z['trials'],z['edge'],n,z['physical'],z['displaced'],z['departed'],z['end'],z['different'],
                               z['teacher']/n if n else '—',z['oracle']/n if n else '—',z['agree'],z['informative']])
        for a,z in values.items():
            official_rows.append([p,a,*[z[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        paired = {}
        groups = sorted({v.rsplit('_c',1)[0] for v in vids})
        if p not in ('C2','C5') and len(groups)>1:
            idx = np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            def draws(arm):
                sufficient = np.stack([sum(official([t]) for t in tasks[arm] if t['video'].rsplit('_c',1)[0]==g) for g in groups])
                return hota(sufficient[idx].sum(1))
            comparisons = [('LEARN','FIXED'),('LEARN','ORIGINAL'),('LEARN','LAST')]
            if 'NO_AUDIT' in arms:
                comparisons.append(('FIXED','NO_AUDIT'))
            if scope == 'full':
                comparisons.extend([('LEARN','NO_AUDIT'),('NO_AUDIT','ORIGINAL'),('NO_AUDIT','LAST'),
                                    ('LEARN','100_SINGLE'),('LEARN','100_FACE')])
            samples = {}
            for left,right in comparisons:
                for key in (left,right):
                    if key not in samples:
                        samples[key] = draws(key)
                interval = np.percentile(samples[left]-samples[right],[2.5,97.5]).tolist()
                paired[left+'-'+right] = interval
                cirows.append([p,len(groups),left+' − '+right,*interval])
        results[p] = dict(metrics=values,counts=counts,paired=paired,source_groups=len(groups))
    mean = np.mean([r[2:] for r in main],axis=0).tolist()
    gate = all(np.mean([r['metrics']['LEARN']['HOTA']-r['metrics'][ctrl]['HOTA'] for r in results.values()])>0 for ctrl in ('FIXED','ORIGINAL'))
    nums = [sum(r['counts'][a]['calls'] for r in results.values()) for a in arms]
    assert len(set(nums))==1
    name = 'face_query_allocation_'+scope+'_20261201'
    obj = dict(directions=results,macro=mean,gate=bool(gate),seal=file_sha(seal),archive=str(OUT),
               official_receipt=file_sha(OUT/(scope+'_official.json')),official=receipt['official'])
    atomic_json(PUBLIC/(name+'.json'),obj)
    main.append(['六向均值',len(data),*mean])
    comparison_label = '预定扩展条件' if scope != 'full' else '全量同时超过固定策略与原学生的条件'
    uncertainty = ('KITTI 只有四个视频，只给点估计。先导 Sports 两段来自同一原视频，也只给点估计。Dance 先导只有两个视频，区间仅描述这两个视频的重采样。'
                   if scope != 'full' else 'KITTI 只有四个视频，只给点估计。Dance 与 Sports 按原视频配对重采样 2,000 次，相同原视频的 Sports 片段一起抽取。')
    doc = ['# 一次换句能否由下一次实际观察校正',
           f"{len(data)} 个方向–视频，每臂 {nums[0]:,} 个付费问题。递归分配较固定半概率 {mean[-5]:+.3f} HOTA，较原学生 {mean[-4]:+.3f}。{comparison_label}{'满足' if gate else '未达到'}。",
           table(['方向','视频','原学生','上轮身份比较',*arms,'学权−固定','学权−原','较最强同费','较满单框','较满双视野'],main),
           '## 独立官方评测',table(['方向','策略','HOTA','DetA','AssA','IDF1','IDSW'],official_rows),
           '## 视觉校验与真实正确性',
           table(['方向','策略','发起','购买换句','完成校验','其它身份','挤占原槽','提前离场','片尾','学权改变硬币选择','教师 Brier 改善','真值 Brier 改善','同号','可辨'],diagnostic),
           '改善是同一后继画面上，购买该批前冻结的核学生相对实际购买后学生的损失降低。预测在查询答案前写盘。不同策略沿各自实际历史演进；学权与固定各自的 HOTA 差衡量完整策略效果。NO_AUDIT 允许原学生继续使用该名额。',
           '## 随机购买的下一步效果',table(['方向','策略','可随机决策','换句批','原问题批','教师净奖励差','GT 净奖励差'],trial_values),
           '以每次真实选择概率的倒数加权，再除以所有已发起的随机决策数。未等到复核收益记零。两列独立用后继教师与 GT 给同一批预报打分，单位为每 100 个视觉 token 对应的限幅 Brier 改善。这是有限样本、条件于策略所产生历史的一步代理。',
           '## 不确定性',table(['方向','独立原视频数','比较','2.5%','97.5%'],cirows),
           uncertainty,
           '## 预算和运行成本',table(['方向','策略','查询','实问','视觉 token','整批复用','断点恢复问数','新推理问数','记录前向秒','适配输出秒','各视频墙秒之和'],cost),
           '冻结教师、付费帧、候选与输出口径沿用上轮。生成 GT 打开为零，独立评测在所有预测封存后执行。所有结果来自开发域。复用过原批和输入特征，墙钟不代表原图冷启动时延。',
           '首次 smoke 发现真实运行使用 FP64 SchurStream；改为直接快照该实现的对偶系数，并用同实现的 CPU 单元验证快照预测。这次失败发生在首次购买之前。',
           '[运行前方案](face_query_allocation_protocol_20261201.md) · [机器结果及校验清单]('+name+'.json)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(doc)+'\n')
    print(dict(macro=mean,gate=gate,calls=nums),flush=True)


if __name__=='__main__':
    report(sys.argv[1])
