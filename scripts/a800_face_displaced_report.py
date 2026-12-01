"""Official paired whole-video and local post-seal attribution of displaced questions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_displaced_gaze import OUT, MODES, READS, PAIRS, sample, read, atomic_json, file_sha, verify_unit
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_shared_scene_report import PUBLIC, metrics, task, KD, KD100, CONTROLS
from scripts.a800_face_measurement_tables import table


def audit(c):
    p,v=c['pair'],c['evaluated_video']
    a,b=(OUT/m/p/v for m in MODES)
    truth=Truth(c['target'],v)
    truth_cache={}
    def positive(q,t,tr):
        if (q,t) not in truth_cache:
            truth_cache[q,t]=truth.matches(q,t)
        return tr in truth_cache[q,t]
    counts=Counter()
    details=[]
    for event in read(a/'pairs.json'):
        fr=event['frame']
        x={}
        forecast=read(a/'forecasts'/(str(fr)+'.json'))
        assert forecast['options']==event['options']
        for role in ('parent','rsi'):
            option=event['options'][role]
            y=positive(option['q'],fr,option['track'])
            answer=event[role+'_answer']
            correct=(answer>.5)==y
            counts[role+'_correct']+=int(correct)
            counts[role+'_already_bought']+=int(option['bought'])
            for base in ('carry','source'):
                was_correct=(option[base]>.5)==y
                key=role+'_'+base
                counts[key+'_repaired']+=int(correct and not was_correct)
                counts[key+'_damaged']+=int(was_correct and not correct)
                counts[key+'_net']+=int(correct)-int(was_correct)
                counts[key+'_brier_gain']+=(option[base]-y)**2-(answer-y)**2
            x[role]=dict(q=option['q'],track=option['track'],truth=int(y),teacher=answer,**{k:option[k] for k in ('carry','source')})
        counts['pairs']+=1
        counts['same_query']+=int(x['parent']['q']==x['rsi']['q'])
        counts['same_person']+=int(x['parent']['track']==x['rsi']['track'])
        details.append(dict(frame=fr,**x))
    s=read(b/'sealed.json')
    fork=s['prefix_fork']
    delta=Counter()
    md=truth.md
    original=mask_from_seal(a/'CONFIRMED',md)
    alt=mask_from_seal(b/'CONFIRMED',md)
    diff=np.nonzero(original!=alt)
    for q,j in zip(*diff):
        t,tr=map(int,truth.obs[j])
        assert fork is not None and t>=fork
        period='at' if t==fork else 'after'
        y=positive(int(q),t,tr)
        delta[period+'_rows']+=1
        delta[period+'_net']+=int(alt[q,j]==y)-int(original[q,j]==y)
    baseline=read(a/'measurements.json')
    branch=read(b/'measurements.json')
    totals=Counter()
    for x,z in zip(baseline,branch,strict=True):
        assert x['frame']==z['frame'] and len(x['keys'])==len(z['keys'])
        t=x['frame']
        if fork is None or t<fork:
            assert x==z
        elif t==fork:
            assert x['requests'][:-1]==z['requests'][:-1] and x['p'][:-1]==z['p'][:-1]
            assert x['keys'][-1]!=z['keys'][-1]
        else:
            totals['later_different_stimuli']+=len(set(x['keys'])-set(z['keys']))
            totals['later_calls']+=len(x['keys'])
    return p,v,dict(pairs=dict(counts),decisions=details,delta=dict(delta),suffix=dict(totals),
        first=fork,common_prefix_rows=s['common_prefix_rows'],
        cost={m:read(d/'sealed.json')['cost'] for m,d in zip(MODES,[a,b])},
        mixed_wall_seconds={m:read(d/'sealed.json')['wall'] for m,d in zip(MODES,[a,b])})


def main():
    cset=sample()
    sealed=read(OUT/'before_eval.json')
    for d,h in sealed['units'].items():
        assert file_sha(Path(d)/'sealed.json')==h
        verify_unit(Path(d))
    assert len(sealed['units'])==24 and len(sealed['tasks'])==72
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(sealed['tasks'],max_workers=8))
    with ProcessPoolExecutor(6) as pool:
        units={p+'/'+v:z for p,v,z in pool.map(audit,cset)}
    rows=[];local=[];time_rows=[];full={};all_cost=Counter()
    for pair in PAIRS:
        vids=[c['evaluated_video'] for c in cset if c['pair']==pair]
        m={k:{r:metrics([task(OUT/k/pair/v,r) for v in vids]) for r in READS} for k in MODES}
        ref={}
        for tag,root,part in [('25',KD,'MATCH25'),('100',KD100,'FULL')]:
            for ctrl,kind in CONTROLS.items():
                ref[tag+'/'+ctrl]=metrics([task(root/'units'/pair/v,'FIXED4800_'+kind+'_'+part) for v in vids])['HOTA']
        primary=m['FORK']['CONFIRMED']
        base=m['AUDIT']['CONFIRMED']['HOTA']
        h=primary['HOTA']
        pair_cases=[units[pair+'/'+v] for v in vids]
        # Counter addition discards nonpositive values. Use update for signed scientific effects.
        counts=Counter()
        delta=Counter()
        costs=Counter()
        for z in pair_cases:
            counts.update(z['pairs'])
            delta.update(z['delta'])
            for mode in MODES:
                costs.update(z['cost'][mode])
        all_cost.update(costs)
        full[pair]=dict(metrics=m,controls=ref,paired=dict(counts),delta=dict(delta),cost=dict(costs))
        rows.append([pair,base,h,h-base,m['FORK']['VISUAL']['HOTA']-m['AUDIT']['VISUAL']['HOTA'],
                     primary['DetA'],primary['AssA'],h-ref['100/SINGLE'],h-max(v for k,v in ref.items() if k.startswith('25/'))])
        local.append([pair,counts['pairs'],counts['parent_already_bought'],counts['parent_carry_net'],
                      counts['rsi_carry_net'],counts['rsi_carry_net']-counts['parent_carry_net'],
                      counts['rsi_source_net']-counts['parent_source_net'],delta['at_net'],delta['after_net']])
        time_rows.append([pair,sum(z['cost']['FORK']['logical'] for z in pair_cases),costs['shadow_extra_questions'],
            costs['physical_fresh'],costs['physical_restored'],costs['physical_seconds'],
            *[sum(z['mixed_wall_seconds'][mode] for z in pair_cases) for mode in MODES]])
    means=np.mean([row[1:] for row in rows],axis=0).tolist()
    name='face_displaced_results_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(seal=file_sha(OUT/'before_eval.json'),source=str(OUT),units=units,results=full,
        mean=dict(zip(('baseline','fork','difference','visual_difference','DetA','AssA','versus_full_single','versus_matched_best'),means)),
        total_cost=dict(all_cost)))
    lines=['# 回访的机会成本与一次干预的整段影响',
        '六方向各两个开发视频，每域先按官方 TrackEval 统计量合并，再取六域等权均值。实验将原策略在本帧可选的两问固定在同一因果前缀。全程两支学习器均只收到其预算内的回答，审计回访在独立通道。如有付费复核机会，干预臂只在第一个分歧上改问一次，之后按原算法选题。三种原策略读出均逐行复现，全部生成进程的 GT 打开次数为零。',
        table(['方向','保留原问题 HOTA','一次回访 HOTA','差值','原视觉读出差值','回访 DetA','回访 AssA','较满费单框','较最强同费蒸馏'],rows+[['宏平均',*means]]),
        '过去两种教师回答不一致时，是否应当花费名额复问，取决于被放弃的问题也能纠正多少错误。下表在每个配对中只更新实际被问对象。旧答优先用本帧仍有效的冲突记忆，否则使用当前源输出。源起点固定为当前学生。正数表示多判对的候选成员数，局部净纠错不是 HOTA。最后两列来自第一次干预后完整 CONFIRMED 名单的变化，包含算法后续自行选题的影响。',
        table(['方向','成对机会','原名额曾问','原名额净纠错/旧答优先','回访净纠错/旧答优先','回访减原名额','源起点差','干预帧净纠错','后续帧净纠错'],local),
        '逻辑名额与对齐两选项而额外支付的计算分别统计。复用时核对相同输入批次；两支共有的问题固定沿用原教师软回答。候选变化需重新执行整批时，共有槽位也计入物理计算。没有重新收费的旧回答来自已封存的实际测量。两类混合回放耗时包含审计与磁盘，不等于独立部署的冷启动速度。',
        table(['方向','每臂逻辑名额','额外审计位置','新物理样本','断点恢复样本','新增前向秒','原策略+审计墙钟秒','一次回访墙钟秒'],time_rows),
        '独立控制组延用已封存的满收敛 9352 维、4800 步蒸馏结果。先导覆盖面和输入与全量验收有区别。轨迹标签仅在封存后的独立评测中打开。逐视频决策、相同前缀行数、测量 SHA、生成成本和两类起点的所有正反向计数见机器文件。',
        '[预注册](face_displaced_protocol_20261201.md) · [机器表](face_displaced_results_20261201.json) · [上一轮](face_route1_evidence_20261201.md)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(lines)+'\n')
    print(means,flush=True)


if __name__=='__main__':
    main()
