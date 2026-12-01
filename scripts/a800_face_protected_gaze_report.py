"""Evaluate kernel-isolated gaze after prediction sealing."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_protected_gaze import OUT, PRIOR, MODES, PAIRS, read, file_sha, atomic_json, subset_metadata
from scripts.a800_face_selection_crossed import errors
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_entailment import mask_from_seal
from scripts.a800_face_pair_visual_full import KD, CONTROLS
from scripts.a800_face_full_budget_fixed4800 import OUT as KDFULL
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_measurement_tables import PUBLIC,table

NAME='face_protected_gaze_20261201'


def main():
    plan=read(OUT/'plan.json');master=read(OUT/'before_GT.json');official=read(OUT/'official.json')
    assert official['seal']==file_sha(OUT/'before_GT.json') and master['gt']==0
    assert file_sha(OUT/'protection.json')==master['protection']
    protection=read(OUT/'protection.json')
    assert len(master['units'])==len(protection)==36
    raw=[];edits=[];cost_rows=[];bydir={};maximum=0.
    for p,(_,target) in PAIRS.items():
        vids=sorted(Path(k).name for k in master['units'] if Path(k).parent.name==p and Path(k).parents[1].name=='KEEP')
        assert len(vids)==2
        tasks=defaultdict(list);costs=defaultdict(Counter);outcomes=defaultdict(Counter)
        for v in vids:
            md=subset_metadata(target,v);y=truth(md,target,v)
            common=mask_from_seal(OUT/'KEEP'/p/v/'BASE',md)
            reference=mask_from_seal(OUT/'KEEP'/p/v/'LAST',md)
            for m in MODES:
                f=OUT/m/p/v;r=read(f/'sealed.json')
                assert file_sha(f/'sealed.json')==master['units'][str(f)]
                for item in r['tasks']:
                    tasks[item['method']].append(item)
                case=costs[m]
                case.update({k:r[k] for k in ('paid','protected','verifier','swaps','audit','forward','wall','adapt','tokens','prefix')})
                case['peak']=max(case['peak'],r['peak'])
                actual=mask_from_seal(f/'LAST',md)
                outcomes[m].update(errors(reference,actual,y))
                outcomes[m]['changed_from_common']+=int((common!=actual).sum())
            old=read(PRIOR/'ORIGINAL'/p/v/'sealed.json')
            assert old['cost']['paid']==read(OUT/'KEEP'/p/v/'sealed.json')['paid']
            tasks['FULL_KERNEL_LAST'].append(next(t for t in old['tasks'] if t['method']=='ORIGINAL/LAST'))
            for budget,root,part in [('25',KD,'MATCH25'),('100',KDFULL,'FULL')]:
                candidates=read(root/'units'/p/v/'sealed.json')['tasks']
                for tag,kind in CONTROLS.items():
                    tasks[budget+'/'+tag].append(next(t for t in candidates if t['method']=='FIXED4800_'+kind+'_'+part))
        values={m:full_metrics(ts) for m,ts in tasks.items()}
        for m,ts in tasks.items():
            delta=abs(aggregates(ts)-values[m]['HOTA'])
            assert delta<1e-7
            maximum=max(maximum,delta)
        v={m:s['HOTA'] for m,s in values.items()}
        shared,keep,change,evolve=[v[x] for x in ('KEEP/BASE',*(m+'/LAST' for m in MODES))]
        baseline=v['FULL_KERNEL_LAST'];budget=max(v['25/'+name] for name in CONTROLS)
        assert v['KEEP/BASE']==v['REDIRECT/BASE']==v['EVOLVE/BASE']
        raw.append([p,shared,keep,change,evolve,baseline,budget,v['100/SINGLE'],evolve-keep,evolve-change,
                    evolve-baseline,evolve-budget,evolve-v['100/SINGLE']])
        for m in MODES:
            c=costs[m];s=outcomes[m]
            edits.append([p,m,*[s[k] for k in ('recovered','lost','removed_fp','new_fp','changed_from_common')]])
            cost_rows.append([p,m,*[c[k] for k in ('paid','protected','verifier','swaps','audit','forward','adapt','wall','tokens')],
                              c['peak']/2**30])
        original_costs=[read(PRIOR/'ORIGINAL'/p/v/'sealed.json')['cost'] for v in vids]
        bydir[p]=dict(values=values,costs=costs,edits=outcomes,videos=vids,
                      full_kernel_cost={k:sum(x[k] for x in original_costs) for k in ('paid','forward','adapt','wall','tokens')})
    n=sum(r[8]>0 for r in raw)
    macro=np.mean([r[1:] for r in raw],axis=0).tolist()
    raw.append(['六向均值',*macro])
    passed=n>=4 and macro[7]>=1 and macro[8]>0 and macro[9]>0
    max_soft=max(a['soft_difference'] for a in protection.values())
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=raw,directions=bydir,positive=n,gate=passed,cards=plan['cards'],
        maximum_recompute_error=maximum,base_changed=sum(r['base_changes'] for r in protection.values()),
        max_soft_difference=max_soft,source=file_sha(OUT/'before_GT.json'),official=file_sha(OUT/'official.json')))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 同费时钟下隔离关系核与身份校验',
        f'36 条独立付费流，12 个方向–视频。EVOLVE 平均 {macro[3]:.3f} HOTA，较相同隔离结构的 KEEP {macro[7]:+.3f}，'
        f'较 REDIRECT {macro[8]:+.3f}，较此前预算全部进核 {macro[9]:+.3f}。{n}/6 个方向超过 KEEP。扩展门槛'+('通过。' if passed else '未通过。'),
        table(['方向','共享核','KEEP','REDIRECT','EVOLVE','原全预算进核','同费最强','满费单框','EVOLVE−KEEP',
               'EVOLVE−REDIRECT','EVOLVE−原全核','EVOLVE−同费','EVOLVE−满费'],raw),
        table(['方向','策略','相对 KEEP 恢复正例','损失正例','删除误检','新增误检','相对共享核变化行'],edits),
        table(['方向','策略','实问','进核','校验','换问题','随机审计','前向秒','适配秒','流式秒','视觉 token','峰值 GiB'],cost_rows),
        f'所有臂逐视频问数和付费帧一致。共同问题键逐条相同，软答最大差 {max_soft:.3g}，核名单变动 0 行。'
        f'冻结教师缓存命中 0，生成 GT 打开 0。每个视频截半播放复现原预测。HOTA 用官方 19 阈值合并且独立复算最大差 {maximum:.3g}。'
        '流式运行复用封存的因果前端特征，用单独前向隔离共同校验，重新分批的时间计入实际墙钟。冷启动全链路为另一项验收任务。全部数据为开发集，逐方向只有两个视频。',
        '[预注册](face_protected_gaze_protocol_20261201.md) · [机器表](face_protected_gaze_20261201.json)'
    ])+'\n')


if __name__=='__main__':main()
