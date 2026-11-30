"""Pool sealed tracking results, physical ID changes and feedback across matched paid actions."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from scripts.a800_face_four_state_active import OUT, READOUTS, POLICIES, CORE, jobs
from scripts.a800_face_four_state_kd import OUT as UNIFORM_KD
from scripts.a800_face_shared_scene_report import task, metrics, KD, KD100, CONTROLS, COMPLETE
from scripts.a800_face_conditional_transfer import PUBLIC, read, atomic_json, file_sha, subset_metadata
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_measurement_tables import table


def sealed(root, count):
    master=read(root/'before_GT.json')
    assert read(root/'official_eval.json')['total_tasks']==count
    for path,sha in master['units'].items():
        d=Path(path);assert file_sha(d/'sealed.json')==sha
        s=read(d/'sealed.json')
        assert s['GT_open_attempts']==0 and all(file_sha(d/f)==h for f,h in s['files'].items())
    return master


def reachable(folder,md,truth,masks):
    """Exact row-error ceiling for changing only an eligible secondary physical identity."""
    actions=defaultdict(list)
    for a in read(folder/'actions.json'):actions[a['frame_id']].append(a)
    video=md['episodes'][0]['video_id']
    query={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    by=defaultdict(dict)
    for j,(t,tr) in enumerate(md['videos'][video]['observations']):by[t][tr]=j
    eligible=np.zeros_like(truth);active={}
    for t,visible in sorted(by.items()):
        if t in actions:
            batch=read(folder/'batches'/f'{t}.json')
            updates=list(zip(actions[t],batch['partners'],strict=True))
            for a,other in updates:
                if other<0:active.pop((query[a['query_id']],a['track_id']),None)
            for a,other in updates:
                if other<0:continue
                q=query[a['query_id']];secondary=batch['tracks'][other]
                if any(b['query_id']==a['query_id'] and b['track_id']==secondary and k<0 for b,k in updates):continue
                active[q,secondary]=a['track_id']
        for (q,tr),first in active.items():
            if first in visible and tr in visible:eligible[q,visible[tr]]=True
    for name in ('MARGINAL','CONDITIONAL','RSI'):
        assert not ((masks[name]!=masks['LOCAL'])&~eligible).any()
    error=masks['LOCAL']!=truth
    return dict(all_errors=int(error.sum()),reachable_errors=int((error&eligible).sum()),
                all_misses=int((error&truth).sum()),reachable_misses=int((error&truth&eligible).sum()),
                all_extra=int((error&~truth).sum()),reachable_extra=int((error&~truth&eligible).sum()))


def report():
    manifest=sealed(OUT,144);sealed(UNIFORM_KD,12)
    cases={(c['pair'],c['evaluated_video']):c for _,c in jobs()}
    result={};audits={};groups={};main=[];mechanism=[];costs=[];slices=[];checks={};kdrows=[];per_video=[];reach=[]
    for (p,v),c in sorted(cases.items()):
        if (c['target'],v) not in checks:
            md=subset_metadata(c['target'],v);_,truth=labels(md,c['target'],v);checks[c['target'],v]=(md,truth)
        md,truth=checks[c['target'],v]
        for policy in POLICIES:
            d=OUT/policy/p/v;s=read(d/'sealed.json')
            masks={k:mask_from_seal(d/k,md) for k in READOUTS}
            changes={}
            for method,control in [('MARGINAL','LOCAL'),('CONDITIONAL','MARGINAL'),('RSI','CONDITIONAL'),('RSI','LOCAL')]:
                move=masks[method]!=masks[control]
                changes[method+'-'+control]=[int((move & (masks[method]==truth)).sum()),int((move & (masks[method]!=truth)).sum())]
            if policy=='FEEDBACK':
                bound=reachable(d,md,truth,masks)
                reach.append([p,v,bound['all_errors'],bound['reachable_errors'],100*bound['reachable_errors']/max(1,bound['all_errors']),
                              bound['all_misses'],bound['reachable_misses'],bound['all_extra'],bound['reachable_extra']])
            fb=read(d/'feedback.json')
            assert all(r['forecast_frame']<r['frame'] for r in fb) and len({(r['q'],r['id']) for r in fb})==s['temporal_verifications']==len(fb)
            gain=sum((r['base']-r['y'])**2-(r['base']+r['before']*(r['proposal']-r['base'])-r['y'])**2 for r in fb)
            audits[p,v,policy]=dict(changes=changes,feedback=len(fb),brier_total=gain,coverage=s['coverage'],
                cost={k:s[k] for k in ('calls','new_calls','replayed','seconds','forward_seconds','visual_tokens','images','peak')})
            per_video.append([p,v,policy,*[metrics([task(d,k)])['HOTA'] for k in READOUTS],len(fb),*changes['RSI-LOCAL']])
    for p in sorted({k[0] for k in cases}):
        videos=sorted(v for pp,v in cases if pp==p)
        v0=CORE[cases[p,videos[0]]['target']]
        udir=UNIFORM_KD/'units'/p/v0
        u=read(udir/'sealed.json')
        kd={m:metrics([task(udir,m)])['HOTA'] for m in ('SOFT','POOLED')}
        kdrows.append([p,v0,kd['SOFT'],kd['POOLED'],u['cost']['calls'],u['cost']['paired'],u['soft_labels'],u['fit']['events'],
                       u['fit']['fit']['steps'],u['cost']['visual_tokens'],u['cost']['seconds'],u['fit']['wall_seconds']])
        for scope,vids in [('core',[v0])]+([('KITTI4',videos)] if len(videos)>1 else []):
            historical={}
            for tag,kind in CONTROLS.items():
                for b,root,suf in [('25',KD,'MATCH25'),('100',KD100,'FULL')]:
                    historical[b+'/'+tag]=metrics([task(root/'units'/p/v,'FIXED4800_'+kind+'_'+suf) for v in vids])['HOTA']
            best25=max(x for k,x in historical.items() if k.startswith('25'))
            best100=max(x for k,x in historical.items() if k.startswith('100'))
            old=metrics([task(COMPLETE/p/v,'VISUAL') for v in vids])['HOTA']
            records={}
            for policy in POLICIES:
                scores={k:metrics([task(OUT/policy/p/v,k) for v in vids]) for k in READOUTS}
                hot=[scores[k]['HOTA'] for k in READOUTS];a=[audits[p,v,policy] for v in vids]
                n=sum(x['feedback'] for x in a);g=sum(x['brier_total'] for x in a);cv=Counter();bill=Counter()
                for x in a:cv.update(x['coverage']);bill.update({k:value for k,value in x['cost'].items() if k!='peak'})
                if scope=='core':assert bill['calls']==u['cost']['calls'] and cv['global_calls']==u['cost']['paired']
                total=np.array([x['changes']['RSI-LOCAL'] for x in a]).sum(0).tolist()
                fair=max(kd.values()) if scope=='core' else None
                row=[old,best25,best100,*hot,hot[-1]-old,hot[-1]-best25]
                main.append([scope,p,policy,*row,fair if fair is not None else '—',hot[-1]-fair if fair is not None else '—'])
                costs.append([scope,p,policy,bill['calls'],cv['global_calls'],bill['new_calls'],bill['replayed'],bill['images'],bill['visual_tokens'],
                              bill['forward_seconds'],bill['seconds'],max(x['cost']['peak'] for x in a)/2**30])
                slices.append([scope,p,policy,*[scores['RSI'][k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')],*total,n,g/n if n else '—'])
                records[policy]=dict(metrics=scores,cost=dict(bill),coverage=dict(cv),feedback=n,brier_gain=g/n if n else None,correct_wrong=total)
                if scope=='core':groups.setdefault(policy,[]).append(row+[fair,hot[-1]-fair])
            def h(policy,rule):return records[policy]['metrics'][rule]['HOTA']
            mechanism.append([scope,p,h('FIXED','RSI')-h('UNIFORM','RSI'),h('FEEDBACK','RSI')-h('FIXED','RSI'),
                              h('FEEDBACK','CONDITIONAL')-h('FEEDBACK','MARGINAL'),h('FEEDBACK','RSI')-h('FEEDBACK','CONDITIONAL')])
            result[scope+'/'+p]=dict(original=old,historical=historical,input_matched=kd if scope=='core' else None,policies=records)
    means={k:np.mean(v,axis=0).tolist() for k,v in groups.items()}
    for policy,row in means.items():main.append(['六向先导','等权',policy,*row])
    h=means['FEEDBACK']
    atomic_json(PUBLIC/'face_four_state_active_20261201.json',dict(results=result,means=means,per_unit={'/'.join(k):v for k,v in audits.items()},
        comparisons=mechanism,uniform_rows=kdrows,reachable_row_errors=reach,seal=file_sha(OUT/'before_GT.json'),kd_seal=file_sha(UNIFORM_KD/'before_GT.json'),
        official=read(OUT/'official_eval.json'),raw=str(OUT),uniform_raw=str(UNIFORM_KD)))
    (PUBLIC/'face_four_state_active_report_20261201.md').write_text('\n\n'.join([
        '# 同时判断两人的真实逐帧跟踪结果',
        f'三个目标各一条核心视频、六个跨域方向。FEEDBACK 和 RSI 联用为 {h[6]:.3f} HOTA，原 VISUAL 为 {h[0]:.3f}；旧问法三项同费最强为 {h[1]:.3f}，新问法同费用的两项均匀蒸馏最强为 {h[-2]:.3f}。另列 KITTI 两方向各四个完整视频，HOTA 先聚合 TP、FP、FN 与关联统计后计算。历史原版及本轮同视野的普通蒸馏均享有整视频拟合的离线条件。',
        table(['范围','方向','选题','原 VISUAL','旧同费最强','旧满费最强',*READOUTS,'RSI−原','RSI−旧同费','同视野均匀最强','RSI−同视野均匀'],main),
        table(['范围','方向','固定−随机挑战者','反馈−固定选题','条件−边际','反馈加权−条件'],mechanism),
        table(['范围','方向','选题','HOTA','DetA','AssA','IDF1','IDSW','相对LOCAL改对','改错','后续单人复核','相对原决定Brier改善'],slices),
        table(['方向','视频','均匀SOFT','均匀POOLED','问数','比较问','软标签数','去重后样本','优化步数','视觉token','前向秒','完整拟合与推理秒'],kdrows),
        table(['范围','方向','选题','问数','比较问','新问','批次恢复','图片','视觉token','前向秒','视频循环秒','峰值GiB'],costs),
        '【ORACLE，仅诊断】给每个当时允许改动的次候选完美标签，以行错误计的最大可纠正量如下。各项真实读出改变的每一行都落在这一集合内。该上限只适用于相同动作和LOCAL的主候选预测，不能换算为HOTA上限。',
        table(['方向','视频','全部行错','可触达行错','可纠正比例%','全部漏选','可触达漏选','全部误选','可触达误选'],reach),
        table(['方向','视频','选题',*READOUTS,'真实后续核查','相对LOCAL改对','改错'],per_video),
        '均匀挑战者只改变第二个人的采样。均匀蒸馏对照同时随机选择主候选和第二人，双人回答贡献两个边际。共享卡计时反映本次开销，独占同硬件冷启动需另测。改对/改错统计相对 IoU 0.5 的一对一匹配。六向先导只有三个不同视频，分方向四视频表只涉及 KITTI。全部生成 GT 打开数为零。[研究依据](face_four_state_design_20261201.md) · [机器结果](face_four_state_active_20261201.json)'])+'\n')
    print(means,flush=True)


if __name__=='__main__':report()

