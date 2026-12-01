"""Full confirmation of the unchanged active policy and reciprocal count matching."""
import argparse
import fcntl
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.a800_face_identity_edge import (OUT,INPUT,EdgeGaze,Reader,PAIRS,MODES,cases,panel,stream,verify,
    subset_metadata,read,atomic_json,file_sha,generation_guard,seal_mask,verify_predictions)
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_shared_scene_report import KD,KD100,CONTROLS,PUBLIC,task,metrics
from scripts.a800_face_stream25_report import hota,official
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_identity_edge_report import visual_cost

MATCH=OUT/'countmatched'
NAME='face_identity_edge_full_20261201'


def project(c):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=MATCH/p/v
    d.mkdir(parents=True,exist_ok=True)
    src=OUT/'RSI'/p/v
    orig=verify(src)
    if (d/'sealed.json').exists():
        old=read(d/'sealed.json')
        assert file_sha(src/'sealed.json')==old['source'] and not old['GT_open_attempts']
        for taskrow in old['tasks']:
            verify_predictions(Path(taskrow['folder']))
        return file_sha(d/'sealed.json')
    md=subset_metadata(t,v)
    actions=read(src/'actions.json')
    held=[]
    def build(*args):
        r=EdgeGaze(*args,reader=Reader(c),policy='RSI',dest=d,record_order=True)
        held.append(r)
        return r
    reads={}
    _,paid,stats=stream(c,None,d,journal=actions,ranker_class=build,extra_readouts=reads,
                        external_budget=False,feature_root=INPUT/'student'/p)
    assert not paid and not guard and stats['actual_calls']==orig['calls']
    assert held[0].comparisons.events==read(src/'events.json')
    for m in MODES:
        np.testing.assert_array_equal(reads[m]>0,mask_from_seal(src/m,md))
    own=reads['LEARNED']>0
    order=reads['DEPLOY_ORDER']
    obs=np.asarray(md['videos'][v]['observations'])
    np.testing.assert_array_equal(project_framewise(order,own,obs),own)
    tasks=[]
    for tag,k in CONTROLS.items():
        other=Path(task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25')['folder'])
        mask=mask_from_seal(other,md)
        scores=np.load(other/'scores.npy',mmap_mode='r').reshape(own.shape)
        np.testing.assert_array_equal(scores>0,mask)
        for name,new in [('P_AT_'+tag,project_framewise(order,mask,obs)),(tag+'_AT_P',project_framewise(scores,own,obs))]:
            dest=d/name
            dest.mkdir(exist_ok=True)
            seal_mask(dest,md,new.ravel(),target=t,model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
            verify_predictions(dest)
            tasks.append(dict(pair=p,video=v,method=name,folder=str(dest)))
    assert not guard
    atomic_json(d/'sealed.json',dict(source=file_sha(src/'sealed.json'),calls=len(actions),GT_open_attempts=0,tasks=tasks))
    return file_sha(d/'sealed.json')


def generate():
    main=read(OUT/'full_before_eval.json')
    assert len(main['units'])==148
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in main['units'].items())
    data=cases()
    with ProcessPoolExecutor(16) as pool:
        hashes=list(pool.map(project,data))
    tasks=[]
    units={}
    for c,h in zip(data,hashes,strict=True):
        d=MATCH/c['pair']/c['evaluated_video']
        units[str(d)]=h
        tasks.extend(read(d/'sealed.json')['tasks'])
    assert len(tasks)==888
    atomic_json(MATCH/'before_eval.json',dict(units=units,tasks=tasks,original=file_sha(OUT/'full_before_eval.json')))


def official_part(source,receipt):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    master=read(source)
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    with receipt.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():
            result=read(receipt)
            assert result['seal']==file_sha(source)
        else:
            result=dict(seal=file_sha(source),official=evaluate_many(master['tasks'],max_workers=18))
            atomic_json(receipt,result)
        return result


def report():
    evaluations=dict(primary=official_part(OUT/'full_before_eval.json',OUT/'full_official.json'),
                     projections=official_part(MATCH/'before_eval.json',MATCH/'projections_official.json'))
    atomic_json(MATCH/'official.json',evaluations)
    original={(c['pair'],c['evaluated_video']) for c in panel()}
    rows=[]
    split=[]
    counts=[]
    costs=[]
    rankrows=[]
    cirows=[]
    results={}
    for p in PAIRS:
        vids=sorted(c['evaluated_video'] for c in cases() if c['pair']==p)
        all_tasks={'PARENT':[task(OUT/'PARENT'/p/v,'BASE') for v in vids]}
        for m in MODES:
            all_tasks[m]=[task(OUT/'RSI'/p/v,m) for v in vids]
        for tag,k in CONTROLS.items():
            all_tasks['25_'+tag]=[task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
            if tag!='POOLED':
                all_tasks['100_'+tag]=[task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
            for m in ('P_AT_'+tag,tag+'_AT_P'):
                all_tasks[m]=[task(MATCH/p/v,m) for v in vids]
        values={k:metrics(ts) for k,ts in all_tasks.items()}
        h={k:r['HOTA'] for k,r in values.items()}
        z=h['LEARNED']
        rows.append([p,len(vids),h['PARENT'],z,z-h['PARENT'],z-max(h['25_'+tag] for tag in CONTROLS),z-h['100_SINGLE'],z-h['100_FACE'],
                     values['LEARNED']['DetA'],values['LEARNED']['AssA'],values['LEARNED']['IDF1']])
        n=Counter()
        for v in vids:
            d=OUT/'RSI'/p/v
            s=read(d/'sealed.json')
            n.update(s['counts'])
            n.update(s['cost'])
            parent_tokens=visual_cost(OUT/'PARENT'/p/v)[0]
            tokens,_,t=visual_cost(d,with_time=True)
            n.update(calls=s['calls'],episodes=s['episodes'],fit=s['fit'],wall=s['wall'],
                     tokens=tokens,parent_tokens=parent_tokens,all_forward=t)
        n.pop('weight')
        counts.append([p,*[n[k] for k in ('calls','complete','repeat')],*[h[m] for m in MODES],z-h['FIXED']])
        costs.append([p,*[n[k] for k in ('episodes','calls','parent_tokens','tokens','borrowed_full_batch','restored','new_physical','common_fixed','all_forward','fit','wall')]])
        for tag in CONTROLS:
            ref=h['25_'+tag]
            left=h['P_AT_'+tag]-ref
            right=z-h[tag+'_AT_P']
            rankrows.append([p,tag,z-ref,left,right,(left+right)/2,z-ref-(left+right)/2])
        for label,in_panel in [('原40',True),('新增108',False)]:
            def selected(k):
                ts=[t for t in all_tasks[k] if ((p,t['video']) in original)==in_panel]
                return metrics(ts)['HOTA'] if ts else None
            count=sum(((p,v) in original)==in_panel for v in vids)
            if count:
                x,y=selected('PARENT'),selected('LEARNED')
                split.append([p,label,count,x,y,y-x])
            else:
                split.append([p,label,0,'—','—','—'])
        intervals={}
        if p not in ('C2','C5'):
            groups=sorted({v.rsplit('_c',1)[0] for v in vids})
            idx=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            def draws(k):
                vstats=np.stack([sum(official([t]) for t in all_tasks[k] if t['video'].rsplit('_c',1)[0]==g) for g in groups])
                return hota(vstats[idx].sum(1))
            primary=draws('LEARNED')
            for k in ['PARENT','BASE','FIXED','100_SINGLE','100_FACE']+['25_'+tag for tag in CONTROLS]:
                intervals[k]=np.percentile(primary-draws(k),[2.5,97.5]).tolist()
                cirows.append([p,k,*intervals[k]])
        results[p]=dict(official=values,cost=dict(n),paired_intervals=intervals)
    avg=np.mean([r[2:] for r in rows],axis=0).tolist()
    totals={k:sum(z['cost'][k] for z in results.values()) for k in ('episodes','calls','parent_tokens','tokens','complete','repeat')}
    assert (totals['episodes'],totals['calls'])==(3506,14038)
    doc=['# 25% 付费时钟下的主动身份比较，全量确认',
         f"148 个方向–视频、3,506 查询。较同口径原注视，六向 HOTA 从 {avg[0]:.3f} 到 {avg[1]:.3f}，差 {avg[2]:+.3f}。较每方向最强同费 KD {avg[3]:+.3f}，较满费单框 {avg[4]:+.3f}，较满费双视野 {avg[5]:+.3f}。固定预算共 14,038 个问题，原选题与主动选题分别消耗 {totals['parent_tokens']:,}、{totals['tokens']:,} 个视觉 token。",
         table(['方向','单元','原注视','主动+回访','较原注视','较最强同费','较满费单框','较满费双视野','DetA','AssA','IDF1'],rows+[['宏平均',148,*avg]]),
         '## 原面板与追加视频',table(['方向','样本','视频','原注视','主动+回访','差'],split),
         'Sports 的追加剪辑仍来自相同的原始视频集合，不能当成新来源的盲测。KITTI 的原面板已覆盖全部验证视频。',
         '## 问谁与怎样解释回答',table(['方向','逻辑调用','完成对','稍后复测','同流原读出','保数交换','直接成员','固定半权','学权成员','学权排序','学权减固定'],counts),
         '## 双向等人数排序',table(['方向','对照','总 HOTA 差','对照人数下排序差','方法人数下排序差','平均排序贡献','平均数量贡献'],rankrows),
         '每次回放复核所有真实原请求、六个封存读出及复测事件。诊断排序先保留最终成员，然后在每组内沿用该问答流的强学生次序。',
         '## 配对区间',table(['方向','主动输出减参照','2.5%','97.5%'],cirows),
         '## 实测成本',table(['方向','查询','逻辑问数','原视觉token','新视觉token','借用整批','恢复','新测样本','其中共用原答','全部前向秒','适配输出秒','各视频墙秒之和'],costs),
         '同费指逐帧逻辑提问名额。视觉 token 按真实输入逐批结算。共享卡耗时和批缓存不能用于推断三视频原图冷启动端到端加速。生成 GT 打开为零，所有评测在封存后进行，Sports 按原视频、Dance 按视频聚类，KITTI 只给点估计。所有数据均为开发域。',
         '[预注册](face_identity_edge_full_protocol_20261201.md) · [排序定义](face_identity_edge_countmatch_20261201.md) · [全部指标与封存 SHA](face_identity_edge_full_20261201.json) · [40 单元机制实验](face_identity_edge_20261201.md)']
    atomic_json(PUBLIC/(NAME+'.json'),dict(results=results,subsets=split,rank=rankrows,means=avg,totals=totals,
                archive=str(OUT),predictions=file_sha(OUT/'full_before_eval.json'),ranks=file_sha(MATCH/'before_eval.json'),official=evaluations))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print(avg,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['project','report','primary'])
    args=parser.parse_args()
    if args.mode=='primary':
        official_part(OUT/'full_before_eval.json',OUT/'full_official.json')
    elif args.mode=='project':
        generate()
    else:
        report()
