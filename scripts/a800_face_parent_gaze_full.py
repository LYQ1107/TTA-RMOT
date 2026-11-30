"""Extend both previously tested causal gaze policies to every remaining stream exactly once."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import time

import numpy as np
from scripts.a800_face_chromatic import cases,sample,source,read,file_sha,atomic_json,configure_worker,generation_guard,CurrentFrameTeacher,verify_predictions
from scripts.a800_face_parent_gaze import OUT as PILOT,one
from scripts.a800_face_conditional_transfer import PUBLIC,KD,CONTROLS
from scripts.a800_face_measurement_tables import table,ci

OUT=PILOT.parent/'face_parent_gaze_full_20261201'
SEEN={(c['pair'],c['evaluated_video']) for c in sample()}


def worker(shard,n):
    configure_worker();guard=generation_guard()
    OUT.mkdir(parents=True,exist_ok=True)
    bins=[[] for _ in range(n)]
    load=np.zeros(n)
    remainder=[c for c in cases() if (c['pair'],c['evaluated_video']) not in SEEN]
    assert len(remainder)==128
    jobs=sorted([(c,active) for c in remainder for active in (False,True)],key=lambda x:-x[0]['logical_budget'])
    for c,active in jobs:
        j=load.argmin();bins[j].append((c,active));load[j]+=c['logical_budget']+100
    teacher=CurrentFrameTeacher(OUT/f'worker{shard}.sqlite')
    start=time.time()
    for c,active in bins[shard]:
        size=one(c,active,teacher,guard,root=OUT,original_clock=True)
        print(c['pair'],c['evaluated_video'],active,size,flush=True)
    if teacher.client:teacher.client.close()
    atomic_json(OUT/f'worker{shard}.json',dict(shard=shard,units=len(bins[shard]),start=start,end=time.time()))


def seal():
    m={};cost=Counter()
    pilotledger=read(PILOT/'before_GT.json')
    for c in cases():
        p,v=c['pair'],c['evaluated_video']
        old=(p,v) in SEEN
        for arm in ('reference','active'):
            d=(PILOT if old else OUT)/arm/p/v;f=d/'sealed.json';s=read(f)
            if old:assert file_sha(f)==pilotledger[str(d)]
            for k,h in s['files'].items():assert file_sha(d/k)==h
            for t in s['tasks']:verify_predictions(Path(t['folder']))
            assert not s['GT_open_attempts'] and not s['cache_hits']
            if not old:assert s['fresh']==s['calls']
            elif arm=='reference':
                # Previously reconstructed with no future schedule, backed by the actual prior teacher journal.
                from scripts.a800_face_chromatic import OUT as CC
                true=CC/'live'/p/v
                assert file_sha(true/'sealed.json')==s['reference_sha']
                cs=read(true/'sealed.json')
                assert cs['fresh']==s['calls'] and cs['files']['answers.jsonl']==file_sha(true/'answers.jsonl')
            m[str(d)]=file_sha(f)
            cost[arm]+=s['calls'];cost[arm+'_new']+=0 if old else s['fresh']
    assert len(m)==296 and all(cost[arm]==14038 and cost[arm+'_new']==10834 for arm in ('active','reference'))
    atomic_json(OUT/'before_GT.json',dict(units=m,cost=cost,pilot=file_sha(PILOT/'before_GT.json')))


def summarize():
    from scripts.a800_face_stream25_report import official,hota
    from scripts.a800_face_raw_comparisons import full_metrics
    from scripts.a800_face_identity_witness_report import aggregates
    full=read(OUT/'before_GT.json')
    result={};tables=[];diagnostic=[];budget=[]
    for p in sorted({c['pair'] for c in cases()}):
        sets={a:sorted((Path(d) for d in full['units'] if Path(d).parents[1].name==a and Path(d).parent.name==p),key=lambda v:v.name) for a in ('reference','active')}
        vids=[d.name for d in sets['reference']];assert vids==[d.name for d in sets['active']]
        parents=[v.rsplit('_c',1)[0] if p in ('C3','C4') else v for v in vids]
        ids,idx=np.unique(parents,return_inverse=True)
        weight=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,idx]
        cs={};metrics={};bs={};groups={}
        for a,ds in sets.items():
            us=[read(d/'sealed.json') for d in ds];cost=Counter()
            for d,s in zip(ds,us):
                cost.update(s['changes'])
                cost.update({k:s[k] for k in ['calls','switched']})
                if d.is_relative_to(OUT) or a=='active':timing=s
                else:
                    from scripts.a800_face_chromatic import OUT as CC
                    timing=read(CC/'live'/p/d.name/'sealed.json')
                cost.update({'actual_paid':timing['fresh'],'forward_seconds':timing['forward'],'summed_stream_wall':timing.get('seconds',timing.get('wall'))})
            cs[a]=cost
            for k in ('COLOR','ALL','HALF','LEARN'):
                groups[a+'/'+k]=[next(t for t in s['tasks'] if t['method']==k) for s in us]
        for k,tag in CONTROLS.items():
            groups[k]=[next(t for t in read(KD/'units'/p/v/'sealed.json')['tasks'] if t['method']=='FIXED4800_'+tag+'_MATCH25') for v in vids]
        for k,ts in groups.items():
            s=np.stack([official([t]) for t in ts]);m=full_metrics(ts)
            assert abs(m['HOTA']-aggregates(ts))<1e-10
            metrics[k]=m
            if p not in ('C2','C5'):bs[k]=hota(np.einsum('ij,jkl->ikl',weight,s))
        kd=max(CONTROLS,key=lambda k:metrics[k]['HOTA'])
        pairs=[('active/'+k,'reference/'+k) for k in ('COLOR','ALL','HALF','LEARN')]+[
            ('active/LEARN',kd),('active/ALL',kd),('active/LEARN','active/HALF'),('active/LEARN','active/ALL')]
        cis={l+' minus '+r:np.percentile(bs[l]-bs[r],[2.5,97.5]).tolist() for l,r in pairs if bs}
        result[p]=dict(metrics=metrics,intervals=cis,cost=cs,strongest=kd,videos=vids)
        get=lambda k:metrics[k]['HOTA']
        tables.append([p,*[get(a+'/'+k) for a in ('reference','active') for k in ('COLOR','ALL','HALF','LEARN')],
            get('SINGLE'),get(kd),get('active/LEARN')-get(kd)])
        diagnostic.append([p,*[metrics['active/LEARN'][k] for k in ('DetA','AssA','IDF1','IDSW')],get('active/LEARN')-get('reference/LEARN'),
            ci(cis.get('active/LEARN minus reference/LEARN')),ci(cis.get('active/LEARN minus '+kd))])
        budget.append([p,cs['active']['calls'],cs['active']['switched'],cs['reference']['trials'],cs['active']['trials'],
            cs['reference']['forward_seconds'],cs['active']['forward_seconds']])
        assert cs['active']['actual_paid']==cs['reference']['actual_paid']==cs['active']['calls']==cs['reference']['calls']
    avg=[mean(x) for x in zip(*(r[1:] for r in tables))]
    wins=sum(r[-1]>0 for r in tables)
    tables.append(['六方向等权',*avg])
    tot=[sum(r[k] for r in budget) for k in range(1,7)];budget.append(['合计',*tot])
    workers=[read(f) for f in OUT.glob('worker*.json')]
    assert len(workers)==8
    wall=max(r['end'] for r in workers)-min(r['start'] for r in workers)
    gpu=sum(r['end']-r['start'] for r in workers)/3600
    atomic_json(PUBLIC/'face_parent_gaze_full_20261201.json',dict(results=result,master=file_sha(OUT/'before_GT.json'),
        root=str(OUT),workers=workers,wall=wall,new_worker_gpu_hours=gpu))
    blocks=['# 用同预算真实注视核查泛称补入：全量 148 单元',
        f'新动作与在线校准读出为 {avg[7]:.3f} HOTA，同样读出但采用原颜色动作时为 {avg[3]:.3f}，同预算最强 KD 为 {avg[9]:.3f}。新动作校准在 {wins}/6 个方向超过该对照。保持新动作、只将读出改为同人全收为 {avg[5]:.3f}。此处报告既定统一方案；没有按域选择读出。',
        table(['方向','原动作颜色','原动作全收','原动作固定半数','原动作校准','新动作颜色','新动作全收','新动作固定半数','新动作校准','单框 KD','三种最强 KD','新校准减最强'],tables),
        table(['方向','新校准 DetA','AssA','IDF1','IDSW','同校准读出的动作差','动作差 95% CI','新校准减强 KD 95% CI'],diagnostic),
        table(['方向','每臂实际调用','新动作更换末问','原动作有效复核','新动作有效复核','原动作教师 forward 秒','新动作教师 forward 秒'],budget),
        f'本轮在两个策略各自补齐 128 个未运行单元，各新增 10,834 次真实问答。先导 20 单元每臂各 3,204 次以对应封存预测和实际前向日志引用。八个 GPU worker 合计 {gpu:.3f} GPU 小时，最早启动至最后完成 {wall:.1f} 秒，不包含已完成先导、独立 CPU 评测或归档。保留原时钟及固定框、ID、源 margin；每个视频两臂的实际调用数相等。冻结教师 SHA、同批键、无缓存命中及因果帧均由生成路径核验。所有预测封存后按官方 TrackEval 的 TP 加权统计聚合，独立与 vendor 合并误差 <1e−10。Dance 按视频、Sports 按来源视频做 2,000 次 bootstrap（seed 0）；KITTI 四视频仅报点估计。开发集结果。严格冷启动和未运行预算未计入本表。',
        '[前序实验、文献来源与严格等人数对照](face_witness_synthesis_20261201.md) · [全量指标、区间与日志入口](face_parent_gaze_full_20261201.json)']
    (PUBLIC/'face_parent_gaze_full_report_20261201.md').write_text('\n\n'.join(blocks)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['worker','seal','evaluate','report']);ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int,default=8)
    a=ap.parse_args()
    if a.phase=='worker':worker(a.shard,a.workers)
    elif a.phase=='seal':seal()
    elif a.phase=='evaluate':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        ts=[]
        for d,h in read(OUT/'before_GT.json')['units'].items():
            p=Path(d)/'sealed.json';assert file_sha(p)==h
            ts+=read(p)['tasks']
        atomic_json(OUT/'official_eval.json',evaluate_many(ts,max_workers=12))
    else:summarize()

