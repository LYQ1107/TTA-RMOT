"""Isolated official evaluation of sealed double-held-out tracking readouts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from scripts.a800_face_binding_tracking import ROOT,MODES,cohort,EDGE,PAIRS,read,file_sha,atomic_json,subset_metadata,mask_from_seal
from scripts.a800_face_shared_scene_report import KD,KD100,CONTROLS,PUBLIC,task,metrics
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stay_switch_analysis import labels


def edits(base,new,gt,sel):
    plus,minus = new&~base&sel,base&~new&sel
    return [int(x.sum()) for x in ((plus & gt),(minus & gt),plus&~gt,minus&~gt)]


def audit(c):
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    d = ROOT/p/v
    s = read(d/'sealed.json')
    md = subset_metadata(t,v)
    obs,gt = labels(md,t,v)
    loc = {tuple(o):j for j,o in enumerate(obs)}
    base = mask_from_seal(EDGE/'RSI'/p/v/'LEARNED',md)
    assert file_sha(d/'prequential.npy')==s['log_sha']
    logs = np.load(d/'prequential.npy')
    frame,q,tr = logs[:,:3].astype(int).T
    actual = gt[q,[loc[f,k] for f,k in zip(frame,tr)]]
    nq = len(base)
    first_q = np.full(nq,int(obs[:,0].max())+1)
    start = {k:int(obs[:,0].max())+1 for k in set(obs[:,1])}
    np.minimum.at(first_q,q,frame)
    for f,k in zip(frame,tr):
        start[k] = min(start[k],f)
    cold = (first_q[:,None]>=obs[:,0])&(np.array([start[k] for k in obs[:,1]])>=obs[:,0])
    result = {}
    for m in MODES:
        bits = mask_from_seal(d/m,md)
        result[m] = dict(all=edits(base,bits,gt,True),cold=edits(base,bits,gt,cold))
    return p+'/'+v,dict(edits=result,cold_rows=int(cold.sum()),rows=base.size,weights=s['weights'],wall=s['wall'],
                         cost=s['counts'],paid=len(q),brier_teacher=((logs[:,3:-1]-logs[:,-1,None])**2).sum(0).tolist(),
                         brier_gt=((logs[:,3:-1]-actual[:,None])**2).sum(0).tolist())


def report(scope):
    data = cohort(scope)
    seal = ROOT/(scope+'_seal.json')
    receipt = official_part(seal,ROOT/(scope+'_official.json'))
    with ProcessPoolExecutor(8) as workers:
        audits = dict(workers.map(audit,data))
    rows,details,ed,ci,pred,costs = [],[],[],[],[],[]
    per = {}
    for p in PAIRS:
        vids = [c['evaluated_video'] for c in data if c['pair']==p]
        tasks = {m:[task(ROOT/p/v,m) for v in vids] for m in MODES}
        tasks['PARENT'] = [task(EDGE/'RSI'/p/v,'LEARNED') for v in vids]
        for tag,k in CONTROLS.items():
            tasks['25_'+tag] = [task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
            if tag!='POOLED':
                tasks['100_'+tag] = [task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
        vals = {m:metrics(ts) for m,ts in tasks.items()}
        h = {m:r['HOTA'] for m,r in vals.items()}
        rows.append([p,len(vids),h['PARENT'],*[h[m] for m in MODES],h['RECURSIVE']-h['PARENT'],h['RECURSIVE']-h['SHRUNK_FLAT'],
                     h['RECURSIVE']-max(h['25_'+m] for m in CONTROLS),h['RECURSIVE']-h['100_SINGLE'],h['RECURSIVE']-h['100_FACE']])
        for m,scores in vals.items():
            details.append([p,m,*[scores[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        au = [audits[p+'/'+v] for v in vids]
        for m in MODES:
            for part in ('all','cold'):
                edits_sum = np.sum([a['edits'][m][part] for a in au],axis=0)
                ed.append([p,m,part,*edits_sum])
        n = sum(a['paid'] for a in au)
        for lab in ('teacher','gt'):
            pred.append([p,lab,n,*(np.sum([a['brier_'+lab] for a in au],axis=0)/n)])
        c = sum((Counter(a['cost']) for a in au),Counter())
        costs.append([p,n,0,c['rgb_frames'],c['crops'],c['kernel_refresh'],sum(a['wall'] for a in au),
                      *np.mean([a['weights'] for a in au],axis=0)])
        groups = sorted({v.rsplit('_c',1)[0] for v in vids})
        intervals = {}
        if p not in ('C2','C5') and len(groups)>1:
            idx = np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            def draws(m):
                by = np.stack([sum(official([t]) for t in tasks[m] if t['video'].rsplit('_c',1)[0]==g) for g in groups])
                return hota(by[idx].sum(1))
            cache = {m:draws(m) for m in ('PARENT',*MODES)}
            for a,b in [('JOINT','PARENT'),('JOINT','FLAT'),('JOINT','SHAM'),('CONTENT','HALF'),
                        ('RECURSIVE','PARENT'),('RECURSIVE','SHRUNK_FLAT'),('RECURSIVE','CONTENT')]:
                interval = np.percentile(cache[a]-cache[b],[2.5,97.5]).tolist()
                ci.append([p,len(groups),a,b,*interval])
                intervals[a+'-'+b] = interval
        per[p] = dict(metrics=vals,intervals=intervals)
    mean = np.mean([r[2:] for r in rows],axis=0).tolist()
    def delta(a,b,directions):
        return [per[p]['metrics'][a]['HOTA']-per[p]['metrics'][b]['HOTA'] for p in directions]
    gates = {m:bool(np.mean(delta(m,'PARENT',PAIRS))>0 and np.mean(delta(m,'FLAT',PAIRS))>0 and max(delta(m,'PARENT',['C3','C4']))>0) for m in ('RECURSIVE','JOINT')}
    name = 'face_binding_tracking_'+scope+'_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=per,units=audits,gates=gates,mean=mean,official=receipt,seal=file_sha(seal)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 双重留出的视觉残差能否提高正式跟踪',
        f'{len(data)} 个方向–视频，同费因果流。RECURSIVE 较强父学生 {mean[-5]:+.3f} HOTA。递归/固定联合两种读出的面板扩展条件分别为 {gates["RECURSIVE"]} / {gates["JOINT"]}。',
        table(['方向','单元','强父',*MODES,'递归−强父','递归−同λ等权','较最强同费','较满单框','较满双视野'],rows+[['宏平均',len(data),*mean]]),
        table(['方向','读出','HOTA','DetA','AssA','IDF1','IDSW'],details),
        table(['方向','读出','切片','恢复 GT 行','丢失 GT 行','新增误报','移除误报'],ed),
        'cold 表示该表达及该物理 ID 在本帧之前均未被购买。逐行匹配使用 IoU≥0.5，与官方多阈值指标分别报告。',
        table(['方向','预报目标','原问题','强父','等权','联合','错配人','递归内容','总递归'],pred),
        table(['方向','原问题','新增VLM','RGB读取帧','人物描述数','残差核刷新帧','各单元重放秒和','平均θ','平均λ'],costs),
        table(['方向','独立原视频','左','右','2.5%','97.5%'],ci),
        '时间包含 CPU 重放与描述读取，未含封存问答原先的 VLM 成本。同帧的多个查询共享一次图像读取。所有同流读出的生成均逐问题复现父策略购买，并逐行核对父输出。全部封存后才做官方评测和 GT 归因。面板 Sports 按原视频聚类，KITTI 仅点估计，全属 DEV。',
        '[预登记](face_binding_tracking_protocol_20261201.md) · [机器结果]('+name+'.json)'])+'\n')
    print(dict(scope=scope,mean=mean,gates=gates),flush=True)


if __name__=='__main__':
    report(sys.argv[1])
