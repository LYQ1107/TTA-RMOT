"""Confirm the fixed visual pair readout on original, causally replayed paid streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from pathlib import Path
import time

import torch
import numpy as np
from scripts.a800_face_pair_decision import (PairGaze,corrected,OUT as FIRST,LIVE,PILOT,SEEN,Reader,FEATURES,stream,
    cases,generation_guard,verify_predictions,read,file_sha,atomic_json,subset_metadata,mask_from_seal,seal_mask,PAIRS,
    EXPECTED_WEIGHT_SHA,PUBLIC,KD,CONTROLS)
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_measurement_tables import table,ci

OUT=LIVE.parent/'face_pair_visual_full_20261201'
KEYS=('BASE','VISUAL','HALF','JOINT','V_COUNT','V_RANK')


class OrderedPair(PairGaze):
    def emit(self,margin,pred):
        super().emit(margin,pred)
        vals=self.readouts
        base=vals['BASE']>0
        color=self.color_score
        hits=color>0
        votes=self.parents.edge@hits.astype(np.int32)
        tier=np.where(hits,0,np.where(votes>0,1,2))
        oldorder=np.lexsort((np.broadcast_to(self.tids,color.shape),-np.where(tier==1,margin,0.),
                            -np.where(tier==1,votes,color),tier),axis=1)
        rank=np.argsort(oldorder,axis=1)
        selected=vals['VISUAL']>0
        assert np.array_equal(rank<base.sum(1)[:,None],base)
        scores=-rank.astype('float32')-(~selected)*len(self.tids)
        self.readouts={key:vals[key] for key in ('BASE','VISUAL','HALF','JOINT')}
        for name,weights in [('V_COUNT',(1.,0.)),('V_RANK',(0.,1.))]:
            m=corrected(base,self.final_pair,self.final_visual,np.array(weights),self.tids) if len(self.tids)>1 else base
            self.readouts[name]=np.where(m,1.,-1.)
        self.readouts['ORDER']=scores
        return vals['VISUAL']


def one(c):
    torch.set_num_threads(1)
    guard=generation_guard();p,v=c['pair'],c['evaluated_video'];d=OUT/p/v
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        s=read(d/'sealed.json')
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        return str(d),file_sha(d/'sealed.json')
    original=(PILOT if (p,v) in SEEN else LIVE)/'active'/p/v
    old=read(original/'sealed.json');journal=original/'answers.jsonl'
    assert old['weight']==EXPECTED_WEIGHT_SHA and not old['GT_open_attempts'] and old['files']['answers.jsonl']==file_sha(journal)
    rows=[json.loads(s) for s in journal.read_text().splitlines()]
    assert all(not r['cache_hit'] and max(r['causal_frames'])<=r['frame_id'] for r in rows)
    def make(*args):return OrderedPair(*args,reader=Reader(c),batches=None,paired=False)
    start=time.perf_counter();extra={}
    z,paid,stats=stream(c,None,d,journal=rows,ranker_class=make,feature_root=FEATURES,external_budget=False,extra_readouts=extra)
    assert not paid and stats['actual_calls']==len(rows) and not guard
    md=subset_metadata(c['target'],v)
    obs=np.asarray(md['videos'][v]['observations'])
    masks={k:extra[k]>0 for k in KEYS}
    np.testing.assert_array_equal(z>0,masks['VISUAL'])
    np.testing.assert_array_equal(mask_from_seal(original/'LEARN',md),masks['BASE'])
    if (p,v) in SEEN:
        for key in ('BASE','VISUAL','HALF','JOINT'):
            np.testing.assert_array_equal(mask_from_seal(FIRST/'original'/p/v/key,md),masks[key])
    order=extra['ORDER'];proposed=masks['VISUAL']
    np.testing.assert_array_equal(project_framewise(order,proposed,obs),proposed)
    kd=read(KD/'units'/p/v/'sealed.json')
    for tag,model in CONTROLS.items():
        t=next(t for t in kd['tasks'] if t['method']=='FIXED4800_'+model+'_MATCH25')
        path=Path(t['folder']);op=np.load(path/'scores.npy',mmap_mode='r').reshape(z.shape)
        bits=op>0
        np.testing.assert_array_equal(bits,mask_from_seal(path,md))
        np.testing.assert_array_equal(bits,project_framewise(op,bits,obs))
        masks['P_AT_'+tag]=project_framewise(order,bits,obs)
        masks[tag+'_AT_P']=project_framewise(op,proposed,obs)
    tasks=[]
    for k,m in masks.items():
        path=d/k;path.mkdir(exist_ok=True)
        seal_mask(path,md,m.ravel(),target=c['target'],model=PAIRS[p][0],method=k,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=k,folder=str(path)))
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,calls=len(rows),source=file_sha(original/'sealed.json'),journal=file_sha(journal),
        seconds=time.perf_counter()-start,GT_open_attempts=len(guard),new_teacher_calls=0))
    return str(d),file_sha(d/'sealed.json')


def report():
    from scripts.a800_face_identity_witness_report import aggregates
    from scripts.a800_face_raw_comparisons import full_metrics
    from scripts.a800_face_stream25_report import official,hota
    from scripts.a800_face_full_budget_fixed4800 import OUT as KDFULL
    outcomes={};rows=[];detail=[];cm=[];bygroup=[]
    expected=read(PUBLIC/'face_parent_gaze_conclusion_20261201.json')['results']
    for p in sorted(PAIRS):
        videos=sorted(c['evaluated_video'] for c in cases() if c['pair']==p)
        units=[read(OUT/p/v/'sealed.json') for v in videos]
        groups={k:[next(t for t in s['tasks'] if t['method']==k) for s in units] for k in [t['method'] for t in units[0]['tasks']]}
        for tag,kind in CONTROLS.items():
            for budget,source,part in [('25',KD,'MATCH25'),('100',KDFULL,'FULL')]:
                groups[budget+'/'+tag]=[next(t for t in read(source/'units'/p/v/'sealed.json')['tasks'] if t['method']=='FIXED4800_'+kind+'_'+part) for v in videos]
        clusters=np.array([v.split('_c')[0] if p in ('C3','C4') else v for v in videos])
        info={};metrics={k:full_metrics(tasks) for k,tasks in groups.items()}
        stats={k:np.stack([official([t]) for t in tasks]) for k,tasks in groups.items()}
        assert abs(metrics['BASE']['HOTA']-expected[p]['primary'])<1e-9
        for n,tasks in groups.items():assert abs(metrics[n]['HOTA']-aggregates(tasks))<1e-9
        for cohort,keep in [('all',np.ones(len(videos),bool)),('pilot',np.array([(p,v) in SEEN for v in videos])),('remaining',np.array([(p,v) not in SEEN for v in videos]))]:
            ids,idx=np.unique(clusters[keep],return_inverse=True)
            w=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,idx]
            values={k:float(hota(x[keep].sum(0))) for k,x in stats.items()}
            bs={k:hota(np.einsum('ij,jkl->ikl',w,x[keep])) for k,x in stats.items()} if p not in ('C2','C5') and len(ids)>1 else {}
            best=max(('25/'+tag for tag in CONTROLS),key=values.get)
            full=max(('100/'+tag for tag in CONTROLS),key=values.get)
            def contrast(l,r):
                return dict(delta=values[l]-values[r],ci=np.percentile(bs[l]-bs[r],[2.5,97.5]).tolist() if bs else None)
            pairs=[('VISUAL','BASE'),('VISUAL','JOINT'),('VISUAL',best),('VISUAL',full)]
            for tag in CONTROLS:pairs.extend([('P_AT_'+tag,'25/'+tag),('VISUAL',tag+'_AT_P')])
            effects={a+' minus '+b:contrast(a,b) for a,b in pairs}
            info[cohort]=dict(n=int(keep.sum()),values=values,effects=effects,strongest=best,full=full)
            bygroup.append([p,cohort,int(keep.sum()),values['BASE'],values['VISUAL'],values[best],
                values['VISUAL']-values['BASE'],ci(effects['VISUAL minus BASE']['ci']),values['VISUAL']-values[best]])
            if cohort=='all':
                rows.append([p,values['BASE'],values['VISUAL'],values['JOINT'],values['25/SINGLE'],values[best],values[full],
                    values['VISUAL']-values[best],values['VISUAL']-values[full]])
                detail.append([p,values['V_COUNT'],values['V_RANK'],values['VISUAL'],metrics['VISUAL']['DetA'],metrics['VISUAL']['AssA'],metrics['VISUAL']['IDF1'],metrics['VISUAL']['IDSW']])
                for tag in CONTROLS:
                    a=effects['P_AT_'+tag+' minus 25/'+tag];b=effects['VISUAL minus '+tag+'_AT_P']
                    cm.append([p,tag,a['delta'],ci(a['ci']),b['delta'],ci(b['ci'])])
        outcomes[p]=dict(metrics=metrics,cohorts=info)
    mean=np.mean([r[1:] for r in rows],axis=0)
    rows.append(['六方向等权',*mean])
    master=read(OUT/'before_GT.json')
    atomic_json(PUBLIC/'face_pair_visual_full_20261201.json',dict(results=outcomes,summary=mean.tolist(),root=str(OUT),seal=file_sha(OUT/'before_GT.json'),episodes=3506,units=len(master['units'])))
    (PUBLIC/'face_pair_visual_full_report_20261201.md').write_text('\n\n'.join([
        '# 把边界二人的视觉读出放回全部付费流',
        f'六方向等权：原方案 {mean[0]:.3f}，先导选出的固定视觉读出 {mean[1]:.3f}，相对同费最强 {mean[-2]:+.3f}，相对满预算最强 {mean[-1]:+.3f}。学生严格按原策略在每帧回答之前生成问题，全部 14,038 次既有真实问答按批复现；新增教师调用零。',
        table(['方向','原输出','固定视觉','两维递归','同费单框','同费最强','满预算最强','减同费最强','减满费最强'],rows),
        table(['方向','固定视觉只改人数','只改二人顺序','联合','DetA','AssA','IDF1','IDSW'],detail),
        '## 先导和另 128 个确认单元',
        table(['方向','子集','单元','原输出','固定视觉','同费最强','减原输出','配对 95% CI','减同费最强'],bygroup),
        '## 三种同费蒸馏的严格逐帧等人数排序检验',
        table(['方向','对照 O','P@O−O','95% CI','P−O@P','95% CI'],cm),
        '固定视觉读出根据先导结果提名；另 128 单元用于确认此次读出，整个数据集仍属于既有 DEV。100% 普通对照使用原 9,352 维和 4,800 步。KITTI 按规定仅列点估计。各行的本身人数与预测一致性均在评测前核实；所有 TrackEval 结果独立按官方充分统计量复算。[注册口径](face_pair_visual_full_protocol_20261201.md) · [机器表](face_pair_visual_full_20261201.json)'])+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['generate','evaluate','report']);a=p.parse_args()
    if a.phase=='generate':
        with ProcessPoolExecutor(10) as pool:units=dict(pool.map(one,sorted(cases(),key=lambda c:-c['logical_budget'])))
        tasks=[];n=0
        for d,h in units.items():
            f=Path(d)/'sealed.json';assert file_sha(f)==h
            s=read(f);n+=s['calls'];tasks+=s['tasks']
        assert len(units)==148 and n==14038 and len(tasks)==148*12
        atomic_json(OUT/'before_GT.json',dict(units=units,tasks=tasks,calls=n))
    elif a.phase=='evaluate':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        master=read(OUT/'before_GT.json')
        assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
        atomic_json(OUT/'official_eval.json',evaluate_many(master['tasks'],max_workers=12))
    else:report()

