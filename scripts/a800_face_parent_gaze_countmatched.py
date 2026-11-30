"""Reconstruct charged online decisions and match output counts in both directions."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from scripts.a800_face_parent_gaze_full import OUT as FULL,PILOT,SEEN
from scripts.a800_face_parent_gaze import VerifyingGaze,Reader,stream,FEATURES
from scripts.a800_face_chromatic import cases,generation_guard,subset_metadata,mask_from_seal,read,file_sha,atomic_json,seal_mask,verify_predictions,PAIRS
from scripts.a800_face_conditional_transfer import PUBLIC,CONTROLS,KD
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_measurement_tables import table,ci


OUT=FULL.parent/'face_parent_gaze_countmatched_20261201'


class OrderedGaze(VerifyingGaze):
    def emit(self,margin,pred):
        result=super().emit(margin,pred)
        color=self.readouts['COLOR'];baseline=color>0
        votes=self.parents.edge@baseline.astype(np.int32)
        tier=np.where(baseline,0,np.where(votes>0,1,2))
        primary=-np.where(tier==1,votes,color)
        secondary=-np.where(tier==1,margin,0.)
        order=np.lexsort((np.broadcast_to(self.tids,color.shape),secondary,primary,tier),axis=1)
        rank=np.argsort(order,axis=1)
        for sc in [result,self.readouts['ALL'],color]:
            bits=sc>0
            np.testing.assert_array_equal(rank<bits.sum(1)[:,None],bits)
        self.readouts['ORDER']=-rank.astype(np.float32)
        return result


def one(c):
    torch.set_num_threads(1)
    guard=generation_guard();p,v=c['pair'],c['evaluated_video']
    dst=OUT/p/v;dst.mkdir(parents=True,exist_ok=True)
    if (dst/'sealed.json').exists():
        s=read(dst/'sealed.json')
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        return str(dst),file_sha(dst/'sealed.json')
    origin=(PILOT if (p,v) in SEEN else FULL)/'active'/p/v
    # Pending generation is not a prediction. Only a sealed unit may supply the journal.
    while not (origin/'sealed.json').exists():time.sleep(2)
    s=read(origin/'sealed.json');jf=origin/'answers.jsonl'
    assert s['files']['answers.jsonl']==file_sha(jf) and not s['GT_open_attempts']
    rows=[json.loads(l) for l in jf.read_text().splitlines()]
    assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in rows)
    reader=Reader(c)
    def make(*args):return OrderedGaze(*args,reader=reader,batches=None,active=True)
    extra={}
    bits,answers,stats=stream(c,None,dst,journal=rows,ranker_class=make,external_budget=False,feature_root=FEATURES,extra_readouts=extra)
    assert not answers and not guard and stats['actual_calls']==len(rows)
    md=subset_metadata(c['target'],v);obs=np.asarray(md['videos'][v]['observations'])
    pred=bits>0;order=extra['ORDER']
    for name,sc in [('LEARN',bits),('COLOR',extra['COLOR']),('ALL',extra['ALL'])]:
        np.testing.assert_array_equal(sc>0,mask_from_seal(origin/name,md))
    ref=read(KD/'units'/p/v/'sealed.json')
    tasks=[];hashes={}
    for k,tag in CONTROLS.items():
        t=next(t for t in ref['tasks'] if t['method']=='FIXED4800_'+tag+'_MATCH25')
        folder=Path(t['folder']);file=folder/'scores.npy';other=np.load(file,mmap_mode='r').reshape(pred.shape)
        hashes[k]=file_sha(file)
        np.testing.assert_array_equal(other>0,mask_from_seal(folder,md))
        for name,mask in [('P_AT_'+k,project_framewise(order,other>0,obs)),(k+'_AT_P',project_framewise(other,pred,obs))]:
            path=dst/name;path.mkdir(exist_ok=True)
            seal_mask(path,md,mask.ravel(),target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
            tasks.append(dict(pair=p,video=v,folder=str(path),method=name))
    assert not guard
    atomic_json(dst/'sealed.json',dict(tasks=tasks,calls=len(rows),new=0,gt_opens=0,journal=file_sha(jf),source=file_sha(origin/'sealed.json'),kd_scores=hashes))
    return str(dst),file_sha(dst/'sealed.json')


def summary():
    from scripts.a800_face_identity_witness_report import aggregates
    from scripts.a800_face_raw_comparisons import full_metrics
    from scripts.a800_face_stream25_report import official,hota
    master=read(OUT/'before_GT.json');f=read(PUBLIC/'face_parent_gaze_full_20261201.json')['results']
    res={};rows=[]
    for p in sorted(f):
        ds=sorted(Path(d) for d in master if Path(d).parent.name==p)
        vids=[d.name for d in ds];assert vids==f[p]['videos']
        gids=[v.rsplit('_c',1)[0] if p in ('C3','C4') else v for v in vids]
        ids,idx=np.unique(gids,return_inverse=True)
        w=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,idx]
        groups={'LEARN':[dict(pair=p,video=v,method='LEARN',folder=str((PILOT if (p,v) in SEEN else FULL)/'active'/p/v/'LEARN')) for v in vids]}
        for k,tag in CONTROLS.items():
            groups[k]=[next(t for t in read(KD/'units'/p/v/'sealed.json')['tasks'] if t['method']=='FIXED4800_'+tag+'_MATCH25') for v in vids]
            for key in ('P_AT_'+k,k+'_AT_P'):
                groups[key]=[next(t for t in read(d/'sealed.json')['tasks'] if t['method']==key) for d in ds]
        numbers={};bs={}
        for k,ts in groups.items():
            stats=np.stack([official([t]) for t in ts]);m=full_metrics(ts);assert abs(m['HOTA']-aggregates(ts))<1e-10
            numbers[k]=m
            if p not in ('C2','C5'):bs[k]=hota(np.einsum('ij,jkl->ikl',w,stats))
        assert abs(numbers['LEARN']['HOTA']-f[p]['metrics']['active/LEARN']['HOTA'])<1e-10
        detail={}
        for k in CONTROLS:
            row=[p,k]
            for key,l,r in [('P@O−O','P_AT_'+k,k),('P−O@P','LEARN',k+'_AT_P')]:
                delta=numbers[l]['HOTA']-numbers[r]['HOTA']
                interval=np.percentile(bs[l]-bs[r],[2.5,97.5]).tolist() if bs else None
                detail[k+' '+key]=dict(delta=delta,interval=interval)
                row.extend([delta,ci(interval)])
            rows.append(row)
        res[p]=dict(metrics=numbers,contrasts=detail)
    atomic_json(PUBLIC/'face_parent_gaze_countmatched_20261201.json',dict(results=res,root=str(OUT),master=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_parent_gaze_countmatched_report_20261201.md').write_text('# 相同人数下，哪种排序更好\n\n'+
        table(['方向','KD 对照 O','P@O 减 O','95% CI','P 减 O@P','95% CI'],rows)+
        '\n\nP 为完整在线定向注视、按教师校准的读出。正值表示在同一逐帧逐句人数下 P 排序更好。以各自输出数截取原顺序时，全部 148 单元逐行复现已封存的 P 以及三项 KD 掩码。没有新增教师调用；独立官方评测只在新预测封存后进行。\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['generate','evaluate','report']);a=ap.parse_args()
    if a.phase=='generate':
        def ready(c):
            p,v=c['pair'],c['evaluated_video']
            if (p,v) in SEEN:return (0,0)
            return (1 if (FULL/'active'/p/v/'sealed.json').exists() else 2,c['logical_budget'])
        with ProcessPoolExecutor(12) as pool:m=dict(pool.map(one,sorted(cases(),key=ready)))
        assert len(m)==148
        atomic_json(OUT/'before_GT.json',m)
    elif a.phase=='evaluate':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        ts=[]
        for d,h in read(OUT/'before_GT.json').items():
            s=Path(d)/'sealed.json';assert file_sha(s)==h;ts+=read(s)['tasks']
        atomic_json(OUT/'official_eval.json',evaluate_many(ts,max_workers=12))
    else:summary()

