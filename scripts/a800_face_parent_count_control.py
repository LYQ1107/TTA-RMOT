"""Rotate additions only among remaining eligible identities, preserving every count exactly."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import numpy as np

from scripts.a800_face_parent_witness import OUT as PARENT,COLOR,cases,subset_metadata,read,file_sha,atomic_json,table,ci,PUBLIC,mask_from_seal,generation_guard,seal_mask,verify_predictions,PAIRS

OUT=PARENT.parent/'face_parent_count_control_20261201'


def unit(c):
    guard=generation_guard();p,v=c['pair'],c['evaluated_video'];md=subset_metadata(c['target'],v)
    receipt=read(PARENT/p/v/'sealed.json')
    dst=OUT/p/v;dst.mkdir(parents=True,exist_ok=True)
    if (dst/'sealed.json').exists():
        for t in read(dst/'sealed.json')['tasks']:verify_predictions(Path(t['folder']))
        return str(dst),file_sha(dst/'sealed.json')
    base=mask_from_seal(COLOR/'replay'/p/v/'COLOR',md)
    obs=np.asarray(md['videos'][v]['observations'])
    frames=defaultdict(list)
    for i,(t,tr) in enumerate(obs):frames[t].append(i)
    tasks=[];changes={}
    for name in ('ALL','LEARN'):
        orig=next(t for t in receipt['tasks'] if t['method']==name)
        src=Path(orig['folder']);bits=mask_from_seal(src,md)
        assert not (base&~bits).any()
        result=bits.copy()
        for indices in frames.values():
            ix=np.asarray(indices);ix=ix[np.argsort(obs[ix,1],kind='stable')]
            baseline=base[:,ix];added=bits[:,ix]&~baseline
            affected=np.flatnonzero(added.any(1)&~(added|baseline).all(1))
            for q in affected:
                eligible=ix[~baseline[q]]
                result[q,eligible]=np.roll(bits[q,eligible],1)
            assert np.array_equal(bits[:,ix].sum(1),result[:,ix].sum(1))
        changes[name]=int((bits&~result).sum())
        folder=src
        if changes[name]:
            folder=dst/(name+'_CM');folder.mkdir(exist_ok=True)
            seal_mask(folder,md,result.ravel(),target=c['target'],model=PAIRS[p][0],method=name+'_CM',GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=name+'_CM',folder=str(folder)))
    assert not guard
    atomic_json(dst/'sealed.json',dict(tasks=tasks,exchanged=changes,GT_open_attempts=0,parent=file_sha(PARENT/p/v/'sealed.json')))
    return str(dst),file_sha(dst/'sealed.json')


def summarize():
    from scripts.a800_face_raw_comparisons import full_metrics
    from scripts.a800_face_stream25_report import official,hota
    from scripts.a800_face_identity_witness_report import aggregates
    parent=read(PUBLIC/'face_parent_witness_20261201.json')['results']
    master=read(OUT/'before_GT.json')
    rows=[];output={}
    for p in sorted(parent):
        us=sorted(Path(d) for d in master if Path(d).parent.name==p)
        vids=[d.name.rsplit('_c',1)[0] if p in ('C3','C4') else d.name for d in us]
        ids,ix=np.unique(vids,return_inverse=True)
        w=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,ix]
        output[p]={}
        for k in ('ALL','LEARN'):
            real=[next(t for t in read(PARENT/p/d.name/'sealed.json')['tasks'] if t['method']==k) for d in us]
            cm=[next(t for t in read(d/'sealed.json')['tasks'] if t['method']==k+'_CM') for d in us]
            a,b=[np.stack([official([t]) for t in ts]) for ts in (real,cm)]
            gap=float(hota(a.sum(0))-hota(b.sum(0)));m=full_metrics(cm)
            assert abs(m['HOTA']-aggregates(cm))<1e-10
            obs=sum(read(d/'sealed.json')['exchanged'][k] for d in us)
            interval=None if p in ('C2','C5') else np.percentile(hota(np.einsum('ij,jkl->ikl',w,a))-hota(np.einsum('ij,jkl->ikl',w,b)),[2.5,97.5]).tolist()
            realH=parent[p]['metrics'][k]['HOTA'];assert abs(realH-m['HOTA']-gap)<1e-10
            output[p][k]=dict(gap=gap,interval=interval,exchange=obs,shuffled=m,real=realH)
            rows.append([p,k,realH,m['HOTA'],gap,ci(interval),obs])
    atomic_json(PUBLIC/'face_parent_count_control_20261201.json',dict(results=output,root=str(OUT),master=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_parent_count_control_report_20261201.md').write_text('# 泛称补入的物理身份与逐帧数量分解\n\n'+table(['方向','读出','原身份','原人数，错身份','身份落点收益','视频聚类 95% CI','被换出行数'],rows)+'\n\n只交换原底座未选的候选，逐帧逐句人数完全相同。所报补入行数可有跨表达重复。本表是对已封存方法进行的额外开发集诊断。\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['generate','evaluate','report']);a=ap.parse_args()
    if a.phase=='generate':
        with ProcessPoolExecutor(10) as w:m=dict(w.map(unit,cases()))
        assert len(m)==148
        atomic_json(OUT/'before_GT.json',m)
    elif a.phase=='evaluate':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        tasks={}
        for d,h in read(OUT/'before_GT.json').items():
            s=Path(d)/'sealed.json';assert file_sha(s)==h
            for t in read(s)['tasks']:tasks[t['folder']]=t
        atomic_json(OUT/'official_eval.json',evaluate_many(list(tasks.values()),max_workers=12))
    else:summarize()

