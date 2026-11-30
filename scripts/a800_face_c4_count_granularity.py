"""C4 DEV diagnostic: transfer the comparator's mass at three coarser granularities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import generation_guard,PAIRS
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_stream25 import PUBLIC,V6,cases,read
from scripts.a800_face_stream25_counts import RAW,RAW_COUNTS,KD

OUT=V6.parent/'face_c4_count_granularity_20261201'


def one(video):
    guard=generation_guard()
    model,target=PAIRS['C4']
    root=OUT/video
    root.mkdir(parents=True,exist_ok=True)
    src=RAW/'C4'/video
    assert file_sha(src/'scores.npy')==read(src/'sealed.json')['scores_sha']
    scores=np.load(src/'scores.npy',mmap_mode='r')
    kd=read(KD/'units'/'C4'/video/'sealed.json')
    ctl=next(t for t in kd['tasks'] if t['method']=='FIXED4800_POOLED_FACE_MATCH25')
    cp=Path(ctl['folder'])
    seal=verify_predictions(cp)
    donor=np.load(cp/'scores.npy',mmap_mode='r').reshape(scores.shape)>0
    md=subset_metadata(target,video)
    bank=md['videos'][video]
    # The hashed predictions, including track IDs and frames, must agree with the score donor.
    for row,bits in zip(seal['episodes'],donor,strict=True):
        assert Path(row['prediction_path']).read_text().splitlines()==[bank['lines'][i] for i in np.flatnonzero(bits)]
    qrate=donor.mean(axis=1)
    rate=float(qrate.mean())
    obs=np.asarray(bank['observations'])
    masks={k:np.zeros(scores.shape,bool) for k in ('VIDEO_RATE','QUERY_RATE','FRAME_RATE')}
    for frame in np.unique(obs[:,0]):
        ids=np.flatnonzero(obs[:,0]==frame)
        order=np.argsort(-scores[:,ids],axis=1,kind='stable')
        rank=np.argsort(order,axis=1)
        for name,r in [('VIDEO_RATE',rate),('QUERY_RATE',qrate),('FRAME_RATE',donor[:,ids].mean())]:
            count=np.floor(len(ids)*np.broadcast_to(r,qrate.shape)+.5).astype(int)
            masks[name][:,ids]=rank<count[:,None]
    tasks=[]
    for name,mask in masks.items():
        path=root/name
        path.mkdir(exist_ok=True)
        seal_mask(path,md,mask.ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
        tasks.append(dict(folder=str(path),method=name,pair='C4',video=video))
    assert not guard
    return tasks


def generate():
    videos=sorted(c['evaluated_video'] for c in cases() if c['pair']=='C4')
    assert len(videos)==45
    with ProcessPoolExecutor(6) as proc:
        tasks=[t for group in proc.map(one,videos) for t in group]
    for t in tasks:
        verify_predictions(Path(t['folder']))
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    from scripts.a800_face_stream25_report import hota
    p=OUT/'all_sealed_before_GT.json'
    tasks=read(p)['tasks']
    assert len(tasks)==135
    evaluate_many(tasks,max_workers=12)
    for video in sorted({t['video'] for t in tasks}):
        for folder,key in [(RAW/'C4'/video,'DIRECT'),(RAW_COUNTS/'C4'/video,'MAIN_AT_POOLED'),
                           (KD/'units'/'C4'/video,'FIXED4800_POOLED_FACE_MATCH25')]:
            tasks.append(next(t for t in read(folder/'sealed.json')['tasks'] if t['method']==key))
    results=pool(tasks)
    vectors={}
    for t in tasks:
        one=next(iter(pool([t]).values()))
        vectors.setdefault(t['method'],{})[t['video']]=[one['numerator'],one['denominator']]
    weights=np.stack([np.bincount(a,minlength=45) for a in np.random.RandomState(0).randint(0,45,(2000,45))])
    sample={name:hota(np.einsum('bv,vij->bij',weights,[arr[v] for v in sorted(arr)])) for name,arr in vectors.items()}
    cis={m:np.percentile(a-sample['DIRECT'],[2.5,97.5]).tolist() for m,a in sample.items()}
    rows={m:sum(read(Path(t['folder'])/'predictions_seal.json')['prediction_rows'] for t in tasks
                if t['method']==m) for m in sample}
    atomic_json(PUBLIC/'face_c4_count_granularity_20261201.json',dict(
        results={k.removeprefix('C4/'):{s:r[s] for s in ['HOTA','videos','episodes']} for k,r in results.items()},
        rows=rows,paired_95_vs_direct=cis,sha=file_sha(p),path=str(p),new_teacher_calls=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    globals()[p.parse_args().phase]()
