"""Retain original counts until an expression has received its own first teacher answer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from flex_uda.a100.mechanism import generation_guard,PAIRS
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_paid_prevalence import OUT,RAW,PUBLIC,read,atomic_json,file_sha


def one(u):
    guard=generation_guard()
    t=u['tasks'][0]
    pair,v=t['pair'],t['video']
    model,target=PAIRS[pair]
    base=RAW/pair/v
    assert file_sha(base/'answers.jsonl')==u['source_answers_sha']
    earliest={}
    with (base/'answers.jsonl').open() as stream:
        for line in stream:
            a=json.loads(line)
            assert a['video_id']==v and max(a['causal_frames'])<=a['frame_id']
            earliest.setdefault(a['query_id'],a['frame_id'])
    md=subset_metadata(target,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    key=lambda x:tuple(int(float(y)) for y in x.split(',',2)[:2])
    lookup={key(row):i for i,row in enumerate(bank['lines'])}
    assert len(lookup)==len(obs)
    original=verify_predictions(base/'DIRECT')['episodes']
    adjusted=verify_predictions(OUT/pair/v/'PAID_QUERY')['episodes']
    masks=[]
    for old,new,ep in zip(original,adjusted,md['episodes'],strict=True):
        q=ep['expression_id']
        assert new['expression']==q==old['expression']
        boundaries=obs[:,0]>=earliest[q] if q in earliest else np.zeros(len(obs),bool)
        mask=np.zeros(len(obs),bool)
        for rows,valid in [(old,~boundaries),(new,boundaries)]:
            idx=np.array([lookup[key(l)] for l in Path(rows['prediction_path']).read_text().splitlines()],int)
            mask[idx[valid[idx]]]=True
        masks.append(mask)
    dest=OUT/pair/v/'OWN_EVIDENCE'
    dest.mkdir(exist_ok=True)
    seal_mask(dest,md,np.concatenate(masks),target=target,model=model,method='OWN_EVIDENCE',GT_open_attempts=len(guard))
    assert not guard
    return dict(pair=pair,video=v,folder=str(dest),method='OWN_EVIDENCE')


def generate():
    units=read(OUT/'six_sealed_before_GT.json')['units']
    with ProcessPoolExecutor(8) as proc:
        tasks=list(proc.map(one,units))
    assert len(tasks)==148
    for t in tasks:
        verify_predictions(Path(t['folder']))
    atomic_json(OUT/'own_evidence_seal.json',dict(tasks=tasks,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    p=OUT/'own_evidence_seal.json'
    tasks=read(p)['tasks']
    evaluate_many(tasks,max_workers=14)
    results={}
    for pair in PAIRS:
        items=sorted([t for t in tasks if t['pair']==pair],key=lambda t:t['video'])
        data={}
        for method in ['OWN_EVIDENCE','DIRECT','PAID_QUERY']:
            metrics=[]
            for t in items:
                path=(RAW if method=='DIRECT' else OUT)/pair/t['video']/method
                metrics.append(official([dict(t,folder=str(path),method=method)]))
            data[method]=np.stack(metrics)
        n=len(items)
        weights=np.stack([np.bincount(a,minlength=n) for a in np.random.RandomState(0).randint(0,n,(2000,n))]) if n>4 else None
        vals={m:float(hota(x.sum(0))) for m,x in data.items()}
        cis={}
        if weights is not None:
            sampled={m:hota(np.einsum('bv,vij->bij',weights,x)) for m,x in data.items()}
            cis={m:np.percentile(sampled['OWN_EVIDENCE']-s,[2.5,97.5]).tolist() for m,s in sampled.items()}
        results[pair]=dict(HOTA=vals,paired_95=cis if weights is not None else None)
    atomic_json(PUBLIC/'face_paid_evidence_gate_20261201.json',dict(results=results,path=str(p),sha=file_sha(p),
                GT_open_attempts=0,new_teacher_calls=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    globals()[p.parse_args().phase]()
