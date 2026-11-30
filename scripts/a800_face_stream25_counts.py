"""Count-projected rankings for fresh causal FACE versus full-width historical KD."""
import argparse
import json
from pathlib import Path
import numpy as np

from flex_uda.a100.mechanism import PAIRS,generation_guard
from flex_uda.presence.predictions import seal_mask,verify_predictions
from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_stream25_kd import cases,FRESH,OUT as KD,read,V6,PUBLIC

OUT=V6.parent/'face_stream25_countmatched_20261130'
CONTROLS={'SINGLE':'SOFT_KD_SINGLE','FACE':'SOFT_KD_FACE','POOLED':'POOLED_FACE'}


def project_framewise(scores,donor,obs):
    out=np.zeros(donor.shape,dtype=bool)
    for frame in np.unique(obs[:,0]):
        ids=np.flatnonzero(obs[:,0]==frame)
        k=donor[:,ids].sum(axis=1)
        order=np.argsort(-scores[:,ids],axis=1,kind='stable')
        local=np.zeros_like(order,dtype=bool)
        np.put_along_axis(local,order,np.arange(len(ids))[None,:]<k[:,None],axis=1)
        assert np.array_equal(local.sum(1),k)
        out[:,ids]=local
    return out


def gen(pair,video):
    guard=generation_guard()
    src=FRESH/pair/video
    fresh=read(src/'sealed.json')
    refs=read(KD/'units'/pair/video/'sealed.json')
    assert fresh['fresh_same_frame'] and fresh['cost']['cache_hits']==0
    assert file_sha(src/'scores.npy')==fresh['scores_sha'] and fresh['stats']['actual_calls']==refs['calls']
    scores=np.load(src/'scores.npy',mmap_mode='r')
    model,target=PAIRS[pair]
    md=subset_metadata(target,video)
    obs=np.asarray(md['videos'][video]['observations'])
    tasks=[]
    for tag,kind in CONTROLS.items():
        ref=next(t for t in refs['tasks'] if t['method']==f'FIXED4800_{kind}_MATCH25')
        verify_predictions(Path(ref['folder']))
        other=np.load(Path(ref['folder'])/'scores.npy',mmap_mode='r').reshape(scores.shape)
        for name,result in [('MAIN_AT_'+tag,project_framewise(scores,other>0,obs)),
                            (tag+'_AT_MAIN',project_framewise(other,scores>0,obs))]:
            p=OUT/pair/video/name
            p.mkdir(exist_ok=True,parents=True)
            seal_mask(p,md,result.ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
            tasks.append(dict(pair=pair,video=video,method=name,folder=str(p)))
    assert not guard
    atomic_json(OUT/pair/video/'sealed.json',dict(tasks=tasks,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    items=cases()
    tasks=[t for c in items for t in read(OUT/c['pair']/c['evaluated_video']/'sealed.json')['tasks']]
    assert len(tasks)==888
    for t in tasks: verify_predictions(Path(t['folder']))
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks))
    evaluate_many(tasks,max_workers=12)
    aggregate=pool(tasks)
    atomic_json(PUBLIC/'face_stream25_counts_20261130.json',dict(results=aggregate,seal_sha=file_sha(OUT/'all_sealed_before_GT.json')))


def contract():
    from scripts.a100_factor_rsi_primary_quality import projection
    rng=np.random.RandomState(0)
    obs=np.array([(t,k) for t,n in enumerate([8,1,13,2]) for k in range(n)])
    scores=rng.randint(-1,2,size=(11,len(obs)))
    donor=rng.rand(*scores.shape)>.5
    donor[0]=False
    donor[1]=True
    assert np.array_equal(project_framewise(scores,donor,obs),projection(scores,donor,obs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['contract','generate','evaluate'])
    p.add_argument('--pair')
    p.add_argument('--video')
    a=p.parse_args()
    if a.phase=='contract':contract()
    elif a.phase=='generate':gen(a.pair,a.video)
    else:evaluate()
