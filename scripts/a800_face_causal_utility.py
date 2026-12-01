"""Replay the paid stream, sealing all causal utility decoders before evaluation."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit
from flex_uda.active.causal_hota_utility import contract,decode
from flex_uda.active.opposed_exchange import Trust
from scripts.a800_face_spatial_factor import (ROOT as PREVIOUS,EDGE,PAIRS,cohort,read,file_sha,atomic_json,metadata,
    subset_metadata,margin_bank,mask_from_seal,student_probability,generation_guard,seal_mask,verify_predictions,countmatch)

ROOT=PREVIOUS.parent/'face_causal_utility_20261201'
MODES=('DETECTION','ASSOCIATION','HALF','ONLINE','ONLINE_AT_PARENT','PARENT_AT_ONLINE')


def schedule(journal,qids,frames):
    groups=defaultdict(list)
    for a in journal:
        assert max(a['causal_frames'])<=a['frame_id']
        groups[a['frame_id']].append(a)
    local=defaultdict(lambda:[1.,2.]);global_=defaultdict(lambda:[1.,2.])
    weights=[]; history=[]; trust=Trust()
    for f in frames:
        weights.append(trust.weight)
        region=[];mem=[];obs=[]
        for a in groups[f]:
            q=qids[a['query_id']];key=q,a['track_id']
            if key in local:
                region.append(global_[q][0]/global_[q][1])
                mem.append(local[key][0]/local[key][1]);obs.append(a['probability'])
        if obs:
            x,y,z=map(np.array,(region,mem,obs))
            trust.update(x,y,z)
            history.append(dict(frame=int(f),checks=len(obs),enter=weights[-1],next=trust.weight,
                    query_error=float(((x-z)**2).sum()),identity_error=float(((y-z)**2).sum())))
        for a in groups[f]:
            q=qids[a['query_id']]
            for val in (local[q,a['track_id']],global_[q]):
                val[0]+=a['probability'];val[1]+=1
    return np.asarray(weights),history


def run(c):
    start=time.perf_counter();guard=generation_guard()
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=ROOT/p/v;d.mkdir(exist_ok=True,parents=True)
    parent=EDGE/'RSI'/p/v;s=read(parent/'sealed.json')
    assert file_sha(parent/'actions.json')==s['files']['actions.json'] and s['GT_open_attempts']==0
    md=subset_metadata(t,v)
    base=mask_from_seal(parent/'LEARNED',md)
    eps=[e for e in metadata(t)['episodes'] if e['video_id']==v]
    starts=np.array([e['start'] for e in eps])
    bank=margin_bank(t,PAIRS[p][0])
    b=student_probability(base,expit(bank[starts[:,None]+np.arange(base.shape[1])].astype(float)))
    obs=np.asarray(md['videos'][v]['observations'])
    frames,counts=np.unique(obs[:,0],return_counts=True)
    ends=np.cumsum(counts);order=np.argsort(obs[:,0],kind='stable')
    _,ids=np.unique(obs[:,1],return_inverse=True)
    weights,history=schedule(read(parent/'actions.json'),{e['expression_id']:i for i,e in enumerate(eps)},frames)
    masks={}
    for m,w in zip(MODES[:4],[np.zeros(len(frames)),np.ones(len(frames)),np.full(len(frames),.5),weights]):
        out,score=decode(b,ids,order,ends,w)
        masks[m]=out
    matched=[base.copy(),base.copy()]
    for ix in np.split(order,ends[:-1]):
        people=obs[ix,1];a=out[:,ix];src=base[:,ix]
        matched[0][:,ix]=countmatch(a,score[:,ix],people,src)
        matched[1][:,ix]=countmatch(src,b[:,ix],people,a)
        assert np.array_equal(matched[0][:,ix].sum(1),src.sum(1)) and np.array_equal(matched[1][:,ix].sum(1),a.sum(1))
    masks.update(zip(MODES[4:],matched))
    tasks=[]
    for m,mask in masks.items():
        folder=d/m
        seal_mask(folder,md,mask.ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=p,video=v,method=m,folder=str(folder)))
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,gt=len(guard),calls=s['calls'],history=history,seconds=time.perf_counter()-start,
                                   parent=file_sha(parent/'LEARNED'/'predictions_seal.json'),episodes=len(eps)))
    return str(d),file_sha(d/'sealed.json'),tasks


def main(scope):
    contract()
    with ProcessPoolExecutor(10) as ex:
        units=list(ex.map(run,cohort(scope)))
    atomic_json(ROOT/(scope+'_seal.json'),dict(units={k:h for k,h,_ in units},tasks=[t for _,_,ts in units for t in ts]))


if __name__=='__main__':
    main(sys.argv[1])
