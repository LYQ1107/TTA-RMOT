"""Decode physical attribute states from all parsed current-frame questions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from scipy.special import expit

from flex_uda.active.semantic_states import contract,dictionary,select
from scripts.a800_face_entailment import (ROOT as GRAPH,cohort,read,file_sha,atomic_json,metadata,subset_metadata,
    margin_bank,mask_from_seal,student_probability,PAIRS,EDGE,Trust,generation_guard,seal_mask,verify_predictions,countmatch)

ROOT=GRAPH.parent/'face_semantic_states_20261201'
MODES=('ONE','UNION','ONE_QUERY','RECURSIVE','RECURSIVE_AT_PARENT','PARENT_AT_RECURSIVE')


def run(c):
    guard=generation_guard();start=time.perf_counter()
    p,v,t=c['pair'],c['evaluated_video'],c['target'];src=GRAPH/p/v
    assert file_sha(src/'sealed.json')==read(GRAPH/'full_seal.json')['units'][str(src)]
    s=read(src/'sealed.json');md=subset_metadata(t,v)
    base=mask_from_seal(Path(s['parent']['folder']),md)
    eps=[e for e in metadata(t)['episodes'] if e['video_id']==v]
    qids=[e['expression_id'] for e in eps]
    assert qids==[e['expression_id'] for e in md['episodes']]
    tags=[a['predicates'] for a in s['descriptions']]
    ix=np.array([i for i,x in enumerate(tags) if x],dtype=int)
    tags=[frozenset(tags[i]) for i in ix]
    assert len(ix)>0
    raw=margin_bank(t,PAIRS[p][0]);off=np.array([eps[i]['start'] for i in ix])[:,None]+np.arange(base.shape[1])
    original=base[ix]
    prob=student_probability(original,expit(raw[off].astype(float)))
    one=dictionary(tags,False);both=dictionary(tags,True)
    mode_one=select(one,prob);mode_both=select(both,prob)
    qi=prob.argmax(0)
    single=np.zeros_like(mode_one);jj=np.arange(prob.shape[1]);single[qi,jj]=prob[qi,jj]>.5
    obs=np.array(md['videos'][v]['observations']);where={tuple(e):i for i,e in enumerate(obs)}
    paid=defaultdict(list);mapping={qids[j]:i for i,j in enumerate(ix)}
    a=EDGE/'RSI'/p/v;assert file_sha(a/'actions.json')==read(a/'sealed.json')['files']['actions.json']
    for x in read(a/'actions.json'):
        assert max(x['causal_frames'])<=x['frame_id']
        if x['query_id'] in mapping:
            f=x['frame_id'];prev=where.get((f-1,x['track_id']))
            if prev is not None:paid[f].append((mapping[x['query_id']],prev,x['probability']))
    blocks=np.split(np.argsort(obs[:,0],kind='stable'),np.cumsum(np.unique(obs[:,0],return_counts=True)[1])[:-1])
    trust=Trust();rec=prob.copy();hist=[]
    for cols in blocks:
        f=int(obs[cols[0],0]);w=trust.weight
        rec[:,cols]=(1-w)*prob[:,cols]+w*mode_both[:,cols]
        if paid[f]:
            j,k,z=np.array(paid[f]).T;j=j.astype(int);k=k.astype(int)
            b=prob[j,k];other=mode_both[j,k].astype(float)
            trust.update(b,other,z)
            hist.append(dict(f=f,n=len(z),base=float(((b-z)**2).sum()),state=float(((other-z)**2).sum()),w=w,next=trust.weight))
    mb=np.where(rec==.5,original,rec>.5)
    rk=mb.copy();ct=mb.copy()
    for cols in blocks:
        ids=obs[cols,1]
        rk[:,cols]=countmatch(mb[:,cols],rec[:,cols],ids,original[:,cols])
        ct[:,cols]=countmatch(original[:,cols],prob[:,cols],ids,mb[:,cols])
    dest=ROOT/p/v;dest.mkdir(parents=True,exist_ok=True);tasks=[]
    for m,accepted in zip(MODES,[mode_one,mode_both,single,mb,rk,ct],strict=True):
        if np.array_equal(accepted,original):
            tasks.append(dict(s['parent'],method=m));continue
        answer=base.copy();answer[ix]=accepted
        folder=dest/m;seal_mask(folder,md,answer.ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(folder);tasks.append(dict(pair=p,video=v,method=m,folder=str(folder)))
    assert not guard
    atomic_json(dest/'sealed.json',dict(tasks=tasks,parent=s['parent'],calls=s['calls'],gt=len(guard),parsed=ix.tolist(),
        total=len(qids),single=len(one),union=len(both),hist=hist,seconds=time.perf_counter()-start))
    return str(dest),file_sha(dest/'sealed.json'),tasks


if __name__=='__main__':
    contract()
    with ProcessPoolExecutor(8) as pool:units=list(pool.map(run,cohort('full')))
    assert len(units)==148
    atomic_json(ROOT/'full_seal.json',dict(units={d:h for d,h,_ in units},tasks=[a for _,_,u in units for a in u]))
