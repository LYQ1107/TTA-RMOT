"""Read the fixed 25% action stream and close semantic implications at each observation."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from flex_uda.active.query_entailment import contract,relations,project
from flex_uda.active.opposed_exchange import Trust
from scripts.a800_face_spatial_factor import (ROOT as FAIR,EDGE,PAIRS,cohort,task,read,file_sha,atomic_json,metadata,
    subset_metadata,margin_bank,mask_from_seal,student_probability,generation_guard,seal_mask,verify_predictions,countmatch)

ROOT=FAIR.parent/'face_entailment_20261201'
MODES=('PROJECT','STRICT','SHUFFLED','RECURSIVE','RECURSIVE_AT_PARENT','PARENT_AT_RECURSIVE')


def violations(bits,edges):
    return sum(int(np.count_nonzero(bits[i]&~bits[j])) for i,j in edges)


def run(case):
    start=time.perf_counter()
    guard=generation_guard()
    p,v,t=case['pair'],case['evaluated_video'],case['target']
    dest=ROOT/p/v;dest.mkdir(parents=True,exist_ok=True)
    parent=task(FAIR/p/v,'FACTOR')
    folder=Path(parent['folder']);md=subset_metadata(t,v)
    texts=Path(case['temporal_queries']);assert file_sha(texts)==case['temporal_queries_sha256']
    qs=read(texts)['queries'];ids=[q['query_id'] for q in qs];words=[q['query_text'] for q in qs]
    assert ids==[e['expression_id'] for e in md['episodes']]
    tags,edges=relations(words);_,strict=relations(words,strict=True)
    perm=np.random.RandomState(int.from_bytes(hashlib.sha256(v.encode()).digest()[:4],'little')).permutation(len(ids))
    random_edges=[(int(perm[i]),int(perm[j])) for i,j in edges]
    desc=[{'query':q,'predicates':sorted(s) if s else None} for q,s in zip(words,tags)]
    src=EDGE/'RSI'/p/v;s=read(src/'sealed.json');assert file_sha(src/'actions.json')==s['files']['actions.json']
    actions=read(src/'actions.json');assert all(max(a['causal_frames'])<=a['frame_id'] for a in actions)
    tasks=[];hist=[];viol={}
    if edges:
        base=mask_from_seal(folder,md)
        obs=np.asarray(md['videos'][v]['observations'])
        eps=[e for e in metadata(t)['episodes'] if e['video_id']==v];assert ids==[e['expression_id'] for e in eps]
        offsets=np.array([e['start'] for e in eps])
        raw=margin_bank(t,PAIRS[p][0])
        prob=student_probability(base,expit(raw[offsets[:,None]+np.arange(len(obs))].astype(float)))
        projected=project(prob,edges)
        def mask(x):return np.where(x==.5,base,x>.5)
        masks={'PROJECT':mask(projected),'STRICT':mask(project(prob,strict)),'SHUFFLED':mask(project(prob,random_edges))}
        lookup={q:i for i,q in enumerate(ids)}
        purchases=defaultdict(list)
        for a in actions:purchases[a['frame_id']].append(a)
        trust=Trust();slots={tuple(o):i for i,o in enumerate(obs)}
        see=prob.copy()
        blocks=np.split(np.argsort(obs[:,0],kind='stable'),np.cumsum(np.unique(obs[:,0],return_counts=True)[1])[:-1])
        for ix in blocks:
            frame=int(obs[ix[0],0]);w=trust.weight
            see[:,ix]=(1-w)*prob[:,ix]+w*projected[:,ix]
            prev=[(lookup[a['query_id']],slots[frame-1,a['track_id']],a['probability']) for a in purchases[frame]
                  if (frame-1,a['track_id']) in slots]
            if prev:
                j,k,y=np.array(prev).T;j=j.astype(int);k=k.astype(int)
                a,b=prob[j,k],projected[j,k]
                trust.update(a,b,y)
                hist.append(dict(frame=frame,checks=len(y),changed=int((a!=b).sum()),w=w,next=trust.weight,
                                 base_loss=float(((a-y)**2).sum()),projected_loss=float(((b-y)**2).sum())))
        masks['RECURSIVE']=mask(see)
        first=base.copy();second=base.copy()
        for ix in blocks:
            tr=obs[ix,1]
            first[:,ix]=countmatch(masks['RECURSIVE'][:,ix],see[:,ix],tr,base[:,ix])
            second[:,ix]=countmatch(base[:,ix],prob[:,ix],tr,masks['RECURSIVE'][:,ix])
        masks['RECURSIVE_AT_PARENT']=first;masks['PARENT_AT_RECURSIVE']=second
        viol['PARENT']=violations(base,edges)
        for m in MODES:
            bits=masks[m];viol[m]=violations(bits,edges)
            if np.array_equal(bits,base):
                tasks.append(dict(parent,method=m))
            else:
                dst=dest/m;seal_mask(dst,md,bits.ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
                verify_predictions(dst);tasks.append(dict(pair=p,video=v,method=m,folder=str(dst)))
    else:
        tasks=[dict(parent,method=m) for m in MODES]
    assert not guard
    atomic_json(dest/'sealed.json',dict(tasks=tasks,parent=parent,descriptions=desc,edges=edges,strict_edges=len(strict),
                violations=viol,history=hist,calls=len(actions),gt=len(guard),wall=time.perf_counter()-start))
    return str(dest),file_sha(dest/'sealed.json'),tasks


def main():
    contract()
    with ProcessPoolExecutor(8) as ex:
        units=list(ex.map(run,cohort('full')))
    assert len(units)==148
    atomic_json(ROOT/'full_seal.json',dict(units={d:h for d,h,_ in units},tasks=[x for _,_,m in units for x in m]))


if __name__=='__main__':main()
