"""Independently reconstruct the first half of three causal query-graph streams."""
from pathlib import Path
import hashlib

import numpy as np
from scipy.special import expit

from scripts.a800_face_entailment import (ROOT,cohort,read,file_sha,atomic_json,subset_metadata,metadata,margin_bank,
    PAIRS,mask_from_seal,student_probability,relations,project,EDGE,Trust,generation_guard,countmatch)
from scripts.a800_face_shared_scene import CORE
from scripts.a800_face_measurement_tables import PUBLIC


def check(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target'];d=ROOT/p/v
    sealed=read(d/'sealed.json')
    md=subset_metadata(t,v)
    obs=np.array(md['videos'][v]['observations'])
    frames=np.unique(obs[:,0]);cut=frames[(len(frames)-1)//2]
    active=obs[:,0]<=cut
    source=Path(sealed['parent']['folder'])
    base=mask_from_seal(source,md)[:,active]
    es=[e for e in metadata(t)['episodes'] if e['video_id']==v]
    off=np.array([e['start'] for e in es])[:,None]+np.flatnonzero(active)
    b=student_probability(base,expit(margin_bank(t,PAIRS[p][0])[off].astype(float)))
    sample=obs[active]
    qs=read(Path(c['temporal_queries']))['queries'];text=[q['query_text'] for q in qs]
    _,edges=relations(text);_,strict=relations(text,True)
    perm=np.random.RandomState(int.from_bytes(hashlib.sha256(v.encode()).digest()[:4],'little')).permutation(len(qs))
    sham=[(perm[i],perm[j]) for i,j in edges]
    qidx={q['query_id']:i for i,q in enumerate(qs)}
    ref={a['method']:mask_from_seal(Path(a['folder']),md)[:,active] for a in sealed['tasks']}
    past={};trust=Trust();actions=read(EDGE/'RSI'/p/v/'actions.json')
    checked=0
    for f in frames[frames<=cut]:
        ix=np.flatnonzero(sample[:,0]==f);tr=sample[ix,1]
        prior=b[:,ix];hard=base[:,ix]
        alt=project(prior,edges)
        mix=(1-trust.weight)*prior+trust.weight*alt
        def choose(x):return np.where(x==.5,hard,x>.5)
        out=choose(mix)
        masks=dict(PROJECT=choose(alt),STRICT=choose(project(prior,strict)),SHUFFLED=choose(project(prior,sham)),
                   RECURSIVE=out,RECURSIVE_AT_PARENT=countmatch(out,mix,tr,hard),
                   PARENT_AT_RECURSIVE=countmatch(hard,prior,tr,out))
        for mode,value in masks.items():
            np.testing.assert_array_equal(value,ref[mode][:,ix])
            checked+=value.size
        compare=[]
        for a in actions:
            if a['frame_id']!=f or a['track_id'] not in past:continue
            last,prob,projected=past[a['track_id']]
            if last==f-1:
                j=qidx[a['query_id']]
                compare.append([prob[j],projected[j],a['probability']])
        if compare:trust.update(*np.array(compare).T)
        past={ident:(f,prior[:,j],alt[:,j]) for j,ident in enumerate(tr)}
    return dict(pair=p,video=v,last_frame=int(cut),decisions=checked,mismatches=0,enter_next=trust.weight)


if __name__=='__main__':
    guard=generation_guard()
    rows=[check(c) for c in cohort('full') if c['pair'] in ('C1','C2','C3') and c['evaluated_video']==CORE[c['target']]]
    assert not guard and len(rows)==3
    atomic_json(PUBLIC/'face_entailment_prefix_20261201.json',dict(units=rows,gt=len(guard)))
