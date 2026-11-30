"""GT-free readout replay on fixed, causal observations with counts allowed to change."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit,softmax
from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,generation_guard
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_gaze_replay import OUT as REPLAY,journal
from scripts.a800_face_costed_pilot import OUT as THIRD
from scripts.a800_face_matched_visual_control import CASES,PILOT
from scripts.a800_face_kitti_prefix_confirmation import OUT as CONF,PUBLIC,V6,read

OUT=V6.parent/'face_prefix_pooling_20261130'


def run_stream(obs,events,score):
    groups=defaultdict(list)
    for i,(t,_) in enumerate(obs):groups[t].append(i)
    last={}
    cumulative={}
    counts=defaultdict(int)
    weight=np.full(2,.5)
    out={name:np.empty_like(score,dtype='float32') for name in ('PREFIX_MEAN','EQUAL','VALIDATED')}
    trace=[]
    j=0
    for t,indices in sorted(groups.items()):
        loss=np.zeros(2)
        usable=0
        for q,tr,y in events[t]:
            if tr not in last:continue
            probs=np.array([last[tr][q],cumulative[tr][q]/counts[tr]]).clip(1e-8,1-1e-8)
            loss-=y*np.log(probs)+(1-y)*np.log1p(-probs)
            usable+=1
        if usable:
            j+=1
            post=softmax(np.log(weight)-loss)
            share=1/(1+j)
            weight=post*(1-share)+.5*share
            trace.append(dict(frame=int(t),n=usable,prior_answer_logloss=loss.tolist(),short_weight=float(weight[0])))
        for i in indices:
            tr=obs[i,1]
            p=expit(score[:,i].astype(float))
            last[tr]=p
            if tr not in cumulative:cumulative[tr]=np.zeros(len(p))
            cumulative[tr]+=p
            counts[tr]+=1
            mean=cumulative[tr]/counts[tr]
            for name,val in [('PREFIX_MEAN',mean),('EQUAL',.5*(mean+p)),('VALIDATED',weight[0]*p+weight[1]*mean)]:
                out[name][:,i]=val-.5
    return out,trace


def gen():
    guard=generation_guard()
    tasks=[]
    units={}
    for pair,v in CASES:
        if (pair,v) in PILOT:
            source=THIRD/pair/v
            original=REPLAY/'COSTED'/pair/v
        else:
            source=CONF/v/'COSTED'
            original=source/'ABSOLUTE'
        verify_predictions(original)
        assert file_sha(source/'answers.jsonl')==read(source/'receipt.json')['answers_sha256']
        md=subset_metadata(PAIRS[pair][1],v)
        obs=np.array(md['videos'][v]['observations'])
        qix={q['expression_id']:i for i,q in enumerate(md['episodes'])}
        ev=defaultdict(list)
        for r in journal(source):ev[r['frame_id']].append((qix[r['query_id']],r['track_id'],r['probability']))
        d=OUT/pair/v
        d.mkdir(exist_ok=True,parents=True)
        raw=np.load(original/'scores.npy',mmap_mode='r')
        start=time.perf_counter()
        outputs,trace=run_stream(obs,ev,raw)
        runtime=time.perf_counter()-start
        upto=np.unique(obs[:,0])[len(np.unique(obs[:,0]))//2]
        past=obs[:,0]<=upto
        short,history=run_stream(obs[past],ev,raw[:,past])
        assert all(np.array_equal(short[k],a[:,past]) for k,a in outputs.items()) and history==[r for r in trace if r['frame']<=upto]
        atomic_json(d/'trace.json',trace)
        tasks.append(dict(pair=pair,video=v,method='ABSOLUTE',folder=str(original)))
        for name,scores in outputs.items():
            p=d/name
            p.mkdir(exist_ok=True)
            np.save(p/'scores.npy',scores)
            seal_mask(p,md,scores.ravel()>0,target=PAIRS[pair][1],model=PAIRS[pair][0],method=name,GT_open_attempts=len(guard))
            tasks.append(dict(pair=pair,video=v,method=name,folder=str(p)))
        units[pair+'/'+v]=dict(answer_events=sum(r['n'] for r in trace),batches=len(trace),last_short_weight=trace[-1]['short_weight'] if trace else .5,readout_seconds=runtime,
                              source_journal_sha256=file_sha(source/'answers.jsonl'),GT_open_attempts=len(guard))
    assert not guard
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks,units=units,GT_open_attempts=0,new_teacher_calls=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    seal=read(OUT/'all_sealed_before_GT.json')
    evaluate_many(seal['tasks'],max_workers=10)
    result={k:r['HOTA'] for k,r in pool(seal['tasks']).items()}
    for key,values in seal['units'].items():
        values['metrics']={t['method']:read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded']
                           for t in seal['tasks'] if t['pair']+'/'+t['video']==key}
    atomic_json(PUBLIC/'face_prefix_pooling_20261130.json',dict(pooled=result,videos=seal['units'],new_teacher_calls=0,GT_open_attempts=0))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    if p.parse_args().phase=='generate':gen()
    else:evaluate()
