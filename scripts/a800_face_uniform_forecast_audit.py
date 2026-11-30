"""Seal pre-answer forecasts before independently joining the uniform teacher audit."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import expit,logit,softmax
from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,generation_guard
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_gaze_replay import CostedWithAbsolute,journal
from scripts.a800_face_costed_pilot import OUT as THIRD
from scripts.a800_face_prefix_pilot import CASES,V6,stream
from scripts.a800_face_causal_uniform_kd import OUT as UNIFORM
from scripts.a800_face_contrast_pilot import PUBLIC

OUT=V6.parent/'face_uniform_forecasts_20261130'
NAMES=('native','absolute','feedback')


def read(p):
    return json.loads(p.read_text())


def generate():
    guard=generation_guard()
    plan=read(V6/'registration.json')
    sealed={}
    for pair,v in CASES:
        d=OUT/pair/v
        d.mkdir(exist_ok=True,parents=True)
        case=next(c for c in plan['cases'] if c['pair']==pair and c['evaluated_video']==v)
        md=subset_metadata(case['target'],v)
        obs=np.asarray(md['videos'][v]['observations'])
        ids_by=defaultdict(list)
        for i,(t,_) in enumerate(obs):
            ids_by[t].append(i)
        fcast=np.full((3,len(md['episodes']),len(obs)),np.nan,'float32')

        class Observe(CostedWithAbsolute):
            def record_before_questions(self,frame,tracks,margin,prediction):
                ids=np.asarray(ids_by[frame])
                assert np.array_equal(tracks,obs[ids,1])
                z=logit(prediction.clip(1e-8,1-1e-8))
                w=softmax(-self.rank_loss)[1]
                fcast[0][:,ids]=margin
                fcast[1][:,ids]=z
                fcast[2][:,ids]=margin+w*(z-margin)

        src=THIRD/pair/v
        paid=journal(src)
        assert file_sha(src/'answers.jsonl')==read(src/'receipt.json')['answers_sha256']
        mat,_,_=stream(case,None,d,journal=paid,ranker_class=Observe)
        assert np.array_equal(mat,np.load(src/'EVIDENCE_RANK/scores.npy')) and np.isfinite(fcast).all()
        np.save(d/'forecasts.npy',fcast)
        sealed[pair]=dict(video=v,forecast_sha256=file_sha(d/'forecasts.npy'),questions_sha256=file_sha(src/'answers.jsonl'),
                          original_scores_reproduced=int(mat.size))
    assert not guard
    atomic_json(OUT/'sealed_before_uniform.json',dict(units=sealed,GT_open_attempts=0,new_calls=0))


def score():
    sealed=read(OUT/'sealed_before_uniform.json')
    result={}
    for pair,v in CASES:
        target=PAIRS[pair][1]
        path=OUT/pair/v/'forecasts.npy'
        assert file_sha(path)==sealed['units'][pair]['forecast_sha256']
        forecast=np.load(path,mmap_mode='r')
        md=subset_metadata(target,v)
        qi={q['expression_id']:i for i,q in enumerate(md['episodes'])}
        obs=md['videos'][v]['observations']
        ids={tuple(row):i for i,row in enumerate(obs)}
        active=journal(THIRD/pair/v)
        first={}
        for a in active:
            key=(a['query_id'],a['track_id'])
            first[key]=min(first.get(key,a['frame_id']),a['frame_id'])
        source=UNIFORM/pair/v/'FULL/FACE'
        assert file_sha(source/'answers.jsonl')==read(source/'receipt.json')['sha256_answers']
        independent=journal(source)
        y=np.array([a['probability'] for a in independent])
        predictions=np.array([forecast[:,qi[a['query_id']],ids[a['frame_id'],a['track_id']]] for a in independent],dtype=float)
        novel=np.array([a['frame_id']<first.get((a['query_id'],a['track_id']),np.inf) for a in independent])
        result[pair]={}
        for name,subset in [('all',np.ones(len(y),dtype=bool)),('never_paid_pair_including_this_frame',novel)]:
            z=predictions[subset]
            truth=y[subset,None]
            result[pair][name]=dict(n=len(z),soft_logloss=dict(zip(NAMES,(np.logaddexp(0,z)-truth*z).mean(0))),
                               brier=dict(zip(NAMES,((expit(z)-truth)**2).mean(0))))
    atomic_json(PUBLIC/'face_uniform_prequential_audit_20261130.json',dict(results=result,seal=sealed))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','score'])
    if p.parse_args().phase=='generate':generate()
    else:score()
