"""Causal count readout using only the original observed question stream."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import generation_guard,margin_bank,metadata,PAIRS
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_stream25 import V6,PUBLIC,cases,read
from scripts.a800_face_stream25_counts import RAW

OUT=V6.parent/'face_paid_prevalence_20261201'


class PaidMass:
    def __init__(self,queries):
        self.n=np.zeros((queries,4))
        self.y=np.zeros_like(self.n)

    def update(self,q,b,soft):
        np.add.at(self.n,(q,b),1)
        np.add.at(self.y,(q,b),soft)

    def counts(self,bins,direct):
        if self.n.sum()==0:
            return {k:direct for k in ('VIDEO','QUERY','STRATA')}
        g=(.5+self.y.sum())/(1+self.n.sum())
        query=(self.y.sum(1)+g)/(self.n.sum(1)+1)
        strata=(self.y.sum(0)+g)/(self.n.sum(0)+1)
        local=(self.y+strata)/(self.n+1)
        expected=np.take_along_axis(local,bins,axis=1).sum(1)
        n=bins.shape[1]
        return {k:np.floor(v+.5).astype(int) for k,v in
                [('VIDEO',np.full(len(direct),n*g)),('QUERY',n*query),('STRATA',expected)]}


def one(case):
    guard=generation_guard()
    pair=case['pair']
    v=case['evaluated_video']
    model,target=PAIRS[pair]
    base=RAW/pair/v
    old=read(base/'sealed.json')
    assert not old['GT_open_attempts'] and old['fresh_same_frame'] and old['frame_appearance']
    assert file_sha(base/'scores.npy')==old['scores_sha'] and file_sha(base/'answers.jsonl')==old['answers_sha']
    scores=np.load(base/'scores.npy',mmap_mode='r')
    md=subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    query={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    source=margin_bank(target,model)
    starts=np.array([e['start'] for e in metadata(target)['episodes'] if e['video_id']==v])
    assert len(starts)==len(query)==len(scores)
    by_frame=defaultdict(list)
    with (base/'answers.jsonl').open() as f:
        for line in f:
            a=json.loads(line)
            assert a['video_id']==v and a['target']==target and max(a['causal_frames'])<=a['frame_id']
            by_frame[a['frame_id']].append((query[a['query_id']],a['track_id'],a['probability']))
    state=PaidMass(len(query))
    masks={k:np.zeros(scores.shape,bool) for k in ('VIDEO','QUERY','STRATA')}
    for t in np.unique(obs[:,0]):
        idx=np.flatnonzero(obs[:,0]==t)
        frame=scores[:,idx]
        native=source[starts[:,None]+idx]
        ids=obs[idx,1]
        order=np.lexsort((np.broadcast_to(ids,native.shape),-native),axis=1)
        bins=4*np.argsort(order,axis=1)//len(ids)
        track={int(x):i for i,x in enumerate(ids)}
        answers=by_frame.pop(t,[])
        for qi,tid,y in answers:
            state.update(qi,bins[qi,track[tid]],y)
        counts=state.counts(bins,(frame>0).sum(1))
        rank=np.argsort(np.argsort(-frame,axis=1,kind='stable'),axis=1)
        for name,k in counts.items():
            masks[name][:,idx]=rank<k[:,None]
    assert not by_frame and state.n.sum()==old['stats']['actual_calls']
    tasks=[]
    for name,mask in masks.items():
        method='PAID_'+name
        path=OUT/pair/v/method
        path.mkdir(parents=True,exist_ok=True)
        seal_mask(path,md,mask.ravel(),target=target,model=model,method=method,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=v,folder=str(path),method=method))
    assert not guard
    return dict(tasks=tasks,calls=int(state.n.sum()),covered=int((state.n.sum(1)>0).sum()),queries=len(query),
                source_answers_sha=old['answers_sha'],source_scores_sha=old['scores_sha'])


def generate():
    items=sorted((c for c in cases() if c['pair']=='C4'),key=lambda c:c['evaluated_video'])
    with ProcessPoolExecutor(6) as proc:
        units=list(proc.map(one,items))
    assert len(units)==45 and sum(u['calls'] for u in units)==908
    for u in units:
        for t in u['tasks']:
            verify_predictions(Path(t['folder']))
    atomic_json(OUT/'all_sealed_before_GT.json',dict(units=units,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    p=OUT/'all_sealed_before_GT.json'
    units=read(p)['units']
    tasks=[t for u in units for t in u['tasks']]
    evaluate_many(tasks,max_workers=12)
    for u in units:
        video=u['tasks'][0]['video']
        old=read(RAW/'C4'/video/'sealed.json')
        tasks.append(next(t for t in old['tasks'] if t['method']=='DIRECT'))
    by_method=defaultdict(dict)
    counts=defaultdict(int)
    for t in tasks:
        m=t['method']
        by_method[m][t['video']]=official([t])
        counts[m]+=read(Path(t['folder'])/'predictions_seal.json')['prediction_rows']
    weights=np.stack([np.bincount(a,minlength=45) for a in np.random.RandomState(0).randint(0,45,(2000,45))])
    metrics={}
    sampled={}
    for m,d in by_method.items():
        z=np.stack([d[v] for v in sorted(d)])
        metrics[m]=float(hota(z.sum(0)))
        sampled[m]=hota(np.einsum('bv,vij->bij',weights,z))
    comparisons={a+'-DIRECT':np.percentile(s-sampled['DIRECT'],[2.5,97.5]).tolist() for a,s in sampled.items()}
    comparisons['PAID_QUERY-PAID_VIDEO']=np.percentile(sampled['PAID_QUERY']-sampled['PAID_VIDEO'],[2.5,97.5]).tolist()
    atomic_json(PUBLIC/'face_paid_prevalence_20261201.json',dict(HOTA=metrics,rows=counts,paired_95=comparisons,
        actual_paid_calls=sum(u['calls'] for u in units),covered_queries=sum(u['covered'] for u in units),
        queries=sum(u['queries'] for u in units),new_teacher_calls=0,seal_sha=file_sha(p),path=str(p)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    globals()[p.parse_args().phase]()
