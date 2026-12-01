"""Seal causal support for two-person checks under the actual paid-question clock."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit
from scripts.a800_face_relational_template import ROOT as TEMPLATE
from scripts.a800_face_relational_template import (EDGE,PAIRS,metadata,margin_bank,features,regression,cohort,
                                                read,file_sha,atomic_json,generation_guard)
from scripts.a800_face_set_online import mask_from_seal
from scripts.a100_factor_rsi_primary_quality import subset_metadata

ROOT=TEMPLATE.parent/'face_dispute_clock_20261201'
MODES=('TWO_TOP','TWO_ALL','ONE_ALL')


class Responses:
    def __init__(self,nq):
        self.beta=np.zeros((nq,nq))
        self.intercept=np.zeros(nq)
        self.mean=np.zeros(nq)
        self.history=defaultdict(dict)
        self.seen=defaultdict(set)

    def add(self,records):
        changed=set()
        for q,tr,x,residual in records:
            if tr not in self.history[q]:
                self.history[q][tr]=(x.copy(),residual)
                self.seen[tr].add(q)
                changed.add(q)
        for q in changed:
            xs,ys=zip(*self.history[q].values())
            coef=regression(np.column_stack((np.ones(len(ys)),np.stack(xs))),np.asarray(ys))
            self.intercept[q]=coef[0]
            self.beta[q]=coef[1:]
            self.mean[q]=sum(ys)/(len(ys)+1)

    def scores(self,raw,centered):
        # Compute the norm after deleting this row's expression dimension.
        sq=centered**2
        total=sq.sum(0,keepdims=True)
        norm=np.sqrt(np.maximum(0,total-sq))
        numerator=self.beta@centered
        dot=np.divide(numerator,norm,out=np.zeros_like(numerator),where=norm>1e-10)
        return np.clip(raw+self.intercept[:,None]+dot,0,1),np.clip(raw+self.mean[:,None],0,1)


def contract():
    from scripts.a800_face_relational_template import Template
    raw=np.array([[.5,.3,.1],[.4,.4,.2],[.8,.5,.6]])
    x=raw-raw.mean(1,keepdims=True)
    bank=Responses(3)
    bank.add([(1,2,features(x,1)[0],.3),(1,5,features(x,1)[1],-.2)])
    ref=Template()
    for (tr,(row,y)) in bank.history[1].items():
        ref.add(tr,row,0,y)
    expected=ref.predict(raw[1],x[1],features(x,1),np.arange(3),.5)
    actual,mean=bank.scores(raw,x)
    np.testing.assert_allclose(actual[1],expected[:,3],atol=1e-12)
    np.testing.assert_allclose(mean[1],expected[:,1],atol=1e-12)


def run(c):
    start=time.perf_counter()
    guard=generation_guard()
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    src=EDGE/'RSI'/p/v
    md=subset_metadata(t,v)
    base=mask_from_seal(src/'LEARNED',md)
    obs=np.asarray(md['videos'][v]['observations'])
    eps=[e for e in metadata(t)['episodes'] if e['video_id']==v]
    qs={e['expression_id']:i for i,e in enumerate(eps)}
    starts=np.array([e['start'] for e in eps])
    scores=margin_bank(t,PAIRS[p][0])
    paid=defaultdict(list)
    journal=src/'actions.json'
    assert file_sha(journal)==read(src/'sealed.json')['files']['actions.json']
    for a in read(journal):
        assert max(a['causal_frames'])<=a['frame_id']
        paid[a['frame_id']].append(a)
    bank=Responses(len(qs))
    masks=np.zeros((len(MODES),*base.shape),bool)
    ordered=np.argsort(obs[:,0],kind='stable')
    blocks=np.split(ordered,np.flatnonzero(np.diff(obs[ordered,0]))+1)
    counts=Counter()
    live=[set() for _ in MODES]
    ever=[set() for _ in MODES]
    prior={}
    last=None
    for ix in blocks:
        f=int(obs[ix[0],0])
        ids=obs[ix,1]
        loc={tr:i for i,tr in enumerate(ids)}
        adjacent=last is not None and last+1==f
        if not adjacent:
            live=[set() for _ in MODES]
            prior={}
        if f in paid:
            slots=len(paid[f])
            counts.update(frames_with_slots=1,calls=slots,two_slot_frames=int(slots>=2))
            raw=expit(scores[starts[:,None]+ix].astype(float))
            centered=raw-raw.mean(1,keepdims=True)
            held=raw>.5
            for j,tr in enumerate(ids):
                if tr in prior:
                    held[:,j]=base[:,prior[tr]]
            other,mean=bank.scores(raw,centered)
            free=np.ones_like(held)
            for j,tr in enumerate(ids):
                if tr in bank.seen:
                    free[list(bank.seen[tr]),j]=False
            cand=[]
            for q in np.flatnonzero((free&held).any(1)&(free&~held).any(1)):
                if q not in bank.history:
                    continue
                js=np.flatnonzero(free[q])
                n=held[q,js].sum()
                ordered_js=js[np.lexsort((ids[js],-other[q,js]))]
                new=ordered_js[:n]
                enter=new[~held[q,new]]
                out=ordered_js[n:]
                leave=out[held[q,out]]
                leave=leave[np.lexsort((ids[leave],-mean[q,leave]))]
                for i,j in zip(enter,leave,strict=True):
                    cand.append((float(other[q,j]-other[q,i]),eps[q]['expression_id'],int(ids[i]),int(ids[j]),int(q)))
            if cand:
                counts.update(opportunity_frames=1,two_opportunity_frames=int(slots>=2),pairs=len(cand),two_pairs=len(cand)*int(slots>=2))
                for idx,allowed in enumerate(([min(cand)] if slots>=2 else [],cand if slots>=2 else [],cand)):
                    for _,_,a,b,q in allowed:
                        live[idx].update(((q,a),(q,b)))
                        ever[idx].update(((q,a),(q,b)))
            records=[]
            for a in paid[f]:
                q,j=qs[a['query_id']],loc[a['track_id']]
                records.append((q,int(ids[j]),features(centered,q)[j],float(a['probability']-raw[q,j])))
            bank.add(records)
        for idx in range(len(MODES)):
            live[idx]={k for k in live[idx] if k[1] in loc}
            if live[idx]:
                qs_live,tr=zip(*live[idx])
                masks[idx,np.asarray(qs_live),ix[[loc[k] for k in tr]]]=True
        prior={tr:int(j) for tr,j in zip(ids,ix)}
        last=f
    assert not np.any(masks[0]&~masks[1]) and not np.any(masks[1]&~masks[2])
    assert not guard
    folder=ROOT/'reach'/p/v
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'masks.npz',packed=np.packbits(masks.reshape(3,-1),axis=1),shape=base.shape)
    atomic_json(folder/'sealed.json',dict(cost=counts,editable=masks.sum((1,2)).tolist(),unique=[len(g) for g in ever],
                rows=base.size,seconds=time.perf_counter()-start,gt=len(guard),mask=file_sha(folder/'masks.npz'),
                parent=file_sha(src/'LEARNED/predictions_seal.json'),journal=file_sha(journal)))
    return p+'/'+v,file_sha(folder/'sealed.json')


def main(scope):
    contract()
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(run,cohort(scope)))
    atomic_json(ROOT/(scope+'_reach.json'),dict(units=units,gt=0))


if __name__=='__main__':
    main(sys.argv[1])
