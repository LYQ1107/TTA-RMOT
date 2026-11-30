"""Equal-count tests of signed evidence on the same physical object, with reciprocal projection."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.special import expit,logit

from scripts.a800_face_conditional_transfer import (OUT,PUBLIC,PAIRS,RAW,KD,ConditionalTransfer,cases,
    file_sha,atomic_json,read,generation_guard,margin_bank,metadata,frame_one_pcd,subset_metadata,
    verify_predictions,seal_mask)
from scripts.a800_face_stream25_counts import RAW_COUNTS
from scripts.a800_face_paid_prevalence import OUT as PAID


class TrackTransfer:
    def __init__(self,state):
        self.graph=state
        self.memory={}
        self.checked=set()
        self.precision=1.
        self.cross=0.
        self.verified=0
        self.weighted_error=np.zeros(2)

    @property
    def weight(self):
        return float(np.clip(self.cross/self.precision,0,1))

    def probabilities(self,source,tracks):
        p=expit(np.clip(source,-6,6))
        s=p.copy()
        r=p.copy()
        supported=np.zeros(p.shape,bool)
        bins=(source>0).astype(int)
        for k,tid in enumerate(tracks):
            hist=self.memory.get(int(tid))
            if hist is None:
                continue
            sn,sy,rn,ry=hist[:,self.graph.q,bins[:,k]]
            s[:,k]=(p[:,k]+sy)/(1+sn)
            r[:,k]=(p[:,k]+sy+ry)/(1+sn+rn)
            supported[:,k]=rn>0
        return s,r,supported

    def update(self,source,tracks,q,k,y):
        s,r,supported=self.probabilities(source,tracks)
        pairs=[(int(i),int(tracks[j])) for i,j in zip(q,k)]
        eligible=np.array([pair not in self.checked for pair in pairs]) & supported[q,k]
        delta=(r[q,k]-s[q,k])[eligible]
        error=(y-s[q,k])[eligible]
        self.precision+=float(delta@delta)
        self.cross+=float(delta@error)
        self.verified+=int(eligible.sum())
        self.weighted_error+=np.array([error@error,(error-delta)@(error-delta)])
        self.checked.update(pairs)
        bins=(source>0).astype(int)
        for i,j,val in zip(q,k,y):
            tid=int(tracks[j])
            if tid not in self.memory:
                self.memory[tid]=np.zeros((4,len(self.graph.q),2))
            h=self.memory[tid]
            b=bins[i,j]
            h[0,i,b]+=1
            h[1,i,b]+=val
            ix=self.graph.q,bins[:,j]
            h[2][ix]+=self.graph.positive[:,i]+self.graph.exclusion[:,i]*val
            h[3][ix]+=self.graph.positive[:,i]*val

    def contrast(self,source,tracks):
        s,r,supported=self.probabilities(source,tracks)
        change=np.clip(logit(r)-logit(s),-2.,2.)
        assert np.all(change[~supported]==0.) and np.isfinite(change).all()
        return change


def contract():
    kernel=np.array([[1,-.6],[-.6,1]])
    tm=TrackTransfer(ConditionalTransfer(kernel,kernel<0))
    tracks=np.array([3,5])
    src=np.zeros((2,2))
    tm.update(src,tracks,np.array([0]),np.array([0]),np.array([1.]))
    delta=tm.contrast(src,tracks)
    assert delta[1,0]<0 and np.count_nonzero(delta)==1 and tm.verified==0
    tm.update(src,tracks,np.array([1]),np.array([0]),np.array([0.]))
    assert tm.verified==1 and tm.weight>0
    tm.update(src,tracks,np.array([1]),np.array([0]),np.array([.7]))
    assert tm.verified==1


def one(c):
    guard=generation_guard()
    pair,v=c['pair'],c['evaluated_video']
    root=OUT/'identity'/pair/v
    model,target=PAIRS[pair]
    base=RAW/pair/v
    source_seal=read(base/'sealed.json')
    assert file_sha(base/'scores.npy')==source_seal['scores_sha'] and file_sha(base/'answers.jsonl')==source_seal['answers_sha']
    direct=np.load(base/'scores.npy',mmap_mode='r')
    kd=read(KD/'units'/pair/v/'sealed.json')
    ctl=next(t for t in kd['tasks'] if t['method']=='FIXED4800_POOLED_FACE_MATCH25')
    ctlpath=Path(ctl['folder'])
    ctlseal=verify_predictions(ctlpath)
    ref=np.load(ctlpath/'scores.npy',mmap_mode='r').reshape(direct.shape)
    md=subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    lines=md['videos'][v]['lines']
    def key(l):
        return tuple(int(float(x)) for x in l.split(',')[:2])
    lookup={key(l):i for i,l in enumerate(lines)}
    assert len(lookup)==direct.shape[1]
    qseal=verify_predictions(PAID/pair/v/'PAID_QUERY')
    qmask=np.zeros(direct.shape,bool)
    for i,(q,r) in enumerate(zip(qseal['episodes'],ctlseal['episodes'],strict=True)):
        assert q['expression']==r['expression']==md['episodes'][i]['expression_id']
        qmask[i,[lookup[key(l)] for l in Path(q['prediction_path']).read_text().splitlines()]]=True
        assert Path(r['prediction_path']).read_text().splitlines()==[lines[j] for j in np.flatnonzero(ref[i]>0)]
    queries=read(Path(c['temporal_queries']))['queries']
    assert file_sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
    qi={q['query_id']:i for i,q in enumerate(queries)}
    assert list(qi)==[e['expression_id'] for e in md['episodes']]
    srcbank=margin_bank(target,model)
    starts=np.array([e['start'] for e in metadata(target)['episodes'] if e['video_id']==v])
    pcd=frame_one_pcd(target,model,v,queries,obs[obs[:,0]==obs[:,0].min()])
    state=TrackTransfer(ConditionalTransfer.from_queries([q['query_text'] for q in queries],pcd))
    events=defaultdict(list)
    with (base/'answers.jsonl').open() as f:
        for l in f:
            a=json.loads(l)
            assert a['video_id']==v and max(a['causal_frames'])<=a['frame_id']
            events[a['frame_id']].append((qi[a['query_id']],a['track_id'],a['probability']))
    masks={name:np.zeros(direct.shape,bool) for name in
           ('LOCAL_AT_DIRECT','LOCAL_AT_PAID','VERIFIED_AT_PAID','LOCAL_AT_POOLED','POOLED_AT_PAID')}
    changed=0
    for t in np.unique(obs[:,0]):
        idx=np.flatnonzero(obs[:,0]==t)
        n=len(idx)
        tr=obs[idx,1]
        source=srcbank[starts[:,None]+idx]
        batch=events.pop(t,[])
        if batch:
            where={track:i for i,track in enumerate(tr)}
            state.update(source,tr,np.array([q for q,_,_ in batch]),np.array([where[k] for _,k,_ in batch]),
                         np.array([y for _,_,y in batch]))
        before=direct[:,idx]
        adj=state.contrast(source,tr)
        donor=ref[:,idx]
        k_direct=(before>0).sum(1)
        k_q=qmask[:,idx].sum(1)
        k_pool=(donor>0).sum(1)
        rank=lambda z:np.argsort(np.argsort(-z,axis=1,kind='stable'),axis=1)
        local=rank(before+adj)
        for name,r,k in [('LOCAL_AT_DIRECT',local,k_direct),('LOCAL_AT_PAID',local,k_q),
            ('VERIFIED_AT_PAID',rank(before+state.weight*adj),k_q),('LOCAL_AT_POOLED',local,k_pool),
            ('POOLED_AT_PAID',rank(donor),k_q)]:
            bits=r<k[:,None]
            assert np.array_equal(bits.sum(1),k)
            masks[name][:,idx]=bits
        changed+=int(np.count_nonzero(masks['LOCAL_AT_PAID'][:,idx]!=qmask[:,idx]))
    assert not events
    tasks=[]
    for name,mask in masks.items():
        path=root/name
        path.mkdir(parents=True,exist_ok=True)
        seal_mask(path,md,mask.ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=v,folder=str(path),method=name))
    assert not guard
    return dict(tasks=tasks,changed=int(changed),confirmed=state.verified,squared=state.weighted_error.tolist(),
                final_weight=state.weight,inputs=[source_seal['scores_sha'],source_seal['answers_sha'],file_sha(ctlpath/'scores.npy')])


def generate():
    contract()
    with ProcessPoolExecutor(8) as proc:
        units=list(proc.map(one,cases()))
    assert len(units)==148
    for u in units:
        for t in u['tasks']:
            verify_predictions(Path(t['folder']))
    atomic_json(OUT/'identity_seal.json',dict(units=units,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    master=OUT/'identity_seal.json'
    units=read(master)['units']
    evaluate_many([t for u in units for t in u['tasks']],max_workers=14)
    out={}
    for pair in PAIRS:
        items=sorted((u for u in units if u['tasks'][0]['pair']==pair),key=lambda u:u['tasks'][0]['video'])
        values=defaultdict(list)
        for u in items:
            v=u['tasks'][0]['video']
            extra=[dict(pair=pair,video=v,folder=str(PAID/pair/v/'PAID_QUERY'),method='PAID_QUERY')]
            for directory,name in [(RAW,'DIRECT'),(RAW_COUNTS,'MAIN_AT_POOLED')]:
                extra.append(next(t for t in read(directory/pair/v/'sealed.json')['tasks'] if t['method']==name))
            extra.append(next(t for t in read(KD/'units'/pair/v/'sealed.json')['tasks'] if t['method']=='FIXED4800_POOLED_FACE_MATCH25'))
            for t in u['tasks']+extra:
                values[t['method']].append(official([t]))
        n=len(items)
        point={m:float(hota(np.sum(z,axis=0))) for m,z in values.items()}
        sampled={}
        if n>4:
            ws=np.stack([np.bincount(a,minlength=n) for a in np.random.RandomState(0).randint(0,n,(2000,n))])
            sampled={m:hota(np.einsum('bv,vij->bij',ws,z)) for m,z in values.items()}
        pairs=[('LOCAL_AT_DIRECT','DIRECT'),('LOCAL_AT_PAID','PAID_QUERY'),('VERIFIED_AT_PAID','PAID_QUERY'),
               ('LOCAL_AT_POOLED','MAIN_AT_POOLED'),('LOCAL_AT_PAID','POOLED_AT_PAID'),('LOCAL_AT_POOLED','FIXED4800_POOLED_FACE_MATCH25')]
        ci={a+'-'+b:np.percentile(sampled[a]-sampled[b],[2.5,97.5]).tolist() for a,b in pairs} if sampled else None
        confirmed=sum(u['confirmed'] for u in items)
        out[pair]=dict(HOTA=point,paired_95=ci,changed_rows=sum(u['changed'] for u in items),
            prospective_pairs=confirmed,teacher_brier=(np.sum([u['squared'] for u in items],0)/confirmed).tolist() if confirmed else None)
    atomic_json(PUBLIC/'face_transfer_identity_20261201.json',dict(results=out,source=str(master),sha=file_sha(master)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate','contract'])
    globals()[p.parse_args().phase]()
