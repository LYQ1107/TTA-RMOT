"""Causal true dual-fixation and later verification with a paid pair-comparison graph."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit,logit
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.active.contrast_fixation import score_with_count
from scripts.a800_face_conditional_transfer import (VerifiedGaze,PAIRS,OUT,PUBLIC,VIDEO,FEATURES,CurrentFrameTeacher,
    cases,configure_worker,read,file_sha,atomic_json,generation_guard,stream,subset_metadata,seal_mask,verify_predictions)
from scripts.a800_face_pair_laplacian import PairGraph

ROOT=OUT/'revisit_pilot'


class Revisit(VerifiedGaze):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.issued=0
        self.pending={}
        self.opened=set()
        self.visits=Counter()
        self.graphs=defaultdict(PairGraph)
        self.precision_pair=1.
        self.cross_pair=0.
        self.confirmations=[]
        self.batch_actions=[]

    @property
    def pair_weight(self):
        return float(np.clip(self.cross_pair/self.precision_pair,0,1))

    def step(self,frame,tracks,boxes,features,valid,margin,ask):
        n=len(set(self.positions)|set(map(int,tracks)))
        self.issued+=min(4,margin.size,max(1,round(.075*self.nq*n))-self.issued)
        self.cap=self.issued
        self.track_ids=tracks
        return super().step(frame,tracks,boxes,features,valid,margin,ask)

    def adjustment(self,margin):
        return np.array([[self.graphs[q].effect.get(t,0.) for t in self.track_ids] for q in range(self.nq)])

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        self.batch_actions=[]
        if batch<2:
            return np.array([],int),np.array([],int)
        where={t:i for i,t in enumerate(tracks)}
        cells=[]
        def add(edge,action):
            q,a,b=edge
            pair=[(q,where[a]),(q,where[b])]
            if len(cells)+2>batch or any(x in cells for x in pair):
                return False
            cells.extend(pair)
            self.batch_actions.append((q,a,b,action))
            return True
        for edge,when in list(self.pending.items()):
            _,a,b=edge
            if when<frame and a in where and b in where and add(edge,'confirm'):
                del self.pending[edge]
        k=(margin>0).sum(1)
        corrected=margin+self.pair_weight*self.adjustment(margin)
        order=np.argsort(-margin,axis=1,kind='stable')
        fresh=[]
        for q in np.flatnonzero((k>0)&(k<len(tracks))):
            i,j=order[q,k[q]-1:k[q]+1]
            edge=int(q),int(min(tracks[i],tracks[j])),int(max(tracks[i],tracks[j]))
            if edge not in self.opened:
                fresh.append((self.visits[int(q)],abs(float(corrected[q,i]-corrected[q,j])),edge))
        for _,_,edge in sorted(fresh):
            if add(edge,'first'):
                self.opened.add(edge)
                self.visits[edge[0]]+=1
                self.pending[edge]=frame
        if batch-len(cells)>=2:
            risk=np.abs(prediction-.5)
            if cells:
                q,k=np.array(cells).T
                risk[q,k]=np.inf
            cells.append(np.unravel_index(int(np.argmin(risk)),risk.shape))
        if not cells:
            return np.array([],int),np.array([],int)
        return np.asarray(cells,dtype=int).T

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        self.transfer.observe(frame,tracks,margin,q,k,y)
        lookup=dict(zip(zip(q,tracks[k]),y))
        where={t:i for i,t in enumerate(tracks)}
        updates=defaultdict(list)
        precision,cross=0.,0.
        for qi,a,b,kind in self.batch_actions:
            src=margin[qi,where[a]]-margin[qi,where[b]]
            left,right=[logit(np.clip(lookup[qi,t],expit(-6),expit(6))) for t in (a,b)]
            evidence=left-right
            effect=self.graphs[qi].effect
            if kind=='confirm':
                s=float(expit(src))
                r=float(expit(src+effect.get(a,0.)-effect.get(b,0.)))
                target=float(expit(evidence))
                precision+=(r-s)**2
                cross+=(r-s)*(target-s)
                self.confirmations.append(dict(frame=int(frame),q=int(qi),a=int(a),b=int(b),source=s,
                    corrected=r,teacher=target,weight_before=self.pair_weight))
            updates[qi].append((a,b,1.,np.clip(evidence-src,-2.,2.)))
        self.precision_pair+=precision
        self.cross_pair+=cross
        for qi,edges in updates.items():
            self.graphs[qi].update(edges)

    def emit(self,margin,prediction):
        direct=PrefixRanker.emit(self,margin,prediction)
        k=self.transfer.counts(margin,direct)['VERIFIED']
        self.readouts={'SAME_GAZE_DIRECT_RANK':score_with_count(direct,k)}
        return score_with_count(direct+self.pair_weight*self.adjustment(margin),k)


def generate(pair):
    configure_worker()
    guard=generation_guard()
    model,target=PAIRS[pair]
    v=VIDEO[target]
    c,=[c for c in cases() if c['pair']==pair and c['evaluated_video']==v]
    p=ROOT/pair/v
    p.mkdir(parents=True,exist_ok=True)
    if (p/'sealed.json').exists():
        for task in read(p/'sealed.json')['tasks']:
            verify_predictions(Path(task['folder']))
        return
    teacher=CurrentFrameTeacher(p/'teacher.sqlite')
    state=[]
    def new(*args):
        r=Revisit(*args)
        state.append(r)
        return r
    extra={}
    tick=time.perf_counter()
    res,answers,stats=stream(c,teacher,p,ranker_class=new,external_budget=False,feature_root=FEATURES,extra_readouts=extra)
    wall=time.perf_counter()-tick
    extra.pop('diagnostic')
    s,=state
    old=read(OUT/'pilot'/pair/v/'sealed.json')
    assert s.issued==old['calls'] and len(answers)==s.count<=s.issued
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in answers)
    cost=dict(teacher.client.stats)
    assert cost['cache_hits']==0 and cost['new_calls']==len(answers)
    teacher.client.close()
    md=subset_metadata(target,v)
    tasks=[]
    for name,z in dict(REVISIT=res,**extra).items():
        dest=p/name
        dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(z>0).ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=v,folder=str(dest),method=name))
    assert not guard
    (p/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
    atomic_json(p/'confirmations.json',s.confirmations)
    atomic_json(p/'sealed.json',dict(tasks=tasks,GT_open_attempts=0,new_calls=s.count,original_calls=s.issued,
        started=len(s.opened),revisited=len(s.confirmations),final_weight=s.pair_weight,stats=stats,cost=cost,
        wall=wall,journal_sha=file_sha(p/'answers.jsonl'),checks_sha=file_sha(p/'confirmations.json')))


def contract():
    def run(last):
        r=Revisit(['red shirt','blue shirt','left player','right player'],np.ones((4,2,12)),None,device='cpu')
        states=[]
        for t in range(1,last+1):
            ids=np.r_[2,3,np.arange(10*t,10*t+5)]
            m=np.full((4,len(ids)),-2.)
            m[:,1]=.02
            m[:,0]=-.02
            states.append(r.step(t,ids,np.ones((len(ids),4)),np.ones((len(ids),768)),np.ones(len(ids),bool),
                m,lambda q,k:expit((q+1)*(k-1))))
        return states,r
    full,r=run(15)
    short,_=run(7)
    assert all(np.array_equal(a,b) for a,b in zip(full,short)) and r.count<=r.issued and r.confirmations
    print('PASS deferred credit, repeat on later observation, exact prefix output')


def seal():
    paths=[ROOT/p/VIDEO[t]/'sealed.json' for p,(_,t) in PAIRS.items()]
    for p in paths:
        for task in read(p)['tasks']:
            verify_predictions(Path(task['folder']))
    atomic_json(ROOT/'all_sealed_before_GT.json',dict(units={str(p):file_sha(p) for p in paths},GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    master=ROOT/'all_sealed_before_GT.json'
    old=read(PUBLIC/'face_conditional_transfer_pilot_20261201.json')['results']
    units=[]
    for p,digest in read(master)['units'].items():
        assert file_sha(Path(p))==digest
        units.append(read(Path(p)))
    evaluate_many([t for u in units for t in u['tasks']],max_workers=6)
    result={}
    for u in units:
        pair=u['tasks'][0]['pair']
        points={t['method']:float(hota(official([t]))) for t in u['tasks']}
        controls=old[pair]['HOTA']
        result[pair]=dict(**{k:v for k,v in u.items() if k!='tasks'},HOTA=dict(**points,
            previous_verified=controls['VERIFIED'],previous_original=controls['ORIGINAL'],
            strong_KD=max(v for k,v in controls.items() if k.startswith('FIXED4800'))))
    atomic_json(PUBLIC/'face_pair_revisit_pilot_20261201.json',dict(results=result,path=str(master),sha=file_sha(master)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['contract','generate','seal','evaluate'])
    p.add_argument('--pair',choices=sorted(PAIRS))
    args=p.parse_args()
    generate(args.pair) if args.phase=='generate' else globals()[args.phase]()
