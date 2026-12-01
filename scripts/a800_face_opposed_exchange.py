"""Prospective causal acquisition and equal-count identity exchanges."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np
from scipy.special import expit
import torch

from flex_uda.active.identity_edge import student_probability
from flex_uda.active.opposed_exchange import Trust,LatestAnswers,options,contract
from scripts.a800_face_identity_edge import (OUT as EDGE,PRIOR,INPUT,EdgeGaze,Reader,Teacher,PairedTeacher,
    PAIRS,pre_visual,teacher_files,student_features,stream,cases,verify,read,file_sha,atomic_json,
    admit,generation_guard,configure_worker,subset_metadata,seal_mask,verify_predictions)
from scripts.a800_face_set_online import mask_from_seal

ROOT=INPUT.parent/'face_opposed_exchange_20261201'
MODES=('BASE','STRICT','HALF','ADAPT')
ARMS=('CONTROL','FIXED','FEEDBACK')


class OpposedGaze(EdgeGaze):
    def __init__(self,*args,c,arm,folder):
        super().__init__(*args,reader=Reader(c),policy='RSI',dest=folder)
        self.exchange_arm=arm
        self.book=LatestAnswers(self.nq)
        self.preferred=Trust()
        self.finished=set()
        self.quote=None
        self.nominations=[]
        self.repeats=[]
        self.suggested=0

    def descriptors_for_frame(self,frame,tracks,*args):
        result=super().descriptors_for_frame(frame,tracks,*args)
        self.book.advance(frame,tracks)
        if self.quote is not None and self.comparisons.pending is None:
            self.quote['status']='departed'
            self.quote=None
        return result

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        state=self.comparisons
        old,_=pre_visual(self,margin,prediction)
        strong=state.decode(self.edge_ids,old,prediction)['LEARNED']
        student=student_probability(strong,prediction)
        if self.exchange_arm!='CONTROL' and state.pending is None and state.starts%2==1:
            opts=options(strong,expit(margin.astype(float)),prediction,tracks,self.finished)
            if opts:
                keys,a,b,u,v=zip(*opts)
                rows=np.asarray([k[0] for k in keys])
                var=sum(w*(s.variance(x,rows,np.asarray(a))+s.variance(x,rows,np.asarray(b))) for w,s,x in zip(mix,self.streams,crosses))
                weight=self.preferred.weight if self.exchange_arm=='FEEDBACK' else .5
                def pick(lam):
                    priority=var*((1-lam)*np.asarray(u)+lam*np.asarray(v))
                    return min(range(len(opts)),key=lambda j:(-priority[j],keys[j]))
                idx=pick(weight)
                self.suggested+=int(idx!=pick(.5))
                key,add,rem,source,kernel=opts[idx]
                cols=[self.edge_ids[tr] for tr in key[1:]]
                state.begin(key,frame,student[key[0],cols])
                self.quote=dict(key=list(key),frame=int(frame),add=int(tracks[add]),remove=int(tracks[rem]),
                                source=float(source),kernel=float(kernel),weight=weight,status='open')
                self.nominations.append(self.quote)
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        self.exchange_before=student[q,k].copy()
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        before=len(self.comparisons.events)
        result=super().local_evidence(frame,tracks,q,k,y)
        if len(self.comparisons.events)>before:
            event=self.comparisons.events[-1]
            self.finished.add(tuple(event['key']))
            if self.quote is not None:
                rec=self.quote
                assert rec['key']==event['key'] and rec['frame']==event['start']
                probs=dict(zip(event['key'][1:],event['answers']))
                passed=int(probs[rec['add']]>.5 and probs[rec['remove']]<.5)
                rec.update(end=int(frame),observed=passed,answers=event['answers'],status='complete')
                self.preferred.update(rec['source'],rec['kernel'],passed)
                self.quote=None
        previous=self.book.observe(q,k,self.exchange_before,y)
        for idx in np.flatnonzero(np.isfinite(previous)):
            self.repeats.append([int(frame),int(q[idx]),int(tracks[k[idx]]),self.exchange_before[idx],previous[idx],float(y[idx])])
        return result

    def emit(self,margin,pred):
        base=super().emit(margin,pred)>0
        masks=self.book.decode(base,student_probability(base,pred))
        self.readouts={m:np.where(z,1.,-1.) for m,z in masks.items()}
        assert all(np.array_equal(z.sum(1),base.sum(1)) for z in masks.values())
        return self.readouts['ADAPT']


def cohort(scope):
    all_=cases()
    if scope=='full':
        return all_
    data=[]
    for p in PAIRS:
        data.extend(sorted((c for c in all_ if c['pair']==p),key=lambda c:c['evaluated_video'])[:2])
    if scope=='smoke':
        return [next(c for c in data if c['pair']==p) for p in ('C1','C2','C3')]
    return data


def unit(c,arm,teacher=None):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=ROOT/arm/p/v
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        verify(d)
        return
    orig=EDGE/'RSI'/p/v
    ref=verify(orig)
    old=read(orig/'actions.json')
    control=arm=='CONTROL'
    client=None
    if not control:
        parent=EDGE/'PARENT'/p/v
        pr=verify(parent)
        origin=Path(pr.get('reference',parent))
        baseline=teacher_files(origin) if origin!=parent else (parent/'fresh/batches',pr['fresh_files'])
        client=PairedTeacher(teacher,d,baseline)
    student_features(c)
    held=[]
    def build(*args):
        agent=OpposedGaze(*args,c=c,arm=arm,folder=d)
        held.append(agent)
        return agent
    reads={}
    start=time.perf_counter()
    _,records,stats=stream(c,client,d,journal=old if control else None,ranker_class=build,extra_readouts=reads,
                          external_budget=False,feature_root=INPUT/'student'/p)
    wall=time.perf_counter()-start
    actions=old if control else records
    assert [r['frame_id'] for r in actions]==[r['frame_id'] for r in old]
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in actions) and len(actions)==stats['actual_calls']==ref['calls']
    moves=sum((a['query_id'],a['track_id'])!=(b['query_id'],b['track_id']) for a,b in zip(old,actions,strict=True))
    md=subset_metadata(t,v)
    g,=held
    if control:
        assert g.comparisons.events==read(orig/'events.json')
        np.testing.assert_equal(reads['BASE']>0,mask_from_seal(orig/'LEARNED',md))
    tasks=[]
    for m in MODES:
        folder=d/m
        folder.mkdir(exist_ok=True)
        seal_mask(folder,md,(reads[m]>0).ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(method=m,folder=str(folder),pair=p,video=v))
    for name,obj in [('actions',actions),('nominations',g.nominations),('repeats',g.repeats)]:
        atomic_json(d/(name+'.json'),obj)
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,GT_open_attempts=len(guard),source=file_sha(orig/'sealed.json'),
                files={k+'.json':file_sha(d/(k+'.json')) for k in ('actions','nominations','repeats')},
                fresh_files={} if control else {f.name:file_sha(f) for f,_ in teacher.logs},cost={'replay':len(actions)} if control else dict(client.n),
                calls=len(actions),wall=wall,fit=stats['adapt_and_emit_sec'],changes=moves,adaptive_changes=g.suggested,
                repeat_weight=g.book.trust.weight,policy_weight=g.preferred.weight,completed=g.preferred.n,
                repeat_updates=g.book.trust.n,episodes=len(md['episodes'])))


def control(c):
    unit(c,'CONTROL')


def master(scope,arms):
    units={}
    tasks=[]
    for c in cohort(scope):
        for arm in arms:
            d=ROOT/arm/c['pair']/c['evaluated_video']
            s=verify(d)
            tasks.extend(s['tasks'])
            units[str(d)]=file_sha(d/'sealed.json')
    atomic_json(ROOT/(scope+'_'+'_'.join(arms)+'_seal.json'),dict(tasks=tasks,units=units))


def launch(scope,kind):
    contract()
    data=cohort(scope)
    log=ROOT/'logs'
    log.mkdir(exist_ok=True,parents=True)
    if kind=='control':
        with ProcessPoolExecutor(min(len(data),12)) as pool:
            list(pool.map(control,data))
        master(scope,['CONTROL'])
        return
    cards,snap=admit()
    assert cards
    alloc={g:[] for g in cards}
    loads=Counter()
    for c in sorted(data,key=lambda c:-c['logical_budget']):
        for arm in ARMS[1:]:
            d=ROOT/arm/c['pair']/c['evaluated_video']
            if not (d/'sealed.json').exists():
                g=min(cards,key=lambda g:loads[g])
                alloc[g].append((c,arm))
                loads[g]+=c['logical_budget']
    plan=log/(scope+'_plan.json')
    atomic_json(plan,dict(alloc=alloc,cards=snap,cap=.16))
    def run(g):
        with (log/(scope+'_'+g+'.log')).open('a') as out:
            subprocess.run([sys.executable,'-m','scripts.a800_face_opposed_exchange','worker',str(plan),g],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=out,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(run,[g for g in cards if alloc[g]]))
    master(scope,list(ARMS[1:]))


if __name__=='__main__':
    if sys.argv[1]=='worker':
        configure_worker()
        plan,g=Path(sys.argv[2]),sys.argv[3]
        teacher=Teacher(ROOT/'logs'/('worker_'+g+'.sqlite'))
        for c,arm in read(plan)['alloc'][g]:
            unit(c,arm,teacher)
        if teacher.client:
            teacher.client.close()
    else:
        launch(*sys.argv[1:3])
