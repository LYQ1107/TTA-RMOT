"""Matched real-time gaze with later verification of physical-ID innovations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from scipy.special import expit

from flex_uda.active.delayed_gaze import TrackAge, DelayedGain, value, transported, contract
from scripts.a800_face_delayed_panel import OUT,admit
from scripts.a800_face_membership_reference import selection
from scripts.a800_face_membership_value import (OUT as PRIOR, OrderedPair, Reader, FEATURES, Teacher, configure_worker,
    cases, stream, subset_metadata, generation_guard, read, file_sha, atomic_json, PAIRS, seal_mask, verify_predictions,mask_from_seal)
from scripts.a800_face_chromatic import FPS

READOUTS=('VISUAL','DIRECT','RECURSIVE')


class DelayedGaze(OrderedPair):
    def __init__(self,*args,reader,fps,retarget):
        super().__init__(*args,reader=reader,paired=False,batches=None)
        self.fps=fps
        self.retarget=retarget
        self.age=TrackAge()
        self.verified_gain=DelayedGain()
        self.by_track={}
        self.seen_pairs=set()
        self.swaps=0
        self.verified=[]
        self.supported=0

    def descriptors_for_frame(self,frame,tracks,*args):
        self.frame=frame
        self.ages=self.age.observe(frame,tracks)
        return super().descriptors_for_frame(frame,tracks,*args)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if self.retarget:
            row=int(q[-1]);col=int(k[-1]);score=value(expit(margin[row]),self.ages,self.fps)
            blocked=set(zip(q[:-1],k[:-1]))
            candidates=[j for j in range(len(tracks)) if (row,j) not in blocked and
                        (row,int(tracks[j])) not in self.seen_pairs and score[j]>score[col]]
            if candidates:
                j=min(candidates,key=lambda j:(-score[j],tracks[j]))
                k=k.copy();k[-1]=j;self.swaps+=1
                paid=set(zip(q,k))
                self.tested=[test for test in self.tested if len(q)-1 not in test[1:3]]
                self.selected_pairs=[(r,a,b) for r,a,b in self.selected_pairs if (r,a) in paid and (r,b) in paid]
                track=int(tracks[j])
                self.pending[-1]=dict(frame=int(frame),q=row,track=track,
                    proposed=bool(self.parents.prev.get(track,np.zeros(self.nq,bool))[row]),
                    fresh=(row,track) not in self.parents.checked,parent_mean=float(self.parents.num[row]/self.parents.den[row]))
        self.pending_local=[]
        for row,col in zip(q,k):
            track=int(tracks[col]);i=int(row);base=float(expit(margin[i,col]))
            past=self.by_track.get(track,{}).get(i)
            valid=past is not None and 0<frame-past[0]<=2*self.fps
            self.pending_local.append((i,track,base,past if valid else None,self.verified_gain.gain))
        return q,k

    def local_evidence(self,frame,tracks,q,k,answers):
        for (i,track,base,past,gain),answer in zip(self.pending_local,answers,strict=True):
            if past is not None:
                old,innovation=past
                self.verified.append(dict(frame=int(frame),previous=int(old),track=track,q=i,base=base,
                    forecast=float(transported(base,innovation,gain)),gain_before=gain,answer=float(answer)))
                self.verified_gain.observe(innovation,base,answer)
            self.by_track.setdefault(track,{})[i]=(frame,float(answer)-base)
            self.seen_pairs.add((i,track))
        return q,k,answers

    def emit(self,margin,pred):
        visual=super().emit(margin,pred)>0
        direct=visual.copy();recursive=visual.copy()
        gain=self.verified_gain.gain
        for col,track in enumerate(self.tids):
            valid=[(i,d) for i,(f,d) in self.by_track.get(int(track),{}).items() if 0<self.frame-f<=2*self.fps]
            if valid:
                qi=np.array([i for i,d in valid],int);innovation=np.array([d for i,d in valid])
                base=expit(margin[qi,col])
                direct[qi,col]=transported(base,innovation,1)>.5
                recursive[qi,col]=transported(base,innovation,gain)>.5
                self.supported+=len(qi)
        self.readouts={key:np.where(mask,1.,-1.) for key,mask in zip(READOUTS,(visual,direct,recursive))}
        return self.readouts['RECURSIVE']


def unit(c,arm,teacher,guard):
    p,v,t=c['pair'],c['evaluated_video'],c['target'];d=OUT/'online'/arm/p/v
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        s=read(d/'sealed.json');assert all(file_sha(d/k)==h for k,h in s['files'].items())
        return
    ref=PRIOR/'ORIGINAL'/p/v
    def old():
        s=read(ref/'sealed.json');assert file_sha(ref/'actions.json')==s['files']['actions.json']
        return read(ref/'actions.json')
    journal=old() if arm=='B0' else None
    if teacher:teacher.begin(d)
    held=[]
    def build(*args):
        g=DelayedGaze(*args,reader=Reader(c),fps=FPS[t],retarget=arm=='B1');held.append(g);return g
    extra={};start=time.perf_counter()
    _,paid,stats=stream(c,teacher,d,ranker_class=build,journal=journal,feature_root=FEATURES,external_budget=False,extra_readouts=extra)
    wall=time.perf_counter()-start;g,=held;md=subset_metadata(t,v)
    if arm=='B0':
        np.testing.assert_array_equal(extra['VISUAL']>0,mask_from_seal(ref/'VISUAL',md))
        journal_rows=journal
    else:
        assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in paid)
        assert [a['frame_id'] for a in paid]==[a['frame_id'] for a in old()]
        journal_rows=paid
    tasks=[];files={}
    for key in READOUTS:
        f=d/key;f.mkdir(exist_ok=True)
        seal_mask(f,md,(extra[key]>0).ravel(),target=t,model=PAIRS[p][0],method=key,GT_open_attempts=len(guard))
        tasks.append(dict(folder=str(f),pair=p,video=v,method=key))
    for name,data in [('actions.json',journal_rows),('checkpoints_of_belief.json',g.verified)]:
        f=d/name;atomic_json(f,data);files[name]=file_sha(f)
    if teacher:
        for f,_ in teacher.logs:files[str(f.relative_to(d))]=file_sha(f)
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,files=files,swaps=g.swaps,stats=stats,actual_calls=len(paid),
        original_calls=len(journal_rows),supported=g.supported,verified=g.verified_gain.verified,final_gain=g.verified_gain.gain,
        wall_seconds=wall,GT_open_attempts=0))


def launch(all_cases=False):
    contract()
    selected,devices=admit();assert selected
    selected=selected[:6];domain=list(PAIRS)
    logs=OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    atomic_json(logs/('online_full_admission.json' if all_cases else 'online_admission.json'),dict(cards=selected,snapshot=devices))
    def run(i):
        for p in domain[i::len(selected)]:
            with (logs/(('full_' if all_cases else '')+p+'_online.log')).open('w') as f:
                args=[sys.executable,'-m','scripts.a800_face_delayed_online','work','--pair',p]+(['--all'] if all_cases else [])
                subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=selected[i]),check=True)
    with ThreadPoolExecutor(len(selected)) as pool:list(pool.map(run,range(len(selected))))
    docs={};tasks=[]
    for p in PAIRS:
        for c in cohort(p,all_cases):
            for arm in ('B0','B1'):
                d=OUT/'online'/arm/p/c['evaluated_video'];s=read(d/'sealed.json')
                assert not s['GT_open_attempts'] and all(file_sha(d/n)==h for n,h in s['files'].items())
                for t in s['tasks']:verify_predictions(Path(t['folder']))
                docs[str(d)]=file_sha(d/'sealed.json');tasks+=s['tasks']
    assert len(tasks)==(888 if all_cases else 72)
    label='online_full' if all_cases else 'online'
    atomic_json(OUT/(label+'_before_GT.json'),dict(units=docs,tasks=tasks,GT_open_attempts=0))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/(label+'_eval.json'),evaluate_many(tasks,max_workers=8))


def cohort(p,all_cases):
    return [c for c in cases() if c['pair']==p] if all_cases else selection(p)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd',choices=['work','launch']);ap.add_argument('--pair')
    ap.add_argument('--all',action='store_true');a=ap.parse_args()
    if a.cmd=='launch':launch(a.all)
    else:
        configure_worker();guard=generation_guard();teacher=Teacher(OUT/(a.pair+'_online.sqlite'))
        for c in cohort(a.pair,a.all):
            unit(c,'B0',None,guard);unit(c,'B1',teacher,guard)
        if teacher.client:teacher.client.close()

