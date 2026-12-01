"""Buy causal gaze observations for joint count/rank decisions in all six directions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from scipy.special import expit

from flex_uda.active.verified_set_fixation import Observation, MemberMemory, contract
from flex_uda.active.set_decision import decision, mixture
from scripts.a800_face_count_gaze import (OrderedPair, Reader, Teacher, FEATURES, HISTORY, admit, stream,
    subset_metadata, generation_guard, atomic_json, file_sha, read, configure_worker, verify_predictions, seal_mask, PAIRS)
from scripts.a800_face_membership_value import cases,mask_from_seal
from scripts.a800_face_shared_scene_report import KD,CONTROLS,task
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_delayed_online import cohort

OUT=HISTORY.parent/'face_set_online_20261201'
ARMS=('ORIGINAL','FIXED','RECURSIVE')
READS=('VISUAL','FRAME','MEMORY')


class SetGaze(OrderedPair):
    def __init__(self,*args,reader,arm):
        super().__init__(*args,reader=reader,batches=None,paired=False)
        self.action_arm=arm
        self.set_num=.5
        self.set_den=1.
        self.set_verified=set()
        self.set_paid=set()
        self.set_history=[]
        self.set_frame=None
        self.prev_visual={}
        self.prev_visual_frame=None
        self.members=MemberMemory()
        self.set_counts=Counter()

    def descriptors_for_frame(self,frame,tracks,*args):
        self.set_frame=int(frame)
        self.set_edits={}
        return super().descriptors_for_frame(frame,tracks,*args)

    def components(self,row,tracks,margin):
        native=expit(margin[row].astype(float)).clip(1e-8,1-1e-8)
        prior=native.copy()
        if self.prev_visual_frame==self.set_frame-1:
            for j,track in enumerate(tracks):
                previous=self.prev_visual.get(int(track))
                if previous is not None:prior[j]=.2+.6*previous[row]
        return np.stack((native,prior))

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        mix_weight=float(np.clip(self.set_num/self.set_den,0,1))
        protected=len(self.set_history)%2==0
        row,old=int(q[-1]),int(k[-1])
        components={i:self.components(i,tracks,margin) for i in np.unique(q)}
        cache={}
        def inspect(i,j,w):
            key=(int(i),int(j),float(w))
            if key not in cache:cache[key]=Observation(w,components[i],j)
            return cache[key]
        fixed=learned=alternative=old
        if not protected:
            blocked={int(col) for i,col in zip(q[:-1],k[:-1]) if i==row}
            opts=[j for j,tr in enumerate(tracks) if j!=old and j not in blocked and (row,int(tr)) not in self.set_paid]
            if opts:
                native,prior=components[row]
                alternative=min(opts,key=lambda j:(-abs(prior[j]-native[j]),int(tracks[j])))
                def better(w):
                    return alternative if inspect(row,alternative,w).value>inspect(row,old,w).value+1e-12 else old
                fixed=better(.5)
                learned=better(mix_weight)
        selected={'FIXED':fixed,'RECURSIVE':learned,'ORIGINAL':old}[self.action_arm]
        if selected!=old:
            k=k.copy();k[-1]=selected
            paid=set(zip(q,k))
            self.tested=[a for a in self.tested if len(q)-1 not in a[1:3]]
            self.selected_pairs=[(r,a,b) for r,a,b in self.selected_pairs if (r,a) in paid and (r,b) in paid]
            track=int(tracks[selected])
            self.pending[-1]=dict(frame=int(frame),q=row,track=track,
                proposed=bool(self.parents.prev.get(track,np.zeros(self.nq,bool))[row]),
                fresh=(row,track) not in self.parents.checked,parent_mean=float(self.parents.num[row]/self.parents.den[row]))
        self.set_observations={}
        for i,comp in components.items():
            slots=np.flatnonzero(q==i)
            slot=min(slots,key=lambda s:(-inspect(i,k[s],.5).value,int(tracks[k[s]])))
            before=decision(*mixture(np.array([.5,.5]),comp))[0]
            self.set_observations[int(i)]=(int(slot),before,inspect(i,k[slot],.5))
        self.set_record=dict(frame=int(frame),original=int(tracks[old]),alternative=int(tracks[alternative]),
            fixed=int(tracks[fixed]),recursive=int(tracks[learned]),actual=int(tracks[selected]),w=mix_weight,
            forecasts=[dict(q=int(i),track=int(tracks[j]),reserved=bool(protected or s<len(q)-1),
                       source=float(components[i][0,j]),temporal=float(components[i][1,j])) for s,(i,j) in enumerate(zip(q,k))])
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        for i,(slot,before,look) in self.set_observations.items():
            self.set_edits[i]=(before,look.after(float(y[slot])))
        for rec,i,j,answer in zip(self.set_record['forecasts'],q,k,y,strict=True):
            key=(int(i),int(tracks[j]))
            assert key==(rec['q'],rec['track'])
            self.set_paid.add(key)
            rec['answer']=float(answer)
            if rec['reserved'] and key not in self.set_verified:
                self.set_verified.add(key)
                slope=.6*(rec['temporal']-rec['source'])
                self.set_num+=slope*(answer-(.2+.6*rec['source']))
                self.set_den+=slope**2
        self.set_history.append(self.set_record)
        return q,k,y

    def emit(self,margin,pred):
        visual=super().emit(margin,pred)>0
        order=self.readouts['ORDER']
        frame,memory=self.members.apply(self.set_frame,self.tids,visual,self.set_edits)
        self.set_counts.update(frame_changes=int(np.sum(frame!=visual)),memory_changes=int(np.sum(memory!=visual)),
             added=int(np.sum(memory&~visual)),removed=int(np.sum(~memory&visual)))
        self.prev_visual={int(tr):visual[:,j].copy() for j,tr in enumerate(self.tids)}
        self.prev_visual_frame=self.set_frame
        self.readouts={name:np.where(x,1.,-1.) for name,x in zip(READS,(visual,frame,memory))}
        if self.action_arm=='RECURSIVE':
            self.readouts['ORDER']=order-3*len(self.tids)*(~memory)
        return self.readouts['MEMORY']


def unit(c,arm,teacher,guard):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=OUT/arm/p/v
    d.mkdir(parents=True,exist_ok=True)
    seal=d/'sealed.json'
    if seal.exists():
        return
    reference=HISTORY/'online'/'B0'/p/v
    old=read(reference/'sealed.json')
    assert file_sha(reference/'actions.json')==old['files']['actions.json']
    old_actions=read(reference/'actions.json')
    held=[]
    def make(*args):
        g=SetGaze(*args,reader=Reader(c),arm=arm);held.append(g);return g
    if teacher:teacher.begin(d)
    begin=time.perf_counter()
    extra={}
    z,paid,stats=stream(c,teacher,d,journal=None if teacher else old_actions,ranker_class=make,
                        extra_readouts=extra,external_budget=False,feature_root=FEATURES)
    elapsed=time.perf_counter()-begin
    assert stats['actual_calls']==len(old_actions)
    if teacher:assert [a['frame_id'] for a in paid]==[a['frame_id'] for a in old_actions]
    md=subset_metadata(t,v)
    assert not guard and all(max(a['causal_frames'])<=a['frame_id'] for a in paid)
    masks={k:extra[k]>0 for k in READS}
    np.testing.assert_array_equal(z>0,masks['MEMORY'])
    if not teacher:
        np.testing.assert_array_equal(masks['VISUAL'],mask_from_seal(reference/'VISUAL',md))
    if arm=='RECURSIVE':
        obs=np.asarray(md['videos'][v]['observations'])
        own=masks['MEMORY'];order=extra['ORDER']
        np.testing.assert_array_equal(project_framewise(order,own,obs),own)
        for tag,kind in CONTROLS.items():
            donor=Path(task(KD/'units'/p/v,'FIXED4800_'+kind+'_MATCH25')['folder'])
            other=np.load(donor/'scores.npy',mmap_mode='r').reshape(own.shape)
            other_mask=mask_from_seal(donor,md)
            np.testing.assert_array_equal(other>0,other_mask)
            masks['P_AT_'+tag]=project_framewise(order,other_mask,obs)
            masks[tag+'_AT_P']=project_framewise(other,own,obs)
    tasks=[]
    for name,x in masks.items():
        pred=d/name;pred.mkdir(exist_ok=True)
        seal_mask(pred,md,x.ravel(),target=t,model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=name,folder=str(pred)))
    raw={'actions.json':paid if teacher else old_actions,'forecasts.json':held[0].set_history}
    files={}
    for f,data in raw.items():
        atomic_json(d/f,data);files[f]=file_sha(d/f)
    if teacher:
        for path,_ in teacher.logs:files[str(path.relative_to(d))]=file_sha(path)
    assert not guard
    atomic_json(seal,dict(files=files,tasks=tasks,logical_calls=stats['actual_calls'],stats=stats,wall=elapsed,
        newly_computed=sum(not a['cache_hit'] for a in paid),resumed=sum(a['cache_hit'] for a in paid),
        forward=sum(b['seconds'] for _,b in teacher.logs) if teacher else 0.,
        peak=max((b['peak'] for _,b in teacher.logs),default=0) if teacher else 0,
        visual_tokens=sum(sum(b['tokens']) for _,b in teacher.logs) if teacher else 0,
        events=dict(held[0].set_counts),verified=len(held[0].set_verified),GT_open_attempts=0,
        original=file_sha(reference/'sealed.json')))


def core(c):
    return c['pair']=='C2' or any(x['evaluated_video']==c['evaluated_video'] for x in cohort(c['pair'],False))


def baseline(c):
    torch.set_num_threads(1)
    unit(c,'ORIGINAL',None,generation_guard())


def validate(sample):
    tasks=[];units={}
    for c in sample:
        for arm in ARMS:
            d=OUT/arm/c['pair']/c['evaluated_video']
            s=read(d/'sealed.json')
            assert all(file_sha(d/f)==h for f,h in s['files'].items()) and not s['GT_open_attempts']
            for t in s['tasks']:verify_predictions(Path(t['folder']))
            tasks.extend(s['tasks']);units[str(d)]=file_sha(d/'sealed.json')
    assert len(units)==444 and len(tasks)==2220
    atomic_json(OUT/'before_GT.json',dict(units=units,tasks=tasks,GT_open_attempts=0))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(tasks,max_workers=12))


def launch():
    contract()
    sample=cases()
    log=OUT/'logs';log.mkdir(parents=True,exist_ok=True)
    devices,snapshot=admit()
    assert devices
    util={n:int(u) for n,uid,free,u in (s.split(', ') for s in snapshot['cards'])}
    speeds={d:1./(1.+4.*util[d]/100) for d in devices}
    schedule={};assigned=Counter()
    for tier in (True,False):
        jobs=sorted([(c,a) for c in sample if core(c)==tier for a in ARMS[1:]
                    if not (OUT/a/c['pair']/c['evaluated_video']/'sealed.json').exists()],
                    key=lambda j:-j[0]['logical_budget'])
        for c,a in jobs:
            d=min(devices,key=lambda gpu:(assigned[gpu]+c['logical_budget'])/speeds[gpu])
            schedule.setdefault(d,[]).append([c['pair'],c['evaluated_video'],a])
            assigned[d]+=c['logical_budget']
    active=[d for d in devices if d in schedule]
    atomic_json(log/'allocation.json',dict(schedule=schedule,snapshot=snapshot,cap=.16))
    def device(d):
        with (log/('gpu'+d+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_set_online','worker','--gpu',d],stdout=f,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=d),check=True)
    with ProcessPoolExecutor(8) as cpus,ThreadPoolExecutor(max(1,len(active))) as gpus:
        cpu_jobs=[cpus.submit(baseline,c) for c in sorted(sample,key=lambda c:-c['logical_budget'])]
        gpu_jobs=[gpus.submit(device,d) for d in active]
        for job in gpu_jobs+cpu_jobs:job.result()
    validate(sample)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['launch','worker','verify']);ap.add_argument('--gpu')
    args=ap.parse_args()
    if args.mode=='launch':launch()
    elif args.mode=='verify':validate(cases())
    else:
        configure_worker();guard=generation_guard()
        all_cases={(c['pair'],c['evaluated_video']):c for c in cases()}
        teacher=Teacher(OUT/'logs'/('gpu'+args.gpu+'.sqlite'))
        for p,v,a in read(OUT/'logs'/'allocation.json')['schedule'][args.gpu]:
            unit(all_cases[p,v],a,teacher,guard)
        if teacher.client:teacher.client.close()

