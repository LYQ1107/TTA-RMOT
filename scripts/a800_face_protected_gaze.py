"""Keep kernel training questions common while allocating a small identity-check budget."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.special import expit

from scripts.a800_face_survival_gaze import (LifetimeGaze, OUT as PRIOR, EDGE, PAIRS, INPUT, FPS, Teacher,
    selection, stream, student_features, subset_metadata, Reader, pre_visual, read, file_sha, atomic_json,
    generation_guard, seal_mask, verify_predictions, configure_worker, admit, official_part, contract as prior_contract)
from scripts.a800_face_stream25 import CurrentFrameTeacher
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

OUT=PRIOR.parent/'face_protected_gaze_20261201'
MODES=('KEEP','REDIRECT','EVOLVE')


def reserved(index):
    return (index+1)%4==0


class SplitTeacher(Teacher):
    def ask(self,spec,requests):
        frame=requests[0]['frame_id']
        split=reserved(len(self.logs))
        groups=(requests[:-1],requests[-1:]) if split else (requests,)
        outputs=[];cost=Counter()
        for group in groups:
            if not group:continue
            raw=CurrentFrameTeacher.ask(self,spec,group)
            cost.update(seconds=raw[0]['batch_forward_seconds'])
            cost['peak']=max(cost['peak'],raw[0]['allocated_peak_bytes'])
            outputs.extend(raw)
        keys=('yes_probability','request_id','cache_hit','clip')
        answers=[{k:r[k] for k in keys} for r in outputs]
        data=dict(reqs=requests,answers=answers,weight=EXPECTED_WEIGHT_SHA,frame=frame,split=split,
                  logits=[[r['yes_logit'],r['no_logit']] for r in outputs],
                  tokens=[r['visual_tokens'] for r in outputs],**cost)
        path=self.where/f'{frame}.json'
        atomic_json(path,data)
        self.logs.append((path,data))
        return answers


class ProtectedGaze(LifetimeGaze):
    def __init__(self,*args,reader,mode,fps,seed):
        super().__init__(*args,reader=reader,policy='ORIGINAL',fps=fps,seed=seed)
        self.mode=mode
        self.checks=0

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if not len(q):
            return q,k
        is_check=reserved(len(self.events))
        self.current['reserved']=is_check
        if not is_check or self.mode=='KEEP':
            return q,k
        parent,_=pre_visual(self,margin,prediction)
        native=expit(margin.astype(float))
        risk=np.where(parent,1-native,native)
        p=self.contradiction.chance(parent,risk) if self.mode=='EVOLVE' else risk
        old=(int(q[-1]),int(k[-1]))
        allowed=np.ones_like(parent)
        for j,t in enumerate(tracks):
            if int(t) in self.latest:
                allowed[list(self.latest[int(t)]),j]=False
        allowed[q[:-1],k[:-1]]=False
        row,col=np.nonzero(allowed)
        if not len(row):
            return q,k
        audit=self.checks%4==0
        if audit:
            key=sha256(f'0/{self.seed}/{frame}'.encode()).digest()
            where=np.random.RandomState(int.from_bytes(key[:4],'big')).randint(len(row))
        else:
            value=p[row,col]*self.lifetime[col]
            where=np.lexsort((tracks[col],row,-value))[0]
        i,j=int(row[where]),int(col[where])
        if not audit and p[i,j]*self.lifetime[j]<=p[old]*self.lifetime[old[1]]:
            i,j=old
        q=q.copy();k=k.copy();q[-1],k[-1]=i,j
        rec=self.current
        rec.update(selected=[i,int(tracks[j])],audit=audit,base=bool(parent[i,j]),
                   risk=float(risk[i,j]),forecast=float(p[i,j]),life=float(self.lifetime[j]))
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        q,k,y=super().local_evidence(frame,tracks,q,k,y)
        if not self.current['reserved']:
            return q,k,y
        self.checks+=1
        self.tested=[r for r in self.tested if len(q)-1 not in r[1:3]]
        fixed=set(zip(q[:-1],k[:-1]))
        self.selected_pairs=[(r,a,b) for r,a,b in self.selected_pairs if (r,a) in fixed and (r,b) in fixed]
        self.pending=self.pending[:-1]
        return q[:-1],k[:-1],y[:-1]


def contract():
    prior_contract()
    assert [j for j in range(16) if reserved(j)]==[3,7,11,15]


def unit(c,mode,teacher,guard):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    dest=OUT/mode/p/v;dest.mkdir(parents=True,exist_ok=True)
    complete=dest/'sealed.json'
    if complete.exists():
        s=read(complete)
        assert all(file_sha(dest/n)==h for n,h in s['files'].items())
        for task in s['tasks']:verify_predictions(Path(task['folder']))
        return s
    student_features(c);teacher.begin(dest);teacher.batches=[]
    previous=EDGE/'RSI'/p/v;clock_path=previous/'actions.json'
    assert file_sha(clock_path)==read(previous/'sealed.json')['files']['actions.json']
    expected=[r['frame_id'] for r in read(clock_path)]
    held=[]
    def make(*args):
        gaze=ProtectedGaze(*args,reader=Reader(c),mode=mode,fps=FPS[t],seed=f'{p}/{v}')
        held.append(gaze)
        return gaze
    start=time.perf_counter();extra={}
    _,actions,stat=stream(c,teacher,dest,ranker_class=make,external_budget=False,extra_readouts=extra,feature_root=INPUT/'student'/p)
    elapsed=time.perf_counter()-start
    assert not guard and expected==[r['frame_id'] for r in actions]
    assert all(not r['cache_hit'] and max(r['causal_frames'])<=r['frame_id'] for r in actions)
    md=subset_metadata(t,v);obs=np.asarray(md['videos'][v]['observations']);gaze,=held
    unique=np.unique(obs[:,0]);cut=int(unique[len(unique)//2]);on_prefix=obs[:,0]<=cut
    check={}
    stream(c,None,dest,cutoff=cut,journal=actions,ranker_class=make,external_budget=False,extra_readouts=check,
           feature_root=INPUT/'student'/p)
    assert held[-1].events==[x for x in gaze.events if x['frame']<=cut]
    tasks=[]
    for name in ('BASE','LAST'):
        np.testing.assert_array_equal(check[name][:,on_prefix],extra[name][:,on_prefix])
        folder=dest/name
        method=mode+'/'+name
        seal_mask(folder,md,(extra[name]>0).ravel(),target=t,model=PAIRS[p][0],method=method,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=p,video=v,method=method,folder=str(folder)))
    files={}
    for name,obj in [('actions.json',actions),('forecasts.json',gaze.events)]:
        atomic_json(dest/name,obj);files[name]=file_sha(dest/name)
    batches=[x for _,x in teacher.logs]
    files.update({str(f.relative_to(dest)):file_sha(f) for f,_ in teacher.logs})
    assert [z['reserved'] for z in gaze.events]==[x['split'] for x in batches]
    kernel=[];verifier=[]
    for b in batches:
        x=[dict(frame=b['frame'],key=z['request_id'],p=z['yes_probability']) for z in b['answers']]
        kernel.extend(x[:-1] if b['split'] else x)
        if b['split']:verifier.append(x[-1])
    assert len(kernel)+len(verifier)==len(actions) and len(verifier)==gaze.checks
    for name,x in [('kernel.json',kernel),('verifier.json',verifier)]:
        atomic_json(dest/name,x);files[name]=file_sha(dest/name)
    s=dict(tasks=tasks,files=files,clock=file_sha(clock_path),gt=len(guard),prefix=int(on_prefix.sum()*len(md['episodes'])),
           paid=len(actions),protected=len(kernel),verifier=len(verifier),
           swaps=sum(e['reserved'] and e['original']!=e['selected'] for e in gaze.events),
           audit=sum(e['audit'] for e in gaze.events),forward=sum(b['seconds'] for b in batches),
           wall=elapsed,adapt=stat['adapt_and_emit_sec'],peak=max(b['peak'] for b in batches),
           tokens=sum(sum(b['tokens']) for b in batches))
    atomic_json(complete,s)
    print(p,v,mode,s['paid'],s['swaps'],round(elapsed,2),flush=True)
    return s


def worker(i):
    configure_worker();guard=generation_guard()
    teacher=SplitTeacher(OUT/f'worker_{i}.sqlite')
    for c,mode in read(OUT/'plan.json')['assign'][str(i)]:
        unit(c,mode,teacher,guard)
    frozen=teacher.client.backend.seal_frozen() if teacher.client else None
    if teacher.client:teacher.client.close()
    assert not guard
    atomic_json(OUT/f'worker_{i}.json',dict(frozen=frozen,gt=len(guard)))


def launch():
    contract();OUT.mkdir(parents=True,exist_ok=True)
    cards,snapshot=admit();cards=cards[:6];assert cards
    work=[(c,m) for d in PAIRS for c in selection(d) for m in MODES]
    assign={i:[] for i in range(len(cards))};loads=Counter()
    for c,m in sorted(work,key=lambda z:-z[0]['logical_budget']):
        i=min(assign,key=lambda i:(loads[i],i));assign[i].append([c,m]);loads[i]+=c['logical_budget']
    atomic_json(OUT/'plan.json',dict(assign=assign,cards=cards,admission=snapshot,cap=.16))
    def job(i):
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_protected_gaze','worker',str(i)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(job,assign))
    seals={};tasks=[];comparison={}
    for c,m in work:
        p,v,t=c['pair'],c['evaluated_video'],c['target']
        a=OUT/m/p/v;b=OUT/'KEEP'/p/v;s=read(a/'sealed.json');orig=read(b/'sealed.json')
        assert not s['gt'] and all(file_sha(a/n)==h for n,h in s['files'].items())
        assert s['clock']==orig['clock'] and s['paid']==orig['paid']
        protected=read(a/'kernel.json');old=read(b/'kernel.json')
        keys=all(x['key']==y['key'] and x['frame']==y['frame'] for x,y in zip(protected,old,strict=True))
        ra=np.array([x['p'] for x in protected]);rb=np.array([x['p'] for x in old])
        md=subset_metadata(t,v)
        from scripts.a800_face_entailment import mask_from_seal
        changes=int((mask_from_seal(a/'BASE',md)!=mask_from_seal(b/'BASE',md)).sum())
        comparison[m+'/'+p+'/'+v]=dict(keys=keys,soft_difference=float(abs(ra-rb).max(initial=0)),
                                       flips=int(((ra>.5)!=(rb>.5)).sum()),base_changes=changes)
        seals[str(a)]=file_sha(a/'sealed.json');tasks.extend(s['tasks'])
    atomic_json(OUT/'protection.json',comparison)
    assert all(d['keys'] and not d['flips'] and not d['base_changes'] for d in comparison.values()), 'kernel isolation failed'
    atomic_json(OUT/'before_GT.json',dict(units=seals,tasks=tasks,gt=0,plan=file_sha(OUT/'plan.json'),
                                        protection=file_sha(OUT/'protection.json')))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='worker':worker(int(sys.argv[2]))
    elif mode=='launch':launch()
    elif mode=='evaluate':official_part(OUT/'before_GT.json',OUT/'official.json')
