"""Compare three live selection policies under the same chronological foveal budget."""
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
import torch

from flex_uda.active.survival_gaze import Survival, Contradiction, contract
from scripts.a800_face_pair_visual_full import OrderedPair
from scripts.a800_face_boundary_witness import (Reader, INPUT, Teacher, pre_visual, stream, student_features,
    generation_guard, subset_metadata, seal_mask, verify_predictions, configure_worker, admit, atomic_json, file_sha, read)
from scripts.a800_face_membership_reference import selection
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_track_allocation import EDGE, PAIRS

OUT = INPUT.parent/'face_survival_gaze_20261201'
POLICIES = ('ORIGINAL','SURVIVAL','FEEDBACK')


class LifetimeGaze(OrderedPair):
    def __init__(self,*args,reader,policy,fps,seed):
        super().__init__(*args,reader=reader,batches=None,paired=False)
        self.policy = policy
        self.survival = Survival(fps)
        self.contradiction = Contradiction()
        self.seed = seed
        self.latest = {}
        self.bought = set()
        self.events = []

    def descriptors_for_frame(self,frame,tracks,*args):
        self.lifetime = self.survival.observe(frame,tracks)
        return super().descriptors_for_frame(frame,tracks,*args)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if not len(q):
            return q,k
        parent,_ = pre_visual(self,margin,prediction)
        native = expit(margin.astype(float))
        risk = np.where(parent,1-native,native)
        p = self.contradiction.chance(parent,risk) if self.policy=='FEEDBACK' else risk
        original = (int(q[-1]),int(k[-1]))
        selected = original
        audit = False
        if self.policy!='ORIGINAL':
            eligible = np.ones_like(parent)
            by_id = {int(t):j for j,t in enumerate(tracks)}
            for t,j in by_id.items():
                if t in self.latest:
                    eligible[list(self.latest[t]),j] = False
            eligible[q[:-1],k[:-1]] = False
            row,col = np.nonzero(eligible)
            if len(row):
                audit = len(self.events)%4==0
                if audit:
                    key = sha256(f'0/{self.seed}/{frame}'.encode()).digest()
                    j = np.random.RandomState(int.from_bytes(key[:4],'big')).randint(len(row))
                else:
                    value = p[row,col]*self.lifetime[col]
                    j = np.lexsort((tracks[col],row,-value))[0]
                selected = (int(row[j]),int(col[j]))
        if selected!=original:
            q=q.copy();k=k.copy();q[-1],k[-1]=selected
            paid=set(zip(q,k))
            self.tested=[rec for rec in self.tested if len(q)-1 not in rec[1:3]]
            self.selected_pairs=[(r,a,b) for r,a,b in self.selected_pairs if (r,a) in paid and (r,b) in paid]
            i,j=selected
            tr=int(tracks[j]);prev=self.parents.prev.get(tr)
            self.pending[-1]=dict(frame=int(frame),q=i,track=tr,proposed=bool(prev[i]) if prev is not None else False,
                                   fresh=(i,tr) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i]))
        i,j=selected
        self.current=dict(frame=int(frame),original=[original[0],int(tracks[original[1]])],
            selected=[i,int(tracks[j])],audit=audit,base=bool(parent[i,j]),risk=float(risk[i,j]),forecast=float(p[i,j]),
            life=float(self.lifetime[j]))
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        for i,j,a in zip(q,k,y,strict=True):
            track=int(tracks[j]);key=int(i)
            self.latest.setdefault(track,{})[key]=float(a)
            self.bought.add((key,track))
        rec=self.current
        assert rec['selected']==[int(q[-1]),int(tracks[k[-1]])]
        answer=float(y[-1]);rec['answer']=answer
        if rec['audit']:
            self.contradiction.observe(rec['base'],rec['risk'],answer)
        self.events.append(rec)
        return q,k,y

    def emit(self,margin,pred):
        base=super().emit(margin,pred)>0
        local=base.copy()
        for j,track in enumerate(self.tids):
            for i,a in self.latest.get(int(track),{}).items():
                if a!=.5:
                    local[i,j]=a>.5
        self.readouts={'BASE':np.where(base,1.,-1.),'LAST':np.where(local,1.,-1.)}
        return self.readouts['LAST']


def unit(c,policy,teacher,guard):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    dest=OUT/policy/p/v;dest.mkdir(parents=True,exist_ok=True)
    complete=dest/'sealed.json'
    if complete.exists():
        receipt=read(complete)
        assert all(file_sha(dest/n)==h for n,h in receipt['files'].items())
        for task in receipt['tasks']:verify_predictions(Path(task['folder']))
        return receipt
    student_features(c)
    ref=EDGE/'RSI'/p/v
    old=ref/'actions.json';assert file_sha(old)==read(ref/'sealed.json')['files']['actions.json']
    clock=[a['frame_id'] for a in read(old)]
    teacher.begin(dest);held=[]
    def make(*args):
        gaze=LifetimeGaze(*args,reader=Reader(c),policy=policy,fps=FPS[t],seed=f'{p}/{v}')
        held.append(gaze)
        return gaze
    start=time.perf_counter();extra={}
    _,actions,stats=stream(c,teacher,dest,ranker_class=make,external_budget=False,extra_readouts=extra,
                           feature_root=INPUT/'student'/p)
    elapsed=time.perf_counter()-start
    assert not guard and [a['frame_id'] for a in actions]==clock
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in actions)
    md=subset_metadata(t,v);gaze,=held
    obs=np.array(md['videos'][v]['observations'])
    midpoint=int(np.unique(obs[:,0])[len(np.unique(obs[:,0]))//2])
    prefix_data={}
    _,_,_=stream(c,None,dest,cutoff=midpoint,journal=actions,ranker_class=make,external_budget=False,extra_readouts=prefix_data,
                            feature_root=INPUT/'student'/p)
    chosen=obs[:,0]<=midpoint
    tasks=[]
    for name in ('BASE','LAST'):
        np.testing.assert_array_equal(prefix_data[name][:,chosen],extra[name][:,chosen])
        folder=dest/name
        seal_mask(folder,md,(extra[name]>0).ravel(),target=t,model=PAIRS[p][0],method=policy+'/'+name,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=p,video=v,method=policy+'/'+name,folder=str(folder)))
    np.testing.assert_equal(held[-1].events,[x for x in gaze.events if x['frame']<=midpoint])
    atomic_json(dest/'actions.json',actions)
    atomic_json(dest/'forecasts.json',gaze.events)
    files={name:file_sha(dest/name) for name in ('actions.json','forecasts.json')}
    files.update({str(f.relative_to(dest)):file_sha(f) for f,_ in teacher.logs})
    batch=[x for _,x in teacher.logs]
    fresh=sum(not a['cache_hit'] for a in actions)
    cost=dict(wall=elapsed,forward=sum(d['seconds'] for d in batch),tokens=sum(sum(d['tokens']) for d in batch),
              peak=max(d['peak'] for d in batch),paid=len(actions),fresh=fresh,restored=len(actions)-fresh,
              adapt=stats['adapt_and_emit_sec'])
    coverage=0
    first={}
    for a in actions:first.setdefault((a['query_id'],a['track_id']),a['frame_id'])
    for (_,tr),f in first.items():coverage+=int(np.count_nonzero((obs[:,1]==tr)&(obs[:,0]>=f)))
    assert not guard
    receipt=dict(tasks=tasks,files=files,gt=len(guard),q=len({a['query_id'] for a in actions}),pairs=len(gaze.bought),
                 covered=coverage,total=len(obs)*len(md['episodes']),cost=cost,clock=file_sha(old),
                 prefix=int(chosen.sum()*len(md['episodes'])),audit=sum(e['audit'] for e in gaze.events))
    atomic_json(complete,receipt)
    return receipt


def worker(i):
    configure_worker();g=generation_guard()
    tasks=read(OUT/'plan.json')['assign'][str(i)]
    teacher=Teacher(OUT/f'worker_{i}.sqlite')
    for c,m in tasks:
        s=unit(c,m,teacher,g)
        print(c['pair'],c['evaluated_video'],m,s['cost'],flush=True)
    frozen=teacher.client.backend.seal_frozen() if teacher.client else None
    if teacher.client:teacher.client.close()
    assert not g
    atomic_json(OUT/f'worker_{i}.json',dict(frozen=frozen,gt=len(g)))


def launch():
    contract()
    OUT.mkdir(parents=True,exist_ok=True)
    cards,snap=admit();cards=cards[:6];assert cards
    work=[(c,m) for d in PAIRS for c in selection(d) for m in POLICIES]
    loads=Counter();assign={i:[] for i in range(len(cards))}
    for c,m in sorted(work,key=lambda z:-z[0]['logical_budget']):
        i=min(assign,key=lambda i:(loads[i],i))
        assign[i].append([c,m]);loads[i]+=c['logical_budget']
    atomic_json(OUT/'plan.json',dict(assign=assign,cards=cards,admission=snap,cap=.16))
    def run(i):
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_survival_gaze','worker',str(i)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(run,assign))
    seals={};tasks=[]
    for c,m in work:
        folder=OUT/m/c['pair']/c['evaluated_video'];p=folder/'sealed.json';data=read(p)
        assert not data['gt'] and all(file_sha(folder/n)==h for n,h in data['files'].items())
        seals[str(folder)]=file_sha(p);tasks.extend(data['tasks'])
    atomic_json(OUT/'before_GT.json',dict(units=seals,tasks=tasks,gt=0,plan=file_sha(OUT/'plan.json')))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='worker':worker(int(sys.argv[2]))
    elif mode=='launch':launch()
    elif mode=='evaluate':official_part(OUT/'before_GT.json',OUT/'official.json')
