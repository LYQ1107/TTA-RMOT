"""Full six-direction replay with validation on a later identity in the same query."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from flex_uda.active.count_witness import DistinctWitness,contract
from scripts.a800_face_set_online import (OUT as FULL, OrderedPair, Reader, PAIRS, FEATURES, cases,
    stream, subset_metadata, mask_from_seal, seal_mask, verify_predictions, generation_guard,
    read, atomic_json, file_sha)
from scripts.a800_face_shared_scene_report import PUBLIC

OUT=FULL.parent/'face_count_witness_20261201'
MODES=('BASE','IMMEDIATE','DELAY','VALIDATED')


def pre_visual(learner,margin,prediction):
    # Emitting a hypothetical prior changes ParentMemory.prev. Isolate that state.
    shadow=copy.copy(learner)
    shadow.parents=copy.deepcopy(learner.parents)
    bits=OrderedPair.emit(shadow,margin,prediction)>0
    return bits,shadow.readouts['ORDER']


class WitnessGaze(OrderedPair):
    def __init__(self,*args,reader,dest):
        super().__init__(*args,reader=reader,batches=None,paired=False)
        self.count_trials=DistinctWitness(self.nq)
        self.dest=dest
        self.observation=None
        self.forecast_hashes={}

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        q,k=self.route(frame,tracks,margin,prediction,crosses,mix,q,k)
        self.quoted=[]
        fresh=self.count_trials.fresh_groups(q,tracks[k])
        if any(i in self.count_trials.pending for i in fresh):
            mask,order=pre_visual(self,margin,prediction)
            rank=np.argsort(np.argsort(-order,axis=1,kind='stable'),axis=1)
            self.quoted=self.count_trials.quote(frame,tracks,q,tracks[k],mask,rank)
            path=self.dest/'forecasts'/(str(frame)+'.json')
            atomic_json(path,self.quoted)
            self.forecast_hashes[path.name]=file_sha(path)
        return q,k

    def route(self,frame,tracks,margin,prediction,crosses,mix,q,k):
        return q,k

    def local_evidence(self,frame,tracks,q,k,answers):
        self.observation=(frame,q.copy(),tracks[k].copy(),answers.copy(),self.quoted)
        return q,k,answers

    def emit(self,margin,pred):
        base=super().emit(margin,pred)>0
        order=self.readouts['ORDER']
        rank=np.argsort(np.argsort(-order,axis=1,kind='stable'),axis=1)
        k=base.sum(axis=1)
        assert np.array_equal(rank<k[:,None],base)
        self.readouts={'BASE':np.where(base,1.,-1.)}
        for name,model in self.count_trials.rates.items():
            wanted=model.sizes(k,base.shape[1])
            self.readouts[name]=np.where(rank<wanted[:,None],1.,-1.)
        if self.observation is not None:
            self.count_trials.observe(*self.observation)
            self.observation=None
        return self.readouts['VALIDATED']


def one(case):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=case['pair'],case['evaluated_video']
    d=OUT/p/v
    if (d/'sealed.json').exists():
        verify(d)
        return
    (d/'forecasts').mkdir(parents=True,exist_ok=True)
    src=FULL/'ORIGINAL'/p/v
    ref=read(src/'sealed.json')
    assert not ref['GT_open_attempts'] and file_sha(src/'actions.json')==ref['files']['actions.json']
    journal=read(src/'actions.json')
    assert all(max(x['causal_frames'])<=x['frame_id'] for x in journal)
    held=[]
    def make(*args):
        g=WitnessGaze(*args,reader=Reader(case),dest=d);held.append(g);return g
    reads={}
    start=time.perf_counter()
    score,_,stats=stream(case,None,d,journal=journal,ranker_class=make,extra_readouts=reads,
                       external_budget=False,feature_root=FEATURES)
    elapsed=time.perf_counter()-start
    target=case['target'];md=subset_metadata(target,v)
    np.testing.assert_array_equal(reads['BASE']>0,mask_from_seal(src/'VISUAL',md))
    np.testing.assert_array_equal(score,reads['VALIDATED'])
    tasks=[]
    for m in MODES:
        dest=d/m;dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(reads[m]>0).ravel(),target=target,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=p,video=v,method=m,folder=str(dest)))
    g,=held
    w=g.count_trials
    assert not guard and stats['actual_calls']==len(journal)
    for e in w.events:
        assert e['frame']>e['start'] and not set(e['support'])&{r['track'] for r in e['witnesses']}
    assert len(w.pending)+len(w.events)==w.support_batches
    atomic_json(d/'validations.json',w.events)
    atomic_json(d/'sealed.json',dict(reference=file_sha(src/'sealed.json'),tasks=tasks,GT_open_attempts=0,new_calls=0,
        calls=len(journal),episodes=len(md['episodes']),base_rows=score.size,seconds=elapsed,
        supports=w.support_batches,unwitnessed=len(w.pending),witnessed=len(w.events),
        admits=sum(e['admit'] for e in w.events),forecasts=g.forecast_hashes,events=file_sha(d/'validations.json')))


def verify(d):
    s=read(d/'sealed.json')
    assert not s['GT_open_attempts'] and s['new_calls']==0
    assert file_sha(d/'validations.json')==s['events']
    assert all(file_sha(d/'forecasts'/n)==h for n,h in s['forecasts'].items())
    for t in s['tasks']:verify_predictions(Path(t['folder']))
    return s


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['smoke','full'])
    a=ap.parse_args()
    contract()
    data=cases()
    if a.mode=='smoke':
        one(next(c for c in data if c['pair']=='C2' and c['evaluated_video']=='0005'))
    else:
        with ProcessPoolExecutor(16) as pool:list(pool.map(one,data))
        units={};tasks=[];calls=episodes=0
        for c in data:
            d=OUT/c['pair']/c['evaluated_video'];s=verify(d)
            units[str(d)]=file_sha(d/'sealed.json');tasks.extend(s['tasks'])
            calls+=s['calls'];episodes+=s['episodes']
        assert (len(units),len(tasks),calls,episodes)==(148,592,14038,3506)
        atomic_json(OUT/'before_eval.json',dict(units=units,tasks=tasks,calls=calls,episodes=episodes))
        subprocess.run([sys.executable,'-m','scripts.a800_face_count_witness_report'],check=True)
