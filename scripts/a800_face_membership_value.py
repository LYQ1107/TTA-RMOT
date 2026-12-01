"""Full-video risk-reduction acquisition and matched-action readouts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time
import numpy as np
import torch

from flex_uda.active.membership_value import Roster, contract, hypotheses
from flex_uda.active.pair_decision import corrected, nominate
from scripts.a800_face_pair_visual_full import OUT as ORIGINAL, OrderedPair
from scripts.a800_face_pair_decision import (LIVE,PILOT,SEEN,FEATURES,PAIRS,EXPECTED_WEIGHT_SHA,CurrentFrameTeacher,Reader,cases,
    stream,subset_metadata,generation_guard,mask_from_seal,seal_mask,read,file_sha,atomic_json,verify_predictions)
from scripts.a800_face_conditional_transfer import configure_worker
from scripts.a800_face_shared_scene import CORE

OUT=ORIGINAL.parent/'face_membership_value_20261201'
METHODS=('VISUAL','POSTERIOR','RSI')


class Gaze(OrderedPair):
    def __init__(self,*args,policy,reader):
        super().__init__(*args,paired=False,batches=None,reader=reader)
        self.roster=Roster(self.nq)
        self.policy=policy
        self.changed_questions=0

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        old_q,old_k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        base=self.initial_mask(margin,prediction)
        if len(tracks)>1:
            alt=self.visual(margin,prediction)
            pair=self.proposals if self.proposals is not None else nominate(base,alt,tracks)
            base=corrected(base,pair,alt,np.ones(2),tracks)
        h=hypotheses(base,margin,prediction,tracks)
        q,k,moved=self.roster.choose(frame,tracks,h,old_q,old_k,self.policy=='VALUE')
        if moved:
            self.changed_questions+=moved
            selected=set(zip(q,k))
            self.selected_pairs=[(i,a,b) for i,a,b in self.selected_pairs if (i,a) in selected and (i,b) in selected]
        if not (np.array_equal(q,old_q) and np.array_equal(k,old_k)):
            self.tested=[]
            self.pending=[dict(frame=int(frame),q=int(i),track=int(tracks[j]),
                          proposed=bool(self.parents.prev.get(tracks[j],np.zeros(self.nq,bool))[i]),
                          fresh=(i,tracks[j]) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i]))
                          for i,j in zip(q,k)]
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        self.roster.update(q,k,y)
        return q,k,y

    def emit(self,margin,pred):
        visual=super().emit(margin,pred)>0
        post,mixed=self.roster.outputs(visual,margin,pred,self.tids)
        self.readouts={m:np.where(mask,1.,-1.) for m,mask in zip(METHODS,(visual,post,mixed))}
        return self.readouts['RSI']


class Teacher(CurrentFrameTeacher):
    def begin(self,folder):
        self.where=folder/'batches'
        self.where.mkdir(parents=True,exist_ok=True)
        self.logs=[]

    def ask(self,spec,reqs):
        frame=reqs[0]['frame_id'];f=self.where/f'{frame}.json'
        if f.exists():
            data=read(f)
            assert data['reqs']==reqs and data['weight']==EXPECTED_WEIGHT_SHA
            answers=[dict(r,cache_hit=True) for r in data['answers']]
        else:
            raw=super().ask(spec,reqs)
            answers=[{k:r[k] for k in ('yes_probability','request_id','cache_hit','clip')} for r in raw]
            data=dict(reqs=reqs,answers=answers,weight=EXPECTED_WEIGHT_SHA,frame=frame,
                      logits=[[r['yes_logit'],r['no_logit']] for r in raw],
                      tokens=[r['visual_tokens'] for r in raw],seconds=raw[0]['batch_forward_seconds'],
                      peak=raw[0]['allocated_peak_bytes'])
            atomic_json(f,data)
        self.logs.append((f,data))
        return answers


def one(c,policy,teacher=None):
    torch.set_num_threads(1)
    guard=generation_guard()
    pair,v=c['pair'],c['evaluated_video']
    folder=OUT/policy/pair/v
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'sealed.json'
    if receipt.exists():
        z=read(receipt)
        assert all(file_sha(folder/f)==h for f,h in z['files'].items())
        return
    original=(PILOT if (pair,v) in SEEN else LIVE)/'active'/pair/v
    s=read(original/'sealed.json');src=original/'answers.jsonl'
    assert file_sha(src)==s['files'][src.name] and s['GT_open_attempts']==0 and s['weight']==EXPECTED_WEIGHT_SHA
    journal=[json.loads(l) for l in src.read_text().splitlines()]
    replay=policy=='ORIGINAL'
    held=[]
    def build(*args):
        g=Gaze(*args,reader=Reader(c),policy=policy);held.append(g);return g
    if teacher:teacher.begin(folder)
    start=time.perf_counter();extra={}
    scores,paid,stats=stream(c,teacher,folder,ranker_class=build,feature_root=FEATURES,
                             journal=journal if replay else None,extra_readouts=extra,external_budget=False)
    loop=time.perf_counter()-start
    learner,=held
    acts=journal if replay else paid
    assert [a['frame_id'] for a in acts]==[a['frame_id'] for a in journal]
    assert len(acts)==stats['actual_calls']==len(learner.roster.records)
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in acts)
    md=subset_metadata(c['target'],v)
    names=[ep['expression_id'] for ep in md['episodes']]
    assert all((a['frame_id'],a['query_id'],a['track_id'])==(r['frame'],names[r['q']],r['track']) and a['probability']==r['p_teacher']
               for a,r in zip(acts,learner.roster.records,strict=True))
    if replay:
        np.testing.assert_array_equal(extra['VISUAL']>0,mask_from_seal(ORIGINAL/pair/v/'VISUAL',md))
    np.testing.assert_array_equal(scores,extra['RSI'])
    tasks=[]
    for key in METHODS:
        path=folder/key;path.mkdir(exist_ok=True)
        seal_mask(path,md,(extra[key]>0).ravel(),target=c['target'],model=PAIRS[pair][0],method=key,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=v,method=key,folder=str(path)))
    files={}
    for f,obj in [('actions.json',acts),('forecasts.json',learner.roster.records)]:
        path=folder/f;atomic_json(path,obj);files[f]=file_sha(path)
    if replay:
        cost=dict(new=0,reused=len(acts),source_loop_s=s['seconds'],forward_s=s['forward'],tokens=None,peak=None)
    else:
        for path,_ in teacher.logs:files[str(path.relative_to(folder))]=file_sha(path)
        cost=dict(new=sum(not a['cache_hit'] for a in acts),reused=sum(a['cache_hit'] for a in acts),
                  forward_s=sum(d['seconds'] for _,d in teacher.logs),tokens=sum(sum(d['tokens']) for _,d in teacher.logs),
                  peak=max(d['peak'] for _,d in teacher.logs))
    assert not guard
    atomic_json(receipt,dict(tasks=tasks,pair=pair,video=v,policy=policy,calls=len(acts),cost=cost,
                queries=len(names),paid_queries=int(learner.roster.asked.sum()),seconds=loop,changed=learner.changed_questions,
                trust=learner.roster.trust(),files=files,journal=file_sha(src),GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA))


def reference(c):
    one(c,'ORIGINAL')


def cpu():
    with ProcessPoolExecutor(8) as pool:list(pool.map(reference,sorted(cases(),key=lambda c:-c['logical_budget'])))


def worker(shard,n):
    configure_worker()
    bins=[[] for _ in range(n)];loads=np.zeros(n)
    for c in sorted(cases(),key=lambda c:-c['logical_budget']):
        i=int(loads.argmin());bins[i].append(c);loads[i]+=c['logical_budget']+60
    teacher=Teacher(OUT/f'worker_{shard}.sqlite')
    # Verify the small normal entry point on every worker before larger units.
    for c in sorted(bins[shard],key=lambda c: c['evaluated_video']!=CORE[c['target']]):
        print(c['pair'],c['evaluated_video'],flush=True);one(c,'VALUE',teacher)
    if teacher.client is not None:teacher.client.close()


def seal():
    files={};tasks=[];nq=0
    for c in cases():
        for policy in ('ORIGINAL','VALUE'):
            d=OUT/policy/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
            assert not s['GT_open_attempts'] and all(file_sha(d/k)==h for k,h in s['files'].items())
            files[str(d)]=file_sha(d/'sealed.json');tasks+=s['tasks']
            if policy=='VALUE':nq+=s['queries']
            for t in s['tasks']:verify_predictions(Path(t['folder']))
    assert len(files)==296 and len(tasks)==888 and nq==3506
    atomic_json(OUT/'before_GT.json',dict(units=files,tasks=tasks,queries=nq,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    s=read(OUT/'before_GT.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in s['units'].items())
    atomic_json(OUT/'official_eval.json',evaluate_many(s['tasks'],max_workers=12))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('contract','cpu','worker','seal','eval','launch','smoke'))
    parser.add_argument('--shard',type=int);parser.add_argument('--workers',type=int)
    a=parser.parse_args()
    if a.stage=='contract':contract()
    elif a.stage=='cpu':cpu()
    elif a.stage=='worker':worker(a.shard,a.workers)
    elif a.stage=='smoke':
        c=next(c for c in cases() if c['pair']=='C1' and c['evaluated_video']==CORE[c['target']]);one(c,'ORIGINAL')
    elif a.stage=='seal':seal()
    elif a.stage=='eval':evaluate()
    else:
        from scripts.a800_face_membership_launch import launch
        launch()


if __name__=='__main__':main()

