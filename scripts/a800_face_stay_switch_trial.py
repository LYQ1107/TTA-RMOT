"""Generate receipt-linked causal stay/switch trials and isolate official evaluation."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.special import expit, softmax, logit

from flex_uda.active.stay_switch import StaySwitchGaze,decisions
from scripts.a800_face_facility_sports import sample as sports_sample
from scripts.a800_face_identity_witness import source,cohort
from scripts.a800_face_conditional_transfer import (V6,FEATURES,PAIRS,PUBLIC,CurrentFrameTeacher,configure_worker,
    generation_guard,atomic_json,file_sha,read,subset_metadata,stream,seal_mask,verify_predictions)

ROOT=V6.parent/'face_stay_switch_trial_20261201'
ARMS=('COIN','VALUE','FEEDBACK')


def sample():
    result=[c for c in cohort() if c['target']!='SportsMOT']+sports_sample()[0]
    assert len({(c['pair'],c['evaluated_video']) for c in result})==20
    return result


def contract():
    class Reference(StaySwitchGaze):
        def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
            q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
            self.protected_logits=logits[:,q[:-1],k[:-1]]
            return q,k

        def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
            self.refs=copy.deepcopy(self.streams)
            self.ref_observer=copy.deepcopy(self.transfer)
            self.ref_mix=softmax(-self.loss-(np.logaddexp(0,self.protected_logits)-self.protected_logits*y[:-1]).sum(1))
            if len(q)>1:
                yy=y[:-1]
                self.ref_observer.observe(frame,tracks,margin,q[:-1],k[:-1],yy)
                delta=logit(np.clip(yy,expit(-6),expit(6)))-margin[q[:-1],k[:-1]]
                for s,x in zip(self.refs,self.descriptors):
                    s.append(q[:-1],tracks[k[:-1]],x[k[:-1]],delta)
            super().check_evidence(frame,tracks,q,k,margin,prediction,y)

        def emit(self,margin,prediction):
            full=super().emit(margin,prediction)
            if self.counter is not None:
                z=np.stack([margin+s.residuals(s.track_cross(self.tracks,x)) for s,x in zip(self.refs,self.descriptors)])
                p=np.einsum('s,sij->ij',self.ref_mix,expit(z))
                np.testing.assert_allclose(self.without_last(margin),p,rtol=1e-10,atol=1e-10)
                np.testing.assert_array_equal(self.readouts['OMIT_LAST'],decisions(self.ref_observer,margin,p))
            return full
    def run(n,arm):
        rng=np.random.RandomState(71)
        names=['red player','red and white player','player in shorts','all players','a blue player','the referee','yellow jersey','player on left']
        r=Reference(names,rng.rand(len(names),6,32),None,policy=arm,key='test')
        outputs=[];actions=[]
        for t in range(1,n+1):
            ts=np.arange(13)+((t-1)//2)*5
            def paid(q,k):
                assert len(set(zip(q,k)))==len(q)
                actions.append([t,list(zip(q,ts[k]))])
                return ((q+ts[k]+t)%7)/6
            y=r.step(t,ts,rng.rand(13,4),rng.rand(13,768),np.ones(13,bool),rng.randn(len(names),13),paid)
            outputs.append((y.copy(),r.readouts['OMIT_LAST'].copy()))
        return outputs,actions,r
    for arm in ARMS:
        long,a,r=run(16,arm);short,b,_=run(7,arm)
        assert b==a[:len(b)]
        assert all(np.array_equal(x,y) for l,s in zip(long,short) for x,y in zip(l,s))
        assert any(e['randomized'] for e in r.events)
        for e in r.events:
            if e['randomized']:
                assert .25<=e['p_switch']<=.75 and ((e['draw']<e['p_switch'])==(e['group']==0))
                assert e['switch'][0]!=e['stay'][0]
        assert all(c[1]!=e['selected'][1] for e in r.events for c in e['next_check'])
    print('PASS full inverse deletion vs independent protected-batch refit, counts, next-frame mixture, action support, truncation on all arms')


def validate(folder):
    s=read(folder/'sealed.json')
    for name,sha in s['sha'].items():
        assert file_sha(folder/name)==sha
    for t in s['tasks']:verify_predictions(Path(t['folder']))
    return s


def one(c,arm,teacher,guard):
    p,v=c['pair'],c['evaluated_video']
    folder=ROOT/arm/p/v
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'sealed.json').exists():
        validate(folder)
        return
    old=read(source(c)/'sealed.json')
    assert old['GT_open_attempts']==0 and file_sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
    teacher.batches=[]
    holders=[]
    def factory(*args):
        r=StaySwitchGaze(*args,policy=arm,key=p+'/'+v)
        holders.append(r)
        return r
    outputs={}
    tic=time.perf_counter()
    main,answers,stats=stream(c,teacher,folder,ranker_class=factory,external_budget=False,feature_root=FEATURES,extra_readouts=outputs)
    wall=time.perf_counter()-tic
    assert stats['actual_calls']==len(answers)==old['calls']
    assert [r['key'] for r in answers]==[k for b in teacher.batches for k in b['keys']]
    assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in answers)
    r,=holders
    assert len(r.events)==len(teacher.batches)
    (folder/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
    atomic_json(folder/'batches.json',teacher.batches)
    atomic_json(folder/'decisions.json',r.events)
    md=subset_metadata(c['target'],v)
    tasks=[]
    for name,score in [('MAIN',main),('OMIT_LAST',outputs['OMIT_LAST'])]:
        path=folder/name
        path.mkdir(exist_ok=True)
        assert np.isfinite(score).all()
        seal_mask(path,md,(score>0).ravel(),target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=name,folder=str(path)))
    assert not guard
    atomic_json(folder/'sealed.json',dict(tasks=tasks,sha={f:file_sha(folder/f) for f in
        ('answers.jsonl','decisions.json','batches.json')},policy=arm,stats=stats,calls=len(answers),weight_sha=old['weight_sha'],
        cache_hits=0,GT_open_attempts=0,wall=wall,forward=sum(b['batch_forward_sec'] for b in teacher.batches)))
    print(p,v,arm,'sealed',round(wall,2),flush=True)


def generate(shard,workers):
    configure_worker()
    guard=generation_guard()
    ROOT.mkdir(exist_ok=True,parents=True)
    teacher=CurrentFrameTeacher(ROOT/f'worker_{shard}.sqlite')
    buckets=[[] for _ in range(workers)]
    cost=np.zeros(workers)
    for c in sorted(sample(),key=lambda x:-x['logical_budget']):
        for arm in ARMS:
            j=np.argmin(cost)
            buckets[j].append((c,arm))
            cost[j]+=200+c['logical_budget']
    for c,arm in buckets[shard]:one(c,arm,teacher,guard)
    if teacher.client:teacher.client.close()


def seal():
    files=[ROOT/a/c['pair']/c['evaluated_video'] for c in sample() for a in ARMS]
    tasks=[t for f in files for t in validate(f)['tasks']]
    assert len(tasks)==120
    atomic_json(ROOT/'all_sealed_before_GT.json',dict(tasks=tasks,files={str(f):file_sha(f/'sealed.json') for f in files},GT_open_attempts=0))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('phase',choices=['contract','live','seal','official'])
    arg.add_argument('--shard',type=int,default=0)
    arg.add_argument('--workers',type=int,default=1)
    a=arg.parse_args()
    if a.phase=='live':generate(a.shard,a.workers)
    elif a.phase=='official':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        m=ROOT/'all_sealed_before_GT.json'
        for path,sha in read(m)['files'].items():assert file_sha(Path(path)/'sealed.json')==sha
        evaluate_many(read(m)['tasks'],max_workers=12)
    else:globals()[a.phase]()

