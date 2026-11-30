"""Use separate full-scene and original focal questions under one common causal clock."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import ImageOps

from flex_uda.active.frozen_spatial_attention import PhraseAttention
from flex_uda.active.scene_gate import SceneGate
from scripts.a800_face_shared_scene import (OUT as JOINT, CORE, JointTeacher, OrderedPair, EXPECTED_WEIGHT_SHA, cases, configure_worker,
    generation_guard, read, atomic_json, file_sha, verify_predictions, unit)
from scripts.a800_face_token_attention import responses

OUT=JOINT.parent/'face_dual_question_20261201'
POLICIES=('UNIFORM_TRUST','FEEDBACK')
READOUTS=('LOCAL','DROP','ADD','COUNT','GATE','RSI')


class DualGaze(OrderedPair):
    def __init__(self,*args,qids,teacher,policy,**kwargs):
        super().__init__(*args,paired=False,batches=None,**kwargs)
        self.memory=SceneGate(qids);self.teacher=teacher;self.policy=policy

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        q,k,wide=self.memory.choose(self.policy,self.count,tracks,margin,q,k)
        self.teacher.wide=wide
        local=set(zip(q[~wide],k[~wide]))
        self.selected_pairs=[(i,a,b) for i,a,b in self.selected_pairs if (i,a) in local and (i,b) in local]
        self.tested=[]
        self.pending=[dict(frame=int(frame),q=int(i),track=int(tracks[j]),proposed=bool(self.parents.prev.get(tracks[j],np.zeros(len(margin),bool))[i]),
            fresh=(i,tracks[j]) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i])) for i,j in zip(q[~wide],k[~wide])]
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        wide=self.teacher.wide
        expected,densities=self.teacher.last
        assert np.array_equal(tracks,expected)
        self.memory.observe(frame,tracks,q,k,y,wide,densities)
        return q[~wide],k[~wide],y[~wide]

    def emit(self,margin,pred):
        base=super().emit(margin,pred)>0
        masks=self.memory.emit(base,self.readouts['ORDER'],self.tids)
        self.readouts={k:np.where(a,1.,-1.) for k,a in masks.items()}
        return self.readouts['RSI']


class DualTeacher(JointTeacher):
    def __init__(self,path):
        super().__init__(path,read_peripheral=False)

    def ask(self,spec,requests):
        t=requests[0]['frame_id'];assert all(r['frame_id']==t for r in requests)
        self.client.set_videos([spec])
        current=[]
        for obs in reversed(spec['observations']):
            if obs['frame_id']!=t:break
            current.append(obs)
        current.reverse();tracks=[o['track_id'] for o in current];boxes=np.array([o['bbox_xywh'] for o in current],float)
        full=self.client.views.frame((spec['target'],spec['video_id']),t)[0]
        boxes[:,2:]+=boxes[:,:2];boxes/=np.array([*full.size,*full.size])
        pano=ImageOps.contain(full,(672,672))
        keys=[];prepared={};clip=[];pic_count=[]
        for j,r in enumerate(requests):
            if self.wide[j]:
                sha=hashlib.sha256(pano.tobytes()).hexdigest()
                keys.append(hashlib.sha256(('unmarked-v1/'+sha+'/'+r['query_text']).encode()).hexdigest())
                clip.append(dict(scope='scene',causal_frames=[t]));pic_count.append(1)
            else:
                key,ims,prompt,info=self.client.prepare(r);prepared[j]=(ims,prompt)
                keys.append(key);clip.append(info['clip']);pic_count.append(len(ims))
        path=self.folder/'batches'/f'{t}.json';cached=path.exists()
        if cached:
            val=read(path);assert val['keys']==keys and val['tracks']==tracks and val['wide']==self.wide.tolist()
        else:
            results={};densities=[None]*len(keys);ses=0.;passes=0
            gl=np.flatnonzero(self.wide);lo=np.flatnonzero(~self.wide)
            if len(gl):
                cap=PhraseAttention(self.backend)
                a,m=responses(self.client,cap,[(pano,requests[j]['query_text'],boxes) for j in gl])
                cap.close()
                ses+=a[0]['batch_forward_seconds'];passes+=1
                for j,answer,spatial in zip(gl,a,m):
                    results[j]=answer;densities[j]=spatial[self.heads].mean(0).tolist()
            if len(lo):
                a=self.backend.forward([prepared[j][0] for j in lo],[prepared[j][1] for j in lo])
                ses+=a[0]['batch_forward_seconds'];passes+=1
                for j,answer in zip(lo,a):results[j]=answer
            assert all(r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for r in results.values())
            val=dict(frame=int(t),keys=keys,tracks=tracks,wide=self.wide.tolist(),scores=densities,
                logits=[[results[j]['yes_logit'],results[j]['no_logit']] for j in range(len(keys))],
                prob=[results[j]['yes_probability'] for j in range(len(keys))],visual_tokens=[results[j]['visual_tokens'] for j in range(len(keys))],
                images=pic_count,seconds=ses,model_batches=passes,weight=EXPECTED_WEIGHT_SHA,peak=int(torch.cuda.max_memory_allocated()))
            atomic_json(path,val);self.physical_calls+=len(keys)
        self.last=(tracks,val['scores']);self.timings.append(val)
        return [dict(yes_probability=p,request_id=k,cache_hit=cached,clip=cc) for p,k,cc in zip(val['prob'],keys,clip)]


def jobs():
    return [(a,c) for c in cases() if c['evaluated_video']==CORE[c['target']] for a in POLICIES]


def contract():
    from flex_uda.active.chromatic_evidence import observe
    hist=observe(np.zeros((100,100,3),np.uint8),np.array([[i*12,10,9,22] for i in range(6)]))
    def run(n,policy):
        rng=np.random.RandomState(9);names=['shirt','blue','red']*5;teacher=SimpleNamespace()
        h=DualGaze(names,rng.rand(15,3,64),None,qids=[str(i) for i in range(15)],teacher=teacher,policy=policy,reader=lambda f,ids:hist)
        outputs=[];questions=[]
        for f in range(1,n+1):
            tracks=np.arange(6)+f//3
            def ask(q,k):
                teacher.last=(tracks,[np.arange(6)+i if w else None for i,w in enumerate(teacher.wide)])
                questions.append((f,list(zip(q.tolist(),k.tolist(),teacher.wide.tolist()))))
                return np.where(teacher.wide,float(f%2),k%2)
            h.step(f,tracks,rng.rand(6,4),rng.rand(6,768),np.ones(6,bool),rng.randn(15,6),ask)
            outputs.append([h.readouts[k].copy() for k in READOUTS])
            assert h.readouts['COUNT'].shape==h.readouts['GATE'].shape and np.array_equal((h.readouts['COUNT']>0).sum(1),(h.readouts['GATE']>0).sum(1))
        assert h.memory.stats['global_calls']+h.memory.stats['focal_calls']==h.count
        return outputs,questions
    for policy in POLICIES:
        a,q=run(16,policy);b,r=run(6,policy);np.testing.assert_array_equal(a[:6],b);assert [z for z in q if z[0]<=6]==r
    g=SceneGate(['q']);ids=np.array([1,2]);m=np.array([[True,True]]);order=np.array([[1.,0.]])
    g.observe(1,ids,np.array([0]),np.array([0]),np.array([0.]),np.array([True]),[[.2,.8]])
    assert not g.emit(m,order,ids)['GATE'].any()
    g.observe(2,ids,np.array([0]),np.array([0]),np.array([1.]),np.array([False]),[None])
    assert g.emit(m,order,ids)['GATE'].tolist()==[[True,False]] and g.trust()[0]<.5
    assert g.emit(m,order,np.array([1,3]))['GATE'].tolist()==[[True,True]]
    print('causal budget, scene/local separation, delayed trust, newcomer and focal overrides passed')


def execute(output, jobs, learner, readouts, contract_test, *, fixed_quota, teacher_class=DualTeacher):
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['contract','worker','seal','eval']);parser.add_argument('--shard',type=int);parser.add_argument('--workers',type=int)
    a=parser.parse_args()
    if a.phase=='contract':contract_test()
    elif a.phase=='worker':
        configure_worker();guard=generation_guard();output.mkdir(exist_ok=True,parents=True)
        bins=[[] for _ in range(a.workers)];loads=np.zeros(a.workers)
        for job in sorted(jobs(),key=lambda z:-z[1]['logical_budget']):
            i=loads.argmin();bins[i].append(job);loads[i]+=job[1]['logical_budget']+60
        client=teacher_class(output/f'worker_{a.shard}.sqlite')
        for policy,c in bins[a.shard]:
            print(policy,c['pair'],unit(policy,c,client,guard,learner_class=learner,readouts=readouts,output=output),flush=True)
        client.close()
    elif a.phase=='seal':
        files={};tasks=[]
        for name,c in jobs():
            d=output/name/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
            assert all(file_sha(d/k)==v for k,v in s['files'].items()) and not s['GT_open_attempts']
            assert s['coverage']['global_calls']+s['coverage']['focal_calls']==s['calls']
            if fixed_quota:assert abs(s['coverage']['global_calls']-.25*s['calls'])<1
            else:assert s['coverage']['global_calls']<=(s['calls']+3)//4
            for task in s['tasks']:verify_predictions(Path(task['folder']))
            files[str(d)]=file_sha(d/'sealed.json');tasks+=s['tasks']
        assert len(tasks)==len(jobs())*len(readouts)
        atomic_json(output/'before_GT.json',dict(units=files,tasks=tasks))
    else:
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        s=read(output/'before_GT.json');assert all(file_sha(Path(d)/'sealed.json')==v for d,v in s['units'].items())
        atomic_json(output/'official_eval.json',evaluate_many(s['tasks'],max_workers=8))



if __name__=='__main__':
    execute(OUT,jobs,DualGaze,READOUTS,contract,fixed_quota=True)
