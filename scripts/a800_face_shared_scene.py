"""Paid prefix scene scan followed by a focal verification in the same frozen Qwen sample."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import torch
from PIL import Image, ImageOps

from flex_uda.active.frozen_spatial_attention import PhraseAttention
from flex_uda.active.shared_scene import SceneMemory
from scripts.a800_face_pair_visual_full import OrderedPair, OUT as COMPLETE
from scripts.a800_face_pair_decision import (FEATURES, LIVE, PILOT, SEEN, Reader, cases, configure_worker, generation_guard, stream,
    subset_metadata, seal_mask, verify_predictions, EXPECTED_WEIGHT_SHA, file_sha, read, atomic_json, PAIRS)
from scripts.a800_face_token_attention import OUT as CAL, REPO, PeripheralFovealTeacher, synthetic

OUT = COMPLETE.parent / 'face_shared_scene_20261201'
POLICIES=('PARENT','BALANCED','FIXED','FEEDBACK')
READOUTS=('LOCAL','SCENE','HALF','RSI')
CORE={'Dance':'dancetrack0004','KITTI-V2':'0005','SportsMOT':'v_00HRwkvvjtQ_c001'}


def worklist():
    return [(p,c) for c in cases() for p in POLICIES if c['evaluated_video']==CORE[c['target']]
            or (c['pair']=='C2' and p in ('PARENT','FEEDBACK'))]


class JointTeacher:
    def __init__(self,path,*,read_peripheral=True):
        self.client=PeripheralFovealTeacher(REPO,[],path,pf_mode='FACE_V6')
        self.backend=self.client.backend
        self.reader=PhraseAttention(self.backend) if read_peripheral else None
        calibration=read(CAL/'calibration.json')
        assert file_sha(CAL/'calibration.json')==read(CAL/'before_GT.json')['files'][str(CAL/'calibration.json')]
        assert self.backend.weight_sha==calibration['weight']==EXPECTED_WEIGHT_SHA
        self.heads=calibration['groups']['selected']

    @torch.inference_mode()
    def forward(self,panos,expressions,boxes,local_images,local_prompts):
        backend=self.backend
        torch.cuda.synchronize()
        start=time.perf_counter()
        messages=[]
        for full,q,local,prompt in zip(panos,expressions,local_images,local_prompts,strict=True):
            content=[dict(type='image',image=full),dict(type='text',text='In this image, can you see '+q+'? Answer Yes or No.\n')]
            content.extend(dict(type='image',image=image) for image in local)
            content.append(dict(type='text',text='For the final answer, the following image numbers refer to the views after the overview. '+prompt))
            messages.append([dict(role='user',content=content)])
        if self.reader is not None:
            self.reader.start(expressions,boxes,[1+len(x) for x in local_images])
        backend.capture=[]
        backend.processor.tokenizer.padding_side='left'
        inputs=backend.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True).to(backend.device)
        backend.model(**inputs,logits_to_keep=1)
        maps=self.reader.finish() if self.reader is not None else None
        torch.cuda.synchronize()
        secs=time.perf_counter()-start
        backend.check_versions()
        assert len(backend.capture)==len(expressions)
        return backend.capture,([m[self.heads].mean(0) for m in maps] if maps is not None else None),secs

    def begin(self,folder):
        self.folder=folder;self.timings=[];self.physical_calls=0
        (folder/'batches').mkdir(exist_ok=True,parents=True)

    def ask(self,spec,requests):
        frame=requests[0]['frame_id'];tracks=[];xywh=[]
        for obs in reversed(spec['observations']):
            if obs['frame_id']!=frame:break
            tracks.append(obs['track_id']);xywh.append(obs['bbox_xywh'])
        tracks.reverse();xywh.reverse()
        assert len(set(tracks))==len(tracks) and all(r['frame_id']==frame for r in requests)
        self.client.set_videos([spec])
        prepared=list(map(self.client.prepare,requests))
        keys,imgs,prompts,info=zip(*prepared)
        pano=self.client.views.frame((spec['target'],spec['video_id']),frame)[0]
        width,height=pano.size
        box=np.asarray(xywh,float);box[:,2:]+=box[:,:2];box/=np.array([width,height,width,height])
        overview=ImageOps.contain(pano,(672,672))
        digest=hashlib.sha256(overview.tobytes()).hexdigest()
        keys=[hashlib.sha256(('shared-scene-v1/'+digest+'/'+k).encode()).hexdigest() for k in keys]
        path=self.folder/'batches'/f'{frame}.json'
        cached=path.exists()
        if cached:
            val=read(path)
            assert keys==val['keys'] and val['tracks']==tracks and val['weight']==EXPECTED_WEIGHT_SHA
        else:
            ans,maps,secs=self.forward([overview]*len(keys),[r['query_text'] for r in requests],[box]*len(keys),imgs,prompts)
            val=dict(frame=int(frame),keys=keys,tracks=tracks,scores=[m.tolist() for m in maps],logits=[[r['yes_logit'],r['no_logit']] for r in ans],
                prob=[r['yes_probability'] for r in ans],visual_tokens=[r['visual_tokens'] for r in ans],images=[1+len(g) for g in imgs],
                seconds=secs,weight=EXPECTED_WEIGHT_SHA,overview_sha=digest,peak=int(torch.cuda.max_memory_allocated()))
            assert all(np.isfinite(val['prob']))
            atomic_json(path,val);self.physical_calls+=len(keys)
        self.timings.append(val);self.last=(tracks,val['scores'])
        return [dict(yes_probability=p,request_id=k,cache_hit=cached,clip=i['clip']) for p,k,i in zip(val['prob'],keys,info)]

    def close(self):
        if self.reader is not None:self.reader.close()
        self.client.close()


class SharedGaze(OrderedPair):
    def __init__(self,*args,qids,teacher,policy,**kwargs):
        super().__init__(*args,paired=False,batches=None,**kwargs)
        self.memory=SceneMemory(qids)
        self.teacher=teacher
        self.policy=policy

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        newq,newk=self.memory.select(self.policy,tracks,margin,q,k)
        if not (np.array_equal(q,newq) and np.array_equal(k,newk)):
            selected=set(zip(newq,newk))
            self.selected_pairs=[(i,a,b) for i,a,b in self.selected_pairs if (i,a) in selected and (i,b) in selected]
            self.tested=[]
            self.pending=[dict(frame=int(frame),q=int(i),track=int(tracks[j]),proposed=bool(self.parents.prev.get(tracks[j],np.zeros(len(margin),bool))[i]),
                fresh=(i,tracks[j]) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i])) for i,j in zip(newq,newk)]
        return newq,newk

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        people,densities=self.teacher.last
        assert np.array_equal(people,tracks)
        self.memory.observe(frame,tracks,q,k,y,densities)
        super().check_evidence(frame,tracks,q,k,margin,prediction,y)

    def emit(self,margin,pred):
        local=super().emit(margin,pred)>0
        masks=self.memory.outputs(local,self.readouts['ORDER'],self.tids)
        self.readouts={key:np.where(m,1.,-1.) for key,m in masks.items()}
        return self.readouts['RSI']


def unit(policy,c,teacher,guard,*,learner_class=SharedGaze,readouts=READOUTS,output=OUT):
    p,v=c['pair'],c['evaluated_video']
    d=output/policy/p/v;record=d/'sealed.json'
    if record.exists():
        z=read(record)
        assert all(file_sha(d/f)==h for f,h in z['files'].items())
        return z['calls']
    original=(PILOT if (p,v) in SEEN else LIVE)/'active'/p/v
    journal=original/'answers.jsonl'
    assert file_sha(journal)==read(original/'sealed.json')['files']['answers.jsonl']
    reference=[json.loads(l)['frame_id'] for l in journal.read_text().splitlines()]
    md=subset_metadata(c['target'],v)
    qids=[e['expression_id'] for e in md['episodes']]
    held=[]
    def build(*args):
        learner=learner_class(*args,qids=qids,teacher=teacher,policy=policy,reader=Reader(c));held.append(learner);return learner
    teacher.begin(d);extra={};start=time.perf_counter()
    scores,paid,stats=stream(c,teacher,d,external_budget=False,ranker_class=build,feature_root=FEATURES,extra_readouts=extra)
    wall=time.perf_counter()-start
    assert reference==[a['frame_id'] for a in paid] and len(paid)==stats['actual_calls']
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in paid)
    assert [k for b in teacher.timings for k in b['keys']]==[a['key'] for a in paid]
    assert not guard and np.array_equal(scores,extra['RSI'])
    atomic_json(d/'actions.json',paid)
    learner,=held
    atomic_json(d/'feedback.json',learner.memory.receipts)
    files={f:file_sha(d/f) for f in ('actions.json','feedback.json')}
    for b in teacher.timings:
        f='batches/'+str(b['frame'])+'.json';files[f]=file_sha(d/f)
    tasks=[]
    for name in readouts:
        path=d/name;path.mkdir(exist_ok=True)
        bits=extra[name]>0
        seal_mask(path,md,bits.ravel(),target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=name,folder=str(path)))
    atomic_json(record,dict(policy=policy,calls=len(paid),new_calls=teacher.physical_calls,replayed=len(paid)-teacher.physical_calls,files=files,tasks=tasks,
        seconds=wall,clock_source=file_sha(journal),visual_tokens=sum(sum(b['visual_tokens']) for b in teacher.timings),images=sum(sum(b['images']) for b in teacher.timings),
        forward_seconds=sum(b['seconds'] for b in teacher.timings),peak=max(b['peak'] for b in teacher.timings),coverage=learner.memory.stats,
        temporal_verifications=len(learner.memory.receipts),weight=EXPECTED_WEIGHT_SHA,GT_open_attempts=len(guard)))
    return len(paid)


def worker(shard,workers):
    configure_worker();guard=generation_guard()
    jobs=[[] for _ in range(workers)];loads=np.zeros(workers)
    for policy,c in sorted(worklist(),key=lambda x:-x[1]['logical_budget']):
        j=loads.argmin();jobs[j].append((policy,c));loads[j]+=c['logical_budget']+70
    client=JointTeacher(OUT/f'worker{shard}.sqlite')
    for policy,c in jobs[shard]:
        print(policy,c['pair'],c['evaluated_video'],unit(policy,c,client,guard),flush=True)
    client.close()


def seal():
    files={};tasks=[];calls=0
    for policy,c in worklist():
        d=OUT/policy/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
        assert not s['GT_open_attempts'] and s['weight']==EXPECTED_WEIGHT_SHA
        assert all(file_sha(d/f)==h for f,h in s['files'].items())
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        files[str(d)]=file_sha(d/'sealed.json');tasks+=s['tasks'];calls+=s['calls']
    assert len(files)==30 and len(tasks)==120
    atomic_json(OUT/'before_GT.json',dict(units=files,tasks=tasks,calls=calls))


def contract():
    from flex_uda.active.chromatic_evidence import observe
    from types import SimpleNamespace
    hist=observe(np.full((64,64,3),60,np.uint8),np.array([[2+i*10,4,9,19] for i in range(6)]))
    def run(n,policy):
        rng=np.random.RandomState(9);texts=['player in red','player','referee']*5
        teacher=SimpleNamespace();ids=[str(i) for i in range(15)]
        h=SharedGaze(texts,rng.rand(15,4,64),None,reader=lambda t,ids:hist,qids=ids,teacher=teacher,policy=policy)
        log=[];snap=[]
        for f in range(1,n+1):
            tracks=np.arange(6)+f//2
            def ask(q,k):
                assert len(set(zip(q,k)))==len(q)
                log.append((f,q.tolist(),k.tolist()))
                teacher.last=(tracks,[np.roll(np.arange(6),qi) for qi in q])
                return (k%3)/2
            h.step(f,tracks,rng.rand(6,4),rng.randn(6,768),np.ones(6,bool),rng.randn(15,6),ask)
            snap.append([h.readouts[k].copy() for k in READOUTS])
        return log,snap
    lens=[]
    for p in POLICIES:
        a,x=run(20,p);b,y=run(7,p)
        assert [r for r in a if r[0]<=7]==b
        np.testing.assert_array_equal(x[:7],y)
        lens.append([(f,len(q)) for f,q,k in a])
    assert all(l==lens[0] for l in lens)
    memory=SceneMemory(['a'])
    memory.observe(1,np.array([10,11]),[0],[0],[.9],[[.1,.9]])
    assert memory.trust[0]==.5 and not memory.receipts
    memory.outputs(np.array([[True,False]]),np.array([[2.,1.]]),np.array([10,11]))
    memory.observe(2,np.array([10,11]),[0],[1],[1.],[[1.,.1]])
    assert len(memory.receipts)==1 and memory.trust[0]==.75
    print('prefix, readout counts, budget and delayed-evidence contracts passed')


def smoke():
    configure_worker();guard=generation_guard();OUT.mkdir(exist_ok=True,parents=True)
    teacher=JointTeacher(OUT/'smoke.sqlite')
    sample=synthetic(0,1)
    imgs,qs,boxes=zip(*[r[:3] for r in sample])
    prompts=['Does this specific object match "'+q+'"? Answer Yes or No.' for q in qs]
    a,m,t=teacher.forward(imgs,qs,boxes,[[im.crop((0,0,192,192))] for im in imgs],prompts)
    b,n,u=teacher.forward(imgs,qs,boxes,[[Image.new('RGB',(192,192),'gray')] for im in imgs],prompts)
    difference=float(np.max(np.abs(np.asarray(m)-np.asarray(n))))
    np.testing.assert_allclose(m,n,rtol=1e-5,atol=1e-5)
    assert not guard
    atomic_json(OUT/'smoke.json',dict(calls=8,prefix_difference=difference,local_logits=[[h['yes_logit'],j['yes_logit']] for h,j in zip(a,b)],
        seconds=t+u,GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA))
    teacher.close();print('postfix intervention max prefix error',difference,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['contract','smoke','worker','seal','eval'])
    parser.add_argument('--shard',type=int);parser.add_argument('--workers',type=int,default=6)
    a=parser.parse_args()
    if a.phase=='worker':worker(a.shard,a.workers)
    elif a.phase=='eval':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        m=read(OUT/'before_GT.json')
        assert all(file_sha(Path(p)/'sealed.json')==h for p,h in m['units'].items())
        atomic_json(OUT/'official_eval.json',evaluate_many(m['tasks'],max_workers=10))
    else:globals()[a.phase]()

