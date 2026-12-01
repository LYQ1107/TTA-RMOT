"""Compare whole questions and independent spatial factors on live causal streams."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from flex_uda.teacher.peripheral_foveal_views import _causal_history,_draw_peripheral_frame
from flex_uda.teacher.decompose_inputs import images_sha
from scripts.a800_face_mirror_teacher import (ROOT as EXPERIMENT,REPO,IGNORE,PF_DUAL_PROMPT,parse,admit,
    configure_worker,generation_guard,PeripheralFovealTeacher,EXPECTED_WEIGHT_SHA,file_sha,read,atomic_json)
from scripts.a800_face_spatial_factor import ROOT as SPATIAL,cohort,EDGE,PAIRS,task,subset_metadata,mask_from_seal
from scripts.a800_face_identity_edge import Reader,EdgeGaze,INPUT,stream,seal_mask,verify_predictions
from scripts.a800_face_stream25_counts import project_framewise

ROOT=EXPERIMENT.parent/'face_mirror_live_20261201'
ARMS=('WHOLE','SEPARATE')
CROSS=('SEPARATE_AT_WHOLE','WHOLE_AT_SEPARATE')


class LiveTeacher:
    def __init__(self,gpu):
        self.cache=ROOT/'logs'/('worker'+gpu+'.sqlite')
        self.client=None

    def ask(self,spec,reqs):
        if self.client is None:
            self.client=PeripheralFovealTeacher(REPO,[spec],self.cache,pf_mode='FACE_V6')
            assert self.client.backend.weight_sha==EXPECTED_WEIGHT_SHA
        else:
            self.client.set_videos([spec])
        c=self.client
        before=time.perf_counter()
        prepared=[]
        vk=spec['target'],spec['video_id']
        for req in reqs:
            frame,tr=req['frame_id'],req['track_id']
            spatial=parse(req['query_text'])
            if spatial:
                v=c.views
                im=v.frame(vk,frame)[0]
                pts=_causal_history(v.tracks[vk,tr],frame,spec['delta'])
                assert pts[-1].frame_id==frame
                x1,y1,x2,y2=pts[-1].bbox_xyxy
                scene,_=_draw_peripheral_frame(im,pts[-1],pts,max_side=672,draw_trail=True)
                crop=c.backend.upstream['crop_with_margin'](im,(x1,y1,x2-x1,y2-y1),.2,None,8).resize((320,320))
                ims=[scene,crop]
                prompt=(IGNORE if self.arm=='SEPARATE' else PF_DUAL_PROMPT).format(expression=req['query_text'],trail_note=' with its past trail when available')
                x=float(np.clip((x1+x2)/2/im.width,.05,.95))
                z=x if spatial[0]=='right' else 1-x
                clip=dict(causal_frames=[o.frame_id for o in pts])
                key=sha256(repr((vk,frame,tr,req['query_id'],images_sha(ims),prompt,EXPECTED_WEIGHT_SHA)).encode()).hexdigest()
            else:
                key,ims,prompt,info=c.prepare(req)
                z=1.;clip=info['clip']
            assert max(clip['causal_frames'])<=frame
            prepared.append((key,ims,prompt,z,clip,bool(spatial)))
        self.cost['prepare_s']+=time.perf_counter()-before
        raw=c.backend.forward([row[1] for row in prepared],[row[2] for row in prepared])
        self.cost['forward_s']+=raw[0]['batch_forward_seconds']
        self.cost['batches']+=1
        ans=[]
        for a,(key,_,_,z,clip,spatial) in zip(raw,prepared,strict=True):
            y=a['yes_probability']*(z if self.arm=='SEPARATE' else 1.)
            assert a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA and a['batch_size']<=4
            ans.append(dict(request_id=key,yes_probability=y,clip=clip,cache_hit=False))
            self.cost.update(physical=1,spatial=int(spatial),tokens=a['visual_tokens'])
            self.log.append(dict(key=key,yes=a['yes_logit'],no=a['no_logit'],raw=a['yes_probability'],z=z,used=y,
                                 spatial=spatial,tokens=a['visual_tokens']))
        return ans


def run(case,arm,engine,guard):
    p,v,t=case['pair'],case['evaluated_video'],case['target']
    d=ROOT/p/v/arm;d.mkdir(exist_ok=True,parents=True)
    assert file_sha(Path(case['temporal_queries']))==case['temporal_queries_sha256']
    eligible=any(parse(q['query_text']) for q in read(Path(case['temporal_queries']))['queries'])
    parent=EDGE/'RSI'/p/v
    original=read(parent/'sealed.json')
    assert eligible==bool(read(SPATIAL/p/v/'sealed.json')['eligible'])
    if not eligible:
        tt=task(parent,'LEARNED');verify_predictions(Path(tt['folder']))
        atomic_json(d/'run.json',dict(alias=True,tasks=[dict(tt,method=arm)],parent=file_sha(parent/'sealed.json'),
                    calls=original['calls'],cost=dict(physical=0,spatial=0),gt=len(guard),episodes=original['episodes']))
        return
    engine.arm=arm;engine.log=[];engine.cost=Counter()
    def build(*args):
        return EdgeGaze(*args,reader=Reader(case),policy='RSI',dest=d,record_order=True)
    reads={}
    start=time.perf_counter()
    scores,actions,stats=stream(case,engine,d,ranker_class=build,extra_readouts=reads,external_budget=False,feature_root=INPUT/'student'/p)
    clock=time.perf_counter()-start
    assert not guard and len(actions)==engine.cost['physical']==original['calls']==stats['actual_calls']
    assert file_sha(parent/'actions.json')==original['files']['actions.json']
    parent_actions=read(parent/'actions.json')
    assert [a['frame_id'] for a in actions]==[a['frame_id'] for a in parent_actions] and all(not a['cache_hit'] for a in actions)
    md=subset_metadata(t,v)
    bits=scores>0
    np.testing.assert_array_equal(bits,reads['LEARNED']>0)
    order=reads['DEPLOY_ORDER']
    obs=np.array(md['videos'][v]['observations'])
    np.testing.assert_array_equal(project_framewise(order,bits,obs),bits)
    np.save(d/'order.npy',order)
    dest=d/'pred'
    seal_mask(dest,md,bits.ravel(),target=t,model=PAIRS[p][0],method=arm,GT_open_attempts=len(guard))
    verify_predictions(dest)
    atomic_json(d/'actions.json',actions);atomic_json(d/'answers.json',engine.log)
    atomic_json(d/'run.json',dict(alias=False,calls=len(actions),episodes=original['episodes'],gt=len(guard),
                    wall=clock,fit=stats['adapt_and_emit_sec'],cost=engine.cost,parent=file_sha(parent/'sealed.json'),
                    tasks=[dict(pair=p,video=v,folder=str(dest),method=arm)],
                    files={f:file_sha(d/f) for f in ('order.npy','actions.json','answers.json')},
                    changed_query_track=sum((a['query_id'],a['track_id'])!=(b['query_id'],b['track_id']) for a,b in zip(actions,parent_actions))))


def worker(plan,gpu):
    configure_worker()
    guard=generation_guard();engine=LiveTeacher(gpu)
    for c,arm in read(plan)['jobs']:
        dest=ROOT/c['pair']/c['evaluated_video']/arm;dest.mkdir(exist_ok=True,parents=True)
        with (dest/'job.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not (dest/'run.json').exists():
                run(c,arm,engine,guard)
    final=engine.client.backend.seal_frozen() if engine.client else None
    if engine.client:engine.client.close()
    assert not guard
    atomic_json(ROOT/'logs'/(plan.stem+'_'+gpu+'_done.json'),dict(frozen=final,gt=len(guard)))


def join(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=ROOT/p/v;states=[read(d/arm/'run.json') for arm in ARMS]
    assert states[0]['alias']==states[1]['alias'] and states[0]['calls']==states[1]['calls']
    tasks=[s['tasks'][0] for s in states]
    for arm,s in zip(ARMS,states):
        assert s['gt']==0
        for f,h in s.get('files',{}).items():assert file_sha(d/arm/f)==h
        verify_predictions(Path(s['tasks'][0]['folder']))
    if states[0]['alias']:
        tasks.extend(dict(tasks[0],method=m) for m in CROSS)
    else:
        md=subset_metadata(t,v);obs=np.array(md['videos'][v]['observations'])
        for m,ranker,donor in zip(CROSS,(1,0),(0,1)):
            dest=d/m
            mask=mask_from_seal(Path(tasks[donor]['folder']),md)
            order=np.load(d/ARMS[ranker]/'order.npy',mmap_mode='r')
            out=project_framewise(order,mask,obs)
            seal_mask(dest,md,out.ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=0)
            verify_predictions(dest)
            tasks.append(dict(pair=p,video=v,folder=str(dest),method=m))
    atomic_json(d/'sealed.json',dict(tasks=tasks,alias=states[0]['alias'],runs={a:file_sha(d/a/'run.json') for a in ARMS}))
    return str(d),file_sha(d/'sealed.json'),tasks,states[0]['alias']


def launch(scope):
    data=cohort('full')
    if scope=='smoke':
        active=lambda c:bool(read(SPATIAL/c['pair']/c['evaluated_video']/'sealed.json')['eligible'])
        data=[min((c for c in data if c['pair']==p and active(c)),key=lambda x:x['logical_budget']) for p in ('C2','C3')]
    logs=ROOT/'logs';logs.mkdir(exist_ok=True,parents=True)
    jobs=[(c,a) for c in sorted(data,key=lambda c:-c['logical_budget']) for a in ARMS]
    cards,snap=admit();assert cards
    plan=logs/(scope+'.json');atomic_json(plan,dict(jobs=jobs,snapshot=snap,cap=.16))
    def execute(g):
        with (logs/(scope+'_'+g+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_mirror_live','worker',str(plan),g],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True,stdout=f,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(execute,cards[:min(len(jobs),len(cards))]))
    guard=generation_guard()
    units={};tasks=[];changed=[]
    for c in data:
        path,h,tt,alias=join(c);units[path]=h;tasks+=tt
        if not alias:changed+=tt
    assert not guard
    atomic_json(ROOT/(scope+'_seal.json'),dict(units=units,tasks=tasks))
    atomic_json(ROOT/(scope+'_new.json'),dict(units=units,tasks=changed,parent=file_sha(ROOT/(scope+'_seal.json'))))


if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(Path(sys.argv[2]),sys.argv[3])
    else:
        launch(sys.argv[1])
