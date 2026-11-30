"""Strict input-matched uniform ordinary and pooled full-width distillation for shared-scene pilots."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import time

import numpy as np
from PIL import ImageOps

from scripts.a800_face_shared_scene import CORE, REPO, JointTeacher, PAIRS, worklist, configure_worker, generation_guard, read, file_sha, atomic_json, EXPECTED_WEIGHT_SHA
from scripts.a800_face_conditional_transfer import V6,PUBLIC
from scripts.a800_face_stream25_kd import spent
from scripts.a800_foveated_route1_v6_primary import _fit_ordinary_from_subset,_subsample_uniform,probability_scores
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from flex_uda.presence.predictions import seal_mask,verify_predictions

OUT=V6.parent/'face_shared_kd_20261201'


def registry():
    return {(c['pair'],c['evaluated_video']):c for _,c in worklist()}


def schedule():
    guard=generation_guard()
    data={};inv=read(PUBLIC/'face_full_budget_inventory_20261201.json')['units']
    for (p,v),c in sorted(registry().items()):
        entry=inv[p+'/'+v]['uniform']['FACE'];raw=Path(entry['path']);assert file_sha(raw)==entry['sha256']
        uids=[int(json.loads(l)['uid']) for l in raw.read_text().splitlines()]
        md=subset_metadata(c['target'],v);obs=np.asarray(md['videos'][v]['observations'])
        qs=read(Path(c['temporal_queries']))['queries']
        assert file_sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
        context=SimpleNamespace(nq=len(qs),quotas={i:int(q['logical_budget']) for i,q in enumerate(qs)})
        assert len(uids)==len(set(uids))==sum(context.quotas.values())
        events=[dict(uid=uid,q=uid//len(obs)) for uid in uids]
        match=[d['uid'] for d in _subsample_uniform(context,events,spent(c),seed=0)]
        frames=defaultdict(list)
        for uid in uids:frames[int(obs[uid%len(obs),0])].append(uid)
        data[p+'/'+v]=dict(full=uids,match=match,frames=frames,source_uid_sha=entry['sha256'])
    assert len(data)==9 and not guard
    OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'schedule.json',data);atomic_json(OUT/'schedule_sha.json',dict(sha=file_sha(OUT/'schedule.json'),GT_open_attempts=0))
    print('matched/full calls:',sum(len(d['match']) for d in data.values()),sum(len(d['full']) for d in data.values()))


def load_schedule():
    path=OUT/'schedule.json';assert file_sha(path)==read(OUT/'schedule_sha.json')['sha']
    return read(path)


class Material:
    def __init__(self,c):
        self.target,self.v=c['target'],c['evaluated_video']
        md=subset_metadata(self.target,self.v);bank=md['videos'][self.v]
        self.image_root=bank['image_root'];self.obs=np.asarray(bank['observations'])
        self.queries=read(Path(c['temporal_queries']))['queries']
        self.xywh=np.asarray([r.split(',')[2:6] for r in bank['lines']],float)
        self.rows=[dict(frame_id=int(t),track_id=int(tr),bbox_xywh=b.tolist()) for (t,tr),b in zip(self.obs,self.xywh)]
        self.chronological=np.argsort(self.obs[:,0],kind='stable')
        self.frames=self.obs[self.chronological,0]
        assert len(set(map(tuple,self.obs)))==len(self.obs)

    def frame(self,teacher,t):
        hi=self.frames.searchsorted(t,side='right');idx=self.chronological[:hi]
        rows=[self.rows[i] for i in idx]
        assert rows[-1]['frame_id']==t
        spec=dict(target=self.target,video_id=self.v,image_root=self.image_root,observations=rows,image_offset=0,
                  extension='.jpg' if self.target=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[self.target])
        teacher.client.set_videos([spec])
        im=teacher.client.views.frame((self.target,self.v),t)[0]
        at=self.chronological[self.frames.searchsorted(t):hi]
        boxes=self.xywh[at].copy();boxes[:,2:]+=boxes[:,:2];boxes/=np.array([*im.size,*im.size])
        return ImageOps.contain(im,(672,672)),boxes

    def request(self,uid,t):
        q,i=divmod(uid,len(self.obs));frame,track=map(int,self.obs[i]);assert frame==t
        expression=self.queries[q]
        return dict(target=self.target,video_id=self.v,frame_id=frame,track_id=track,query_id=expression['query_id'],query_text=expression['query_text'],view=expression['view'])


def collect(shard,workers):
    configure_worker();guard=generation_guard();plan=load_schedule()
    all_frames=sorted([(key,int(t),uids) for key,d in plan.items() for t,uids in d['frames'].items()],key=lambda r:-len(r[2]))
    cost=np.zeros(workers);jobs=[[] for _ in range(workers)]
    for job in all_frames:
        i=cost.argmin();jobs[i].append(job);cost[i]+=1+(len(job[2])+3)//4
    teacher=JointTeacher(OUT/f'worker_{shard}.sqlite',read_peripheral=False);cases=registry();bank={}
    for key,t,uids in sorted(jobs[shard],key=lambda j:(j[0],j[1])):
        p,v=key.split('/');d=OUT/'units'/p/v/'frames';d.mkdir(exist_ok=True,parents=True)
        path=d/f'{t}.json'
        if path.exists():continue
        if key not in bank:bank[key]=Material(cases[p,v])
        m=bank[key];pano,boxes=m.frame(teacher,t);records=[];secs=0.;peak=0
        for offset in range(0,len(uids),4):
            batch=uids[offset:offset+4]
            partial=d/'batches'/f'{t}_{offset}.json'
            if not partial.exists():
                requests=[m.request(uid,t) for uid in batch]
                preps=list(map(teacher.client.prepare,requests))
                assert all(max(info['clip']['causal_frames'])<=t for _,_,_,info in preps)
                local=[imgs for _,imgs,_,_ in preps]
                a,_,dt=teacher.forward([pano]*len(batch),[r['query_text'] for r in requests],[boxes]*len(batch),local,[row[2] for row in preps])
                import torch
                results=[dict(uid=uid,probability=r['yes_probability'],logits=[r['yes_logit'],r['no_logit']],visual_tokens=r['visual_tokens'],
                              images=1+len(img),view=req['view'],local_key=prep[0]) for uid,r,img,req,prep in zip(batch,a,local,requests,preps)]
                partial.parent.mkdir(exist_ok=True)
                atomic_json(partial,dict(rows=results,seconds=dt,peak=int(torch.cuda.max_memory_allocated()),weight=EXPECTED_WEIGHT_SHA))
            b=read(partial);assert [r['uid'] for r in b['rows']]==batch and b['weight']==EXPECTED_WEIGHT_SHA
            records.extend(b['rows']);secs+=b['seconds'];peak=max(peak,b['peak'])
        assert not guard
        atomic_json(path,dict(frame=t,rows=records,seconds=secs,peak=peak,GT_open_attempts=0))
    teacher.close()


def fit(c):
    from flex_uda.active.fullscope_visual_runtime import Context
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.unified_rsi_runtime import broker_rows_to_events
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video'];d=OUT/'units'/p/v;plan=load_schedule()[p+'/'+v]
    md=subset_metadata(c['target'],v);raw={};seconds=0;peak=0;files={}
    for t,uids in plan['frames'].items():
        f=d/'frames'/f'{t}.json';r=read(f)
        assert r['GT_open_attempts']==0 and [e['uid'] for e in r['rows']]==uids
        files[str(f.relative_to(d))]=file_sha(f);seconds+=r['seconds'];peak=max(peak,r['peak'])
        raw.update({e['uid']:e for e in r['rows']})
    assert set(raw)==set(plan['full'])
    if (d/'sealed.json').exists():return
    shutil.copyfile(V6/'units'/p/v/'unlabeled_normalizer.npz',d/'unlabeled_normalizer.npz')
    context=Context(c,d,None,0);accessor=FastVideoFeatureAccessor(context)
    hp=read(V6/'registration.json')['hyperparams'];assert len(context.mean)==9352 and hp['ordinary_max_steps']==4800
    tasks=[];fits={}
    for tag in ('match','full'):
        uids=plan[tag]
        selected=broker_rows_to_events(context,[raw[uid] for uid in uids])
        a,b,s=_fit_ordinary_from_subset(context,accessor,selected,hp,'cuda:0',min_steps=4800)
        assert s['events']==len(uids) and s['fit']['steps']==4800
        fits[tag]=dict(fit=s,calls=len(uids),tokens=sum(raw[i]['visual_tokens'] for i in uids),images=sum(raw[i]['images'] for i in uids))
        for k,prob in [('SOFT',a),('POOLED',b)]:
            name=tag+'/'+k;path=d/name;path.mkdir(exist_ok=True,parents=True);scores=probability_scores(prob)
            np.save(path/'scores.npy',scores)
            seal_mask(path,md,scores.ravel()>0,target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
            tasks.append(dict(pair=p,video=v,folder=str(path),method=name))
    assert not guard
    atomic_json(d/'sealed.json',dict(fits=fits,tasks=tasks,files=files,full_teacher_seconds=seconds,peak=peak,GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA))


def seal():
    files={};tasks=[]
    for p,v in registry():
        d=OUT/'units'/p/v;s=read(d/'sealed.json');files[str(d)]=file_sha(d/'sealed.json')
        assert not s['GT_open_attempts'] and all(file_sha(d/f)==h for f,h in s['files'].items())
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        tasks+=s['tasks']
    assert len(tasks)==36
    atomic_json(OUT/'before_GT.json',dict(units=files,tasks=tasks))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['schedule','collect','fit','seal','eval']);ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int)
    a=ap.parse_args()
    if a.phase=='collect':collect(a.shard,a.workers)
    elif a.phase=='fit':
        configure_worker();ordered=sorted(registry().values(),key=lambda c:-c['logical_budget'])
        for c in ordered[a.shard::a.workers]:fit(c)
    elif a.phase=='eval':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        m=read(OUT/'before_GT.json');assert all(file_sha(Path(p)/'sealed.json')==h for p,h in m['units'].items())
        atomic_json(OUT/'official_eval.json',evaluate_many(m['tasks'],max_workers=8))
    else:globals()[a.phase]()

