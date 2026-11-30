"""Run causal identity-specific visual measurements and leave-one-track-out count estimates."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from flex_uda.active.identity_scope import IdentityScope, ScopedGaze
from flex_uda.active.conditional_query_transfer import ConditionalTransfer
from flex_uda.teacher.peripheral_foveal_views import (EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, classify_semantic_cortical_route)
from scripts.a800_face_conditional_transfer import (FEATURES, PAIRS, V6, atomic_json, cases, configure_worker,
    file_sha, generation_guard, read, seal_mask, stream, subset_metadata, verify_predictions)
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_group_glance_scope import COLORS, FONT, REPO
from scripts.a800_face_identity_witness import source
from scripts.a800_face_stay_switch_trial import sample

OUT=V6.parent/'face_identity_scope_20261201'
PILOT=('MARKED_FIXED','FOCUS_FIXED','FOCUS_LIVE')


def scoped_board(image, boxes, visible):
    canvas=Image.new('RGB',(672,448),'#202020')
    scene=image.copy()
    upper=ImageDraw.Draw(scene)
    lower=ImageDraw.Draw(canvas)
    for i,(x,y,w,h) in enumerate(boxes):
        name='ABC'[i]
        if name not in visible:continue
        upper.rectangle((x,y,x+w,y+h),outline=COLORS[i],width=max(3,image.width//170))
        upper.text((x,y),name,font=FONT,fill='white',stroke_width=2,stroke_fill='black')
        xy=(max(0,int(x-.1*w)),max(0,int(y-.1*h)),min(image.width,int(np.ceil(x+1.1*w))),
            min(image.height,int(np.ceil(y+1.1*h))))
        left=224*i
        if xy[2]>xy[0] and xy[3]>xy[1]:
            crop=ImageOps.contain(image.crop(xy),(218,198))
            canvas.paste(crop,(left+(224-crop.width)//2,247+(198-crop.height)//2))
        lower.rectangle((left+1,225,left+222,446),outline=COLORS[i],width=2)
        lower.text((left+5,225),name,font=FONT,fill=COLORS[i])
    top=ImageOps.contain(scene,(672,224))
    canvas.paste(top,((672-top.width)//2,(224-top.height)//2))
    return canvas


class ScopedTeacher:
    def __init__(self,shard):
        self.client=PeripheralFovealTeacher(REPO,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')

    def ask(self,spec,requests):
        frame=requests[0]['frame_id']
        assert all(r['frame_id']==frame for r in requests)
        boxes={}
        for o in reversed(spec['observations']):
            if o['frame_id']!=frame:break
            boxes[o['track_id']]=o['bbox_xywh']
        path=Path(spec['image_root'])/(f'{frame:06d}'+spec['extension'])
        img_sha=file_sha(path)
        with Image.open(path) as f:im=f.convert('RGB')
        images=[];prompts=[];info=[]
        moving=[classify_semantic_cortical_route(r['query_text'],r['view'])[0]=='DORSAL_EGO_KINEMATIC' for r in requests]
        if any(moving):self.client.set_videos([spec])
        for motion,r in zip(moving,requests):
            target=r['track_id']
            if motion:
                key,ims,prompt,meta=self.client.prepare(r)
                clip=meta['clip']
                assert max(clip['causal_frames'])<=frame
                content_sha=key
                members=[target]
            else:
                def center(t):
                    x,y,w,h=boxes[t]
                    return np.array([(x+w/2)/im.width,(y+h/2)/im.height])
                xy=center(target)
                near=sorted((tr for tr in boxes if tr!=target),key=lambda tr:(np.sum((center(tr)-xy)**2),tr))[:2]
                members=sorted([target,*near])
                letter='ABC'[members.index(target)]
                visible='ABC'[:len(members)] if self.mark_all else letter
                rendered=scoped_board(im,[boxes[t] for t in members],visible)
                prompt=(f'Top is the whole current scene. Close-ups of marked subjects are below. Description: "{r["query_text"]}". '
                    f'Does marked subject {letter} match the description? Judge that subject independently of the others. Answer Yes or No.')
                ims=[rendered]
                content_sha=hashlib.sha256(rendered.tobytes()).hexdigest()
                key=hashlib.sha256(json.dumps([EXPECTED_WEIGHT_SHA,r,img_sha,content_sha,prompt],sort_keys=True).encode()).hexdigest()
                clip=dict(causal_frames=[frame],route='SCOPED_BOARD')
            images.append(ims);prompts.append(prompt)
            info.append(dict(key=key,clip=clip,members=members,visual_sha=content_sha))
        start=time.perf_counter()
        results=self.client.backend.forward(images,prompts)
        wall=time.perf_counter()-start
        answers=[]
        for r,m in zip(results,info):
            assert r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
            answers.append(dict(request_id=m['key'],clip=m['clip'],cache_hit=False,yes_probability=r['yes_probability']))
        self.batches.append(dict(frame=frame,image_sha=img_sha,inputs=info,prompts=prompts,
            logits=[[r['yes_logit'],r['no_logit']] for r in results],tokens=[r['visual_tokens'] for r in results],forward=wall))
        return answers


def validate(path):
    s=read(path/'sealed.json')
    assert s['weight_sha']==EXPECTED_WEIGHT_SHA and s['GT_open_attempts']==0
    for f,h in s['sha'].items():assert file_sha(path/f)==h
    for t in s['tasks']:verify_predictions(Path(t['folder']))
    return s


def one(case,arm,teacher,guard):
    p,v=case['pair'],case['evaluated_video']
    folder=OUT/arm/p/v
    if (folder/'sealed.json').is_file():return validate(folder)
    folder.mkdir(exist_ok=True,parents=True)
    src=source(case)
    old=read(src/'sealed.json')
    assert file_sha(src/'answers.jsonl')==old['answers_sha'] and old['weight_sha']==EXPECTED_WEIGHT_SHA and not old['GT_open_attempts']
    assert file_sha(Path(case['temporal_queries']))==case['temporal_queries_sha256']
    rows=[json.loads(x) for x in (src/'answers.jsonl').read_text().splitlines()]
    md=subset_metadata(case['target'],v)
    qi={x['expression_id']:i for i,x in enumerate(md['episodes'])}
    saved=defaultdict(list)
    for r in rows:
        assert max(r['causal_frames'])<=r['frame_id']
        saved[r['frame_id']].append((qi[r['query_id']],r['track_id']))
    ran=[]
    def factory(*args):
        x=ScopedGaze(*args,batches=None if arm=='FOCUS_LIVE' else saved)
        ran.append(x)
        return x
    if teacher is not None:
        teacher.batches=[]
        teacher.mark_all=arm=='MARKED_FIXED'
    extra={}
    tic=time.perf_counter()
    main,answers,stats=stream(case,teacher,folder,journal=rows if arm=='ORIGINAL' else None,ranker_class=factory,
        external_budget=False,feature_root=FEATURES,extra_readouts=extra)
    wall=time.perf_counter()-tic
    costs={}
    if arm=='ORIGINAL':
        prior=next(t for t in old['tasks'] if t['method']=='VERIFIED')
        np.testing.assert_array_equal(extra['BASE']>0,mask_from_seal(Path(prior['folder']),md))
        assert not answers
    else:
        assert len(answers)==len(rows)==old['calls'] and all(not a['cache_hit'] for a in answers)
        assert [r['frame_id'] for r in answers]==[r['frame_id'] for r in rows]
        if arm.endswith('FIXED'):
            assert all((r['query_id'],r['track_id'])==(s['query_id'],s['track_id']) for r,s in zip(answers,rows))
        assert [a['key'] for a in answers]==[x['key'] for b in teacher.batches for x in b['inputs']]
        (folder/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
        atomic_json(folder/'batches.json',teacher.batches)
        costs=dict(forward=sum(b['forward'] for b in teacher.batches),tokens=sum(sum(b['tokens']) for b in teacher.batches))
    assert len(rows)==stats['actual_calls']
    extra.pop('diagnostic')
    extra['SCOPE']=main
    tasks=[]
    for key,mat in extra.items():
        assert np.isfinite(mat).all()
        d=folder/key;d.mkdir(exist_ok=True)
        seal_mask(d,md,(mat>0).ravel(),target=case['target'],model=PAIRS[p][0],method=key,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=key,folder=str(d)))
    h,=ran
    (folder/'forecasts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in h.scope.audit))
    assert not guard and len(h.scope.audit)==len(rows)
    files=['forecasts.jsonl']+(['answers.jsonl','batches.json'] if teacher else [])
    s=dict(pair=p,video=v,arm=arm,calls=stats['actual_calls'],fresh=len(answers),GT_open_attempts=0,cache_hits=0,
        wall=wall,stats=stats,cost=costs,final_weight=h.scope.weight,switched=h.switched,tasks=tasks,
        original_answers=old['answers_sha'],weight_sha=EXPECTED_WEIGHT_SHA,sha={n:file_sha(folder/n) for n in files})
    atomic_json(folder/'sealed.json',s)
    print(arm,p,v,len(rows),round(wall,2),flush=True)
    return s


def cpu(c):
    torch.set_num_threads(1)
    return one(c,'ORIGINAL',None,generation_guard())['calls']


def live(shard,workers):
    configure_worker()
    g=generation_guard()
    OUT.mkdir(exist_ok=True,parents=True)
    teacher=ScopedTeacher(shard)
    buckets=[[] for _ in range(workers)]
    work=np.zeros(workers)
    for c in sorted(sample(),key=lambda c:-c['logical_budget']):
        for a in PILOT:
            j=np.argmin(work)
            buckets[j].append((c,a))
            work[j]+=150+c['logical_budget']
    for c,a in buckets[shard]:one(c,a,teacher,g)
    teacher.client.close()


def seal(scope):
    ids=cases() if scope=='full' else sample()
    arms=('ORIGINAL',) if scope=='full' else ('ORIGINAL',*PILOT)
    files=[OUT/a/c['pair']/c['evaluated_video'] for a in arms for c in ids]
    tasks=[t for d in files for t in validate(d)['tasks']]
    assert len(tasks)==len(arms)*len(ids)*5
    atomic_json(OUT/(scope+'_before_GT.json'),dict(tasks=tasks,files={str(d):file_sha(d/'sealed.json') for d in files}))


def contract():
    from scripts.a800_face_group_glance_scope import board
    image=Image.new('RGB',(360,160),'teal')
    boxes=[(2,7,61,90),(100,0,49,77),(290,40,54,40)]
    for vis in ('ABC','B','C'):
        assert scoped_board(image,boxes,vis).tobytes()==board(image,boxes,vis).tobytes()
    assert scoped_board(image,boxes[:1],'A').size==(672,448)
    pool=ConditionalTransfer(np.array([[1.,.7,-.5],[.7,1.,.5],[-.5,.5,1.]]),np.array([[0,0,1],[0,0,0],[1,0,0]],bool))
    sc=IdentityScope(pool)
    ts=np.array([1,2,3])
    m=np.array([[2.,-1.,1.],[-1.,2.,1.],[1.,-1.,1.]])
    bs=(m>0).astype(int)
    def add(q,k,y):
        q,k,y=np.array(q),np.array(k),np.array(y)
        pool.observe(1,ts,m,q,k,y)
        sc.update(ts,q,k,bs,y)
    add([0,2],[0,1],[.85,.1]);add([0,1],[1,1],[.6,.35]);add([0],[0],[.23])
    G,L=sc.stats(ts,m)
    for j,tr in enumerate(ts):
        excluded=ConditionalTransfer(pool.positive**.5,np.zeros_like(pool.positive,bool))
        excluded.positive=pool.positive;excluded.exclusion=pool.exclusion
        for rec in pool.receipts:
            if rec['track']!=tr:
                k=int(np.flatnonzero(ts==rec['track'])[0])
                excluded.observe(1,ts,m,np.array([rec['q']]),np.array([k]),np.array([rec['teacher']]))
        expected=np.stack([f[pool.q,bs[:,j]] for f in (excluded.self_y,excluded.self_n,excluded.rel_y,excluded.rel_n)])
        np.testing.assert_allclose((G-L)[:,:,j],expected,atol=1e-12)
    old,new=sc.forecasts(np.full_like(m,.45),(G,L))
    assert np.allclose(old[:,2],new[:,2]) and np.all((new>=0)&(new<=1))
    def run(n):
        rng=np.random.RandomState(19)
        r=ScopedGaze(['one','two','three'],rng.rand(3,4,20),None,batches=None)
        out=[]
        for f in range(1,n+1):
            tr=np.arange(8)+f//3
            out.append(r.step(f,tr,rng.rand(8,4),rng.rand(8,10),np.ones(8,bool),rng.randn(3,8),lambda q,k:(q+k+1)%4/3.))
        return out,r.scope.audit
    a,qa=run(30);b,qb=run(14)
    assert all(np.array_equal(x,y) for x,y in zip(a,b)) and qb==[e for e in qa if e['frame']<=14]
    print('PASS exact per-ID deletion including signed relation counts; unmeasured identity equality; causal audit')


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('phase',choices=['contract','cpu','live','seal','evaluate'])
    arg.add_argument('--scope',choices=['full','pilot'],default='pilot')
    arg.add_argument('--shard',type=int,default=0)
    arg.add_argument('--workers',type=int,default=8)
    a=arg.parse_args()
    if a.phase=='contract':contract()
    elif a.phase=='cpu':
        with ProcessPoolExecutor(a.workers) as ex:assert sum(ex.map(cpu,cases()))==14038
    elif a.phase=='live':live(a.shard,a.workers)
    elif a.phase=='seal':seal(a.scope)
    else:
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        m=read(OUT/(a.scope+'_before_GT.json'))
        assert all(file_sha(Path(d)/'sealed.json')==sha for d,sha in m['files'].items())
        evaluate_many(m['tasks'],max_workers=12)

