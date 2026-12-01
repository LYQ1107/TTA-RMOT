"""Acquire current-frame judgments with genuinely earlier named visual examples."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from PIL import Image,ImageDraw,ImageOps
import torch

from scripts.a800_face_roster_choice import OUT as BEFORE, EDGE, PAIRS, cohort, file_sha, read, atomic_json, subset_metadata
from scripts.a800_face_point_glance import (REPO,EXPECTED_WEIGHT_SHA,PeripheralFovealTeacher,configure_worker,
    generation_guard,admit)
from scripts.a800_face_group_glance import FONT

OUT=BEFORE.parent/'face_labeled_examples_20261201'
ARMS=('ORIGINAL','BLANK','CORRECT','SWAPPED')


def choose(history,now):
    yes,no=history
    target=now['track_id']
    # Only the two most recent distinct IDs in each class can win this ordering:
    # after excluding the current ID each has at most one further conflict.
    def options(pool):
        return sorted((r for t,r in pool.items() if t!=target),key=lambda r:(-r['frame_id'],r['track_id']))[:2]
    pairs=[(p,n) for p in options(yes) for n in options(no) if p['track_id']!=n['track_id']]
    return min(pairs,key=lambda z:(-min(r['frame_id'] for r in z),-max(r['frame_id'] for r in z),
                                    z[0]['track_id'],z[1]['track_id'])) if pairs else None


def sequence(actions):
    history=defaultdict(lambda:({},{}));events=[];available=[];done=set()
    for t,batch in groupby(actions,key=lambda r:r['frame_id']):
        batch=list(batch)
        for a in batch:
            q=a['query_id']
            prev=choose(history[q],a)
            if prev:
                assert len({a['track_id'],*(z['track_id'] for z in prev)})==3 and all(z['frame_id']<t for z in prev)
                available.append(dict(key=a['key'],q=q,frame=t,track=a['track_id']))
                if len(events)<2 and q not in done:
                    events.append(dict(current=a,positive=prev[0],negative=prev[1]));done.add(q)
        for a in batch:
            p=a['probability'];slot=0 if p>=.8 else 1 if p<=.2 else None
            if slot is not None:history[a['query_id']][slot][a['track_id']]=a
    return events,available


def contract():
    def row(t,i,p,q='q'):
        return dict(frame_id=t,track_id=i,probability=p,query_id=q,key=f'{q}/{t}/{i}')
    a=[row(0,1,.8),row(0,2,.2),row(0,3,.7),row(1,3,.45),row(2,3,.7,'other')]
    first,eligible=sequence(a)
    assert len(first)==1 and len(eligible)==1 and first[0]['current']==a[3]
    assert sequence(a[:3])==([],[])
    assert choose(({1:row(1,1,1),2:row(2,2,1)},{2:row(3,2,0)}),row(4,7,.5))[0]['track_id']==1


def plan():
    guard=generation_guard();contract();OUT.mkdir(exist_ok=True)
    units={}
    for c in cohort('full'):
        d,v=c['pair'],c['evaluated_video'];src=EDGE/'RSI'/d/v
        f=src/'actions.json';sha=file_sha(f);s=read(src/'sealed.json')
        assert sha==s['files']['actions.json'] and s['GT_open_attempts']==0
        actions=read(f);assert all(max(a['causal_frames'])<=a['frame_id'] for a in actions)
        seq,avail=sequence(actions)
        units[d+'/'+v]=dict(sha=sha,q=len(subset_metadata(c['target'],v)['episodes']),calls=len(actions),
                             available=avail,experiments=seq)
    assert not guard and len(units)==148 and sum(r['calls'] for r in units.values())==14038
    atomic_json(OUT/'plan.json',dict(units=units,gt=len(guard),weight=EXPECTED_WEIGHT_SHA))


def board(old,mode):
    canvas=Image.new('RGB',(448,224),'#252525')
    pen=ImageDraw.Draw(canvas)
    for i,tag in enumerate(('Earlier YES','Earlier NO')):
        pen.text((6+224*i,2),tag,fill='white',font=FONT)
        if mode!='BLANK':
            im=ImageOps.contain(old[1-i if mode=='SWAPPED' else i],(218,194))
            canvas.paste(im,(224*i+(224-im.width)//2,28+(194-im.height)//2))
    return canvas


def measure(d,v,exp,teacher,ordinal):
    target=PAIRS[d][1];md=subset_metadata(target,v)
    b=md['videos'][v];now=exp['current'];t=now['frame_id']
    members=[dict(frame_id=int(frame),track_id=int(tr),bbox_xywh=list(map(float,line.split(',')[2:6])))
             for (frame,tr),line in zip(b['observations'],b['lines'],strict=True) if frame<=t]
    spec=dict(target=target,video_id=v,image_root=b['image_root'],observations=members,image_offset=0,
              extension='.jpg' if target=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[target])
    teacher.set_videos([spec])
    key,original,msg,info=teacher.prepare(now);assert key==now['key'] and max(info['clip']['causal_frames'])<=t
    past=[];sources=[]
    for a in (exp['positive'],exp['negative']):
        f=a['frame_id'];tr=a['track_id'];assert f<t
        source=Path(b['image_root'])/(f'{f:06d}'+spec['extension'])
        obs=teacher.views.observations[(target,v),f,tr]
        x,y,x2,y2=obs.bbox_xyxy;box=[x,y,x2-x,y2-y]
        with Image.open(source) as im:
            past.append(teacher.backend.upstream['crop_with_margin'](im.convert('RGB'),box,.2,None,8))
        sources.append(dict(frame=f,track=tr,image=file_sha(source),probability=a['probability']))
    extra=(' The final image is a reference board for the same description. Its left and right columns can show '
           'earlier candidates that the observer judged Yes and No. Judge the CURRENT marked subject. '
           'Use the earlier examples when helpful. Answer Yes or No.')
    scores={}
    order=ARMS[ordinal%4:]+ARMS[:ordinal%4]
    for mode in order:
        imgs=original if mode=='ORIGINAL' else [*original,board(past,mode)]
        prompt=msg if mode=='ORIGINAL' else msg+extra
        start=time.perf_counter()
        r,=teacher.backend.forward([imgs],[prompt])
        scores[mode]=dict(p=r['yes_probability'],logits=[r['yes_logit'],r['no_logit']],
                          tokens=r['visual_tokens'],forward=r['batch_forward_seconds'],wall=time.perf_counter()-start,
                          prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(),
                          pixels=[hashlib.sha256(im.tobytes()).hexdigest() for im in imgs])
    assert scores['BLANK']['tokens']==scores['CORRECT']['tokens']==scores['SWAPPED']['tokens']
    return dict(scores=scores,target=target,unit=d+'/'+v,query=now['query_id'],frame=t,track=now['track_id'],
                historical=now['probability'],key=key,original_image=info['input']['image'],sources=sources,order=list(order))


def worker(i,n):
    configure_worker();g=generation_guard();reg=read(OUT/'plan.json')
    teacher=PeripheralFovealTeacher(REPO,[],OUT/f'worker_{i}.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    paths={}
    for ordinal,(k,r) in enumerate(sorted(reg['units'].items())):
        if ordinal%n!=i:continue
        d,v=k.split('/');f=OUT/'raw'/d/(v+'.json');f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():
            rows=[measure(d,v,x,teacher,ordinal+j) for j,x in enumerate(r['experiments'])]
            atomic_json(f,dict(rows=rows,plan=r['sha'],gt=len(g)))
        paths[str(f)]=file_sha(f)
    audit=teacher.backend.seal_frozen();teacher.close();assert not g
    atomic_json(OUT/f'return_{i}.json',dict(paths=paths,frozen=audit,gt=len(g),peak=torch.cuda.max_memory_allocated()))


def launch():
    reg=read(OUT/'plan.json');assert reg['gt']==0
    cards,snap=admit();cards=cards[:3];assert cards
    atomic_json(OUT/'admission.json',dict(cards=cards,snapshot=snap,cap=.16))
    def run(i):
        with (OUT/f'worker_{i}.log').open('w') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_labeled_examples','worker',str(i),str(len(cards))],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(run,range(len(cards))))
    files={};peaks=[]
    for i in range(len(cards)):
        s=read(OUT/f'return_{i}.json');assert not s['gt']
        files.update(s['paths']);peaks.append(s['peak'])
    assert len(files)==148 and all(file_sha(Path(f))==h for f,h in files.items())
    atomic_json(OUT/'forecast_seal.json',dict(files=files,gt=0,plan=file_sha(OUT/'plan.json'),peaks=peaks))


if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*map(int,sys.argv[2:]))
    else:globals()[sys.argv[1]]()
