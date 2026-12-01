"""Paired answer-key interventions with matched real foveal observations."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import zip_longest
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.special import expit
import torch
from scripts.a800_face_labeled_examples import (OUT as PREVIOUS, EDGE, PAIRS, REPO, EXPECTED_WEIGHT_SHA,
    PeripheralFovealTeacher, cohort, read, file_sha, atomic_json, subset_metadata, configure_worker, generation_guard, admit)
from scripts.a800_face_roster_choice import OUT as MENU, metadata, margin_bank

ROOT=PREVIOUS.parent/'face_response_key_20261201'


def digest(key):
    return sha256(key.encode()).hexdigest()


def plan():
    guard=generation_guard()
    ROOT.mkdir(parents=True,exist_ok=True)
    units={};sources={}
    for d,(source,target) in PAIRS.items():
        by={}
        for c in cohort('full'):
            if c['pair']!=d:continue
            v=c['evaluated_video'];a=EDGE/'RSI'/d/v/'actions.json'
            seal=read(a.parent/'sealed.json')
            assert not seal['GT_open_attempts'] and file_sha(a)==seal['files']['actions.json']
            sources[d+'/'+v]=file_sha(a)
            md=subset_metadata(target,v);observations=md['videos'][v]['observations']
            live=defaultdict(list)
            for frame,track in observations:live[frame].append(track)
            query_index={e['expression_id']:i for i,e in enumerate(md['episodes'])}
            episodes={e['expression_id']:e for e in metadata(target)['episodes'] if e['video_id']==v}
            address={tuple(o):i for i,o in enumerate(observations)}
            menu=MENU/'proposals'/d/v
            assert read(menu/'seal.json')['sha']==file_sha(menu/'masks.npz')
            with np.load(menu/'masks.npz') as ar:base=ar['a']
            margins=margin_bank(target,source)
            chosen=[];seen=set()
            for row in sorted(read(a),key=lambda z:digest('0/event/'+z['key'])):
                f=row['frame_id'];tr=row['track_id'];k=row['key']
                others=sorted(i for i in live[f] if i!=tr)
                if f in seen or not others:continue
                seen.add(f)
                rand=np.random.RandomState(int(digest('0/person/'+k)[:8],16))
                alt=others[rand.randint(len(others))]
                q=row['query_id'];idx=[address[f,i] for i in (tr,alt)]
                keep=base[query_index[q],idx]
                raw=np.abs(margins[episodes[q]['start']+np.array(idx,dtype=int)]).astype(float)
                # Historical soft answers are never passed to the collection policy.
                action={key:row[key] for key in ('target','video_id','frame_id','track_id','query_text','query_id','view','key')}
                chosen.append(dict(action=action,second=alt,keep=keep.tolist(),prior=(np.where(keep,raw,-raw)).tolist(),
                                   sign=[1 if int(digest('0/sign/'+k+'/'+str(i))[:8],16)%2 else -1 for i in (tr,alt)]))
            by[v]=chosen
        pool=[(v,e) for batch in zip_longest(*[by[v] for v in sorted(by)]) for v,e in zip(sorted(by),batch) if e]
        for v,e in pool[:96]:units.setdefault(d+'/'+v,[]).append(e)
    for events in units.values():events.sort(key=lambda e:e['action']['frame_id'])
    assert not guard
    atomic_json(ROOT/'plan.json',dict(units=units,original=sources,gt=len(guard),weight=EXPECTED_WEIGHT_SHA))


def decode(rows,prior,sign,bias,n):
    raw=np.array([[x[k]['d'] for k in ('original','plus','minus')] for x in rows])
    center=(raw[:,1]+raw[:,2])/2;signal=(raw[:,1]-raw[:,2])/2
    direct=expit(raw[:,0]);pair=[expit(signal[0]),expit(prior[1])]
    mixed=raw[np.arange(2),np.where(np.asarray(sign)>0,1,2)]
    if n%4==0:
        main=pair;uncal=pair;next_center=center[0]
    else:
        main=expit(np.asarray(sign)*(mixed-bias)).tolist()
        uncal=expit(np.asarray(sign)*mixed).tolist();next_center=None
    return dict(DIRECT=direct.tolist(),DUAL=pair,INTERLEAVED=main,UNCALIBRATED=uncal,
                FOUR=expit(signal).tolist()),next_center


def contract():
    semantic=np.array([.7,-1.2]);bias=1.8
    rows=[dict(original=dict(d=z),plus=dict(d=bias+z),minus=dict(d=bias-z)) for z in semantic]
    for signs in ([1,-1],[-1,1]):
        val,new=decode(rows,[0,-1],signs,bias,1)
        np.testing.assert_allclose(val['INTERLEAVED'],expit(semantic));assert new is None
        val,new=decode(rows,[0,-1],signs,0,0)
        assert abs(new-bias)<1e-12 and val['DUAL'][1]==expit(-1)


def measure(teacher,d,v,events):
    target=PAIRS[d][1];md=subset_metadata(target,v);bank=md['videos'][v]
    end=max(e['action']['frame_id'] for e in events)
    obs=[dict(frame_id=f,track_id=tr,bbox_xywh=list(map(float,line.split(',')[2:6])))
         for (f,tr),line in zip(bank['observations'],bank['lines'],strict=True) if f<=end]
    teacher.set_videos([dict(target=target,video_id=v,image_root=bank['image_root'],observations=obs,
         image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[target])])
    records=[];total=0.;count=0;start=time.perf_counter()
    for i,e in enumerate(events):
        req=e['action'];render=[];data=[]
        for j,tr in enumerate([req['track_id'],e['second']]):
            k,images,msg,info=teacher.prepare(dict(req,track_id=tr))
            assert (j or k==req['key']) and max(info['clip']['causal_frames'])<=req['frame_id']
            if len(images)==1:
                full=teacher.views.frame((target,v),req['frame_id'])[0]
                x,y,x2,y2=info['input']['bbox']
                context=f'The crop shows the candidate at normalized scene position ({(x+x2)/(2*full.width):.3f}, {(y+y2)/(2*full.height):.3f}). '
            else:
                context=msg.split('Does this',1)[0]
                assert context!=msg
            question=context+'Description: "'+req['query_text']+'". Use this response key. '
            plus=question+'If the description applies to this subject, output Yes. If it does not apply, output No. Output only the response word.'
            minus=question+'If the description applies to this subject, output No. If it does not apply, output Yes. Output only the response word.'
            render.append((images,dict(original=msg,plus=plus,minus=minus)))
            data.append(dict(input_key=k,pixel_sha=info['input']['visual'],image=info['input']['image'],
                             past=info['clip']['causal_frames'],route=info['clip']['route']))
        seconds=0.
        kinds=['original','plus','minus'];shift=int(digest(req['key'])[:8],16)%3
        for kind in kinds[shift:]+kinds[:shift]:
            prompts=[s[kind] for _,s in render]
            out=teacher.backend.forward([imgs for imgs,_ in render],prompts)
            sec=out[0]['batch_forward_seconds'];seconds+=sec
            for j,r in enumerate(out):
                data[j][kind]=dict(d=r['yes_logit']-r['no_logit'],yes=r['yes_logit'],no=r['no_logit'],
                                   tokens=r['visual_tokens'],seconds_per_sample=sec/2,prompt=digest(prompts[j]))
        bias=total/(1+count);values,next_center=decode(data,e['prior'],e['sign'],bias,i)
        records.append(dict(values=values,observations=data,bias=bias,anchor=next_center is not None,seconds=seconds))
        if next_center is not None:total+=next_center;count+=1
    return dict(records=records,seconds=time.perf_counter()-start)


def worker(i,n):
    configure_worker();guard=generation_guard();contract()
    manifest=read(ROOT/'plan.json')
    model=PeripheralFovealTeacher(REPO,[],ROOT/f'worker_{i}.sqlite',pf_mode='FACE_V6')
    assert model.backend.weight_sha==EXPECTED_WEIGHT_SHA
    paths={};parts=[[] for _ in range(n)];loads=np.zeros(n)
    for key,es in sorted(manifest['units'].items(),key=lambda it:(-len(it[1]),it[0])):
        j=loads.argmin();parts[j].append(key);loads[j]+=len(es)
    for key in parts[i]:
        d,v=key.split('/');path=ROOT/'measured'/d/(v+'.json');path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            measures=measure(model,d,v,manifest['units'][key])
            atomic_json(path,dict(**measures,gt=len(guard),plan=file_sha(ROOT/'plan.json')))
        paths[str(path)]=file_sha(path)
    weights=model.backend.seal_frozen();model.close();assert not guard
    atomic_json(ROOT/f'worker_{i}.json',dict(paths=paths,gt=len(guard),frozen=weights,peak=torch.cuda.max_memory_allocated()))


def launch():
    contract();reg=read(ROOT/'plan.json');cards,snap=admit();cards=cards[:4]
    assert cards and reg['gt']==0
    atomic_json(ROOT/'admission.json',dict(cards=cards,snapshot=snap,cap=.16))
    def lane(i):
        with (ROOT/f'worker_{i}.log').open('w') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_response_key','worker',str(i),str(len(cards))],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(lane,range(len(cards))))
    files={};peaks=[]
    for i in range(len(cards)):
        s=read(ROOT/f'worker_{i}.json');assert not s['gt'];files.update(s['paths']);peaks.append(s['peak'])
    assert len(files)==len(reg['units']) and all(file_sha(Path(f))==h for f,h in files.items())
    atomic_json(ROOT/'before_GT.json',dict(files=files,weight=EXPECTED_WEIGHT_SHA,gt=0,plan=file_sha(ROOT/'plan.json'),peaks=peaks))


if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*map(int,sys.argv[2:]))
    else:globals()[sys.argv[1]]()
