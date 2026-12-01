"""Measure both ends of each independently scheduled verification slot."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_earlier_witness import EDGE, ROOT, admit, configure_worker, family
from scripts.a800_face_linked_fovea import FPS, PROMPT, contract as render_contract, fovea, paths, plate
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read, subset_metadata
from scripts.a800_face_verification_reserve import OUT as RESERVE, segment_entries

NAME = 'face_reserve_live_20261202'
OUT = RESERVE.parent / NAME
MEASUREMENTS = ('INITIAL_CURRENT', 'INITIAL_LINKED', 'DONOR', 'VERIFY')


def old_inputs(case):
    d,v,t=(case[k] for k in ('pair','evaluated_video','target'))
    folder=EDGE/'RSI'/d/v
    seal=folder/'sealed.json'
    source=folder/'actions.json'
    pin=read(seal)
    assert read(EDGE/'full_before_eval.json')['units'][str(folder)]==file_sha(seal)
    assert not pin['GT_open_attempts'] and pin['files']['actions.json']==file_sha(source)
    p=Path(case['temporal_queries'])
    assert file_sha(p)==case['temporal_queries_sha256']
    qs=read(p)['queries']
    md=subset_metadata(t,v)
    assert [x['query_id'] for x in qs]==[x['expression_id'] for x in md['episodes']]
    return source,read(source),{a['query_id']:a for a in qs},md


def view_request(a,parts,frame,q,track):
    return dict(target=a['target'],video_id=a['video_id'],frame_id=frame,track_id=track,
                query_id=q,query_text=parts[q]['query_text'],view=parts[q]['view'])


def compile_plan(rows,original,qs,lag):
    work=[]
    occupied=set()
    for z in rows:
        initial,later=z['initial_slot']-1,z['slot']-1
        a,b=original[initial],original[later]
        assert initial<later and initial not in occupied and later not in occupied
        occupied.update((initial,later))
        assert [a['query_id'],a['track_id']]==z['review'] and a['frame_id']==z['observed']
        assert [b['query_id'],b['track_id']]==z['donor'] and b['frame_id']==z['frame']
        assert z['earliest_image']==b['frame_id']-lag>a['frame_id']
        review=view_request(b,qs,b['frame_id'],a['query_id'],a['track_id'])
        t=b['frame_id']
        assert not any(x['frame_id']==t and x['query_id']==review['query_id'] and
                       x['track_id']==review['track_id'] for x in original)
        work.append(dict(initial=initial,donor=later,first_frame=a['frame_id'],last_frame=t,
                         family=family(a['target'],a['query_text']) or 'other', review=review))
    return work


def register(case):
    guard=generation_guard()
    d,v,t=(case[k] for k in ('pair','evaluated_video','target'))
    old,original,qs,md=old_inputs(case)
    root=RESERVE/d/(v+'.json')
    assert read(RESERVE/'before_GT.json')['plans'][str(root)]==file_sha(root)
    reserve=read(root)
    assert reserve['source']==file_sha(old) and not reserve['GT_open_attempts']
    lag=round(.6*FPS[t])
    appointments=compile_plan(reserve['plan'],original,qs,lag)
    bank=md['videos'][v]
    starts=segment_entries(sorted(tuple(row) for row in bank['observations']))
    for z in appointments:
        prev,now=z['first_frame'],z['last_frame']
        identity=z['review']['track_id']
        assert (prev-lag,identity) in starts and (now-lag,identity) in starts
        assert starts[now,identity]<=prev
    path=OUT/'plan'/d/(v+'.json')
    assert not guard
    atomic_json(path,dict(pair=d,video=v,target=t,source=str(old),source_sha=file_sha(old),
                          reserve_sha=file_sha(root),appointments=appointments,
                          lag=lag,slots=len(original),GT_open_attempts=0))
    return str(path),file_sha(path),len(appointments)


def contract():
    render_contract()
    q={'a':dict(query_text='a person',view='CROP'),'b':dict(query_text='a car',view='CROP')}
    r=[dict(target='KITTI-V2',video_id='x',query_id='a',query_text='a person',track_id=9,frame_id=10),
       dict(target='KITTI-V2',video_id='x',query_id='b',query_text='a car',track_id=1,frame_id=19)]
    p=dict(initial_slot=1,slot=2,review=['a',9],observed=10,donor=['b',1],frame=19,earliest_image=13)
    z,=compile_plan([p],r,q,6)
    assert z['review']['query_id']=='a' and z['review']['track_id']==9 and z['review']['frame_id']==19
    assert z['review']['query_text']=='a person'
    print('verified strict independent times and unchanged chargeable slots',flush=True)


def prepare():
    guard=generation_guard()
    contract()
    cases=cohort('full')
    assert len(cases)==148
    with ProcessPoolExecutor(8) as pool:
        plans=list(pool.map(register,cases))
    assert not guard and sum(v for _,_,v in plans)==1171
    atomic_json(OUT/'registry.json',dict(plans={p:h for p,h,_ in plans},cost={p:n for p,_,n in plans},
        appointments=sum(n for _,_,n in plans),GT_open_attempts=0))
    print('registered',len(plans),1171,flush=True)


def observation_pair(req,lag,get,boxes,context,teacher,mode):
    t,track=req['frame_id'],req['track_id']
    after,before=get(t),get(t-lag)
    box=boxes[t,track]
    current=teacher.backend.upstream['crop_with_margin'](after,box,.20,None,8)
    focal=current.resize((320,320),Image.Resampling.BICUBIC)
    extra=(teacher.backend.upstream['crop_with_margin'](before,boxes[t-lag,track],.20,None,8)
           if mode=='LINKED' else current)
    if track==context[0] and t==context[1]:
        base=context[2]
    else:
        base=plate(after,before,box)
        context[:]=[track,t,base]
    images=[fovea(base,extra,mode),focal]
    prompt=PROMPT.format(expression=req['query_text'])
    (output,)=teacher.backend.forward([images],[prompt])
    assert output['images']==2 and output['batch_size']==1
    assert output['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
    return dict(output,key=images_sha(images),prompt_sha=sha256(prompt.encode()).hexdigest(),
                causal_frames=[t-lag,t])


def measure(path,teacher,worker):
    guard=generation_guard()
    doc=read(path)
    d,v,t=(doc[k] for k in ('pair','video','target'))
    root=OUT/'answers'/d/v
    stamp=root/'sealed.json'
    if stamp.exists():
        z=read(stamp)
        assert z['plan']==file_sha(path) and z['sha']==file_sha(root/'answers.json')
        return str(root),file_sha(stamp),teacher
    root.mkdir(parents=True,exist_ok=True)
    src=Path(doc['source'])
    assert doc['source_sha']==file_sha(src) and not doc['GT_open_attempts']
    old=read(src)
    bank=subset_metadata(t,v)['videos'][v]
    boxes={tuple(a):list(map(float,row.split(',')[2:6])) for a,row in
           zip(bank['observations'],bank['lines'],strict=True)}
    get=paths(bank['image_root'],t)
    lag=doc['lag']
    work=doc['appointments']
    if work and teacher is None:
        teacher=PeripheralFovealTeacher(ROOT,[],worker/'unused.sqlite',pf_mode='FACE_V6')
    started=perf_counter()
    results={i:{} for i in range(len(work))}
    costs={m:Counter() for m in MEASUREMENTS}
    tasks=[]
    for i,z in enumerate(work):
        tasks.extend(((z['first_frame'],i,MEASUREMENTS[:2]),(z['last_frame'],i,MEASUREMENTS[2:])))
    context=[None,None,None]
    for _,i,pair in sorted(tasks):
        z=work[i]
        visit={'INITIAL_CURRENT':(old[z['initial']],'CURRENT'),
               'INITIAL_LINKED':(old[z['initial']],'LINKED'),
               'DONOR':(old[z['donor']],'CURRENT'),'VERIFY':(z['review'],'CURRENT')}
        for name in pair if i%2==0 else pair[::-1]:
            req,mode=visit[name]
            item=observation_pair(req,lag,get,boxes,context,teacher,mode)
            results[i][name]=item
            costs[name].update(calls=1,tokens=item['visual_tokens'],seconds=item['batch_forward_seconds'])
            costs[name]['peak']=max(costs[name]['peak'],item['allocated_peak_bytes'])
        assert len({results[i][m]['visual_tokens'] for m in pair})==1
    assert all(set(x)==set(MEASUREMENTS) for x in results.values())
    assert not guard
    atomic_json(root/'answers.json',[results[i] for i in range(len(work))])
    atomic_json(stamp,dict(plan=file_sha(path),sha=file_sha(root/'answers.json'),n=len(work),cost=costs,
                GT_open_attempts=0,cache_hits=0,seconds=perf_counter()-started))
    if work:
        print(d,v,len(work),flush=True)
    return str(root),file_sha(stamp),teacher


def worker(index):
    configure_worker()
    guard=generation_guard()
    root=OUT/f'worker_{index}'
    root.mkdir(parents=True,exist_ok=True)
    allocation=read(OUT/'gpu_plan.json')
    registry=OUT/'registry.json'
    assert allocation['registry']==file_sha(registry)
    model=None
    units={}
    for p,h in allocation['groups'][index]:
        assert file_sha(Path(p))==h
        path,digest,model=measure(Path(p),model,root)
        units[path]=digest
    weights=model.backend.seal_frozen() if model is not None else None
    if model is not None:
        model.close()
    assert not guard
    atomic_json(root/'receipt.json',dict(units=units,weights=weights,GT_open_attempts=0))


def launch():
    guard=generation_guard()
    registry=OUT/'registry.json'
    spec=read(registry)
    devices,_=admit()
    assert devices
    configuration=OUT/'gpu_plan.json'
    if not configuration.exists():
        ordered=sorted(spec['plans'].items(),key=lambda x:-spec['cost'][x[0]])
        groups=[[] for _ in devices]
        burden=[0]*len(devices)
        for path,key in ordered:
            slot=min(range(len(devices)),key=lambda i:(burden[i],len(groups[i])))
            groups[slot].append((path,key))
            burden[slot]+=spec['cost'][path]
        atomic_json(configuration,dict(gpus=devices,groups=groups,registry=file_sha(registry),loads=burden))
    alloc=read(configuration)
    assert alloc['registry']==file_sha(registry)
    todo=[(i,g) for i,g in enumerate(alloc['gpus']) if not (OUT/f'worker_{i}'/'receipt.json').exists()]
    assert all(g in devices for _,g in todo)

    def run(item):
        i,gpu=item
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_reserve_live','worker','--index',str(i)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)

    started=perf_counter()
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,todo))
    reports=[read(OUT/f'worker_{i}'/'receipt.json') for i in range(len(alloc['gpus']))]
    units={p:h for row in reports for p,h in row['units'].items()}
    assert len(units)==148 and not guard
    assert all(r['weights'] is None or r['weights']['frozen_parameters_unchanged'] for r in reports)
    assert sum(read(Path(p)/'sealed.json')['n'] for p in units)==spec['appointments']
    atomic_json(OUT/'answers_before_GT.json',dict(units=units,registry=file_sha(registry),GT_open_attempts=0,
                                                 workers=reports,wall=perf_counter()-started))
    print('sealed',len(units),spec['appointments']*4,'fresh teacher calls',flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('contract','prepare','launch','worker'))
    p.add_argument('--index',type=int)
    a=p.parse_args()
    worker(a.index) if a.stage=='worker' else globals()[a.stage]()
