"""Purchase novel evidence at the already frozen times and emit local masks."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealTeacher
from scripts.a800_face_earlier_witness import ROOT, admit, configure_worker
from scripts.a800_face_linked_fovea import paths
from scripts.a800_face_local_review import local_mask
from scripts.a800_face_local_review_buy import previous
from scripts.a800_face_novel_disagreement import ARMS, BUY, OUT as NOVEL, inputs
from scripts.a800_face_reserve_live import observation_pair
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, seal_mask, verify_predictions,
)

NAME='face_novel_live_20261202'
OUT=NOVEL.parent/NAME
LOCAL=('DONOR_LOCAL','REVIEW_LOCAL','UNIFORM_LOCAL','TARGETED_LOCAL','TARGETED_BLEND')
MODES=('KEEP','FIXED',*LOCAL)


def pins():
    source=NOVEL/'before_GT.json'
    plan=read(source)
    assert not plan['GT_open_attempts'] and len(plan['units'])==148
    return source,plan['units']


def lookup_cases():
    return {(c['pair'],c['evaluated_video']):c for c in cohort('full')}


def collect(path,model,worker,asset):
    guard=generation_guard()
    proposal=read(path)
    d,v=path.parent.name,path.stem
    case=asset[d,v]
    t=case['target']
    f=OUT/'answers'/d/v
    p=f/'sealed.json'
    if p.exists():
        receipt=read(p)
        assert receipt['plan_sha']==file_sha(path) and receipt['sha']==file_sha(f/'observations.json')
        return str(f),file_sha(p),model
    f.mkdir(parents=True,exist_ok=True)
    source=BUY/'plan'/d/(v+'.json')
    doc=read(source)
    ck,raw=previous(source)
    total={}
    cost={}
    started=perf_counter()
    n=len(doc['appointments'])
    if n:
        if model is None:
            model=PeripheralFovealTeacher(ROOT,[],worker/'unused.sqlite',pf_mode='FACE_V6')
        _,_,_,_,_,_,_,md=inputs(proposal['parent'],proposal['parent_sha'])
        bank=md['videos'][v]
        boxes={tuple(a):list(map(float,row.split(',')[2:6])) for a,row in
               zip(bank['observations'],bank['lines'],strict=True)}
        load=paths(bank['image_root'],t)
        qfile=Path(case['temporal_queries'])
        assert file_sha(qfile)==case['temporal_queries_sha256']
        expr={q['query_id']:q['query_text'] for q in read(qfile)['queries']}
        index={a['donor']:i for i,a in enumerate(doc['appointments'])}
        assert len(index)==n
        context=[None,None,None]
        for arm in ARMS:
            current=[]
            k=Counter()
            for q in proposal['plan'][arm]:
                i=index[q['slot']]
                event=doc['appointments'][i]
                assert q['frame']==event['last_frame']
                req=dict(frame_id=q['frame'],track_id=q['track'],query_text=expr[q['query']])
                out=observation_pair(req,doc['lag'],load,boxes,context,model,'CURRENT')
                assert out['visual_tokens']==raw[i]['DONOR']['visual_tokens']==394
                assert out['causal_frames']==raw[i]['DONOR']['causal_frames']
                current.append(dict(q,response=out))
                k.update(calls=1,tokens=out['visual_tokens'],forward=out['batch_forward_seconds'])
            total[arm]=current
            cost[arm]=k
    assert not guard
    atomic_json(f/'observations.json',total)
    atomic_json(p,dict(sha=file_sha(f/'observations.json'),plan_sha=file_sha(path),cost=cost,
                       wall=perf_counter()-started,GT_open_attempts=0,slots=n))
    if n:
        print(d,v,[len(total[x]) for x in ARMS],flush=True)
    return str(f),file_sha(p),model


def worker(index):
    configure_worker()
    guard=generation_guard()
    root=OUT/f'worker_{index}'
    root.mkdir(parents=True,exist_ok=True)
    config=read(OUT/'gpu.json')
    src,_=pins()
    assert config['input']==file_sha(src)
    cases=lookup_cases()
    model=None
    artifacts={}
    for name,h in config['groups'][index]:
        path=Path(name)
        assert file_sha(path)==h
        p,pin,model=collect(path,model,root,cases)
        artifacts[p]=pin
    proof=model.backend.seal_frozen() if model else None
    if model:
        model.close()
    assert not guard
    atomic_json(root/'sealed.json',dict(units=artifacts,frozen=proof,GT_open_attempts=0))


def launch():
    guard=generation_guard()
    src,plan=pins()
    location=OUT/'gpu.json'
    if not location.exists():
        devices,_=admit()
        assert devices
        size={p:sum(len(a) for a in read(Path(p))['plan'].values()) for p in plan}
        ordered=sorted(plan.items(),key=lambda x:-size[x[0]])
        groups=[[] for _ in devices]
        sums=[0]*len(devices)
        for row in ordered:
            i=min(range(len(devices)),key=lambda a:(sums[a],len(groups[a])))
            groups[i].append(row)
            sums[i]+=size[row[0]]
        atomic_json(location,dict(devices=devices,groups=groups,input=file_sha(src)))
    layout=read(location)
    assert layout['input']==file_sha(src)
    todo=[(i,g) for i,g in enumerate(layout['devices']) if not (OUT/f'worker_{i}'/'sealed.json').exists()]
    if todo:
        devices,_=admit()
        assert all(g in devices for _,g in todo)

    def run(item):
        i,g=item
        with (OUT/f'worker_{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_novel_live','worker','--index',str(i)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,todo))
    worker_seals=[OUT/f'worker_{i}'/'sealed.json' for i in range(len(layout['devices']))]
    workers=[read(path) for path in worker_seals]
    wall=max(path.stat().st_mtime for path in worker_seals)-location.stat().st_mtime
    assert wall>=0
    leaf={f:h for z in workers for f,h in z['units'].items()}
    assert all(x['frozen'] is None or x['frozen']['frozen_parameters_unchanged'] for x in workers)
    assert len(leaf)==148 and not guard
    assert sum(c.get('calls',0) for path in leaf for c in read(Path(path)/'sealed.json')['cost'].values())==2335
    atomic_json(OUT/'answers_before_GT.json',dict(units=leaf,schedule=file_sha(src),
                                        wall=wall,wall_basis='GPU layout seal to final worker seal',GT_open_attempts=0))
    print('sealed 2,335 true novel samples',flush=True)


def selected(config,actions,raw,observed):
    source={}
    for arm in ARMS:
        source[arm]={z['slot']:z for z in observed.get(arm,[])}
    memory={a:[] for a in LOCAL}
    for i,a in enumerate(config['appointments']):
        slot=a['donor']
        p,t=raw[i],a['last_frame']
        row=actions[slot]
        donor=dict(slot=slot,frame=t,query=row['query_id'],track=row['track_id'],p=p['DONOR']['yes_probability'])
        rv=a['review']
        memory['DONOR_LOCAL'].append(donor)
        memory['REVIEW_LOCAL'].append(dict(slot=slot,frame=t,query=rv['query_id'],track=rv['track_id'],
                                        p=p['VERIFY']['yes_probability']))
        for arm in ARMS:
            z=source[arm].get(slot)
            item=(dict(slot=slot,frame=t,query=z['query'],track=z['track'],p=z['response']['yes_probability'])
                  if z is not None else donor)
            memory[arm+'_LOCAL'].append(item)
    if config['appointments']:
        assert all(len(z)==len(config['appointments']) for a,z in memory.items() if a!='TARGETED_BLEND')
    memory['TARGETED_BLEND']=memory['TARGETED_LOCAL']
    return memory


def predict(item):
    guard=generation_guard()
    path,pin,parent_hash=item
    f=Path(path)
    d,v=f.parts[-2:]
    leaf=f/'sealed.json'
    assert file_sha(leaf)==pin
    doc=read(leaf)
    assert not doc['GT_open_attempts'] and file_sha(f/'observations.json')==doc['sha']
    plan=NOVEL/'plans'/d/(v+'.json')
    assert file_sha(plan)==parent_hash==doc['plan_sha']
    design=read(plan)
    assert not design['GT_open_attempts']
    d,v,t,c,old,obs,base,md=inputs(design['parent'],design['parent_sha'])
    receipt=read(Path(design['parent'])/'sealed.json')
    controls={a['method']:a for a in receipt['tasks']}
    target=Path(controls['DROP']['folder'])
    here=OUT/'predictions'/d/v
    here.mkdir(parents=True,exist_ok=True)
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    mask_paths={}
    readouts={}
    requests=[controls[a] for a in ('KEEP','FIXED')]
    if c['appointments']:
        observed=read(f/'observations.json')
        p=BUY/'plan'/d/(v+'.json')
        _,raw=previous(p)
        memory=selected(c,old,raw,observed)
        excluded={x['donor'] for x in c['appointments']}
        normal=[x for i,x in enumerate(old) if i not in excluded]
        full=margin_bank(t,PAIRS[d][0])
        bank=[q for q in metadata(t)['episodes'] if q['video_id']==v]
        native=np.stack([full[q['start']:q['stop']] for q in bank])
        assert [q['expression_id'] for q in bank]==list(ids)
        cut=design['cut']
        early=obs[:,0]<=cut
        for key,data in memory.items():
            hard=key!='TARGETED_BLEND'
            y,k=local_mask(base,native,obs,normal,data,ids,c['lag'],hard)
            small,_=local_mask(base[:,early],native[:,early],obs[early],
                [q for q in normal if q['frame_id']<=cut],[q for q in data if q['frame']<=cut],ids,c['lag'],hard)
            np.testing.assert_array_equal(y[:,early],small)
            added,removed=int((y&~base).sum()),int((base&~y).sum())
            dest=target
            if added+removed:
                dest=here/key
                seal_mask(dest,md,y.ravel(),target=t,model=PAIRS[d][0],method=key,GT_open_attempts=len(guard))
                verify_predictions(dest)
                mask_paths[str(dest)]=file_sha(dest/'predictions_seal.json')
            readouts[key]=dict(footprint=int(k.sum()),add=added,remove=removed,actions=data)
            requests.append(dict(pair=d,video=v,method=key,folder=str(dest)))
    else:
        requests.extend(dict(pair=d,video=v,method=k,folder=str(target)) for k in LOCAL)
    assert not guard
    out=here/'sealed.json'
    atomic_json(out,dict(tasks=requests,physical=mask_paths,episodes=len(ids),changes=readouts,
         teacher=doc['cost'],inputs=[file_sha(plan),pin],GT_open_attempts=0))
    return str(here),file_sha(out),requests


def generate():
    guard=generation_guard()
    leaf=OUT/'answers_before_GT.json'
    z=read(leaf)
    src,schedules=pins()
    assert z['schedule']==file_sha(src) and not z['GT_open_attempts']
    pending=[]
    for path,h in z['units'].items():
        f=Path(path)
        parent=NOVEL/'plans'/f.parent.name/(f.name+'.json')
        pending.append((path,h,schedules[str(parent)]))
    clock=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        tasks=list(pool.map(predict,pending))
    assert not guard and len(tasks)==148
    unit={p:h for p,h,_ in tasks}
    models=[q for _,_,t in tasks for q in t]
    assert len(models)==148*len(MODES)
    count=sum(read(Path(p)/'sealed.json')['episodes'] for p in unit)
    assert count==3506
    atomic_json(OUT/'before_GT.json',dict(units=unit,tasks=models,gt=0,episodes=count,
                  answers=file_sha(leaf),wall=perf_counter()-clock))
    print('sealed all seven cohorts',flush=True)


def official():
    from scripts.a800_face_identity_edge_full import official_part

    f=OUT/'before_GT.json'
    m=read(f)
    assert not m['gt'] and m['episodes']==3506 and len(m['units'])==148
    assert m['answers']==file_sha(OUT/'answers_before_GT.json')
    fresh={a['folder']:a for a in m['tasks'] if Path(a['folder']).is_relative_to(OUT)}
    p=OUT/'official_inputs.json'
    atomic_json(p,dict(m,tasks=list(fresh.values()),all_manifest=file_sha(f)))
    official_part(p,OUT/'official.json')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('launch','worker','generate','official'))
    p.add_argument('--index',type=int)
    a=p.parse_args()
    worker(a.index) if a.phase=='worker' else globals()[a.phase]()
