"""Paired same-pixel affirmative and complementary first-pass verification."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.presence_review_budget import apply
from scripts import a800_face_scene_route as scene
from scripts.a800_face_scene_route_parity import load
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_roster_choice import mask_from_seal

bank, live = scene.bank, scene.live
NAME = 'face_answer_polarity_20261202'
OUT = scene.OUT.parent / NAME
PROMPTS = ('ORIGINAL', 'MATCH', 'MISMATCH')
ARMS = ('ORIGINAL', 'MATCH', 'REVERSE', 'PARAPHRASE', 'ANTISYMMETRIC', 'ONLINE', 'BOTH_AGREE')
ALL = ('PARENT', *ARMS)
COMPARE = [('MATCH','ORIGINAL'), ('REVERSE','MATCH'), ('ANTISYMMETRIC','PARAPHRASE'),
           ('ANTISYMMETRIC','ORIGINAL'), ('ONLINE','ANTISYMMETRIC'), ('BOTH_AGREE','ANTISYMMETRIC'),
           ('ANTISYMMETRIC','PARENT'), ('ONLINE','PARENT')]


def prompts(text, trail):
    p = live.PROMPT.format(trail='The cyan line shows earlier positions of that track. ' if trail else '',
                           text=json.dumps(text,ensure_ascii=False))
    prefix, end = p.rsplit('Does the target match ', 1)
    return (p, prefix+'Is the target a match for '+end, prefix+'Is the target a mismatch for '+end)


def replay(rows, mode):
    weighted_bias, denom = 0., 4.
    choices = []
    for row in rows:
        answers = row['answers']
        bias = weighted_bias / denom
        if mode == 'ORIGINAL':
            score = answers['ORIGINAL']
        elif mode == 'MATCH':
            score = answers['MATCH']
        elif mode == 'REVERSE':
            score = -answers['MISMATCH']
        elif mode == 'PARAPHRASE':
            score = (answers['ORIGINAL'] + answers['MATCH']) / 2
        elif mode == 'ANTISYMMETRIC':
            score = (answers['MATCH'] - answers['MISMATCH']) / 2
        elif mode == 'BOTH_AGREE':
            score = min(answers['MATCH'], -answers['MISMATCH'])
        else:
            assert mode == 'ONLINE'
            score = answers['MATCH'] - bias
            weighted_bias += np.clip((answers['MATCH'] + answers['MISMATCH']) / 2, -2., 2.)
            denom += 1
        p = float(expit(score))
        choices.append(dict(frame=row['frame'], action=row['action'], role='FIRST', edit=p>=.8,
                            answer=p, previous_bias=float(bias)))
    return choices


def contract():
    p = prompts('cars on the left',True)
    assert all(x.count('cars on the left')==1 for x in p)
    assert p[1].replace('a match','a mismatch',1)==p[2]
    row = dict(frame=1,action=dict(q=0,track=7),answers=dict(ORIGINAL=2, MATCH=3,MISMATCH=-1))
    s = replay([row],'ANTISYMMETRIC')
    assert s[0]['answer']==float(expit(2)) and s[0]['edit']
    assert not replay([row],'BOTH_AGREE')[0]['edit']
    new = dict(row,frame=2)
    online = replay([row,new],'ONLINE')
    assert online[0]['previous_bias']==0. and online[1]['previous_bias']==.2
    assert replay([row,new],'ONLINE')[:1]==replay([row],'ONLINE')
    alt = dict(row,answers=dict(ORIGINAL=-100, MATCH=3,MISMATCH=-1))
    assert replay([row,new],'ONLINE')==replay([alt,new],'ONLINE')
    print('PASS exact prompt repair, polarity, online offset, and prefix independence')


def plan(out=OUT):
    guard = bank.generation_guard()
    f=scene.OUT/'before_GT.json'
    s=bank.read(f)
    seal=scene.OUT/'replies_before_GT.json'
    assert not s['GT_open_attempts'] and live.sha(seal)==s['replies']
    h=scene.OUT/'plan.json'
    assert live.sha(h)==bank.read(seal)['plan']
    responses=load(seal,'rows')
    units=bank.read(h)['units']
    cards,snapshot=bank.admit()
    assert cards
    groups=[[] for _ in cards]
    totals=[0]*len(cards)
    for i in sorted(range(len(units)),key=lambda j: -len(units[j]['questions'])):
        rows=responses.get(str(i),[])
        assert len(rows)==len(units[i]['questions'])
        if not rows:
            continue
        j=min(range(len(cards)),key=totals.__getitem__)
        totals[j]+=len(rows)
        groups[j].append(i)
    assert sum(totals)==1934 and not guard
    bank.atomic_json(out/'plan.json',dict(input_sha=live.sha(h), input_seal=live.sha(f),
                  reply_sha=live.sha(seal),cards=cards,admission=snapshot,groups=groups,totals=totals,GT_open_attempts=0))


def worker(slot):
    import torch

    bank.configure_worker()
    guard=bank.generation_guard()
    start=perf_counter()
    p=OUT/'plan.json'
    a=bank.read(p)
    source=scene.OUT/'plan.json'
    seal=scene.OUT/'replies_before_GT.json'
    assert live.sha(source)==a['input_sha'] and live.sha(seal)==a['reply_sha']
    units=bank.read(source)['units']
    archive=load(seal,'rows')
    teacher=bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    b=teacher.backend
    output={}
    for i in a['groups'][slot]:
        old,meta,obs,_,texts,_,_=scene.parse_inputs(units[i])
        t=scene.PAIRS[old['direction']][1]
        v=old['video']
        box=np.asarray([z.split(',')[2:6] for z in meta['videos'][v]['lines']],float)
        box[:,2:]+=box[:,:2]
        root=Path(meta['videos'][v]['image_root'])
        history=defaultdict(list)
        byf={r['frame']:r for r in archive[str(i)]}
        rows=[]
        for f,ix in scene.by_frame(obs).items():
            for j in ix:
                tr=int(obs[j,1])
                history[tr]=[x for x in history[tr] if x.frame_id>=f-6][-4:]
                history[tr].append(SimpleNamespace(frame_id=f,bbox_xyxy=box[j].tolist()))
            if f not in byf:
                continue
            before=byf[f]
            offer=before['offers']['FULL']
            q,tr=offer['q'],offer['track']
            shot=history[tr]
            image=root/(f'{f:06d}'+('.jpg' if t=='SportsMOT' else '.png'))
            assert live.sha(image)==before['image']
            with Image.open(image) as x:
                rgb=x.convert('RGB')
            a0,draw=live._draw_peripheral_frame(rgb,shot[-1],shot,max_side=448,draw_trail=True)
            a1=live._draw_foveal_crop(rgb,shot[-1],b.upstream)
            raw=before['answers']['FULL']
            assert [live.sha256(x.tobytes()).hexdigest() for x in (a0,a1)]==raw['render']
            frames=[x.frame_id for x in shot]
            assert max(frames)<=f and frames==raw['causal_frames']
            commands=prompts(texts[q],draw)
            batch=b.forward([[a0,a1]]*len(commands),commands)
            assert batch[0]['input_tokens']==raw['input_tokens']
            assert all(z['visual_tokens']==raw['visual_tokens'] for z in batch)
            rows.append(dict(frame=f,action=offer,previous=raw['yes_probability_fp32'],pixels=raw['render'],
                   causal_frames=frames,prompts=commands,measured=dict(zip(PROMPTS,batch,strict=True)),
                   answers={k:float(z['yes_logit']-z['no_logit']) for k,z in zip(PROMPTS,batch,strict=True)}))
        assert len(rows)==len(byf)
        output[str(i)]=rows
    end=b.seal_frozen()
    assert end['final_parameter_sha256']==end['initial_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
    teacher.close()
    assert not guard
    bank.atomic_json(OUT/f'worker_{slot}.json',dict(plan=live.sha(p),rows=output,teacher=end,
                     gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=torch.cuda.max_memory_allocated(),
                     wall=perf_counter()-start,GT_open_attempts=0))


def acquire(out=OUT, worker_module='scripts.a800_face_answer_polarity', variants=PROMPTS):
    guard=bank.generation_guard()
    start=perf_counter()
    path=out/'plan.json'
    r=bank.read(path)
    cards, _=bank.admit()
    leaves=[out/f'worker_{i}.json' for i in range(len(r['groups']))]
    todo=[i for i,leaf in enumerate(leaves) if not leaf.exists()]
    assert len(cards)>=len(todo)

    def invoke(p):
        slot,gpu=p
        with (out/f'worker_{slot}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',worker_module,'worker',str(slot)],
                         stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))

    if todo:
        with ThreadPoolExecutor(len(todo)) as jobs:
            list(jobs.map(invoke,zip(todo,cards)))
    for leaf,n in zip(leaves,r['totals'],strict=True):
        unit=bank.read(leaf)
        assert unit['plan']==live.sha(path) and not unit['GT_open_attempts']
        assert n==sum(len(rows) for rows in unit['rows'].values())
        assert all(set(row['measured'])==set(variants) for rows in unit['rows'].values() for row in rows)
    assert not guard
    bank.atomic_json(out/'replies_before_GT.json',dict(files={str(x):live.sha(x) for x in leaves},plan=live.sha(path),
                        slots=1934, fresh_calls=1934*len(variants),GT_open_attempts=0,wall=perf_counter()-start))
    print('SEALED',1934*len(variants),'fresh responses',flush=True)


def generate_unit(job, out=OUT, arms=ARMS, readout=replay):
    u,rows=job
    guard=bank.generation_guard()
    old,meta,obs,base,_,_,fixed=scene.parse_inputs(u)
    d,v=old['direction'],old['video']
    model,t=scene.PAIRS[d]
    root=out/'units'/d/v
    tasks=[]
    actions={}
    before=obs[:,0]<=(obs[:,0].min()+obs[:,0].max())//2
    cut=obs[before,0].max()
    ttl=round(2.4*scene.FPS[t])
    frames=scene.by_frame(obs)
    for m in arms:
        choices=readout(rows,m)
        reduced=[r for r in rows if r['frame']<=cut]
        early=readout(reduced,m)
        assert early==[x for x in choices if x['frame']<=cut]
        z,_,_=apply(base,obs,frames,fixed,choices,ttl)
        ref,_,_=apply(base[:,before],obs[before],scene.by_frame(obs[before]),
                     {k:f for k,f in fixed.items() if f<=cut},early,ttl)
        np.testing.assert_array_equal(ref,z[:,before])
        target=root/m
        live.seal_mask(target,meta,z.ravel(),target=t,model=model,method=m,GT_open_attempts=len(guard))
        live.verify_predictions(target)
        tasks.append(dict(pair=d,video=v,folder=str(target),method=m))
        actions[m]=choices
    assert not guard and len(rows)==len(u['questions'])
    bank.atomic_json(root/'actions.json',actions)
    bank.atomic_json(root/'sealed.json',dict(tasks=tasks, parent=dict(old['parent'],method='PARENT'),
         actions=live.sha(root/'actions.json'),rows=rows,calls=old['calls'],queries=len(base),GT_open_attempts=0))
    return str(root),live.sha(root/'sealed.json')


def generate(out=OUT, arms=ARMS, generator=generate_unit):
    guard=bank.generation_guard()
    start=perf_counter()
    p=out/'plan.json'
    af=out/'replies_before_GT.json'
    r=bank.read(af)
    assert r['plan']==live.sha(p) and not r['GT_open_attempts']
    source=scene.OUT/'plan.json'
    assert live.sha(source)==bank.read(p)['input_sha']
    rows=load(af,'rows')
    jobs=[(u,rows.get(str(i),[])) for i,u in enumerate(bank.read(source)['units'])]
    with ProcessPoolExecutor(14) as pool:
        units=dict(pool.map(generator,jobs))
    data=[bank.read(Path(x)/'sealed.json') for x in units]
    assert len(data)==148 and not guard
    for k,n in dict(calls=14038,queries=3506).items():
        assert sum(r[k] for r in data)==n
    assert sum(len(r['rows']) for r in data)==1934
    bank.atomic_json(out/'before_GT.json',dict(units=units,tasks=[t for r in data for t in r['tasks']],
              reply_seal=live.sha(af),GT_open_attempts=0,wall=perf_counter()-start))
    print('SEALED',len(data)*len(arms),'causal prediction units',flush=True)


def assess(job, diagnosis=None):
    from scripts.a800_face_proxy_risk import truth

    root,digest=Path(job[0]),job[1]
    path=root/'sealed.json'
    assert live.sha(path)==digest
    r=bank.read(path)
    assert not r['GT_open_attempts'] and live.sha(root/'actions.json')==r['actions']
    d,v=root.parts[-2:]
    target=scene.PAIRS[d][1]
    meta=live.subset_metadata(target,v)
    y=truth(meta,target,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    ix={tuple(x):j for j,x in enumerate(obs)}
    base=mask_from_seal(Path(r['parent']['folder']),meta)
    action=bank.read(root/'actions.json')
    counts={}
    anchor=np.array([bool(y[q,ix[x['frame'],tr]]) for x in r['rows']
                       for q,tr in [(x['action']['q'],x['action']['track'])]],dtype=bool)
    for t in r['tasks']:
        m=t['method']
        mask=mask_from_seal(Path(t['folder']),meta)
        assert np.all(mask|~base)
        added=mask&~base
        p=np.array([x['answer'] for x in action[m]])
        yes=p>=.8
        counts[m]=dict(total=len(anchor),matched=int(anchor.sum()),brier=float(np.square(p-anchor).sum()),
            brier_pos=float(np.square(p[anchor]-1).sum()),brier_neg=float(np.square(p[~anchor]).sum()),
            tp=int((yes&anchor).sum()),fp=int((yes&~anchor).sum()),
            true_rows=int((added&y).sum()),false_rows=int((added&~y).sum()))
    metrics = (polarity_agreement if diagnosis is None else diagnosis)(r['rows'], action)
    return d,r['parent'],r['tasks'],counts,metrics


def polarity_agreement(rows, action):
    pre=np.array([x['previous'] for x in rows])
    now=np.array([x['answer'] for x in action['ORIGINAL']])
    a=np.array([x['answers']['MATCH'] for x in rows])
    b=np.array([x['answers']['MISMATCH'] for x in rows])
    agreement=dict(slots=len(pre),repeated_threshold_flips=int(((pre>=.8)!=(now>=.8)).sum()),
                   both_raw_yes=int(((a>=0)&(b>=0)).sum()),both_raw_no=int(((a<0)&(b<0)).sum()),
                   max_original_delta=float(np.max(np.abs(pre-now),initial=0.)),
                   shared_bias_sum=float(((a+b)/2).sum()))
    return agreement


def polarity_gate(effects, data):
    first=effects['ANTISYMMETRIC-PARAPHRASE']
    return (first['point']>=.3 and first['ci'][0]>0 and
            sum(x['effects']['ANTISYMMETRIC-PARAPHRASE']['point']>0 for x in data.values())>=4 and
            effects['ANTISYMMETRIC-PARENT']['ci'][0]>0)


def evaluate(out=OUT, arms=ARMS, comparisons=COMPARE, assessor=assess, gate_fn=None):
    start=perf_counter()
    p=out/'before_GT.json'
    s=bank.read(p)
    f=out/'replies_before_GT.json'
    r=bank.read(f)
    assert not s['GT_open_attempts'] and s['reply_seal']==live.sha(f)
    official=scene.official_part(p,out/'official.json')['official']
    grouped=defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for d,*a in pool.map(assessor,s['units'].items()):
            grouped[d].append(a)
    data,draws= {},defaultdict(list)
    methods=('PARENT',*arms)
    for d,items in sorted(grouped.items()):
        refs=defaultdict(list)
        costs=defaultdict(Counter)
        contrast=Counter()
        maximum=0.
        for parent,tasks,counts,row in items:
            for t in [parent,*tasks]:
                refs[t['method']].append(t)
            for m,x in counts.items():
                costs[m].update(x)
            maximum=max(maximum,row.pop('max_original_delta'))
            contrast.update(row)
        arrays=defaultdict(dict)
        metrics, max_error={},0.
        for m in methods:
            metric,by_video,err=result(refs[m])
            max_error=max(max_error,err)
            metrics[m]=metric
            for v,x in by_video.items():
                key=live.recording(v) if scene.PAIRS[d][1]=='SportsMOT' else v
                arrays[key][m]=arrays[key].get(m,0)+x
        a=np.stack([np.stack([x[m] for m in methods]) for k,x in sorted(arrays.items())])
        n=len(a)
        point=scene.hota(a.sum(0))
        np.testing.assert_allclose(point,[metrics[m]['HOTA'] for m in methods],atol=1e-9,rtol=0)
        bs=(scene.hota(a[np.random.RandomState(0).randint(n,size=(2000,n))].sum(1))
            if n>4 else np.repeat(point[None],2000,axis=0))
        effects={}
        for m,b in comparisons:
            i,j=map(methods.index,(m,b))
            key=f'{m}-{b}'
            diff=bs[:,i]-bs[:,j]
            effects[key]=dict(point=float(point[i]-point[j]),ci=np.quantile(diff,[.025,.975]).tolist() if n>4 else None)
            draws[key].append(diff)
        data[d]=dict(metrics=metrics,counts=costs,clusters=n,official_error=max_error,effects=effects,
                     consistency=dict(contrast,max_original_delta=maximum))
    gpu, costs = [],defaultdict(Counter)
    for name,digest in r['files'].items():
        assert live.sha(name)==digest
        w=bank.read(Path(name))
        gpu.append({k:w[k] for k in ('teacher','gpu','peak','wall')})
        for rows in w['rows'].values():
            for row in rows:
                for m,z in row['measured'].items():
                    costs[m].update(calls=1,visual_tokens=z['visual_tokens'],input_tokens=z['input_tokens'],
                                  seconds=z['batch_forward_seconds']/z['batch_size'])
    assert {x['calls'] for x in costs.values()}=={1934} and len({x['visual_tokens'] for x in costs.values()})==1
    macro={m:float(np.mean([x['metrics'][m]['HOTA'] for x in data.values()])) for m in methods}
    effects={k:dict(point=float(np.mean([x['effects'][k]['point'] for x in data.values()])),
                 ci=np.quantile(np.mean(z,axis=0),[.025,.975]).tolist()) for k,z in draws.items()}
    gate=(polarity_gate if gate_fn is None else gate_fn)(effects,data)
    bank.atomic_json(scene.PUBLIC/(out.name+'.json'),dict(macro=macro,effects=effects,directions=data,teacher_cost=costs,
                  GPUs=gpu,official=official,promote=bool(gate),prediction_sha=live.sha(p),acquire=r['wall'],
                  generate=s['wall'],evaluate=perf_counter()-start,GT_open_attempts=0))
    print(macro,'advance with original budget:',gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','plan','worker','acquire','generate','evaluate'))
    parser.add_argument('slot',type=int,nargs='?')
    a=parser.parse_args()
    worker(a.slot) if a.phase=='worker' else globals()[a.phase]()
