"""Measure paired visual dependence at independently funded fixed addresses."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.special import expit, logit
import torch

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_verified_evidence_lifetime as lifetime

NAME='face_visual_dependence_20261204'
OUT=Path('/dev/shm')/NAME
PROTOCOL=OUT/'PROTOCOL.md'
MODULE='scripts.a800_face_visual_dependence'
SIDE=256
VISUAL_PER_VIEW=128
PAIR_TOKENS=2*VISUAL_PER_VIEW
INTERVENTIONS=('INTACT','FOCUS','PERIPH')
METHODS=('ARCHIVED','CLEAN','INTACT_AVG','FOCUS_VCD','PERIPH_VCD','ROUTED_VCD',
         'FOCUS_GROUNDED','PERIPH_GROUNDED','ROUTED_GROUNDED','ONLINE_FEEDBACK',
         'GROUNDED_FIXED','INTACT_FIXED')
gaze,review,run=lifetime.gaze,lifetime.review,lifetime.run
native=review.native
read,write,pin,verify,sha=lifetime.read,lifetime.write,lifetime.pin,lifetime.verify,lifetime.sha
PROMPT=('Two views of the same current scene. In the first image, find the candidate in the red rectangle. '
        'A cyan trace shows its recent positions, ending at the current position. '
        'The second image is a close view of the red-box candidate. For this particular object, '
        'does the complete description apply: {sentence}? Answer Yes or No.')


def proposal(rows, protected, attributes):
    balance=0
    drops=0
    shortlist={}
    totals=Counter()
    for r in rows:
        t=r['frame']
        balance+=r['native_visual']-r['visual']+100*len(r['first'])
        totals['tokens_released']+=r['native_visual']-r['visual']+100*len(r['first'])
        for k in sorted({x[1] for x in r['first']}):
            answers=[(q,p) for q,j,p in r['answers'] if j==k and (q,k) not in protected.get(t,{})]
            if not answers:
                continue
            if balance<PAIR_TOKENS:
                drops+=1
                continue
            geo=sum(bool(attributes[q]['mot'] or attributes[q]['side'] or attributes[q]['hdir'])
                    for q,_ in answers)
            route='PERIPH' if 2*geo>len(answers) else 'FOCUS'
            shortlist.setdefault(t,[]).append(dict(track=k,questions=answers,route=route))
            balance-=PAIR_TOKENS
            totals.update(sites=1,questions=len(answers),PERIPH_sites=route=='PERIPH')
    totals.update(tokens_unspent=balance,sites_unaffordable=drops)
    assert totals['sites']*PAIR_TOKENS+balance==totals['tokens_released']
    return shortlist,dict(totals)


def prepare_one(item):
    key,previous,donor=item
    guard=gaze.generation_guard()
    old=verify(previous)
    stamp=verify(donor)
    assert old['key']==stamp['key']==key and not old['GT_open_attempts'] and not stamp['GT_open_attempts']
    root,target,md,obs,_,_,source=lifetime.shared.model_inputs(key,old)
    scopes=review.original_replies(source,md)
    attrs=parse_v4_query_semantics([q['query_text'] for q in md['episodes']])
    rows=verify(stamp['data'])
    out,stats=proposal(rows,scopes,attrs)
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    prefix,_=proposal([r for r in rows if r['frame']<=mid],scopes,attrs)
    assert prefix=={f:r for f,r in out.items() if f<=mid} and not guard
    name=OUT/'plan'/key/'seal.json'
    write(name,dict(key=key,schedule=out,mid=mid,parent=previous,evidence=donor,stats=stats,
                    queries=len(md['episodes']),GT_open_attempts=0))
    return key,pin(name)


def crop(image,box,expansion):
    x,y,w,h=box
    ext=np.array([w,h])*expansion
    low=np.floor(np.array([x,y])-ext).astype(int)
    high=np.ceil(np.array([x+w,y+h])+ext).astype(int)
    a,b=np.clip(low,(0,0),image.size)
    c,d=np.clip(high,(0,0),image.size)
    assert c>a and d>b
    local=np.array(image.crop((a,b,c,d)))
    x0,y0=np.clip(np.floor([x-a,y-b]).astype(int),0,(c-a,d-b))
    x1,y1=np.clip(np.ceil([x+w-a,y+h-b]).astype(int),0,(c-a,d-b))
    original=Image.fromarray(local.copy()).resize((SIDE,SIDE),Image.Resampling.LANCZOS)
    context=np.ones(local.shape[:2],bool)
    context[y0:y1,x0:x1]=False
    ring=local[context]
    color=np.median(ring,axis=0) if len(ring) else np.array([128]*3)
    local[y0:y1,x0:x1]=color.astype(np.uint8)
    null=Image.fromarray(local).resize((SIDE,SIDE),Image.Resampling.LANCZOS)
    return original,null


def views(image,bbox,points):
    full=image.resize((SIDE,SIDE),Image.Resampling.LANCZOS)
    scaler=SIDE/np.asarray(image.size)
    a,b,w,h=bbox
    red=np.rint(np.array([a,b,a+w,b+h])*np.tile(scaler,2)).astype(int)
    draw=ImageDraw.Draw(full)
    if len(points)>1:
        draw.line([tuple(np.rint(np.asarray(p)*scaler)) for p in points],fill=(16,234,243),width=2)
    draw.rectangle(tuple(red),outline=(255,30,40),width=2)
    focused,neutral=crop(image,bbox,.20)
    other,_=crop(image,bbox,.30)
    tone=np.median(np.asarray(full).reshape(-1,3),axis=0)
    blank=Image.new('RGB',(SIDE,SIDE),tuple(map(int,tone)))
    return dict(CLEAN=[full,focused],INTACT=[full,other],FOCUS=[full,neutral],PERIPH=[blank,focused])


def contract():
    im=Image.new('RGB',(70,100),(140,140,155))
    ImageDraw.Draw(im).rectangle((28,35,40,78),fill=(200,10,0))
    z=views(im,[28,35,13,44],[(29,55),(34,59)])
    assert np.array_equal(z['FOCUS'][0],z['CLEAN'][0]) and np.array_equal(z['PERIPH'][1],z['CLEAN'][1])
    assert not np.array_equal(z['FOCUS'][1],z['CLEAN'][1])
    assert len(np.unique(np.asarray(z['PERIPH'][0]).reshape(-1,3),axis=0))==1
    attrs=[dict(side=1,mot=0,hdir=0),dict(side=0,mot=0,hdir=0)]
    rows=[dict(frame=0,native_visual=300,visual=100,first=[(0,1)],answers=[(0,1,.9)]),
          dict(frame=1,native_visual=500,visual=300,first=[(1,2)],answers=[(1,2,.1)])]
    plan,c=proposal(rows,{},attrs)
    assert plan[0][0]['route']=='PERIPH' and plan[1][0]['route']=='FOCUS'
    assert c['sites']==2 and c['tokens_unspent']==88 and proposal(rows[:1],{},attrs)[0]=={0:plan[0]}
    print('PASS independent visual perturbations, causality and exact budget',flush=True)


def prepare():
    start=perf_counter()
    guard=gaze.generation_guard()
    contract()
    previous=lifetime.focus.OUT/'plan.json'
    evidence=native.OUT/'evidence.json'
    p,b=map(read,(previous,evidence))
    assert len(p['units'])==148 and set(p['units'])==set(b['units']) and b['passed']
    with ProcessPoolExecutor(16) as pool:
        plans=dict(pool.map(prepare_one,((k,v,b['units'][k]) for k,v in p['units'].items())))
    pilot=[k for k in plans if k[:2] in ('C2','C5') or k.split('/')[1] in ('dancetrack0004','v_00HRwkvvjtQ_c001')]
    counts=defaultdict(Counter)
    qn=0
    for k,stamp in plans.items():
        a=verify(stamp)
        qn+=a['queries']
        counts[k[:2]].update(a['stats'])
    assert len(pilot)==12 and qn==3506 and not guard
    write(OUT/'plan.json',dict(units=plans,pilot=pilot,cost=counts,source=pin(previous),evidence=pin(evidence),
              protocol=pin(PROTOCOL),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED SIX-DIRECTION INPUTS',dict(counts),flush=True)


def real_work(stamp,teacher,guard):
    a=verify(stamp)
    key=a['key']
    where=OUT/'responses'/key/'seal.json'
    if where.exists():
        x=read(where)
        assert not x['GT_open_attempts'] and x['plan']==list(stamp)
        verify(x['data'])
        return pin(where)
    d,v=key.split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    video=md['videos'][v]
    obs=np.asarray(video['observations'])
    coords=np.asarray([x.split(',')[2:6] for x in video['lines']],float)
    by_track=lifetime.tracks(obs)
    backend=teacher.backend
    fps=review.archive.FPS[target]
    stride=max(1,fps//5)
    ext='.jpg' if target=='SportsMOT' else '.png'
    result=[]
    fees=Counter()
    elapsed=perf_counter()
    for t,rs in a['schedule'].items():
        t=int(t)
        start=perf_counter()
        filename=Path(video['image_root'])/f'{t:06d}{ext}'
        with Image.open(filename) as raw:
            im=raw.convert('RGB')
        fees['render']+=perf_counter()-start
        for row in rs:
            k=row['track']
            cols=by_track[k]
            times=obs[cols,0]
            at=int(np.searchsorted(times,t))
            assert times[at]==t
            trail=[]
            for j in range(at,-1,-1):
                dt=t-int(times[j])
                if at-j!=dt or dt>fps:
                    break
                if dt%stride==0:
                    x,y,w,h=coords[cols[j]]
                    trail.append([x+w/2,y+h/2])
            start=perf_counter()
            pictures=views(im,coords[cols[at]],list(reversed(trail)))
            questions=[q for q,_ in row['questions']]
            prompts=[PROMPT.format(sentence=md['episodes'][q]['query_text']) for q in questions]
            root=native.branch_data(backend,pictures['CLEAN'],prompts)
            torch.cuda.synchronize()
            assert root[3]==VISUAL_PER_VIEW
            fees['clean_prepare']+=perf_counter()-start
            score={}
            for arm in (INTERVENTIONS if len(result)%2==0 else INTERVENTIONS[::-1]):
                start=perf_counter()
                tail=native.branch_data(backend,pictures[arm],prompts)
                torch.cuda.synchronize()
                fees[arm+'_prepare']+=perf_counter()-start
                start=perf_counter()
                probs,expense=native.forward(backend,[root,tail])
                torch.cuda.synchronize()
                fees[arm+'_seconds']+=perf_counter()-start
                assert expense['visual']==PAIR_TOKENS and len(probs)==2*len(prompts)
                n=len(prompts)
                first,second=probs[:n],probs[n:]
                parity=[]
                if len(result)<2:
                    ref=backend.forward([pictures['CLEAN']]*n+[pictures[arm]]*n,prompts+prompts)
                    parity=[abs(z-r['yes_probability_fp32']) for z,r in zip(probs,ref,strict=True)]
                    fees[arm+'_audit']+=1
                    fees[arm+'_audit_seconds']+=ref[0]['batch_forward_seconds']
                fees.update({arm+'_forward':1,arm+'_visual':PAIR_TOKENS,arm+'_language':expense['language'],
                             arm+'_answers':len(probs)})
                score[arm]=dict(pairs=[first,second],parity=parity)
            result.append(dict(t=t,k=k,queries=questions,archived=[p for _,p in row['questions']],
                          route=row['route'],arms=score,images={k:native.images_sha(v) for k,v in pictures.items()},
                          uses_frame=t,causal_trail_points=len(trail)))
            backend.check_versions()
    assert not guard and len(result)==a['stats'].get('sites',0)
    dest=where.with_name('answers.json')
    write(dest,result)
    write(where,dict(key=key,plan=stamp,data=pin(dest),cost=fees,wall=perf_counter()-elapsed,
                     peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(where)


def worker(scope,gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    plan=read(OUT/'plan.json')
    route=OUT/scope
    allocation=read(route/'admission.json')
    assert allocation['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
             route/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    native.packed.FP32_HEAD=True
    units={k:real_work(plan['units'][k],teacher,guard) for k in allocation['jobs'][gpu]}
    audit=teacher.close()
    assert not guard and not audit['cache_hits'] and audit['backend_unmodified']
    assert audit['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(route/f'worker_{gpu}.json',dict(units=units,frozen=audit,GT_open_attempts=0))


def launch(scope):
    tick=perf_counter()
    p=OUT/'plan.json'
    plan=read(p)
    assert plan['protocol']==list(pin(PROTOCOL)) and not plan['GT_open_attempts']
    if scope=='pilot':
        cohort=plan['pilot']
    elif scope=='full':
        status=read(OUT/'pilot'/'RESULT.json')
        assert status['passed']
        cohort=list(plan['units'])
    elif scope=='confirm':
        status=read(OUT/'pilot'/'RESULT.json')
        assert not status['passed']
        assert (OUT/'dance'/'RESULT.json').is_file()
        assert (OUT/'CONFIRMATION.md').is_file()
        cohort=list(plan['units'])
    else:
        assert scope=='dance' and read(OUT/'pilot'/'RESULT.json')['requires_dance']
        cohort=[k for k in plan['units'] if k[:2] in ('C1','C6')]
    fees={k:verify(plan['units'][k])['stats'].get('sites',0) for k in cohort}
    devices=native.native.cold.snapshot()
    gpus=[i for i,r in sorted(devices.items(),key=lambda a:(len(a[1]['jobs']),-int(a[1]['memory.free'])))
          if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert gpus
    load=Counter()
    jobs={i:[] for i in gpus}
    for key in sorted(fees,key=lambda k:-fees[k]):
        device=min(gpus,key=load.__getitem__)
        jobs[device].append(key)
        load[device]+=max(1,fees[key])
    root=OUT/scope
    write(root/'admission.json',dict(plan=sha(p),jobs=jobs,resources=devices))
    print('ADMITTED',scope,dict(load),fees,flush=True)

    def call(device):
        with (root/f'gpu_{device}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',scope,device],check=True,
                           stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device))
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(call,gpus))
    collect(scope,tick)


def collect(scope,tick=None):
    root=OUT/scope
    p=OUT/'plan.json'
    allocation=read(root/'admission.json')
    assert allocation['plan']==sha(p)
    gpus=allocation['jobs']
    cohort={k for queue in gpus.values() for k in queue}
    responses={}
    fees=Counter()
    audit=defaultdict(list)
    root_gap=[]
    reports=[pin(root/f'worker_{device}.json') for device in gpus]
    for report in reports:
        for key,entry in verify(report)['units'].items():
            responses[key]=entry
            z=verify(entry)
            assert not z['GT_open_attempts']
            fees.update(z['cost'])
            for a in verify(z['data']):
                first=np.asarray(a['arms']['INTACT']['pairs'][0])
                for v,b in a['arms'].items():
                    audit[v].extend(b['parity'])
                    root_gap.extend(np.abs(first-b['pairs'][0]))
    assert set(responses)==set(cohort)
    for suffix in ('forward','visual','answers','language'):
        assert len({fees[a+'_'+suffix] for a in INTERVENTIONS})==1
    p99={a:float(np.quantile(er,.99)) for a,er in audit.items()}
    max_gap=float(max(root_gap,default=0.))
    passed=bool(p99 and max(p99.values())<=.075 and max_gap<=.075)
    if tick is None:
        seconds=max(Path(r[0]).stat().st_mtime for r in reports)-(root/'admission.json').stat().st_mtime
        clock='admission_to_last_worker_receipt'
    else:
        seconds=perf_counter()-tick
        clock='launcher_monotonic'
    write(root/'evidence.json',dict(units=responses,workers=reports,plan=pin(p),cost=fees,
               parity=p99,root_max=max_gap,gate=passed,wall=seconds,clock=clock,GT_open_attempts=0))
    print('PAIRED FOVEAL EVIDENCE SEALED',scope,passed,p99,fees,flush=True)


def scores(record):
    values={}
    clean={k:logit(np.clip(x['pairs'][0],1e-6,1-1e-6)) for k,x in record['arms'].items()}
    alt={k:logit(np.clip(x['pairs'][1],1e-6,1-1e-6)) for k,x in record['arms'].items()}
    values['ARCHIVED']=record['archived']
    values['CLEAN']=expit(clean['INTACT'])
    values['INTACT_AVG']=expit((clean['INTACT']+alt['INTACT'])/2)
    for view in ('FOCUS','PERIPH'):
        a,b=clean[view],alt[view]
        values[view+'_VCD']=expit(2*a-b)
        keep=((a>=logit(.9))&(a-b>=np.log(2)))|((a<=logit(.1))&(b-a>=np.log(2)))
        values[view+'_GROUNDED']=np.where(keep,expit(a),.5)
    for method in ('VCD','GROUNDED'):
        values['ROUTED_'+method]=values[record['route']+'_'+method]
    return values


def feedback_policy(rows,span,root):
    totals=defaultdict(lambda:np.zeros(2))
    owned=defaultdict(lambda:np.zeros(2))
    applied=Counter()
    opt={}
    # Audit events are scored after all decisions at their frame, against independently bought direct replies.
    events=[]
    for stamp in span:
        t,q,k,_,_,_,_,_,_,final=stamp
        cell=t,q,k
        a=rows[cell]['ROUTED_GROUNDED']
        b=rows[cell]['INTACT_AVG']
        direction=review.label(float(a)) or review.label(float(b))
        events.append((t,False,cell,direction))
        if direction and final is not None and (q,k) in root.get(final,{}):
            events.append((final,True,cell,direction))
    counted=set()
    for time,arrived,cell,sign in sorted(events):
        _,q,k=cell
        a=float(rows[cell]['ROUTED_GROUNDED'])
        b=float(rows[cell]['INTACT_AVG'])
        if not arrived:
            n,advantage=totals[sign]-owned[sign,k]
            use=n>=5 and advantage>0
            opt[cell]=a if use else b
            applied['applied']+=int(use)
        elif (sign,k) not in counted:
            counted.add((sign,k))
            soft=root[time][q,k]
            cost=(b-soft)**2-(a-soft)**2
            totals[sign]+=np.array([1,cost])
            owned[sign,k]+=np.array([1,cost])
            applied['n_'+str(sign)]+=1
            applied['brier_gain_'+str(sign)]+=float(cost)
    return opt,dict(applied)


def decoding(obs,base,raw,source,attrs,fps,actual):
    rows={}
    for a in actual:
        ms=scores(a)
        for i,q in enumerate(a['queries']):
            rows[a['t'],q,a['k']]={k:float(x[i]) for k,x in ms.items()}
    roots,direct=source
    template=tuple(np.zeros(len(obs),np.int8) for _ in range(3))
    addresses=[(*a,.5) for a in rows]
    points=lifetime.scopes(obs,addresses,roots,template,attrs,fps)
    feed,notes=feedback_policy(rows,points,direct)
    for cell,v in feed.items():
        rows[cell]['ONLINE_FEEDBACK']=v
    ids=lifetime.tracks(obs)
    z={k:base.copy() for k in METHODS}
    fixeds={'GROUNDED_FIXED':'ROUTED_GROUNDED','INTACT_FIXED':'INTACT_AVG'}
    codes={a:np.zeros(base.shape,np.int8) for a in fixeds}
    for t,q,k,_,lo,hi,*_ in points:
        a=rows[t,q,k]
        take=ids[k][lo:hi]
        for name,p in a.items():
            result=review.label(p)
            if result:
                z[name][q,take]=result>0
        for name,parent in fixeds.items():
            codes[name][q,take]=review.label(a[parent])
    for f,ix in gaze.by_frame(obs).items():
        known=defaultdict(set)
        for q,k in roots.get(f,{}):
            known[q].add(k)
        for name,sign in codes.items():
            for q in np.flatnonzero(sign[:,ix].any(axis=1)):
                lock=np.isin(obs[ix,1],list(known[q]))
                z[name][q,ix]=review.atoms.edit_count(base[q,ix],lock,sign[q,ix],raw[q,ix],obs[ix,1])
    return z,notes


def readout(args):
    src,destination=args
    guard=gaze.generation_guard()
    r=verify(src)
    plan=verify(r['plan'])
    key=r['key']
    d,v=key.split('/')
    parent=verify(plan['parent'])
    original,target,md,obs,base,_,schedule=lifetime.shared.model_inputs(key,parent)
    raw=review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
    roots=review.original_replies(schedule,md)
    qmap={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    direct=defaultdict(dict)
    for a in schedule['book']:
        direct[a['frame_id']][qmap[a['query_id']],a['track_id']]=a['probability']
    attrs=parse_v4_query_semantics([q['query_text'] for q in md['episodes']])
    tmax=plan['mid']
    prior=obs[:,0]<=tmax
    full=verify(r['data'])
    fps=review.archive.FPS[target]
    masks,notes=decoding(obs,base,raw,(roots,direct),attrs,fps,full)
    short,_=decoding(obs[prior],base[:,prior],raw[:,prior],(roots,direct),attrs,fps,[x for x in full if x['t']<=tmax])
    old=original['tasks']['COVER_FIXED']
    pinned=original['pins']['COVER_FIXED']
    tasks={'BASE':old}
    folder=destination/'masks'/key
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pinned)
    for name,z in masks.items():
        np.testing.assert_array_equal(z[:,prior],short[name])
        tasks[name]=(run.official.compact.save_mask(folder/name,md,z.ravel(),card,name,old)
                     if not np.array_equal(z,base) else old)
    assert not guard
    return run.official.seal(folder,dict(key=key,tasks=tasks,audit=dict(evidence=src,notes=notes,
                                costs=r['cost'],counts={},prefix=True,sites=len(full))))


def generate(scope):
    begin=perf_counter()
    guard=gaze.generation_guard()
    folder=OUT/scope/'tracking'
    f=OUT/scope/'evidence.json'
    e=read(f)
    assert not e['GT_open_attempts']
    with ProcessPoolExecutor(14) as pool:
        paths=dict(pool.map(readout,[(u,folder) for u in e['units'].values()]))
    assert not guard and len(paths)==len(e['units'])
    write(folder/'before_GT.json',dict(units=paths,totals=dict(videos=len(paths)),
          sources=dict(map(pin,(f,PROTOCOL))),seconds=perf_counter()-begin,GT_open_attempts=0))
    print('VISUAL DEPENDENCE MASKS SEALED',scope,len(paths),flush=True)


def audit_one(entry):
    from scripts.a800_face_proxy_risk import truth

    u=verify(entry)
    p=verify(u['audit']['evidence'])
    key=u['key']
    d,v=key.split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    labels=truth(md,target,v)
    pos={(int(t),int(k)):j for j,(t,k) in enumerate(obs)}
    stats=defaultdict(Counter)
    for row in verify(p['data']):
        j=pos[row['t'],row['k']]
        for m,vec in scores(row).items():
            q=row['queries']
            actual=labels[q,j]
            pred=np.asarray(vec)
            stats[m].update(n=len(q),yes=int(actual.sum()),brier=float(np.square(pred-actual).sum()),
                            add_true=int((actual&(pred>=.9)).sum()),add_false=int((~actual&(pred>=.9)).sum()),
                            neg_true=int((~actual&(pred<=.1)).sum()),neg_false=int((actual&(pred<=.1)).sum()))
    return d,stats


def evaluate(scope):
    start=perf_counter()
    main=OUT/scope
    p=main/'tracking'/'before_GT.json'
    dst=p.parent
    s,e=read(p),read(main/'evidence.json')
    assert not s['GT_open_attempts']
    r=run.official.evaluate(dst,methods=METHODS,expected_units=len(e['units']),
          comparisons=[(a,'INTACT_AVG') for a in METHODS if a!='INTACT_AVG']+[('INTACT_AVG','BASE')],
          aggregate_existing=(dst/'official_receipts.json').exists())
    a=r['metrics']['native']
    means={m:float(np.mean([v[m]['HOTA'] for v in a.values()])) for m in ('BASE',*METHODS)}
    assert 'C1' in a
    denses=defaultdict(lambda:defaultdict(Counter))
    notes=defaultdict(Counter)
    fixed_edits=defaultdict(lambda:defaultdict(Counter))
    for k,entry in r['fixed_match_edits'].items():
        d=k.split('/')[1]
        for m,array in entry.items():
            fixed_edits[d][m].update(dict(enumerate(array)))
        notes[d].update(r['audits'][k]['notes'])
    jobs=list(s['units'].items())
    with ProcessPoolExecutor(14) as pool:
        for d,z in pool.map(audit_one,jobs):
            for name,data in z.items():
                denses[d][name].update(data)
    which={m:dict(delta=means[m]-means['INTACT_AVG'],
               c1_bad=fixed_edits['C1'][m][2]-fixed_edits['C1']['INTACT_AVG'][2],
               kitti={d:a[d][m]['HOTA']-a[d]['INTACT_AVG']['HOTA'] for d in ('C2','C5') if d in a})
           for m in ('ROUTED_GROUNDED','ROUTED_VCD')}
    confirmed=None
    if scope=='confirm':
        values={d:v['FOCUS_VCD']['HOTA']-v['INTACT_AVG']['HOTA'] for d,v in a.items()}
        confirmed=dict(delta=means['FOCUS_VCD']-means['INTACT_AVG'],directions=values,
                       passed=bool(e['gate'] and len(values)==6 and min(values.values())>0.
                                   and means['FOCUS_VCD']-means['INTACT_AVG']>=.25),
                       registration=pin(OUT/'CONFIRMATION.md'))
    for v in which.values():
        v['passed']=e['gate'] and v['delta']>=.25 and min(v['kitti'].values(),default=-1)>=0 and v['c1_bad']<0
    needs_dance=(scope=='pilot' and not any(verify(e['units'][k])['cost'].get('INTACT_forward',0)
                     for k in e['units'] if k.startswith('C1/')))
    write(main/'RESULT.json',dict(scope=scope,metrics=r,means=means,variants=which,requires_dance=needs_dance,
       passed=any(x['passed'] for x in which.values()),confirmation=confirmed,at_purchase=denses,feedback=notes,edits=fixed_edits,
       evidence=pin(main/'evidence.json'),prediction=pin(p),seconds=perf_counter()-start))
    print('VISUAL DEPENDENCE OFFICIAL',scope,means,which,'needs Dance',needs_dance,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode')
    p.add_argument('scope',nargs='?')
    p.add_argument('gpu',nargs='?')
    a=p.parse_args()
    if a.mode=='worker':
        worker(a.scope,a.gpu)
    elif a.scope:
        globals()[a.mode](a.scope)
    else:
        globals()[a.mode]()
