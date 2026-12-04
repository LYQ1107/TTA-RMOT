"""Audit paid whole-query evidence and test a one-image causal appearance repair."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

import a800_face_conjunction_budget as current
import a800_face_latest_count_gap as gap

OUT=Path('/dev/shm/face_causal_occlusion_repair_20261204')
gaze,native,official=current.gaze,current.native,current.official
read,write,pin,verify,sha=current.read,current.write,current.pin,current.verify,current.sha
ARMS=('CURRENT','HISTORY','FILL','SHAM')
LAGS=(2,4,6,8)


def links(obs,shape,roots,extra,whole,fps):
    seen={'roots':defaultdict(dict),'whole':defaultdict(dict)}
    origin=np.full(shape,-1,np.int32)
    sign=np.zeros(shape,np.int8)
    via=np.zeros(shape,np.int8)
    prev=None
    prior=set()
    for t,cols in gaze.by_frame(obs).items():
        present={int(obs[j,1]):int(j) for j in cols}
        keep=set(present)&prior if prev==t-1 else set()
        for bank in seen.values():
            current.expire(bank,keep,t,10*fps)
        for (q,k),p in {**roots.get(t,{}),**{(q,k):p for q,k,p in extra.get(t,())}}.items():
            seen['roots'][k][q]=(t,present[k],current.parent.review.label(p))
            seen['whole'][k].pop(q,None)
        if t in whole:
            row=whole[t]
            k=row['k']
            for q,p in zip(row['whole'],row['whole_scores'],strict=True):
                seen['whole'][k][q]=(t,present[k],current.parent.review.label(p))
        for stage,name in ((2,'whole'),(1,'roots')):
            for k,qs in seen[name].items():
                if qs:
                    q=list(qs)
                    j=present[k]
                    r=np.asarray(list(qs.values()))
                    origin[q,j],sign[q,j],via[q,j]=r[:,1],r[:,2],stage
        prev,prior=t,set(present)
    return origin,sign,via


def inputs(stamp):
    source=verify(stamp)
    main=verify(source['source'])
    old=verify(source['parent'])
    d,v=source['key'].split('/')
    _,target=gaze.PAIRS[d]
    md,obs,_,raw,kind,roots,extra,fps=current.parent.old.inputs(old['before'],old['evidence'])
    schedule=main['audit']['answers']
    whole={r['t']:r for r in verify(verify(schedule)['data'])} if schedule else {}
    return source,main,old,target,v,md,obs,raw,kind,roots,extra,fps,whole


def prepare_audit(stamp):
    guard=gaze.generation_guard()
    e,_,_,_,_,_,obs,raw,_,roots,extra,fps,whole=inputs(stamp)
    origin,sign,via=links(obs,raw.shape,roots,extra,whole,fps)
    path,h=e['scope']
    assert sha(Path(path))==h
    with np.load(path) as z:
        scope=np.unpackbits(z['direct'],count=raw.size).reshape(raw.shape).astype(bool)
        np.testing.assert_array_equal(origin>=0,scope)
    assert not guard
    f=OUT/'audit_inputs'/e['key']/'records.npz'
    f.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f,origin=origin,sign=sign,via=via)
    s=f.with_name('seal.json')
    write(s,dict(key=e['key'],input=stamp,records=pin(f),coverage=int(scope.sum()),GT_open_attempts=0))
    return e['key'],pin(s)


def freeze_audit():
    start=perf_counter()
    f=gap.OUT/'before_GT.json'
    p=read(f)
    assert not p['GT_open_attempts']
    with ProcessPoolExecutor(24) as pool:
        units=dict(pool.map(prepare_audit,p['units'].values()))
    assert len(units)==148
    write(OUT/'audit_inputs.json',dict(units=units,sources=dict(map(pin,(f,OUT/'PROTOCOL.md'))),
                  GT_open_attempts=0,wall=perf_counter()-start))
    print('SEALED EXACT PAID ANSWERS FOR 148 UNITS',flush=True)


def diagnose(stamp):
    from scripts.a800_face_proxy_risk import truth
    r=verify(stamp)
    assert not r['GT_open_attempts']
    e,main,_,target,v,md,obs,_,_,_,_,fps,_=inputs(r['input'])
    b=official.fair.source_mask(main['tasks']['MIXED_RSI'],main['pins']['MIXED_RSI'],md)
    y=truth(md,target,v)
    p,h=r['records']
    assert sha(Path(p))==h
    with np.load(p) as f:
        q,j=np.where(f['origin']>=0)
        index=f['origin'][q,j]
        sign=f['sign'][q,j]
        via=f['via'][q,j]
    assert len(q)==r['coverage'] and (obs[j,1]==obs[index,1]).all()
    age=obs[j,0]-obs[index,0]
    assert (age>=0).all() and (age<10*fps).all()
    said=sign>0
    certain=sign!=0
    truth_then=y[q,index]
    truth_now=y[q,j]
    pred=b[q,j]
    wrong=pred!=truth_now
    bins=dict(unknown=~certain,correct_witness=certain&(said==truth_now),
              wrong_at_observation=certain&(said!=truth_now)&(said!=truth_then),
              changed_after_observation=certain&(said!=truth_now)&(said==truth_then))
    np.testing.assert_array_equal(sum(x.astype(int) for x in bins.values()),np.ones(len(q),int))
    totals=defaultdict(Counter)
    for name,mask in (('all',np.ones(len(q),bool)),('fresh',age==0),
                      ('within_1s',(age>0)&(age<=fps)),('older',age>fps),
                      ('root',via==1),('extra_whole',via==2)):
        row=totals[name]
        row.update(rows=int(mask.sum()),positive=int((mask&truth_now).sum()),
                   errors=int((mask&wrong).sum()),wrong_positive=int((mask&wrong&pred).sum()),
                   wrong_negative=int((mask&wrong&~pred).sum()),truth_changed=int((mask&(truth_then!=truth_now)).sum()))
        for label,why in bins.items():
            row.update({label:int((mask&why&wrong).sum()),
                        label+'_FP':int((mask&why&wrong&pred).sum()),
                        label+'_FN':int((mask&why&wrong&~pred).sum())})
        assert sum(row[k] for k in bins)==row['errors']
    return e['key'],dict(totals)


def run_audit():
    start=perf_counter()
    p=OUT/'audit_inputs.json'
    f=read(p)
    assert not f['GT_open_attempts'] and all(sha(Path(x))==h for x,h in f['sources'].items())
    with ProcessPoolExecutor(24) as pool:
        values=dict(pool.map(diagnose,f['units'].values()))
    dirs=defaultdict(lambda:defaultdict(Counter))
    for k,r in values.items():
        for a,v in r.items():
            dirs[k[:2]][a].update(v)
    write(OUT/'AUDIT.json',dict(direction=dirs,by_video=values,units=len(values),source=pin(p),
              offline_only=True,wall=perf_counter()-start))
    print('PAID ANSWER ATTRIBUTION',{k:v['all'] for k,v in dirs.items()},flush=True)


def static_colour(text,terms):
    import re
    excluded=re.search(
        r'\b(?:left|right|center|centre|front|behind|near|closest|same direction|opposite|'
        r'moving|stationary|parked|running|walking|jumping|running|role|team|referee|goalkeeper|libero)\b',
        text.lower())
    return bool(terms and not excluded and any(':' in a and current.parent.static(a) for a in terms)
                and not any(current.missing_kind(a) in ('position','team_or_role','motion_or_heading')
                            and a not in ('dancing','player') for a in terms))


def intervals(target,others):
    x,y,w,h=target
    before=others[(others[:,1]+others[:,3]>y+h)&(others[:,3]>=.85*h)]
    if not len(before):
        return np.empty((0,4),float)
    lo=np.maximum(before[:,:2],[x,y])
    hi=np.minimum(before[:,:2]+before[:,2:],[x+w,y+h])
    both=hi>lo
    return np.c_[lo,hi][both.all(1)]


def covered(rects,box):
    if not len(rects):
        return 0.
    x,y,w,h=box
    a=np.asarray(rects)
    pix=np.zeros((48,48),bool)
    lo=np.floor(48*(a[:,:2]-[x,y])/[w,h]).astype(int).clip(0,48)
    hi=np.ceil(48*(a[:,2:]-[x,y])/[w,h]).astype(int).clip(0,48)
    for (j,i),(jj,ii) in zip(lo,hi,strict=True):
        pix[i:ii,j:jj]=True
    return float(pix.mean())


def choices(obs,xy,kind,questions,paid,scope):
    frames={t:{int(obs[j,1]):int(j) for j in idx} for t,idx in gaze.by_frame(obs).items()}
    output=[]
    for t,rr in sorted(paid.items()):
        if not rr or t not in scope:
            continue
        track=rr[0][1]
        available=[(q,float(p)) for q,k,p in rr if k==track and questions[q]]
        if not available:
            continue
        row=frames[t][track]
        b=xy[row]
        if not all(track in frames.get(f,{})
                   and kind[frames[f][track]]==kind[row] for f in range(t-8,t+1)):
            continue
        others=xy[[j for k,j in frames[t].items() if k!=track]]
        rects=intervals(b,others)
        occ=covered(rects,b)
        if occ<.04:
            continue
        options=[]
        for lag in LAGS:
            k=t-lag
            selected=frames[k][track]
            past=xy[selected]
            if np.any(past[2:]/b[2:]<.70) or np.any(past[2:]/b[2:]>1.40):
                continue
            exclude=intervals(past,xy[[j for x,j in frames[k].items() if x!=track]])
            ratio=covered(exclude,past)
            if ratio<=occ-.02:
                options.append((ratio,-float(past[2]*past[3]),lag,selected,exclude.tolist()))
        if len(options)<2:
            continue
        chosen=sorted(options)[:2]
        rr=dict(t=t,k=track,index=row,questions=available[:3],overlap=rects.tolist(),coverage=occ,
                past=[dict(t=t-k,index=j,mat=ex,coverage=h) for h,_,k,j,ex in chosen])
        output.append(rr)
        if len(output)==36:
            break
    return output


def crop_window(b,img_size):
    x,y,w,h=np.asarray(b)
    ww,hh=img_size
    lo=np.maximum(0.,[x-.2*w,y-.2*h])
    hi=np.minimum([ww,hh],[x+w+.2*w,y+h+.2*h])
    centre=.5*(lo+hi)
    crop_lo=np.where(hi-lo<8,np.maximum(0.,centre-4.),lo)
    crop_hi=np.where(hi-lo<8,np.minimum([ww,hh],centre+4.),hi)
    return tuple(np.r_[crop_lo,crop_hi].astype(int))


def raster(rects,origin,step,dim):
    result=np.zeros((dim,dim),bool)
    for r in rects:
        lo=np.floor((np.asarray(r[:2])-origin)/step).astype(int).clip(0,dim)
        hi=np.ceil((np.asarray(r[2:])-origin)/step).astype(int).clip(0,dim)
        result[lo[1]:hi[1],lo[0]:hi[0]]=True
    return result


def donors_image(frame,past,anchor,corner,dim,excludes):
    lo=np.array(corner[:2],float)
    step=(np.array(corner[2:],float)-lo)/dim
    ratio=np.asarray(past[2:])/anchor[2:]
    origin=np.asarray(past[:2])+(lo-anchor[:2])*ratio
    dd=step*ratio
    warped=frame.transform((dim,dim),Image.Transform.AFFINE,
                (dd[0],0,origin[0],0,dd[1],origin[1]),resample=Image.Resampling.BILINEAR)
    axis=np.arange(dim)+.5
    xx=origin[0]+axis*dd[0]
    yy=origin[1]+axis*dd[1]
    limit=(xx[None,:]>=0)&(xx[None,:]<frame.width)&(yy[:,None]>=0)&(yy[:,None]<frame.height)
    safe=limit&~raster(excludes,origin,dd,dim)
    return np.asarray(warped),limit,safe


def fixed_views(now,ref,history,b,bs,occluders,excluded,target):
    size=ref.width
    base=np.asarray(ref)
    corner=crop_window(b,now.size)
    step=(np.asarray(corner[2:])-corner[:2])/size
    origin=np.asarray(corner[:2])
    projected=raster(occluders,origin,step,size)
    x,y,w,h=b
    bbox=np.array([[x,y,x+w,y+h]])
    local=raster(bbox,origin,step,size)
    capture=[donors_image(f,box,b,corner,size,mask) for f,box,mask in zip(history,bs,excluded,strict=True)]
    (a,valid_a,ok_a),(c,_,ok_c)=capture
    detail=(a.astype(np.int16)+c.astype(np.int16)+1)//2
    same=(abs(a.astype(np.int16)-c.astype(np.int16)).max(-1)<=24)
    selected=local&projected&same&ok_a&ok_c
    fill=np.where(selected[...,None],detail,base).astype(np.uint8)
    sham=base.copy()
    yi,xi=np.where(local)
    lo=(int(min(yi)),int(min(xi)))
    hi=(int(max(yi)),int(max(xi)))
    j,i=np.where(selected)
    sham[lo[0]+hi[0]-j,lo[1]+hi[1]-i]=detail[j,i]
    unseen=np.where(valid_a[...,None],a,base).astype(np.uint8)
    views={'CURRENT':ref,'HISTORY':Image.fromarray(unseen),'FILL':Image.fromarray(fill),'SHAM':Image.fromarray(sham)}
    return views,dict(eligible=int(projected.sum()),filled=int(selected.sum()),fraction=float(selected.mean()),
                      target_cover=float((selected&local).sum()/local.sum()))


def pilot_contract():
    p=np.full((80,80,3),[200,200,200],np.uint8)
    a=np.full_like(p,[60,100,100])
    i=Image.fromarray(p)
    j=Image.fromarray(a)
    b=np.array([20.,20.,40.,40.])
    cropped=i.crop(crop_window(b,i.size)).resize((80,80))
    frames,s=fixed_views(i,cropped,[j,j],b,[b,b],[[22,22,34,35]],[[],[]],'KITTI-V2')
    assert s['filled']>0 and s['eligible']==s['filled']
    assert frames['CURRENT'].tobytes()==cropped.tobytes()
    d=np.array(frames['FILL'])
    c=np.array(frames['SHAM'])
    assert np.count_nonzero(np.any(d!=np.asarray(cropped),axis=2))==np.count_nonzero(np.any(c!=np.asarray(cropped),axis=2))
    assert np.any(d!=c)
    blank,s=fixed_views(i,cropped,[i,j],b,[b,b],[[22,22,34,35]],[[],[]],'KITTI-V2')
    assert s['filled']==0 and blank['FILL'].tobytes()==cropped.tobytes()
    print('PASS paired donor agreement, same-area sham, and untouched current view',flush=True)


def pilot_units(units):
    groups=defaultdict(set)
    for key in units:
        d,v=key.split('/')
        t=gaze.PAIRS[d][1]
        groups[t].add(v)
    from hashlib import sha256
    def digest(v):
        return sha256(v.encode()).hexdigest()
    kit=groups['KITTI-V2']
    dance={'dancetrack0004',*sorted(groups['Dance']-{'dancetrack0004'},key=digest)[:2]}
    anchor='v_00HRwkvvjtQ_c001'
    sport={anchor}
    seen={anchor.rsplit('_c',1)[0]}
    for v in sorted(groups['SportsMOT'],key=digest):
        if v.rsplit('_c',1)[0] not in seen:
            sport.add(v)
            seen.add(v.rsplit('_c',1)[0])
        if len(sport)==4:
            break
    vs={'KITTI-V2':kit,'Dance':dance,'SportsMOT':sport}
    assert all(vs[k]<=groups[k] for k in vs)
    return [(k,s) for k,s in units.items() if k[3:] in vs[gaze.PAIRS[k[:2]][1]]]


def pilot_plan_item(item):
    guard=gaze.generation_guard()
    k,ref=item
    e,main,old,target,v,md,obs,raw,kind,roots,paid,fps,whole=inputs(ref)
    fovea=verify(main['audit']['source'])['schedule']
    _,terms,_,_=current.parent.text_bank(md,target)
    text=[q['query_text'] for q in md['episodes']]
    flags=[static_colour(q,tag) for q,tag in zip(text,terms,strict=True)]
    xy=np.asarray([s.split(',')[2:6] for s in md['videos'][v]['lines']],float)
    schedule=choices(obs,xy,kind,flags,paid,{int(t) for t in fovea})
    cut=obs[:,0]<=(obs[:,0].min()+obs[:,0].max())//2
    indices=np.flatnonzero(cut)
    early=choices(obs[cut],xy[cut],kind[cut],flags,{t:r for t,r in paid.items() if t<=obs[cut,0].max()},
                  {int(t) for t in fovea})
    for r in early:
        r['index']=int(indices[r['index']])
        for q in r['past']:
            q['index']=int(indices[q['index']])
    assert early==[r for r in schedule if r['t']<=obs[cut,0].max()] and not guard
    x=OUT/'pilot'/'plan'/k/'seal.json'
    write(x,dict(key=k,source=ref,plan=schedule,queries=sum(len(r['questions']) for r in schedule),GT_open_attempts=0))
    return k,pin(x)


def prepare_pilot():
    start=perf_counter()
    pilot_contract()
    f=gap.OUT/'before_GT.json'
    s=read(f)
    assert not s['GT_open_attempts']
    items=pilot_units(s['units'])
    with ProcessPoolExecutor(16) as pool:
        survey=dict(pool.map(pilot_plan_item,s['units'].items()))
    units={k:survey[k] for k,_ in items}
    assert len(units)==22 and len(survey)==148
    n={k:verify(v)['queries'] for k,v in units.items()}
    totals=defaultdict(Counter)
    for k,ptr in survey.items():
        a=verify(ptr)
        totals[k[:2]].update(videos=1,have_cases=int(bool(a['plan'])),queries=a['queries'],sites=len(a['plan']))
    write(OUT/'pilot'/'survey.json',dict(units=survey,coverage=totals,GT_open_attempts=0))
    write(OUT/'pilot'/'plan.json',dict(units=units,queries=n,sources=dict(map(pin,(f,OUT/'PROTOCOL.md',OUT/'pilot'/'survey.json'))),
                                      GT_open_attempts=0,wall=perf_counter()-start))
    print('SEALED CAUSAL OCCLUSION PLAN',n,'FULL SUPPORT',dict(totals),flush=True)


def run_case(entry,teacher,guard):
    from a800_face_complement_cardinality import share_prepare,native_rows
    trial=verify(entry)
    k=trial['key']
    f=OUT/'pilot'/'answers'/k/'seal.json'
    if f.exists():
        r=read(f)
        assert r['plan']==list(entry) and not r['GT_open_attempts']
        verify(r['data'])
        return pin(f)
    start=perf_counter()
    e,main,old,target,v,md,obs,_,_,_,_,_,_=inputs(trial['source'])
    pixels=current.parent.pixel_receipts(verify(old['evidence']),target)
    bank=md['videos'][v]
    queries=[q['query_text'] for q in md['episodes']]
    folder=Path(bank['image_root'])
    xy=np.asarray([s.split(',')[2:6] for s in bank['lines']],float)
    ext='.jpg' if target=='SportsMOT' else '.png'
    side=320 if target=='KITTI-V2' else 256
    visual=100 if side==320 else 64
    answers=[]
    cost=defaultdict(Counter)
    reference=[]
    backend=teacher.backend
    helper=backend.upstream['crop_with_margin']
    for pos,r in enumerate(trial['plan']):
        t=r['t']
        j=r['index']
        assert tuple(obs[j])==(t,r['k'])
        with Image.open(folder/f'{t:06d}{ext}') as im:
            now=im.convert('RGB')
        raw=helper(now,xy[j],.2,None,8)
        assert raw.size==tuple(np.subtract(crop_window(xy[j],now.size)[2:],crop_window(xy[j],now.size)[:2]))
        fresh=raw.resize((side,side)) if side==320 else raw.resize((side,side),Image.Resampling.LANCZOS)
        assert native.images_sha([fresh])==pixels[t]
        past=[]
        for d in r['past']:
            assert d['t']<t and 2<=t-d['t']<=8 and tuple(obs[d['index']])==(d['t'],r['k'])
            with Image.open(folder/f"{d['t']:06d}{ext}") as im:
                past.append(im.convert('RGB'))
        traces=[d['index'] for d in r['past']]
        views,support=fixed_views(now,fresh,past,xy[j],xy[traces],r['overlap'],[x['mat'] for x in r['past']],target)
        x0,y0,w,h=xy[j]
        xy0=f'{(x0+w/2)/now.width:.3f} {(y0+h/2)/now.height:.3f}'
        pr=teacher.prompts['official_single']
        prompts=[pr.format(coord=xy0,sentence=queries[q]) for q,p in r['questions']]
        labs=[backend.yes_id,backend.no_id]
        arms={}
        shift=pos%len(ARMS)
        for arm in ARMS[shift:]+ARMS[:shift]:
            begin=perf_counter()
            pre=share_prepare(backend,views[arm],prompts)
            torch.cuda.synchronize()
            prep=perf_counter()-begin
            begin=perf_counter()
            values,stat=native_rows(backend,[pre],labs)
            torch.cuda.synchronize()
            wall=perf_counter()-begin
            from scipy.special import softmax
            prob=softmax(values.astype(np.float64),axis=1)[:,0]
            assert stat['vision']==visual and len(prob)==len(prompts)
            cost[arm].update(stat)
            cost[arm].update(forward=wall,prepare=prep,panels=1,questions=len(prob),batches=1)
            arms[arm]=dict(probability=prob.tolist(),pixels=native.images_sha([views[arm]]))
            if pos==0 and arm in ('CURRENT','FILL'):
                t1=perf_counter()
                control=backend.forward([[views[arm]]]*len(prompts),prompts)
                ceiling=np.asarray([q['yes_probability_fp32'] for q in control])
                error=np.abs(ceiling-prob)
                reference.extend(error.tolist())
                cost[arm].update(audit_vis=sum(q['visual_tokens'] for q in control),
                                 audit_calls=len(control),audit_wall=perf_counter()-t1)
        backend.check_versions()
        answers.append(dict(t=t,k=r['k'],index=j,judge=r['questions'],before=r['past'],
                            support=support,arms=arms))
    assert not guard
    x=f.with_name('answers.json')
    write(x,answers)
    write(f,dict(key=k,plan=entry,data=pin(x),cost=cost,compare=reference,wall=perf_counter()-start,
                 peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(f)


def worker(dev):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    configure()
    path=OUT/'pilot'/'plan.json'
    p=read(path)
    alloc=read(OUT/'pilot'/'admission.json')
    assert alloc['plan']==sha(path)
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                  OUT/'pilot'/f'worker_{dev}.sqlite',pf_mode='FACE_V6')
    outputs={k:run_case(p['units'][k],teacher,guard) for k in alloc['jobs'][dev]}
    info=teacher.close()
    assert info['backend_unmodified'] and not info['cache_hits'] and info['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    assert not guard
    write(OUT/'pilot'/f'worker_{dev}.json',dict(units=outputs,model=info,GT_open_attempts=0))


def launch():
    root=OUT/'pilot'
    path=root/'plan.json'
    p=read(path)
    start=perf_counter()
    assert not p['GT_open_attempts'] and all(sha(Path(k))==v for k,v in p['sources'].items())
    cards=native.native.cold.snapshot()
    selected=[g for g,r in sorted(cards.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
              if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    todo={k:n for k,n in p['queries'].items() if n}
    selected=selected[:len(todo)]
    assert selected
    jobs={g:[] for g in selected}
    sizes=Counter()
    for k,n in sorted(todo.items(),key=lambda x:-x[1]):
        dev=min(selected,key=sizes.__getitem__)
        jobs[dev].append(k)
        sizes[dev]+=n
    write(root/'admission.json',dict(jobs=jobs,plan=sha(path),resources=cards))
    print('ADMITTED CAUSAL APPEARANCE A800',dict(sizes),flush=True)
    from concurrent.futures import ThreadPoolExecutor
    def run(g):
        with (root/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],stdout=log,stderr=subprocess.STDOUT,
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(selected)) as pool:
        list(pool.map(run,selected))
    workers=[pin(root/f'worker_{g}.json') for g in selected]
    answers={k:r for a in workers for k,r in verify(a)['units'].items()}
    assert set(answers)==set(todo)
    work=defaultdict(Counter)
    control=[]
    for r in answers.values():
        z=verify(r)
        assert not z['GT_open_attempts']
        control.extend(z['compare'])
        for a,c in z['cost'].items():
            work[a].update(c)
    assert len({x['vision'] for x in work.values()})==1
    assert {x['questions'] for x in work.values()}=={sum(todo.values())}
    write(root/'before_GT.json',dict(units=answers,workers=workers,cost=work,
            sources=dict(map(pin,(path,root/'admission.json',OUT/'PROTOCOL.md'))),
            wall=perf_counter()-start,stock_p99=float(np.quantile(control,.99)),GT_open_attempts=0))
    print('SEALED CAUSAL APPEARANCE EXPERIMENT',dict(work),flush=True)


def check_votes(ptr):
    from scripts.a800_face_proxy_risk import truth
    e=verify(ptr)
    assert not e['GT_open_attempts']
    d,v=e['key'].split('/')
    _,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    y=truth(md,target,v)
    st=defaultdict(Counter)
    diag=Counter()
    for r in verify(e['data']):
        idx=r['index']
        q=np.array([q for q,_ in r['judge']])
        gold=y[q,idx]
        diag.update(r['support'])
        diag.update(sites=1,changed=int(r['support']['filled']>0))
        base=np.asarray(r['arms']['CURRENT']['probability'])
        for a,k in r['arms'].items():
            p=np.asarray(k['probability'])
            new=p>=.5
            old=base>=.5
            confident=p>=.90
            st[a].update(n=len(q),positive=int(gold.sum()),Brier_sum=float(np.square(p-gold).sum()),
                         true_positive=int((new&gold).sum()),false_positive=int((new&~gold).sum()),
                         reject_error=int((old&~new&~gold).sum()),reject_true=int((old&~new&gold).sum()),
                         recover=int((~old&new&gold).sum()),introduce_error=int((~old&new&~gold).sum()),
                         high_conf_missed=int((gold&~confident).sum()),high_conf_false=int((confident&~gold).sum()))
    return e['key'],dict(st),diag


def evaluate_pilot():
    t=perf_counter()
    f=OUT/'pilot'/'before_GT.json'
    p=read(f)
    assert not p['GT_open_attempts'] and all(sha(Path(x))==h for x,h in p['sources'].items())
    with ProcessPoolExecutor(12) as pool:
        data=list(pool.map(check_votes,p['units'].values()))
    directions=defaultdict(lambda:defaultdict(Counter))
    support=defaultdict(Counter)
    for key,stats,x in data:
        d=key[:2]
        support[d].update(x)
        for a,c in stats.items():
            directions[d][a].update(c)
    def norm(r):
        return {a:dict(m,Brier=m['Brier_sum']/m['n']) for a,m in r.items()}
    out={k:norm(r) for k,r in directions.items()}
    passes={}
    for d in gaze.PAIRS:
        r=out.get(d)
        passes[d]=False if r is None else (r['FILL']['n']>=50 and
                min(r[a]['Brier'] for a in ('CURRENT','SHAM'))-r['FILL']['Brier']>=.015
                and r['FILL']['reject_error']>r['FILL']['reject_true'])
    gates={f'{a}/{b}':passes[a] and passes[b] for a,b in (('C1','C6'),('C2','C5'),('C3','C4'))}
    write(OUT/'PILOT.json',dict(metrics=out,by_video={k:norm(r) for k,r,_ in data},support=support,
                 survey=read(OUT/'pilot'/'survey.json')['coverage'],worker_count=len(p['workers']),
                 gates=gates,passed=any(gates.values()),per_direction=passes,cost=p['cost'],wall=p['wall'],
                 peak=max(verify(x)['peak'] for x in p['units'].values()),stock_p99=p['stock_p99'],
                 result=pin(f),eval_wall=perf_counter()-t))
    print('CAUSAL APPEARANCE',gates,{d:{a:(s['n'],s['Brier'],s['reject_error'],s['reject_true'])
          for a,s in r.items()} for d,r in out.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('freeze_audit','run_audit','plan','launch','worker','evaluate'))
    parser.add_argument('gpu',nargs='?')
    a=parser.parse_args()
    if a.phase=='worker':
        worker(a.gpu)
    else:
        dict(freeze_audit=freeze_audit,run_audit=run_audit,plan=prepare_pilot,launch=launch,
             evaluate=evaluate_pilot)[a.phase]()
