"""Causal contextual checks on new objects bought by same-frame visual sharing."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from scripts import a800_face_visual_dividend as dividend

MODULE = 'scripts.a800_face_dividend_neighbors'
OUT = Path('/dev/shm/face_dividend_neighbors_20261204')
PROTOCOL = OUT/'PROTOCOL.md'
PARENT = dividend.OUT
read,write,sha,pin,verify = dividend.read,dividend.write,dividend.sha,dividend.pin,dividend.verify
gaze,archive,run = dividend.gaze,dividend.archive,dividend.run
ARMS = ('CONTEXT','NEIGHBOR')
FIXED = ('SINGLE_FIXED','CONTEXT_FIXED','NEIGHBOR_FIXED')
REAL = ('SINGLE',*ARMS,'AGREEMENT',*FIXED)
ORACLES = ('IDEAL_ACCEPT','IDEAL_QUERY','IDEAL_FANOUT')
RED, CYAN = (249,44,44),(17,222,239)


def previous_boxes(t, target, history, delta):
    points=[(t,history[t,target])]
    for back in range(1,3*delta+1):
        value=history.get((t-back,target))
        if value is None:
            break
        if back%delta==0:
            points.append((t-back,value))
    return points[::-1]


def nearest(columns, boxes, types, obs, focal):
    allowed = columns[(columns!=focal)&(types[columns]==types[focal])]
    if not len(allowed):
        return None
    refs=boxes[allowed]
    a=boxes[focal]
    offsets=refs[:,:2]+refs[:,2:]/2-a[:2]-a[2:]/2
    scale=(np.linalg.norm(refs[:,2:],axis=1)+np.linalg.norm(a[2:]))/2
    at = np.lexsort((obs[allowed,1],np.linalg.norm(offsets,axis=1)/np.maximum(scale,1e-8)))
    return int(obs[allowed[at[0]],1])


def draw_boxes(canvas, image, tracks):
    display=ImageOps.contain(image,(320,128),Image.Resampling.BICUBIC)
    u,v=(320-display.width)//2,(128-display.height)//2
    canvas.paste(display,(u,v))
    draw=ImageDraw.Draw(canvas)
    def display_xy(x,y):
        return (int(np.clip(round(u+x*display.width/image.width),0,319)),
                int(np.clip(round(v+y*display.height/image.height),0,127)))
    for trail,color in tracks:
        points=[display_xy(x+w/2,y+h) for _,(x,y,w,h) in trail]
        if len(set(points))>1:
            draw.line(points,fill=color,width=2)
        x,y,w,h=trail[-1][1]
        draw.rectangle((*display_xy(x,y),*display_xy(x+w,y+h)),outline=color,width=2)
        x,y=points[-1]
        draw.ellipse((x-1,min(y,126)-1,x+1,min(y,126)+1),fill=color)


def panel(image, patch, primary, peer=None):
    canvas = Image.new('RGB',(320,320),(32,32,32))
    draw_boxes(canvas,image,[(primary,RED)] if peer is None else [(peer,CYAN),(primary,RED)])
    detail = ImageOps.contain(patch,(320,192),Image.Resampling.BICUBIC)
    canvas.paste(detail,((320-detail.width)//2,128+(192-detail.height)//2))
    return canvas


def prompt(text, peer):
    focus = ('Cyan marks a different nearby object. A nearby object can also match. '
             'Judge only the red object. ') if peer else ''
    return ('The upper view shows the current scene. A red box marks the target candidate. '
            'The bottom view is a close-up of the current red object. Colored lines only show '
            'earlier positions of their own objects. '+focus+
            f'Does the red object itself match this description: "{text}"? Answer Yes or No.')


def contract():
    obs=np.array([[1,17],[1,9],[1,4],[1,2]])
    boxes=np.array([[2,4,4,8],[0,4,4,8],[4,4,4,8],[2,4,4,8]],float)
    assert nearest(np.arange(4),boxes,np.array([0,0,0,1]),obs,0)==4
    assert nearest(np.arange(4),boxes,np.arange(4),obs,0) is None
    history={(t,17):boxes[0] for t in (1,2,4,5,6,7)}
    curr=previous_boxes(7,17,history,2)
    assert [t for t,_ in curr]==[5,7]
    image,patch=Image.new('RGB',(64,48),'black'),Image.new('RGB',(22,40),'yellow')
    sample=panel(image,patch,curr,curr)
    assert sample.size==(320,320)
    assert np.any(np.all(np.asarray(sample)==RED,axis=2))
    assert panel(image,patch,curr).crop((0,128,320,320)).tobytes()==sample.crop((0,128,320,320)).tobytes()
    dividend.contract()
    dividend.check_hold()


def prepare():
    guard=gaze.generation_guard()
    contract()
    upstream=PARENT/'evidence.json'
    z=read(upstream)
    ref=verify(z['plan'])
    assert not z['GT_open_attempts'] and len(z['units'])==len(ref['units'])==148
    sources={}
    total=Counter()
    for key,p in z['units'].items():
        x=verify(p)
        assert x['plan']==ref['units'][key] and not x['GT_open_attempts']
        frames=verify(x['data'])
        found = sum(len(u['answers']) for u in frames)
        assert found==x['cost'].get('new_questions',0)
        total.update(answers=found,frames=sum(bool(row['answers']) for row in frames),units=1)
        sources[key]=dict(answers=p,original_plan=x['plan'],length=len(frames),questions=found)
    formal=PARENT/'tracking'/'before_GT.json'
    baseline={verify(s)['key']:list(s) for s in read(formal)['units'].items()}
    assert len(baseline)==148 and total['answers']==15406 and not guard
    write(OUT/'plan.json',dict(units=sources,baseline=baseline,source=pin(upstream),source_predictions=pin(formal),
                              protocol=pin(PROTOCOL),totals=total,GT_open_attempts=0))
    print('SEALED MATCHED ADDRESSES',total,flush=True)


def root_args(teacher,requests):
    atoms={}
    for j,r in enumerate(requests):
        key,images,text,detail=teacher.prepare(r)
        assert key==r['key'] and detail['clip']['causal_frames']==r['causal_frames']
        k=dividend.images_sha(images)
        if k not in atoms:
            atoms[k]=dict(images=images,prompts=[],positions=[])
        atoms[k]['prompts'].append(text)
        atoms[k]['positions'].append(j)
    roots=[dividend.branch_data(teacher.backend,x['images'],x['prompts']) for x in atoms.values()]
    order=[j for x in atoms.values() for j in x['positions']]
    native=sum(g[3]*len(x['positions']) for g,x in zip(roots,atoms.values(),strict=True))
    return roots,order,native,len(atoms)


def physical_teacher():
    from scripts.a800_face_causal_pareto_kd import configure

    configure()
    dividend.packed.FP32_HEAD=True
    return dividend.native.IncrementalTeacher(dividend.native.cold.kd.ROOT,[],OUT/f'{os.getpid()}.sqlite',pf_mode='FACE_V6')


def one(key, plan, teacher, guard):
    old, old_plan=verify(plan['answers']),verify(plan['original_plan'])
    dirname=OUT/'answers'/key
    seal=dirname/'sealed.json'
    if seal.exists():
        stored=read(seal)
        assert stored['upstream']==plan['answers'] and not stored['GT_open_attempts']
        verify(stored['data'])
        return pin(seal)
    d,v=key.split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    video=md['videos'][v]
    obs=np.asarray(video['observations'])
    boxes=np.asarray([x.split(',')[2:6] for x in video['lines']],float)
    ty=dividend.clock.KINDS.typed_candidates(video)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    frames=gaze.by_frame(obs)
    delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target]
    extension='.jpg' if target=='SportsMOT' else '.png'
    history=[]
    seen={}
    spec=dict(target=target,video_id=v,image_root=video['image_root'],observations=history,image_offset=0,
              extension=extension,delta=delta)
    prior=verify(old['data'])
    fixed={a['frame']:a for a in prior if a['answers']}
    original=dividend.screen(verify(old_plan['book'])) if fixed else {}
    last=max(fixed,default=-1)
    rows=[]
    costs=Counter()
    start=perf_counter()
    backend=teacher.backend
    for t,cols in frames.items():
        if t>last:
            break
        local={int(obs[j,1]):int(j) for j in cols}
        for k,j in local.items():
            seen[t,k]=boxes[j]
            history.append(dict(frame_id=t,track_id=k,bbox_xywh=boxes[j].tolist()))
        if t not in fixed:
            continue
        p=fixed[t]
        before=perf_counter()
        teacher.set_videos([spec])
        rr=original[t]
        roots,order,native,group_count=root_args(teacher,rr)
        assert native==p['native_visual'] and group_count==p['unique_groups'] and len(rr)==p['raw_groups']
        original_p=[rr[j]['probability'] for j in order]
        with Image.open(Path(video['image_root'])/f'{t:06d}{extension}') as image_h:
            image=image_h.convert('RGB')
        goals=defaultdict(list)
        for q,k,_ in p['answers']:
            goals[k].append(q)
        panels=[]
        for k,qs in goals.items():
            focal=local[k]
            patch=backend.upstream['crop_with_margin'](image,tuple(boxes[focal]),.20,None,8)
            assert patch is not None
            peer=nearest(cols,boxes,ty,obs,focal)
            primary=previous_boxes(t,k,seen,delta)
            other=previous_boxes(t,peer,seen,delta) if peer is not None else None
            panels.append(dict(track=k,query=qs,primary=primary,other=other,patch=patch,peer=peer))
        torch.cuda.synchronize()
        common=perf_counter()-before
        ledger={}
        order_arms=ARMS if len(rows)%2==0 else ARMS[::-1]
        for arm in order_arms:
            begin=perf_counter()
            use_near=arm=='NEIGHBOR'
            groups, addresses = [],[]
            for a in panels:
                other=a['other'] if use_near else None
                canvas=panel(image,a['patch'],a['primary'],other)
                qs=a['query']
                prompts=[prompt(md['episodes'][q]['query_text'],other is not None) for q in qs]
                group=dividend.branch_data(backend,[canvas],prompts)
                assert group[3]==100
                groups.append(group)
                addresses.extend((q,a['track']) for q in qs)
            assert addresses==[(q,k) for q,k,_ in p['answers']]
            torch.cuda.synchronize()
            prep=perf_counter()-begin
            begin=perf_counter()
            scores,price=dividend.forward(backend,[*roots,*groups])
            torch.cuda.synchronize()
            seconds=perf_counter()-begin
            assert price['visual']==p['visual']
            errors=[abs(x-y) for x,y in zip(scores[:len(rr)],original_p,strict=True)]
            probs=[float(x) for x in scores[len(rr):]]
            assert len(probs)==len(addresses) and np.isfinite(probs).all()
            ledger[arm]=dict(p=probs,seconds=seconds,prepare=prep,err=errors,**price)
            for k,val in dict(forwards=1,visual=price['visual'],language=price['language'],prepare=prep,seconds=seconds).items():
                costs[arm+'_'+k]+=val
        backend.check_versions()
        peers=[dict(track=a['track'],other=a['peer'],own_frames=[t for t,_ in a['primary']],
                    peer_frames=[] if a['other'] is None else [t for t,_ in a['other']]) for a in panels]
        assert all((a['own_frames'][-1]==t and max(a['peer_frames'],default=t)==t) for a in peers)
        costs.update(frames=1,new_objects=len(panels),actual_neighbors=sum(a['other'] is not None for a in panels),
                     questions=len(p['answers']),common=common)
        rows.append(dict(frame=t,addresses=addresses,tape=p['answers'],peers=peers,modes=ledger,
                         roots=len(rr),raw_price=native,visual=p['visual']))
    assert not guard and sum(len(r['addresses']) for r in rows)==plan['questions']
    record=dirname/'rows.json'
    write(record,rows)
    write(seal,dict(key=key,upstream=plan['answers'],data=pin(record),cost=dict(costs),
                    seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(seal)


def worker(gpu):
    guard=gaze.generation_guard()
    z=read(OUT/'plan.json')
    cards=read(OUT/'admission.json')
    keys=cards['assignments'][gpu]
    assert cards['plan']==sha(OUT/'plan.json') and keys
    start=perf_counter()
    teacher=physical_teacher()
    units={key:one(key,z['units'][key],teacher,guard) for key in keys}
    statement=teacher.close()
    assert statement['teacher_weight_sha256']==dividend.EXPECTED_WEIGHT_SHA and statement['backend_unmodified']
    assert not statement['cache_hits'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=units,wall=perf_counter()-start,teacher=statement,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    src=OUT/'plan.json'
    z=read(src)
    assert z['protocol']==list(pin(PROTOCOL)) and not z['GT_open_attempts']
    audit=dividend.native.cold.snapshot()
    gpus=[g for g,r in sorted(audit.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
          if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert gpus
    loads=Counter()
    assignments={g:[] for g in gpus}
    for k in sorted(z['units'],key=lambda key:-z['units'][key]['length']):
        g=min(gpus,key=lambda g:loads[g])
        assignments[g].append(k)
        loads[g]+=max(1,z['units'][k]['length'])
    assignments={g:seq for g,seq in assignments.items() if seq}
    write(OUT/'admission.json',dict(plan=sha(src),snapshot=audit,assignments=assignments))
    print('A800 SHARDS',loads,flush=True)
    def execute(g):
        with (OUT/f'gpu_{g}.log').open('a') as f:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',g],check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT)
    start=perf_counter()
    with ThreadPoolExecutor(len(assignments)) as pool:
        list(pool.map(execute,assignments))
    units={}
    totals=Counter()
    errors=defaultdict(list)
    workers={g:pin(OUT/f'worker_{g}.json') for g in assignments}
    for p in workers.values():
        x=verify(p)
        assert not x['GT_open_attempts']
        units.update(x['units'])
        for a in x['units'].values():
            v=verify(a)
            totals.update(v['cost'])
            for frame in verify(v['data']):
                for arm in ARMS:
                    errors[arm].extend(frame['modes'][arm]['err'])
    assert len(units)==148 and totals['questions']==15406 and not guard
    assert totals['CONTEXT_visual']==totals['NEIGHBOR_visual'] and totals['CONTEXT_forwards']==totals['NEIGHBOR_forwards']
    agreement={k:dict(n=len(x),p99=float(np.quantile(x,.99)),maximum=max(x)) for k,x in errors.items()}
    write(OUT/'evidence.json',dict(workers=workers,units=units,plan=pin(src),parity=agreement,
                                  passed=all(x['p99']<=.075 for x in agreement.values()),
                                  costs=totals,elapsed=perf_counter()-start,GT_open_attempts=0))
    print('FRESH PAIRED ANSWERS SEALED',dict(totals),agreement,flush=True)


def series(rows, arm):
    out=[]
    for r in rows:
        pairs=r['addresses']
        if arm=='SINGLE':
            values=[p for q,k,p in r['tape']]
        elif arm=='AGREEMENT':
            values=[min(p,a) for (_,_,p),a in zip(r['tape'],r['modes']['NEIGHBOR']['p'],strict=True)]
        else:
            values=r['modes'][arm]['p']
        out.append(dict(frame=r['frame'],answers=[(q,k,p) for (q,k),p in zip(pairs,values,strict=True)]))
    return out


def probabilities(obs, shape, evidence, fps):
    """Track probabilities at an emitted frame use past responses of that track only."""
    by_track=defaultdict(list)
    for record in evidence:
        for q,k,p in record['answers']:
            by_track[k].append((q,record['frame'],p))
    held=np.zeros(shape,np.float32)
    for track,answers in by_track.items():
        indices=np.flatnonzero(obs[:,1]==track)
        indices=indices[np.argsort(obs[indices,0],kind='stable')]
        times=obs[indices,0]
        by_query=defaultdict(list)
        for q,t,p in answers:
            by_query[q].append((t,p))
        runs=np.split(np.arange(len(indices)),np.flatnonzero(np.diff(times)!=1)+1)
        run_end=np.repeat([part[-1]+1 for part in runs],[len(part) for part in runs])
        for q,rows in by_query.items():
            asked=np.asarray([t for t,p in rows])
            pos=np.searchsorted(times,asked)
            assert np.array_equal(times[pos],asked) and (np.diff(asked)>0).all()
            end=np.minimum.reduce([run_end[pos],np.r_[pos[1:],len(times)],np.searchsorted(times,asked+10*fps)])
            for a,b,(_,p) in zip(pos,end,rows,strict=True):
                if p>=.90:
                    held[q,indices[a:b]]=p
    return held


def fixed_count(obs, base, proxy, locked, strength):
    result=base.copy()
    for columns in gaze.by_frame(obs).values():
        qs=np.flatnonzero((strength[:,columns]>0).any(axis=1))
        for q in qs:
            opened=columns[~base[q,columns]&(strength[q,columns]>0)]
            replaceable=columns[base[q,columns]&~locked[q,columns]]
            n=min(len(opened),len(replaceable))
            if not n:
                continue
            before=np.lexsort((obs[replaceable,1],proxy[q,replaceable]))
            after=np.lexsort((obs[opened,1],-proxy[q,opened],-strength[q,opened]))
            result[q,replaceable[before[:n]]]=False
            result[q,opened[after[:n]]]=True
            assert result[q,columns].sum()==base[q,columns].sum()
    return result


def base_inputs(key, entry):
    d,v=key.split('/')
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    ref=verify(entry)
    assert ref['key']==key and not ref['GT_open_attempts']
    old=ref['tasks']['BASE']
    base=run.official.fair.source_mask(old,ref['pins']['BASE'],md)
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=ref['pins']['BASE'])
    return d,v,model,target,md,obs,ref,old,base,card


def seal_real(job):
    key,entry,proof,baseline=job
    guard=gaze.generation_guard()
    r=verify(proof)
    assert not r['GT_open_attempts'] and r['upstream']==entry['answers']
    old_plan=verify(entry['original_plan'])
    d,v,model,target,md,obs,ref,old,base,card=base_inputs(key,baseline)
    bank=gaze.margin_bank(target,model)
    episodes=[e for e in gaze.metadata(target)['episodes'] if e['video_id']==v]
    assert [e['expression_id'] for e in episodes]==[e['expression_id'] for e in md['episodes']]
    proxy=np.stack([bank[e['start']:e['stop']] for e in episodes])
    assert proxy.shape==base.shape
    fps=archive.FPS[target]
    rows=verify(r['data'])
    ids={e['expression_id']:q for q,e in enumerate(episodes)}
    by_t=defaultdict(dict)
    for row in verify(old_plan['book']):
        frame,q,k=row['frame_id'],ids[row['query_id']],row['track_id']
        prev=by_t[frame].get((q,k),0)
        by_t[frame][q,k]=max(prev,row['probability'])
    paid=[dict(frame=t,answers=[(q,k,p) for (q,k),p in a.items()]) for t,a in sorted(by_t.items())]
    locked=dividend.extend_single_track(obs,np.zeros_like(base),paid,fps)
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    keep=obs[:,0]<=cut
    tasks={'BASE':old}
    folder=OUT/'tracking'/key
    audit={}
    for method in ('SINGLE',*ARMS,'AGREEMENT'):
        tape=series(rows,method)
        strength=probabilities(obs,base.shape,tape,fps)
        prefix=probabilities(obs[keep],base[:,keep].shape,[x for x in tape if x['frame']<=cut],fps)
        np.testing.assert_array_equal(strength[:,keep],prefix)
        mask=base|(strength>0)
        if method=='SINGLE':
            ref_single=ref['tasks']['FORMAL_MANY']
            a=run.official.fair.source_mask(ref_single,ref['pins']['FORMAL_MANY'],md)
            np.testing.assert_array_equal(mask,a)
            tasks[method]=ref_single
        else:
            tasks[method]=(run.official.compact.save_mask(folder/method,md,mask.ravel(),card,method,old)
                           if not np.array_equal(mask,base) else old)
        audit[method]={'added':int((mask&~base).sum())}
        if method=='AGREEMENT':
            continue
        tag=method+'_FIXED'
        mask=fixed_count(obs,base,proxy,locked,strength)
        short=fixed_count(obs[keep],base[:,keep],proxy[:,keep],locked[:,keep],prefix)
        np.testing.assert_array_equal(mask[:,keep],short)
        assert mask.sum()==base.sum()
        tasks[tag]=(run.official.compact.save_mask(folder/tag,md,mask.ravel(),card,tag,old)
                    if not np.array_equal(mask,base) else old)
        audit[tag]={'changed':int((mask!=base).sum())}
    assert not guard
    return run.official.seal(folder,dict(key=key,tasks=tasks,audit=dict(arms=audit,cost=r['cost'],prefix=True),
                                      evidence=proof))


def generate():
    start=perf_counter()
    guard=gaze.generation_guard()
    plan,evidence=OUT/'plan.json',OUT/'evidence.json'
    z,e=read(plan),read(evidence)
    assert len(z['units'])==len(e['units'])==148 and e['plan']==list(pin(plan)) and not e['GT_open_attempts']
    with ProcessPoolExecutor(18) as pool:
        seal=dict(pool.map(seal_real,((k,p,e['units'][k],z['baseline'][k]) for k,p in z['units'].items())))
    assert len(seal)==148 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=seal,sources=dict(map(pin,(plan,evidence,PROTOCOL))),
          seconds=perf_counter()-start,totals=dict(videos=148,queries=3506),
          GT_open_attempts=0))
    print('REAL TRACKING MASKS SEALED',perf_counter()-start,flush=True)


def oracle_unit(item):
    from scripts.a800_face_proxy_risk import truth

    key,parent,proof=item
    r=verify(proof)
    d,v,model,target,md,obs,ref,old,base,card=base_inputs(key,parent)
    record=verify(r['data'])
    fps=archive.FPS[target]
    y=truth(md,target,v)
    # The addresses of every support are frozen. Truth is only used for the responses below.
    identical=series(record,'SINGLE')
    factual=dividend.extend_single_track(obs,np.zeros_like(base),identical,fps)
    query=[dict(frame=a['frame'],answers=[(q,k,1.) for q,k,_ in a['answers']]) for a in identical]
    physical=[dict(frame=a['frame'],answers=[(0,k,1.) for k in sorted({k for _,k,_ in a['answers']})]) for a in identical]
    asked=dividend.extend_single_track(obs,np.zeros_like(base),query,fps)
    fan=dividend.extend_single_track(obs,np.zeros_like(base[:1]),physical,fps)
    assert not (factual&~asked).any() and not (asked&~fan).any()
    supports=(factual,asked,fan)
    tasks={}
    directory=OUT/'oracle'/key
    for name,scope in zip(ORACLES,supports,strict=True):
        value=base|(y&scope)
        if np.array_equal(value,base):
            tasks[name]=old
            continue
        root=directory/name
        write_receipt=gaze.seal_mask(root,md,value.ravel(),target=target,model=model,method=name,
                                     status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(md['episodes']),
                                     extra=dict(offline_oracle_uses_GT=True,source_seal_sha256=parent[1]))
        assert write_receipt['offline_oracle_uses_GT']
        tasks[name]=dict(folder=str(root),pair=d,video=v,method=name)
    missed=y&~base
    coverage=dict(all_missed=int(missed.sum()),recovered={a:int((missed&m).sum()) for a,m in zip(ORACLES,supports)})
    loc={(int(f),int(k)):j for j,(f,k) in enumerate(obs)}
    observations=defaultdict(list)
    for row in record:
        t=row['frame']
        choose=[(q,loc[t,k]) for q,k in row['addresses']]
        labels=[int(y[q,j]) for q,j in choose]
        for a in ('SINGLE',*ARMS,'AGREEMENT'):
            sample=series([row],a)[0]['answers']
            observations[a].extend([[p,label] for (_,_,p),label in zip(sample,labels,strict=True)])
    p=directory/'sealed.json'
    write(p,dict(tasks=dict(BASE=old,**tasks),coverage=coverage,observations=observations,
                 seals={m:pin(run.official.stamp_for(t)) for m,t in tasks.items()},
                 offline_oracle_uses_GT=True,key=key))
    return key,pin(p)


def realize_oracles():
    f=OUT/'tracking'/'before_GT.json'
    master=read(f)
    assert len(master['units'])==148 and not master['GT_open_attempts']
    plan=read(OUT/'plan.json')
    with ProcessPoolExecutor(16) as pool:
        jobs=[]
        for p,h in master['units'].items():
            r=verify((p,h))
            assert not r['GT_open_attempts']
            k=r['key']
            jobs.append((k,plan['baseline'][k],r['evidence']))
        all_units=dict(pool.map(oracle_unit,jobs))
    assert len(all_units)==148
    write(OUT/'oracle_seal.json',dict(units=all_units,primary=pin(f),offline_oracle_uses_GT=True))
    print('ALL OFFLINE ORACLE MASKS SEALED',len(all_units),flush=True)


def uncached_oracle(task):
    import contextlib
    from flex_uda.a100.evaluation_reuse import dataset_for,metrics,write_results
    from scripts.active_eval import official_stats
    from scripts.pf_diag_common import official_metrics
    from trackeval.eval import eval_sequence

    path=Path(task['folder'])
    f=path/'predictions_seal.json'
    seal=read(f)
    assert seal['offline_oracle_uses_GT'] and seal['status']=='SEALED_ORACLE_AFTER_GT'
    assert seal['GT_open_attempts']==len(seal['episodes'])
    assert all(sha(Path(e['prediction_path']))==e['prediction_sha256'] for e in seal['episodes'])
    c=path/'official_completion.json'
    csv=path/'results/pedestrian_detailed.csv'
    if c.exists():
        done=read(c)
        assert done['offline_oracle_uses_GT'] and done['prediction_seal_sha256']==sha(f)
        assert done['detailed_sha256']==sha(csv)
        return str(path)
    tools=metrics()
    names=[m.get_name() for m in tools]
    tracker=str(path/'results')
    with (path/'trackeval.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        dataset,seqs=dataset_for(path,task['pair'],seal)
        rows={s:eval_sequence(s,dataset,tracker,['pedestrian'],tools,names) for s in seqs}
        write_results(path,rows,tools)
    m=official_metrics(path/'results')
    assert int(m['Dets'])==seal['prediction_rows']
    write(c,dict(status='PASS',offline_oracle_uses_GT=True,exact_episode_reuse=0,
                pair=task['pair'],metrics=m,HOTA_unrounded=official_stats(path)['HOTA_unrounded'],
                prediction_seal_sha256=sha(f),detailed_sha256=sha(csv)))
    return str(path)


def oracle_evaluate():
    from scripts.a800_face_deferred_gaze import result
    from scripts.diag_pf_query_information import average_precision,auroc
    from tempfile import TemporaryDirectory

    f=OUT/'oracle_seal.json'
    source=read(f)
    assert source['offline_oracle_uses_GT'] and sha(Path(source['primary'][0]))==source['primary'][1]
    units={k:verify(p) for k,p in source['units'].items()}
    unique={}
    for u in units.values():
        assert u['offline_oracle_uses_GT']
        for a,p in u['seals'].items():
            assert sha(Path(p[0]))==p[1]
            v=u['tasks'][a]
            if v['method']==a:
                unique[v['folder']]=v
    with ProcessPoolExecutor(24) as pool:
        done=list(pool.map(uncached_oracle,unique.values()))
    with TemporaryDirectory(prefix='face-dividend-oracle-',dir='/dev/shm') as tmp:
        existing={}
        for u in units.values():
            for t in u['tasks'].values():
                path=Path(t['folder'])
                if path in existing:
                    continue
                stamp=run.official.stamp_for(t)
                if stamp.name=='packed.json':
                    candidate=run.official.compact.rehydrate(t,Path(tmp)/sha(stamp)[:16])
                    assert run.official.context.balance.restore_official(t,candidate)
                    existing[path]=candidate
                else:
                    existing[path]=t
        scores={}
        for d in gaze.PAIRS:
            rows=[r for k,r in units.items() if k.startswith(d+'/')]
            metrics={}
            for a in ('BASE',*ORACLES):
                m,_,e=result([existing[Path(u['tasks'][a]['folder'])] for u in rows])
                assert e==0.
                metrics[a]=m
            cover=dict(missed=sum(r['coverage']['all_missed'] for r in rows),
                       recovered={a:sum(r['coverage']['recovered'][a] for r in rows) for a in ORACLES})
            reli={}
            for a in ('SINGLE',*ARMS,'AGREEMENT'):
                x=np.concatenate([np.asarray(r['observations'].get(a,[])).reshape(-1,2) for r in rows])
                p,y=x.T
                hit=p>=.90
                reli[a]=dict(n=len(p),positives=int(y.sum()),ppv=float(y[hit].mean()) if hit.any() else None,
                             accepted=int(hit.sum()),brier=float(np.mean((p-y)**2)),
                             auroc=auroc(p,y),ap=average_precision(p,y))
            scores[d]=dict(metrics=metrics,coverage=cover,address_reliability=reli)
    writes={p:sha(Path(p)/'official_completion.json') for p in done}
    write(OUT/'ORACLE.json',dict(source=pin(f),directions=scores,official_receipts=writes,
                                offline_oracle_uses_GT=True))
    print('OFFLINE REFERENCE FINISHED',len(done),flush=True)


def count_empty(task):
    import csv
    import gzip

    folder=Path(task['folder'])
    compressed=folder/'official_detailed.csv.gz'
    if compressed.exists():
        z=read(folder/'official_metrics.json')
        assert sha(compressed)==z['compressed_sha']
        f=gzip.open(compressed,'rt')
    else:
        p=folder/'results'/'pedestrian_detailed.csv'
        o=read(folder/'official_completion.json')
        assert sha(p)==o['detailed_sha256']
        f=p.open()
    with f:
        rows=[r for r in csv.DictReader(f) if '+' in r['seq']]
    n=0
    fp=0
    for r in rows:
        if float(r['GT_Dets'])==0:
            n+=1
            assert float(r['Dets'])==float(r['CLR_FP'])
            fp+=int(float(r['Dets']))
    return n,fp


def empty_unit(item):
    r=verify(item)
    assert not r['GT_open_attempts']
    out={}
    cached={}
    for a,t in r['tasks'].items():
        p=t['folder']
        if p not in cached:
            cached[p]=count_empty(t)
        n,fp=cached[p]
        out[a]={'episodes':n,'rows':fp}
    assert len({x['episodes'] for x in out.values()})==1
    return r['key'].split('/')[0],out


def evaluate():
    tracker=OUT/'tracking'
    order=[verify(x)['key'] for x in read(dividend.formal.previous.OUT/'before_GT.json')['units'].items()]
    pairs=[(a,'BASE') for a in REAL]+[(a,'SINGLE') for a in ARMS]+[('NEIGHBOR','CONTEXT'),
         ('CONTEXT_FIXED','SINGLE_FIXED'),('NEIGHBOR_FIXED','SINGLE_FIXED')]
    official=run.official.evaluate(tracker,methods=REAL,expected_units=148,comparisons=pairs,unit_order=order,
                                   aggregate_existing=(tracker/'official_receipts.json').exists())
    main=official['metrics']['native']
    macro={a:float(np.mean([unit[a]['HOTA'] for unit in main.values()])) for a in ('BASE',*REAL)}
    old=read(PARENT/'RESULT.json')
    np.testing.assert_allclose([macro['BASE'],macro['SINGLE']],[old['macro']['BASE'],old['macro']['FORMAL_MANY']],
                               atol=1e-10,rtol=0)
    e=read(OUT/'evidence.json')
    delta={a:dict(gain=macro[a]-macro['BASE'],win=sum(r[a]['HOTA']>r['BASE']['HOTA'] for r in main.values()))
           for a in ARMS}
    for row in delta.values():
        row['passed']=e['passed'] and row['gain']>=.25 and row['win']==6
    tasks=read(tracker/'before_GT.json')['units']
    with ProcessPoolExecutor(16) as pool:
        ecount=list(pool.map(empty_unit,tasks.items()))
    empty=defaultdict(Counter)
    for d,rows in ecount:
        for a,r in rows.items():
            for k,v in r.items():
                empty[d][a+'_'+k]+=v
    write(OUT/'RESULT.json',dict(macro=macro,selection=delta,empty=empty,score=official,evidence=pin(OUT/'evidence.json')))
    print('SIX DIRECTIONS EVALUATED',macro,delta,flush=True)


def audit_unit(info):
    key, pins, parent_plan = info
    guard=gaze.generation_guard()
    d,v=key.split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    fps=archive.FPS[target]
    ids={e['expression_id']:q for q,e in enumerate(md['episodes'])}
    obs=md['videos'][v]['observations']
    seen={(t,k) for t,k in obs}
    seal=verify(pins)
    book=verify(verify(parent_plan)['book'])
    rows=verify(seal['data'])
    timeline=defaultdict(dict)
    for a in book:
        addr=(ids[a['query_id']],a['track_id'])
        t=a['frame_id']
        timeline[t].setdefault('root',defaultdict(list))[addr].append(a['probability'])
    for a in rows:
        timeline[a['frame']]['new']=a

    learned=np.zeros(2)
    per_track=defaultdict(lambda:np.zeros(2))
    pending={}
    quality=Counter()
    for t,event in sorted(timeline.items()):
        # Treat a given timestamp as one batch. The next candidate predictions use
        # only statistics whose confirming root was observed strictly earlier.
        learned_this_frame=[]
        for addr,refs in event.get('root',{}).items():
            if addr not in pending:
                continue
            old,context,near,forecast=pending.pop(addr)
            q,k=addr
            if not 0<t-old<10*fps or not all((f,k) in seen for f in range(old,t+1)):
                continue
            answer=float(np.mean(refs))
            contrast=near-context
            learned_this_frame.append((k,np.array([contrast*(answer-context),contrast**2])))
            quality.update(targets=1,contexts=(context-answer)**2,neighbors=(near-answer)**2,
                           half=((context+near)/2-answer)**2,recursive=(forecast-answer)**2)
        panel=event.get('new')
        if panel:
            for (q,k),context,near in zip(panel['addresses'],panel['modes']['CONTEXT']['p'],
                                         panel['modes']['NEIGHBOR']['p'],strict=True):
                credit=learned-per_track[k]
                weight=np.clip((.5+credit[0])/(1.+credit[1]),0.,1.)
                pending[q,k]=(t,context,near,float(context+(near-context)*weight))
        for k,value in learned_this_frame:
            learned+=value
            per_track[k]+=value
    assert not guard
    return key,dict(quality=quality,GT_open_attempts=0)


def audit_observer():
    start=perf_counter()
    plan=read(OUT/'plan.json')
    source=OUT/'evidence.json'
    e=read(source)
    assert not e['GT_open_attempts'] and e['plan']==list(pin(OUT/'plan.json'))
    jobs=[(k,p,plan['units'][k]['original_plan']) for k,p in e['units'].items()]
    with ProcessPoolExecutor(12) as pool:
        audit=dict(pool.map(audit_unit,jobs))
    totals=defaultdict(Counter)
    for k,row in audit.items():
        totals[k.split('/')[0]].update(row['quality'])
    assert len(audit)==148 and not any(x['GT_open_attempts'] for x in audit.values())
    out=dict(teacher_future_heldout=dict(totals),units=audit,input=pin(source),seconds=perf_counter()-start,
             thresholds_unchanged=True)
    write(OUT/'observer.json',out)
    print('INDEPENDENT PAST-TO-LATER TEACHER FORECAST',dict(totals),flush=True)


if __name__=='__main__':
    app=ArgumentParser()
    app.add_argument('stage')
    app.add_argument('gpu',nargs='?')
    args=app.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
