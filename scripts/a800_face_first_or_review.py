"""New paired frozen-teacher evidence over the sealed six-direction parent."""
from argparse import ArgumentParser
from bisect import bisect_right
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

from flex_uda.active.presence_review_budget import ROLES, MODES, actions, apply
from flex_uda.a100.runtime import ROOT, relocate
from scripts import a800_face_paired_live as live
from scripts.a800_face_pair_rank_graph import CLOCK, PAIRS, PUBLIC, by_frame, load_unit, native_scores, official_part, hota
from scripts.a800_face_chromatic import FPS

bank = live.bank
NAME = 'face_first_or_review_20261202'
OUT = CLOCK.parent / NAME
ALL = ('PARENT', *MODES)


def choose(f, obs, ix, base, p, past, queried, last_positive, age, ttl, role):
    ordered = ix[np.argsort(obs[ix, 1], kind='stable')]
    ids = obs[ordered,1]
    selected = base[:,ordered]
    prob = p[:,ordered]
    full = selected.any(1)
    legal = np.broadcast_to(full[:,None] if role=='REVIEW' else ~full[:,None], prob.shape).copy()
    for j, tr in enumerate(ids):
        for q in past.get(tr, ()):
            legal[q,j] = False
        for q in queried.get(tr, ()):
            legal[q,j] = False
    value = np.where(selected, 1.-prob, prob)
    if role=='FIRST':
        elapsed = f-last_positive[:,0]
        evidence = np.where(elapsed<=ttl, last_positive[:,1], .5)
        value *= (.5+.5*evidence)[:,None]
    duration = np.asarray([min(1.,(age[int(tr)]/ttl)) for tr in ids])
    risk = np.where(legal, value*(.5+.5*duration)[None,:], -1.)
    q,j = np.unravel_index(risk.argmax(),risk.shape)
    if not legal[q,j]:
        return None
    return dict(q=int(q),track=int(ids[j]),selected=bool(selected[q,j]),value=float(risk[q,j]),
                source_probability=float(prob[q,j]),current_count=int(selected[q].sum()))


def schedule(obs, base, p, events, fps, nominal_frames, budget):
    """Release one slot per nominal video segment, requiring both actions."""
    ttl = round(2.4*fps)
    occupied = defaultdict(set)
    recent = np.column_stack((np.full(len(base),-np.inf),np.full(len(base),.5)))
    acquisitions={key:defaultdict(set) for key in ROLES}
    out=[]
    frame_vis = {}
    last, previous_segment = None, -1
    for f,ix in by_frame(obs).items():
        prior = frame_vis if last is not None and f==last+1 else {}
        frame_vis = {int(obs[k,1]):prior.get(int(obs[k,1]),0)+1 for k in ix}
        last=f
        for q,tr,y in events.get(f,()):
            occupied[tr].add(q)
            if y >= .5:
                recent[q] = f,y
        segment = min(budget-1,(max(1,f)-1)*budget//nominal_frames)
        if segment <= previous_segment:
            continue
        values={r:choose(f,obs,ix,base,p,occupied,acquisitions[r],recent,frame_vis,ttl,r) for r in ROLES}
        if any(z is None for z in values.values()):
            continue
        previous_segment=segment
        for r,z in values.items():
            acquisitions[r][z['track']].add(z['q'])
        out.append(dict(frame=f,segment=int(segment),offers=values))
    return out


def contract():
    obs=np.array([(f,tr) for f,other in [(1,12),(2,12),(3,13),(4,13),(6,14),(7,14)] for tr in (7,other)])
    base=np.zeros((2,len(obs)),bool)
    base[1,1::2]=True
    p=np.tile([.7,.2],(2,len(obs)//2))
    hist={1:[(0,12,.7)]}
    plan=schedule(obs,base,p,hist,5,8,4)
    assert [z['frame'] for z in plan]==[1,3,6]
    assert plan[0]['offers']['FIRST']['track']==7
    assert schedule(obs[:6],base[:,:6],p[:,:6],hist,5,8,4)==plan[:2]
    row=dict(plan[0],answers={r:dict(yes_probability_fp32=.95 if r=='FIRST' else .1) for r in ROLES})
    p1=actions([row],'FIRST'); p2=actions([row],'REVIEW')
    assert p1[0]['edit'] and p1[0]['before']==.5
    x,_,_ = apply(base,obs,by_frame(obs),{(0,7):3},p1,9)
    assert x[0,slice(0,6,2)].tolist()==[True,True,False] and not x[0,8]
    x,_,_ = apply(base,obs,by_frame(obs),{},p2,9)
    assert not x[1,1] and x[1,9]
    safe=dict(row,offers=dict(row['offers'],REVIEW=dict(row['offers']['REVIEW'],value=0.)))
    original=actions([safe,safe],'ONLINE')
    other=dict(safe,answers=dict(safe['answers'],REVIEW=dict(yes_probability_fp32=.99)))
    assert original==actions([other,other],'ONLINE')
    print('PASS independent choice, exact prefix, no hidden reply, physical gaps and paid supersession',flush=True)


def plan_unit(job):
    fn,key,case=job
    guard=bank.generation_guard()
    assert live.sha(fn)==key
    r=bank.read(Path(fn))
    d,v=r['direction'],r['video']
    model,t,meta,ids,obs,base,_,_=load_unit(d,v,r['parent'])
    assert live.sha(Path(r['parent']['folder'])/'predictions_seal.json')==r['parent_sha']
    jf=Path(r['journal'])
    assert live.sha(jf)==r['journal_sha'] and not r['GT_open_attempts']
    textfile=Path(case['temporal_queries'])
    assert live.sha(textfile)==case['temporal_queries_sha256']
    text=bank.read(textfile)['queries']
    assert list(ids)==[g['query_id'] for g in text]
    events=defaultdict(list)
    for a in bank.read(jf):
        f=a['frame_id']
        assert max(a['causal_frames'])<=f
        events[f].append((ids[a['query_id']],a['track_id'],a['probability']))
    p=expit(native_scores(d,v,meta).astype(float)/2.)
    T=int(meta['episodes'][0]['frame_count'])
    assert T>0 and len({a['frame_count'] for a in meta['episodes']})==1
    budget=max(8,r['calls']//10)
    history=(FPS[t],T,budget)
    plan=schedule(obs,base,p,events,*history)
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    early=obs[:,0]<=cut
    assert schedule(obs[early],base[:,early],p[:,early],{f:a for f,a in events.items() if f<=cut},*history)==[
        row for row in plan if row['frame']<=cut]
    assert not guard
    return dict(case=case,clock=[fn,key],questions=plan,budget=budget,calls=r['calls'])


def plan():
    guard=bank.generation_guard()
    src=CLOCK/'before_GT.json'
    clock=bank.read(src)
    work=[]
    margins={}
    registry=bank.read(ROOT/'results/multidomain_generality/margin_paths.json')['files']
    for d,(model,target) in PAIRS.items():
        data=next(x for x in registry if (x['target'],x['model'],x['coverage'])==(target,model,'complete'))
        location=relocate(data['path'])
        assert live.sha(location)==data['sha256']
        margins[d]=[str(location),data['sha256']]
    cases={(x['pair'],x['evaluated_video']):x for x in live.cohort('full')}
    for fn,key in sorted(clock['units'].items()):
        r=bank.read(Path(fn))
        work.append((fn,key,cases[r['direction'],r['video']]))
    with ProcessPoolExecutor(12) as pool:
        items=list(pool.map(plan_unit,work))
    assert len(items)==148 and not guard and not clock['GT_open_attempts']
    paired=Counter()
    for x in items:
        paired[x['case']['pair']]+=len(x['questions'])
    bank.atomic_json(OUT/'plan.json',dict(units=items,clock=live.sha(src),margins=margins,GT_open_attempts=0,paired=paired))
    print('sealed matched slots within nominal video budgets',dict(paired),flush=True)


def render(backend,unit):
    c=unit['case']
    v,t=c['evaluated_video'],c['target']
    meta=live.subset_metadata(t,v)
    data=meta['videos'][v]
    texts=bank.read(Path(c['temporal_queries']))['queries']
    tracks=defaultdict(list)
    for (f,tr),line in zip(data['observations'],data['lines'],strict=True):
        b=SimpleNamespace(frame_id=int(f),bbox_xyxy=live.xyxy(list(map(float,line.split(',')[2:6]))))
        tracks[tr].append(b)
    for seq in tracks.values():
        seq.sort(key=lambda x:x.frame_id)
    sequence={tr:[x.frame_id for x in a] for tr,a in tracks.items()}
    ext='.jpg' if t=='SportsMOT' else '.png'
    for i,row in enumerate(unit['questions']):
        f=row['frame']
        path=Path(data['image_root'])/f'{f:06d}{ext}'
        with Image.open(path) as h:
            rgb=h.convert('RGB')
        asset=live.sha(path)
        images,prompts,poses=[],[],[]
        for r in ROLES:
            offer=row['offers'][r]
            tr=offer['track']
            at=bisect_right(sequence[tr],f)
            trail=[x for x in tracks[tr][max(0,at-5):at] if x.frame_id>=f-6]
            assert trail[-1].frame_id==f
            peri, drawn = live._draw_peripheral_frame(rgb,trail[-1],trail,max_side=448,draw_trail=True)
            crop=live._draw_foveal_crop(rgb,trail[-1],backend.upstream)
            images.append([peri,crop])
            prompts.append(live.PROMPT.format(trail='The cyan line shows earlier positions of that track. ' if drawn else '',
                           text=json.dumps(texts[offer['q']]['query_text'],ensure_ascii=False)))
            poses.append(dict(frames=[a.frame_id for a in trail],render=[live.sha256(x.tobytes()).hexdigest() for x in images[-1]]))
        yield i,dict(row,image_sha=asset,poses=poses),images,prompts


def worker(slot):
    import torch

    bank.configure_worker()
    guard=bank.generation_guard()
    start=perf_counter()
    p=OUT/'plan.json'
    allocation=bank.read(OUT/'admission.json')
    assert allocation['plan']==live.sha(p)
    units=bank.read(p)['units']
    teacher=bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    assert backend.weight_sha==bank.EXPECTED_WEIGHT_SHA
    packets={}
    staged=[]
    def batch():
        images=[z for _,_,_,x,_ in staged for z in x]
        prompts=[x for _,_,_,_,y in staged for x in y]
        answers=backend.forward(images,prompts)
        for k,(unit,i,row,_,_) in enumerate(staged):
            a,b=answers[2*k:2*k+2]
            assert a['visual_tokens']==b['visual_tokens']
            packet=packets.setdefault(unit,[])
            assert i==len(packet)
            packet.append(dict(row,answers=dict(zip(ROLES,(a,b)))))
        staged.clear()
    for j in allocation['groups'][slot]:
        for i,row,images,prompts in render(backend,units[j]):
            staged.append((str(j),i,row,images,prompts))
            if len(staged)==2:
                batch()
    if staged:
        batch()
    frozen=backend.seal_frozen()
    teacher.close()
    assert not guard and packets
    bank.atomic_json(OUT/f'worker_{slot}.json',dict(packets=packets,plan=allocation['plan'],GT_open_attempts=0,
        weights=frozen,gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=torch.cuda.max_memory_allocated(),
        wall=perf_counter()-start))


def acquire():
    guard=bank.generation_guard()
    start=perf_counter()
    p=OUT/'plan.json'
    plan=bank.read(p)
    a=OUT/'admission.json'
    cards,snapshot=bank.admit()
    if not a.exists():
        work=[i for i,u in enumerate(plan['units']) if u['questions']]
        assert cards and len(work)>=len(cards)
        groups=[[] for _ in cards]
        load=[0]*len(groups)
        for k in sorted(work,key=lambda i:-len(plan['units'][i]['questions'])):
            j=min(range(len(load)),key=lambda x:(load[x],x))
            groups[j].append(k)
            load[j]+=len(plan['units'][k]['questions'])
        bank.atomic_json(a,dict(groups=groups,cards=cards,admission=snapshot,plan=live.sha(p)))
    allocation=bank.read(a)
    assert allocation['plan']==live.sha(p)
    files=[OUT/f'worker_{i}.json' for i in range(len(allocation['groups']))]
    todo=[i for i,path in enumerate(files) if not path.exists()]
    assert len(cards)>=len(todo)
    def go(arg):
        i,card=arg
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_first_or_review','worker',str(i)],check=True,
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=card))
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(go,zip(todo,cards)))
    seen={}
    for file in files:
        w=bank.read(file)
        assert w['plan']==allocation['plan'] and not w['GT_open_attempts']
        assert w['weights']['final_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
        for i,rows in w['packets'].items():
            assert i not in seen
            for row in rows:
                assert max(max(x['frames']) for x in row['poses'])<=row['frame']
            seen[i]=len(rows)
    assert not guard and sum(seen.values())==sum(plan['paired'].values())
    for i,u in enumerate(plan['units']):
        assert len(u['questions'])==seen.get(str(i),0)
    bank.atomic_json(OUT/'measured_before_GT.json',dict(files={str(f):live.sha(f) for f in files},plan=live.sha(p),
        actual_pairs=sum(seen.values()),GT_open_attempts=0,seconds=perf_counter()-start))
    print('sealed actual matched teacher answers',sum(seen.values())*2,flush=True)


def generate_unit(arg):
    u,rows=arg
    guard=bank.generation_guard()
    name,h=u['clock']
    assert live.sha(name)==h
    r=bank.read(Path(name))
    d,v=r['direction'],r['video']
    model,t,meta,ids,obs,base,_,_=load_unit(d,v,r['parent'])
    assert live.sha(Path(r['parent']['folder'])/'predictions_seal.json')==r['parent_sha']
    j=Path(r['journal'])
    assert live.sha(j)==r['journal_sha']
    fixed={}
    for item in bank.read(j):
        fixed.setdefault((ids[item['query_id']],item['track_id']),item['frame_id'])
    frames=by_frame(obs)
    cut=(min(frames)+max(frames))//2
    prefix=obs[:,0]<=cut
    end=[x for x in rows if x['frame']<=cut]
    horizon=round(2.4*FPS[t])
    dest=OUT/'units'/d/v
    stats,receipts,tasks={},{},[]
    for mode in MODES:
        a=actions(rows,mode)
        g,n,_=apply(base,obs,frames,fixed,a,horizon)
        b=actions(end,mode)
        assert b==a[:len(end)]
        early,_,_=apply(base[:,prefix],obs[prefix],by_frame(obs[prefix]),fixed,b,horizon)
        np.testing.assert_array_equal(g[:,prefix],early)
        root=dest/mode
        live.seal_mask(root,meta,g.ravel(),target=t,model=model,method=mode,GT_open_attempts=len(guard))
        live.verify_predictions(root)
        tasks.append(dict(pair=d,video=v,method=mode,folder=str(root)))
        receipts[mode]=a
        stats[mode]=dict(covered=n,did=sum(x['edit'] for x in a),n=Counter(x['role'] for x in a))
    assert not guard and len(rows)==len(u['questions'])
    bank.atomic_json(dest/'choices.json',receipts)
    bank.atomic_json(dest/'sealed.json',dict(tasks=tasks,parent=dict(r['parent'],method='PARENT'),clock=u['clock'],
        choices=live.sha(dest/'choices.json'),stats=stats,queries=len(ids),calls=r['calls'],slots=len(rows),GT_open_attempts=0))
    return str(dest),live.sha(dest/'sealed.json')


def generate():
    guard=bank.generation_guard()
    start=perf_counter()
    p=OUT/'plan.json'
    plan=bank.read(p)
    source=OUT/'measured_before_GT.json'
    receipt=bank.read(source)
    assert live.sha(p)==receipt['plan'] and not receipt['GT_open_attempts']
    offers={}
    for file,h in receipt['files'].items():
        assert live.sha(file)==h
        offers.update(bank.read(Path(file))['packets'])
    with ProcessPoolExecutor(12) as pool:
        manifest=dict(pool.map(generate_unit,[(u,offers.get(str(i),[])) for i,u in enumerate(plan['units'])]))
    units=[bank.read(Path(f)/'sealed.json') for f in manifest]
    assert len(units)==148 and sum(x['queries'] for x in units)==3506
    assert sum(x['calls'] for x in units)==14038 and sum(x['slots'] for x in units)==receipt['actual_pairs'] and not guard
    bank.atomic_json(OUT/'before_GT.json',dict(units=manifest,tasks=[q for x in units for q in x['tasks']],
        observations=live.sha(source),GT_open_attempts=0,seconds=perf_counter()-start))
    print('sealed tracking predictions',len(units)*len(MODES),flush=True)


def attribute(item):
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_roster_choice import mask_from_seal

    name,h = item
    p=Path(name)
    assert live.sha(p/'sealed.json')==h
    r=bank.read(p/'sealed.json')
    assert not r['GT_open_attempts'] and live.sha(p/'choices.json')==r['choices']
    d,v=p.parts[-2:]
    t=PAIRS[d][1]
    m=live.subset_metadata(t,v)
    y=truth(m,t,v)
    obs=m['videos'][v]['observations']
    index={tuple(x):j for j,x in enumerate(obs)}
    base=mask_from_seal(Path(r['parent']['folder']),m)
    controls=bank.read(p/'choices.json')
    out={}
    for a in r['tasks']:
        mode=a['method']
        new=mask_from_seal(Path(a['folder']),m)
        add,remove=new&~base,base&~new
        stats=Counter(add_true=int((y&add).sum()),add_false=int((~y&add).sum()),
                      lose_true=int((y&remove).sum()),remove_false=int((~y&remove).sum()))
        for x in controls[mode]:
            q,tr=x['action']['q'],x['action']['track']
            label=y[q,index[x['frame'],tr]]
            need=bool(label)!=x['action']['selected']
            stats.update({x['role']+'_asked':1,x['role']+'_needed':int(need),x['role']+'_edited':int(x['edit']),
                          x['role']+'_correct_edit':int(need and x['edit']),
                          x['role']+'_wrong_edit':int(not need and x['edit'])})
        out[mode]=stats
    return d,v,r,out


def evaluate():
    from scripts.a800_face_deferred_gaze import result

    start=perf_counter()
    p=OUT/'before_GT.json'
    s=bank.read(p)
    assert not s['GT_open_attempts']
    measurement=OUT/'measured_before_GT.json'
    assert live.sha(measurement)==s['observations']
    receipts=bank.read(measurement)
    official=official_part(p,OUT/'official.json')['official']
    grouped=defaultdict(list)
    with ProcessPoolExecutor(10) as pool:
        for x in pool.map(attribute,s['units'].items()):
            grouped[x[0]].append(x)
    contrasts=[(m,'PARENT') for m in MODES]+[('FIRST','REVIEW'),('ONLINE','HALF'),('ONLINE','FIRST'),('ONLINE','REVIEW')]
    outputs,macro_draw={},defaultdict(list)
    for d,group in sorted(grouped.items()):
        tasks=defaultdict(list)
        changes=defaultdict(Counter)
        n=0
        for _,_,r,z in group:
            n+=r['slots']
            for x in [r['parent'],*r['tasks']]:
                tasks[x['method']].append(x)
            for key,u in z.items():
                changes[key].update(u)
        metrics,clusters,err={},defaultdict(dict),0.
        for mode,refs in tasks.items():
            score, stats, error = result(refs)
            metrics[mode]=score
            err=max(error,err)
            for v,stat in stats.items():
                rec=live.recording(v) if PAIRS[d][1]=='SportsMOT' else v
                clusters[rec][mode]=clusters[rec].get(mode,0)+stat
        A=np.stack([np.stack([z[m] for m in ALL]) for _,z in sorted(clusters.items())])
        n_cluster=len(A)
        points=hota(A.sum(0))
        np.testing.assert_allclose(points,[metrics[m]['HOTA'] for m in ALL],rtol=0,atol=1e-9)
        draw=hota(A[np.random.RandomState(0).randint(n_cluster,size=(2000,n_cluster))].sum(1))
        estimates={}
        for a,b in contrasts:
            ai,bi=ALL.index(a),ALL.index(b)
            effect=draw[:,ai]-draw[:,bi]
            key=a+'-'+b
            macro_draw[key].append(effect)
            estimates[key]=dict(point=float(points[ai]-points[bi]),
                                interval=np.quantile(effect,[.025,.975]).tolist() if n_cluster>4 else None)
        assert all(changes[m]['FIRST_asked']+changes[m]['REVIEW_asked']==n for m in MODES)
        outputs[d]=dict(metrics=metrics,estimates=estimates,match_edits=changes,slots=n,clusters=n_cluster,exact_error=err)
    macro={m:float(np.mean([x['metrics'][m]['HOTA'] for x in outputs.values()])) for m in ALL}
    estimates={k:dict(point=float(np.mean([x['estimates'][k]['point'] for x in outputs.values()])),
        interval=np.quantile(np.mean(bs,axis=0),[.025,.975]).tolist()) for k,bs in macro_draw.items()}
    eligible=[key for key in MODES if estimates[key+'-PARENT']['point']>=.3 and
              estimates[key+'-PARENT']['interval'][0]>0 and
              sum(x['estimates'][key+'-PARENT']['point']>0 for x in outputs.values())>=4]
    costs=defaultdict(Counter)
    workers=[]
    for f,h in receipts['files'].items():
        assert live.sha(f)==h
        w=bank.read(Path(f))
        workers.append({a:w[a] for a in ('gpu','peak','wall','weights')})
        for rows in w['packets'].values():
            for row in rows:
                for r,x in row['answers'].items():
                    costs[r].update(asks=1,visual_tokens=x['visual_tokens'],input_tokens=x['input_tokens'],
                                    batch_share=x['batch_forward_seconds']/x['batch_size'])
    assert costs['FIRST']['asks']==costs['REVIEW']['asks']==receipts['actual_pairs']
    assert costs['FIRST']['visual_tokens']==costs['REVIEW']['visual_tokens']
    bank.atomic_json(PUBLIC/(NAME+'.json'),dict(macro=macro,estimates=estimates,directions=outputs,promoted=eligible,
        official=official,predictions=live.sha(p),paired=receipts['actual_pairs'],costs=costs,workers=workers,
        acquire_seconds=receipts['seconds'],generation_seconds=s['seconds'],eval_seconds=perf_counter()-start,GT_open_attempts=0))
    print('full official',macro,'promotion',eligible,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['contract','plan','worker','acquire','generate','evaluate'])
    ap.add_argument('slot',type=int,nargs='?')
    args=ap.parse_args()
    worker(args.slot) if args.command=='worker' else globals()[args.command]()
