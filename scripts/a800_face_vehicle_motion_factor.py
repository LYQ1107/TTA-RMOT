"""Use one-sided epipolar support to budget verification of the non-motion clause."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import softmax
import torch

from scripts import a800_face_kitti_motion_witness as geometry
from scripts import a800_face_road_motion as road

import a800_face_uncertain_followup as follow

EXACT=Path('/dev/shm/face_vehicle_motion_factor_20261204')
OUT=Path(os.environ.get('FACE_MOTION_FACTOR_OUT',str(EXACT)))
HISTORY=int(os.environ.get('FACE_MOTION_FACTOR_HISTORY','0'))
EVIDENCE_TTL=HISTORY or 2
ARMS=('WHOLE','WHOLE_GATED','FACTOR')
METHODS=('DROPPED',*ARMS,'FACTOR_AT_BASE','BASE_AT_FACTOR')
gaze,native,official=follow.gaze,follow.native,follow.official
read,write,pin,verify,sha=follow.read,follow.write,follow.pin,follow.verify,follow.sha
current=follow.current
baseline=follow.prev.audit.gap.OUT/'before_GT.json'
motion=geometry.OUT/'before_GT.json'
motion_pattern=re.compile(r'\b(?:(?:that|which) (?:is|are) moving|(?:is|are) moving|in motion|moving)\b',re.I)
restricted=re.compile(r"\b(?:not|never|except|without|barely|hardly|while|stopped|then|previously|formerly|beginning|began|starting|start|will|moves|drove|faster|slower|around|away|toward|towards|relative)\b",re.I)
vehicle=re.compile(r'\b(?:car|cars|automobile|automobiles|auto|autos|vehicle|vehicles|truck|trucks|van|vans)\b',re.I)


def factor_phrase(text):
    if tuple(road.query_group(text))!=('moving',1) or restricted.search(text):
        return None
    pieces=list(motion_pattern.finditer(text))
    if len(pieces)!=1:
        return None
    a=pieces[0]
    left=text[:a.start()].strip()
    right=text[a.end():].strip()
    # Remove only plain motion, with no object or relational complement.
    modifying_noun=not left or left.lower() in ('the','a','an','these','those')
    if right and not modifying_noun and not right.startswith(('.',',')) and not re.match(
            r'(?:cars?|autos?|automobiles?|vehicles?|vans?|trucks?|on|in|at|with|that|which|whose|and|are|is)\b',right,re.I):
        return None
    if not right or not right.strip(',.?! '):
        left=re.sub(r'\b(?:and|also)\s*$', '', left, flags=re.I).rstrip()
    result=' '.join((left+' '+right).split())
    if result and vehicle.search(result) and not re.search(r'\b(?:and|are|is|that|which|the|a)\W*$',result,re.I):
        return result
    return None


def epipolar(v,obs):
    receipt=read(motion)
    assert not receipt['GT_open_attempts']
    ref=receipt['motion'][v]
    scan=verify(ref)
    path=Path(ref[0]).with_name('evidence.npz')
    assert not scan['GT_open_attempts'] and sha(path)==scan['sha256']
    with np.load(path) as z:
        np.testing.assert_array_equal(obs,z['obs'])
        return z['confirmed'][1] & (z['types']==1),ref


def direct_at(t,roots,paid):
    return {**roots.get(t,{}),**{(q,k):p for q,k,p in paid.get(t,())}}


def recent_evidence(obs,kind,certificate,radius):
    confirmed=np.zeros(len(obs),bool)
    old={}
    for t,cols in gaze.by_frame(obs).items():
        now={}
        for j in cols:
            if kind[j]!=1:
                continue
            k=int(obs[j,1])
            prev,last=old.get(k,(-2,-1000))
            if prev!=t-1:
                last=-1000
            if certificate[j]:
                last=t
            now[k]=(t,last)
            confirmed[j]=t-last<=radius
        old=now
    return confirmed


def plan_slots(obs,raw,kind,certificate,tokens,roots,paid,old,fps):
    plans=[]
    stats=Counter()
    touched=defaultdict(dict)
    prev=None
    earlier=set()
    for t,cols in gaze.by_frame(obs).items():
        where={int(obs[j,1]):int(j) for j in cols}
        live=set(where)&earlier if prev==t-1 else set()
        current.expire(touched,live,t,10*fps)
        for q,k in direct_at(t,roots,paid):
            touched[k][q]=(t,)
        if t in old:
            row=old[t]
            k=row['k']
            j=where[k]
            assert j==row['index']
            stats.update(old_panels=1,old_slots=len(row['atom'])+len(row['whole']))
            if certificate[j] and kind[j]==1:
                stats['motion_panels']+=1
                cap=len(row['atom'])+len(row['whole'])
                eligible=[q for q in tokens if q not in touched[k] and np.isfinite(raw[q,j])]
                selected=sorted(eligible,key=lambda q:(abs(float(raw[q,j])),q))[:cap]
                if selected:
                    plans.append(dict(frame=int(t),track=int(k),index=int(j),queries=selected,
                                      replace_slots=len(selected)))
                    stats.update(replaced=len(selected),panels=1)
        prev,earlier=t,set(where)
    return plans,stats


def contract():
    assert factor_phrase('moving red cars')=='red cars'
    assert factor_phrase('the red cars are moving')=='the red cars'
    assert factor_phrase('moving cars on the left')=='cars on the left'
    assert factor_phrase('moving cars in the same direction') is None
    assert factor_phrase('walking pedestrians') is None
    xy=np.array([[t,k] for t in (0,1,4) for k in (7,9)])
    raw=np.array([[.1]*6,[.3]*6,[.5]*6])
    old={t:dict(k=7,index=t*2,atom=['car'],whole=[]) for t in (0,1)}
    cases,_=plan_slots(xy,raw,np.ones(6,int),np.ones(6,bool),{i:str(i) for i in range(3)},
                       {0:{(0,7):.4}},{},old,10)
    assert [u['queries'] for u in cases]==[[1],[1]]
    marks=recent_evidence(xy,np.array([1,1,1,2,1,1]),np.array([True,True,False,False,False,False]),5)
    np.testing.assert_array_equal(marks,[True,True,True,False,False,False])
    print('PASS phrase projection and causal protected-slot scope',flush=True)


def one_plan(it):
    key,src=it
    guard=gaze.generation_guard()
    e,main,old,target,v,md,obs,raw,kind,roots,paid,fps,answers=follow.prev.audit.inputs(src)
    assert target=='KITTI-V2'
    eligible={q:s for q,x in enumerate(md['episodes']) if (s:=factor_phrase(x['query_text']))}
    instantaneous,ref=epipolar(v,obs)
    cert=recent_evidence(obs,kind,instantaneous,HISTORY)
    selected,stats=plan_slots(obs,raw,kind,cert,eligible,roots,paid,answers,fps)
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    fs=obs[:,0]<=cut
    early,_=plan_slots(obs[fs],raw[:,fs],kind[fs],cert[fs],eligible,roots,paid,answers,fps)
    assert early==[x for x in selected if x['frame']<=cut]
    assert not guard
    stats['eligible_queries']=len(eligible)
    stats['confirmed_car_rows']=int(instantaneous.sum())
    stats['ready_car_rows']=int(cert.sum())
    r=OUT/'plans'/key/'seal.json'
    write(r,dict(key=key,source=src,motion=ref,events=selected,summary=stats,
                 phrases=eligible,GT_open_attempts=0))
    return key,pin(r)


def prepare():
    guard=gaze.generation_guard()
    contract()
    cohort=read(baseline)
    assert not cohort['GT_open_attempts'] and len(cohort['units'])==148
    cases={k:v for k,v in cohort['units'].items() if k[:2] in ('C2','C5')}
    assert len(cases)==8
    with ProcessPoolExecutor(8) as pool:
        items=dict(pool.map(one_plan,cases.items()))
    total=defaultdict(Counter)
    for key,r in items.items():
        total[key[:2]].update(verify(r)['summary'])
    passed=all(total[d]['replaced']>=30 for d in ('C2','C5'))
    assert not guard
    milestones=[baseline,motion,OUT/'PROTOCOL.md']
    if HISTORY:
        milestones.append(EXACT/'plan.json')
        assert not read(milestones[-1])['passed']
    write(OUT/'plan.json',dict(tasks=items,totals=total,passed=passed,GT_open_attempts=0,
                history=HISTORY,sources=dict(map(pin,milestones))))
    print('VEHICLE SLOT COVERAGE',dict(total),passed,flush=True)


def run_case(key,stamp,teacher,guard):
    plan=verify(stamp)
    out=OUT/'answers'/key/'seal.json'
    if out.exists():
        e=read(out)
        assert e['plan']==stamp and not e['GT_open_attempts']
        verify(e['data'])
        return pin(out)
    start=perf_counter()
    e,main,old,target,v,md,obs,_,_,_,_,_,answers=follow.prev.audit.inputs(plan['source'])
    assert target=='KITTI-V2'
    frame_hash=current.parent.pixel_receipts(verify(old['evidence']),target)
    bank=md['videos'][v]
    boxes=np.asarray([str(s).split(',')[2:6] for s in bank['lines']],float)
    names=[q['query_text'] for q in md['episodes']]
    backend=teacher.backend
    wrap=teacher.prompts['official_single']
    ids=[backend.yes_id,backend.no_id]
    costs={a:Counter() for a in ('WHOLE','FACTOR')}
    checks={a:[] for a in costs}
    new=[]
    for i,r in enumerate(plan['events']):
        t,k,j=r['frame'],r['track'],r['index']
        assert tuple(obs[j])==(t,k)
        packet=answers[t]
        assert (packet['k'],packet['index'])==(k,j)
        qs=r['queries']
        kept=follow.prune(packet,len(qs))
        x,y,w,h=boxes[j]
        with Image.open(Path(bank['image_root'])/f'{t:06d}.png') as img:
            rgb=img.convert('RGB')
        pix=backend.upstream['crop_with_margin'](rgb,boxes[j],.2,None,8).resize((320,320))
        assert native.images_sha([pix])==frame_hash[t]==packet['crop_sha']
        center=f'{(x+w/2)/rgb.width:.3f} {(y+h/2)/rgb.height:.3f}'
        root=[names[q] for q in packet['root']+kept['whole']]
        root.extend('the tracked object '+current.parent.PRED.atomic_text(word) for word in kept['atom'])
        row=dict(t=t,k=k,index=j,crop_sha=packet['crop_sha'],queries=qs)
        arm_order=tuple(costs) if i%2==0 else tuple(reversed(costs))
        for arm in arm_order:
            text=[names[q] if arm=='WHOLE' else plan['phrases'][str(q)] for q in qs]
            prompts=[wrap.format(coord=center,sentence=s) for s in root+text]
            assert len(prompts)==len(packet['root'])+len(packet['whole'])+len(packet['atom'])
            began=perf_counter()
            ready=follow.share_prepare(backend,pix,prompts)
            torch.cuda.synchronize()
            costs[arm]['prepare']+=perf_counter()-began
            began=perf_counter()
            z,ask=follow.native_rows(backend,[ready],ids)
            torch.cuda.synchronize()
            costs[arm]['forward']+=perf_counter()-began
            assert len(z)==len(prompts) and ask['vision']==100
            prob=softmax(z.astype(float),axis=1)[:,0]
            row[arm]=prob[-len(qs):].tolist()
            costs[arm].update(ask)
            costs[arm].update(panels=1,leaves=len(z),answers=len(qs))
            if i==0:
                started=perf_counter()
                stock=backend.forward([[pix]]*len(prompts),prompts)
                checks[arm].extend(np.abs(np.asarray(
                    [r['yes_probability_fp32'] for r in stock])-prob).tolist())
                costs[arm].update(audit_vision=sum(r['visual_tokens'] for r in stock),
                                  audit_answers=len(stock),audit_wall=perf_counter()-started)
            backend.check_versions()
        new.append(row)
    assert not guard
    saved=out.with_name('scores.json')
    write(saved,new)
    write(out,dict(plan=stamp,data=pin(saved),cost=costs,native_parity=checks,GT_open_attempts=0,
                  peak=torch.cuda.max_memory_allocated(),seconds=perf_counter()-start))
    return pin(out)


def worker(dev):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    configure()
    a=read(OUT/'admission.json')
    p=read(OUT/'plan.json')
    assert sha(OUT/'plan.json')==a['plan']
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                  OUT/f'worker_{dev}.sqlite',pf_mode='FACE_V6')
    units={k:run_case(k,p['tasks'][k],teacher,guard) for k in a['jobs'][dev]}
    info=teacher.close()
    assert info['backend_unmodified'] and info['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    assert not info['cache_hits'] and not guard
    write(OUT/f'worker_{dev}.json',dict(model=info,units=units,GT_open_attempts=0))


def launch():
    start=perf_counter()
    p=OUT/'plan.json'
    reg=read(p)
    assert reg['passed'] and reg['history']==HISTORY and not reg['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in reg['sources'].items())
    adm=native.native.cold.snapshot()
    items={k:len(verify(stamp)['events']) for k,stamp in reg['tasks'].items()}
    items={k:v for k,v in items.items() if v}
    chips=[g for g,r in sorted(adm.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
           if 'A800' in r['name'] and int(r['memory.free'])>=20480][:len(items)]
    assert chips and items
    load=Counter()
    jobs={g:[] for g in chips}
    for k,n in sorted(items.items(),key=lambda x:(-x[1],x[0])):
        g=min(chips,key=load.__getitem__)
        jobs[g].append(k)
        load[g]+=n
    write(OUT/'admission.json',dict(jobs=jobs,plan=sha(p),resources=adm))
    print('A800 MOTION FACTOR',dict(load),flush=True)

    def call(gpu):
        with (OUT/f'gpu_{gpu}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',gpu],check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(len(chips)) as pool:
        list(pool.map(call,chips))
    markers=[pin(OUT/f'worker_{g}.json') for g in chips]
    gathered={k:v for x in markers for k,v in verify(x)['units'].items()}
    assert set(gathered)==set(items)
    cost={a:Counter() for a in ('WHOLE','FACTOR')}
    delta=defaultdict(list)
    for s in gathered.values():
        u=verify(s)
        assert not u['GT_open_attempts']
        for arm in cost:
            cost[arm].update(u['cost'][arm])
            delta[arm].extend(u['native_parity'][arm])
    for field in ('answers','panels','leaves','vision'):
        assert cost['WHOLE'][field]==cost['FACTOR'][field]
    assert cost['WHOLE']['answers']==sum(t['replaced'] for t in reg['totals'].values())
    write(OUT/'answers.json',dict(units=gathered,workers=markers,cost=cost,
                 p99={a:float(np.quantile(x,.99)) for a,x in delta.items()},seconds=perf_counter()-start,
                 GT_open_attempts=0,sources=dict(map(pin,(p,OUT/'admission.json',OUT/'PROTOCOL.md')))))
    print('SEALED MATCHED FACTOR ANSWERS',cost,flush=True)


def replay(obs,kind,base,certificate,roots,paid,answers,fps):
    outputs={name:base.copy() for name in ARMS}
    active={name:defaultdict(dict) for name in ARMS}
    visible=recent_evidence(obs,kind,certificate,EVIDENCE_TTL)
    selectable=recent_evidence(obs,kind,certificate,HISTORY)
    prev=None
    earlier=set()
    stats=Counter()
    for t,cols in gaze.by_frame(obs).items():
        cols={int(obs[j,1]):int(j) for j in cols}
        live=set(cols)&earlier if prev==t-1 else set()
        direct=direct_at(t,roots,paid)
        for method,bank in active.items():
            current.expire(bank,live,t,10*fps)
            for q,k in direct:
                bank.get(k,{}).pop(q,None)
            if t in answers:
                r=answers[t]
                key='FACTOR' if method=='FACTOR' else 'WHOLE'
                k=r['k']
                assert selectable[cols[k]]
                for q,p in zip(r['queries'],r[key],strict=True):
                    assert (q,k) not in direct
                    s=current.parent.review.label(p)
                    if s:
                        bank[k][q]=t,s
                        stats[method+('_yes' if s>0 else '_no')]+=1
            for k,row in bank.items():
                for q,(_,s) in row.items():
                    if s<0 or method=='WHOLE' or visible[cols[k]]:
                        outputs[method][q,cols[k]]=s>0
        prev,earlier=t,set(cols)
    return outputs,stats


def readout_contract():
    obs=np.array([[t,6] for t in (0,1,2,3,6,7)])
    base=np.zeros((1,len(obs)),bool)
    cert=np.array([True,False,False,False,True,False])
    answers={0:dict(k=6,queries=[0],WHOLE=[.95],FACTOR=[.95]),
             6:dict(k=6,queries=[0],WHOLE=[.04],FACTOR=[.04])}
    scored,_=replay(obs,np.ones(len(obs),int),base,cert,{7:{(0,6):.95}},{},answers,10)
    assert scored['WHOLE'].tolist()==[[True,True,True,True,False,False]]
    assert scored['FACTOR'].tolist()==[[True,True,True,HISTORY>=3,False,False]]
    np.testing.assert_array_equal(scored['WHOLE_GATED'],scored['FACTOR'])
    print('PASS sign, certificate expiry, lost track and new direct evidence',flush=True)


def unit(item,calibration,stock):
    key,src,trial=item
    guard=gaze.generation_guard()
    e,main,_,target,v,md,obs,raw,kind,roots,paid,fps,answers=follow.prev.audit.inputs(src)
    task=main['tasks']['MIXED_RSI']
    tasks={'BASE':task}
    changed=Counter()
    if target=='KITTI-V2':
        b=official.fair.source_mask(task,main['pins']['MIXED_RSI'],md)
        parent=verify(e['parent'])
        parent=verify(parent['before'])
        initial=official.fair.source_mask(parent['tasks']['CROP_10'],parent['pins']['CROP_10'],md)
        text,needs,_,types=current.parent.text_bank(md,target)
        original,_=current.readout(key,obs,initial,raw,kind,types,needs,text,roots,paid,answers,fps,calibration)
        np.testing.assert_array_equal(original['MIXED_RSI'],b)
        live={x['t']:x for x in verify(verify(trial)['data'])} if trial else {}
        remainder={t:follow.prune(r,len(live[t]['queries'])) if t in live else r for t,r in answers.items()}
        early_cal=deepcopy(stock)
        blank,drop_stats=current.readout(key,obs,initial,raw,kind,types,needs,text,roots,paid,remainder,fps,stock)
        cert,witness=epipolar(v,obs)
        state,changed=replay(obs,kind,blank['MIXED_RSI'],cert,roots,paid,live,fps)
        fs=obs[:,0]<=((obs[:,0].min()+obs[:,0].max())//2)
        prefix,_=current.readout(key,obs[fs],initial[:,fs],raw[:,fs],kind[fs],types,needs,text,roots,paid,remainder,
                              fps,early_cal)
        verify_half,_=replay(obs[fs],kind[fs],prefix['MIXED_RSI'],cert[fs],roots,paid,live,fps)
        for a in ARMS:
            np.testing.assert_array_equal(state[a][:,fs],verify_half[a])
        state['DROPPED']=blank['MIXED_RSI']
        state['FACTOR_AT_BASE']=b.copy()
        state['BASE_AT_FACTOR']=b.copy()
        for cols in gaze.by_frame(obs).values():
            old,now=b[:,cols],state['FACTOR'][:,cols]
            if np.array_equal(old,now):
                continue
            ids=np.broadcast_to(obs[cols,1],old.shape)
            diff=now.astype(np.int8)-old.astype(np.int8)
            state['FACTOR_AT_BASE'][:,cols]=follow.prev.reorder(old,now,raw[:,cols],diff,ids,False)
            state['BASE_AT_FACTOR'][:,cols]=follow.prev.reorder(old,now,raw[:,cols],diff,ids,True)
            np.testing.assert_array_equal(state['FACTOR_AT_BASE'][:,cols].sum(1),old.sum(1))
            np.testing.assert_array_equal(state['BASE_AT_FACTOR'][:,cols].sum(1),now.sum(1))
        ctx=dict(unit=dict(case=dict(pair=key[:2],evaluated_video=v)),baseline_sha=main['pins']['MIXED_RSI'])
        for label,m in state.items():
            tasks[label]=(task if np.array_equal(m,b) else official.compact.save_mask(
                OUT/'tracking'/'masks'/key/label,md,m.ravel(),ctx,label,task))
    else:
        tasks.update(dict.fromkeys(METHODS,task))
    assert not guard
    return official.seal(OUT/'tracking'/'masks'/key,
                  dict(key=key,tasks=tasks,audit=dict(counts=changed,costs={},source=src,prefix=True)))


def direction(jobs):
    base=current.parent.Calibration()
    stock=current.parent.Calibration()
    return [unit(r,base,stock) for r in sorted(jobs)]


def generate():
    start=perf_counter()
    source=OUT/'answers.json'
    a=read(source)
    assert not a['GT_open_attempts'] and all(sha(Path(p))==h for p,h in a['sources'].items())
    readout_contract()
    groups=defaultdict(list)
    for k,x in read(baseline)['units'].items():
        groups[k[:2]].append((k,x,a['units'].get(k)))
    with ProcessPoolExecutor(6) as pool:
        units=dict(kv for batch in pool.map(direction,groups.values()) for kv in batch)
    assert len(units)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,GT_open_attempts=0,
               seconds=perf_counter()-start,totals=dict(videos=148,queries=3506),
               sources=dict(map(pin,(source,baseline,motion,OUT/'PROTOCOL.md')))))
    print('SEALED MOTION FACTORIZATION',len(units),flush=True)


def shifts(ptr):
    from scripts.a800_face_proxy_risk import truth

    v=verify(ptr)
    d,video=v['key'].split('/')
    md=gaze.subset_metadata('KITTI-V2',video)
    target=truth(md,'KITTI-V2',video)
    base=official.fair.source_mask(v['tasks']['BASE'],v['pins']['BASE'],md)
    result={}
    for arm in METHODS:
        mask=official.fair.source_mask(v['tasks'][arm],v['pins'][arm],md)
        removed=base&~mask
        added=mask&~base
        result[arm]=dict(added_match=int((added&target).sum()),removed_match=int((removed&target).sum()),
                    added_unmatched=int((added&~target).sum()),removed_unmatched=int((removed&~target).sum()))
    return d,result,v['audit']['counts']


def answers_offline(pair):
    from scripts.a800_face_proxy_risk import truth

    a=verify(pair)
    case=verify(a['plan'])
    d,v=case['key'].split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    target=truth(md,'KITTI-V2',v)
    result={name:Counter() for name in ('WHOLE','FACTOR')}
    for r in verify(a['data']):
        for name,totals in result.items():
            for q,p in zip(r['queries'],r[name],strict=True):
                y=target[q,r['index']]
                s=current.parent.review.label(p)
                pred='high_yes' if s>0 else 'high_no' if s<0 else 'unknown'
                totals.update(n=1,positive=int(y),squared_error=(float(p)-bool(y))**2)
                totals[pred+('_true' if y else '_false')]+=1
    return d,result


def evaluate():
    start=perf_counter()
    dest=OUT/'tracking'
    source=dest/'before_GT.json'
    p=read(source)
    assert not p['GT_open_attempts'] and all(sha(Path(path))==h for path,h in p['sources'].items())
    report=official.evaluate(dest,methods=METHODS,expected_units=148,comparisons=[
                *((m,'BASE') for m in METHODS),('FACTOR','WHOLE_GATED'),('FACTOR','BASE_AT_FACTOR')],
                aggregate_existing=(dest/'official_receipts.json').exists())
    scores=report['metrics']['native']
    means={m:float(np.mean([x[m]['HOTA'] for x in scores.values()])) for m in scores['C2']}
    assert abs(means['BASE']-48.173563384988476)<1e-10
    notes=defaultdict(Counter)
    counts=defaultdict(lambda:defaultdict(Counter))
    samples=defaultdict(lambda:defaultdict(Counter))
    answers=read(OUT/'answers.json')
    chosen=[p for p in p['units'].items() if verify(p)['key'][:2] in ('C2','C5')]
    with ProcessPoolExecutor(8) as pool:
        for d,all_counts,b in pool.map(shifts,chosen):
            notes[d].update(b)
            for method,x in all_counts.items():
                counts[d][method].update(x)
        for d,data in pool.map(answers_offline,answers['units'].values()):
            for name,t in data.items():
                samples[d][name].update(t)
    passed=(means['FACTOR']-means['BASE']>=.20 and means['FACTOR_AT_BASE']>=means['BASE']
            and all(scores[d]['FACTOR']['HOTA']>scores[d]['BASE']['HOTA'] for d in ('C2','C5')))
    write(OUT/'RESULT.json',dict(official=report,means=means,edits=counts,confirmed=notes,
              answer_audit=samples,cost=answers['cost'],gate=passed,teacher_wall=answers['seconds'],
              p99=answers['p99'],eval_wall=perf_counter()-start,
              plan=read(OUT/'plan.json')['totals'],sources=dict(map(pin,(source,dest/'official_receipts.json',
                                     OUT/'answers.json',OUT/'plan.json',OUT/'PROTOCOL.md')))))
    print('MOTION FACTOR OFFICIAL',means,'PASS',passed,flush=True)


if __name__=='__main__':
    fn=dict(prepare=prepare,launch=launch,worker=worker,generate=generate,evaluate=evaluate)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=tuple(fn))
    cli.add_argument('gpu',nargs='?')
    arg=cli.parse_args()
    if arg.stage=='worker':
        worker(arg.gpu)
    else:
        fn[arg.stage]()
