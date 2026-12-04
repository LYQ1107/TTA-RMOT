"""Measure whether choosing the question can recover capacity at a fixed gaze."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np

from scripts import a800_face_resolution_dividend as recent
from scripts import a800_face_kitti_tracker_type as road
from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics

OUT=Path('/dev/shm/face_query_exposure_20261204')
KITTI=Path('/dev/shm/face_priced_temporal_coverage_20261204_slots/plan.json')
ROSTER=recent.OUT/'plan.json'
PRIOR=recent.OUT/'tracking'/'before_GT.json'
ARMS=('ORIGINAL','UNIFORM','DISPUTE')
read,write,verify,pin,sha=recent.read,recent.write,recent.verify,recent.pin,recent.sha
gaze,official=recent.gaze,recent.run.official


def inputs(card):
    key=card['key']
    d,v=key.split('/')
    source,target=gaze.PAIRS[d]
    prior=verify(card['prior'])
    z=verify(card['funding'])
    assert not prior['GT_open_attempts'] and not z['GT_open_attempts']
    md=gaze.subset_metadata(target,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    base=official.fair.source_mask(prior['tasks']['LOW'],prior['pins']['LOW'],md)
    text=[r['query_text'] for r in md['episodes']]
    return target,md,obs,base,text,prior,z


def addresses(card,target,md,text,z):
    is_road=target=='KITTI-V2'
    d,v=card['key'].split('/')
    if is_road:
        sites={int(t):dict(k=r['COVERAGE']['track'],old=r['COVERAGE']['queries'])
               for t,r in z['schedule'].items()}
        kinds=road.typed_candidates(md['videos'][v])[0]
        qt=np.asarray([road.intent(s)[0] for s in text])
        trusted=recent.lifetime.shared.model_inputs(card['key'],z)[-1]
        replay=recent.review.original_replies(trusted,md)
    else:
        sites={}
        answers=verify(z['data'])
        for f in answers:
            extras=f['arms']['RANDOM']['extra']
            if extras:
                q,k,_=zip(*extras,strict=True)
                assert len(set(k))==1
                sites[f['t']]=dict(k=k[0],old=list(q),image=f['arms']['RANDOM']['image_sha'])
        a=parse_v4_query_semantics(text)
        qt=np.asarray([not recent.dynamic(s,b) for s,b in zip(text,a,strict=True)],int)
        kinds=np.ones(len(md['videos'][v]['observations']),int)
        replay={f['t']:{(q,k):p for q,k,p in f['arms']['LOW']['roots']} for f in answers}
    return sites,kinds,qt,replay


def select(key,t,k,q,n,previous,raw,old_events,q_prior,fps):
    u=np.asarray(q,int)
    old_events=np.asarray(old_events,float)
    observed=old_events[:,0]>=0
    weight=np.where(observed,np.abs(old_events[:,1]-.5)*2*np.exp(-(t-old_events[:,0])/(4*fps)),0.)
    # The source's margin is on the same logit scale within a candidate list.
    rank=(np.count_nonzero(raw[:,1:]<raw[:,:1],axis=1)+.5*np.count_nonzero(raw[:,1:]==raw[:,:1],axis=1))
    rank=(rank+.5)/raw.shape[1]
    supply=1/(1+np.exp(-np.clip(raw[:,0],-24,24)))
    support=(rank+supply)/2
    # Disagreement with the deployed decision persists when rare independent evidence
    # from other trajectories cannot already explain the source's score.
    contradict=np.where(previous[:,0]>0,1-support,support)
    other=np.where(previous[:,0]>0,1-q_prior,q_prior)
    persistence=1.+np.minimum(previous[:,1]/fps,2.)*.20
    value=(contradict*.75+other*.25)*persistence*(1.-.85*weight)
    valid=list(np.lexsort((u,-value)))
    idx=[]
    for action in (False,True):
        choice=next((j for j in valid if bool(previous[j,0])==action),None)
        if choice is not None and len(idx)<n:
            idx.append(choice)
            valid.remove(choice)
    idx.extend(valid[:n-len(idx)])
    seed=int.from_bytes(sha256(f'{key}/{t}/{k}/queries'.encode()).digest()[:4],'big')
    random=np.random.RandomState(seed).permutation(u)[:n]
    return dict(DISPUTE=u[idx].tolist(),UNIFORM=random.tolist())


def stream(key,obs,base,raw,sites,kinds,qt,roots,fps):
    previous_t=-100
    own={}
    support=defaultdict(lambda:np.zeros(2))
    independent=np.zeros((len(base),2))
    streak={}
    last={}
    schedule={}
    for t,cols in gaze.by_frame(obs).items():
        here={int(obs[j,1]):int(j) for j in cols}
        arrived=roots.get(t,{})
        if previous_t+1!=t:
            streak.clear()
            last.clear()
        streak={k:x for k,x in streak.items() if k in here}
        if t in sites:
            site=sites[t]
            k=site['k']
            column=here[k]
            old=site['old']
            allowed=np.flatnonzero(qt==kinds[column])
            allowed=[int(q) for q in allowed if (int(q),k) not in arrived]
            assert len(old)==len(set(old)) and set(old)<=set(allowed),(key,t,k,old,allowed)
            same=[column]+[int(j) for j in cols if j!=column and kinds[j]==kinds[column]]
            q=np.asarray(allowed,int)
            prev=last.get(k)
            decision=base[q,prev] if prev is not None else raw[q,column]>0.
            history=streak.get(k,np.zeros(len(base),int))[q]
            signals=[own.get((i,k),(-1,.5)) for i in q]
            sensor=np.asarray([support[i,k] for i in q])
            prior=independent[q]-sensor
            rate=(prior[:,0]+1.)/(prior.sum(1)+2.)
            changes=select(key,t,k,q,len(old),np.column_stack((decision,history)),raw[np.ix_(q,same)],signals,rate,fps)
            schedule[t]=dict(site,ORIGINAL=old,**changes)
        for (q,k),p in arrived.items():
            own[q,k]=(t,p)
            if p<=.10 or p>=.90:
                bucket=0 if p>=.90 else 1
                independent[q,bucket]+=1.
                support[q,k][bucket]+=1.
        for k,j in here.items():
            prior=streak.get(k,np.zeros(len(base),int))
            conflict=base[:,j]!=(raw[:,j]>0)
            streak[k]=np.where(conflict,prior+1,0)
        previous_t=t
        last=here
    return schedule


def plan_one(card):
    guard=gaze.generation_guard()
    key=card['key']
    target,md,obs,base,text,_,z=inputs(card)
    sites,kinds,qt,roots=addresses(card,target,md,text,z)
    raw=recent.review.atoms.margin_cube(target,gaze.PAIRS[key[:2]][0],md,key.split('/')[1])
    fps=recent.review.archive.FPS[target]
    full=stream(key,obs,base,raw,sites,kinds,qt,roots,fps)
    mask=obs[:,0]<=(obs[0,0]+obs[-1,0])//2
    half=stream(key,obs[mask],base[:,mask],raw[:,mask],sites,kinds[mask],qt,roots,fps)
    assert half=={t:r for t,r in full.items() if t<=obs[mask,0].max()} and not guard
    assert len(full)==len(sites)
    record=OUT/'plans'/key/'seal.json'
    write(record,dict(card=card,queries=len(text),schedule=full,GT_open_attempts=0,
          questions=sum(len(v['old']) for v in full.values()),visual=(100 if target=='KITTI-V2' else 64)*len(full)))
    return key,pin(record)


def prepare():
    prior,kit,roster,e=map(read,(PRIOR,KITTI,ROSTER,recent.OUT/'evidence.json'))
    assert not any(x['GT_open_attempts'] for x in (prior,kit,roster,e))
    lookup={verify(pair)['key']:pair for pair in prior['units'].items()}
    batch=[]
    for key in lookup:
        funding=kit['units'][key] if key[:2] in ('C2','C5') else e['units'][key]
        batch.append(dict(key=key,prior=lookup[key],funding=funding,original=roster['units'][key]))
    with ProcessPoolExecutor(16) as pool:
        rows=dict(pool.map(plan_one,batch))
    assert len(rows)==148 and sum(verify(v)['queries'] for v in rows.values())==3506
    write(OUT/'plan.json',dict(units=rows,inputs=dict(map(pin,(PRIOR,KITTI,ROSTER,recent.OUT/'evidence.json',OUT/'PROTOCOL.md'))),
              GT_open_attempts=0))
    print('SEALED SAME-LOCATION QUERY PURCHASES',len(rows),flush=True)


def diagnose_unit(stamp):
    from scripts.a800_face_proxy_risk import truth

    plan=verify(stamp)
    card=plan['card']
    key=card['key']
    d,v=key.split('/')
    target,md,obs,base,text,prior,z=inputs(card)
    _,kinds,qt,roots=addresses(card,target,md,text,z)
    y=truth(md,target,v)
    now_plan={int(t):r for t,r in plan['schedule'].items()}
    fps=recent.review.archive.FPS[target]
    scoped={a:np.zeros_like(base) for a in ARMS}
    labels={a:np.zeros_like(base) for a in ARMS}
    history={a:{} for a in ARMS}
    forever={}
    segment={}
    previous_loc={}
    physical={}
    previous=-100
    exposure=defaultdict(Counter)
    for t,cols in gaze.by_frame(obs).items():
        where={int(obs[j,1]):int(j) for j in cols}
        live=where.keys() & previous_loc.keys() if t==previous+1 else set()
        recent_roots=roots.get(t,{})
        for (q,k),score in recent_roots.items():
            if k not in where:
                raise AssertionError((key,t,k))
            observed=y[q,where[k]]
            forever[q,k]=t,bool(observed),score
            physical[k]=t
        for k,j in where.items():
            if k not in live:
                segment[k]=t
            for q in np.flatnonzero(base[:,j]!=y[:,j]):
                q=int(q)
                address=q,k
                old=forever.get(address)
                cls='all' if target!='KITTI-V2' else {0:'other',1:'car',2:'pedestrian'}[int(qt[q])]
                if address in recent_roots:
                    case='same_frame'
                elif old is None:
                    case='only_other_query' if k in physical else 'no_causal_exposure'
                elif old[0]<segment[k]:
                    case='past_visit'
                elif t-old[0]<2*fps:
                    case='fresh_lt_2s'
                elif t-old[0]<10*fps:
                    case='2_to_10s'
                else:
                    case='expired_ge_10s'
                row=exposure[cls+'/'+case]
                row['fp' if base[q,j] else 'fn']+=1
                if old is not None:
                    row['prior_at_purchase_label_matches_now']+=bool(old[1]==y[q,j])
                    row['prior_at_purchase_label_changed']+=bool(old[1]!=y[q,j])
                    sign=recent.review.label(old[2])
                    row['old_teach_correct_at_acquisition']+=bool(sign and (sign>0)==old[1])
                    row['old_teacher_equivocal']+=sign==0
        for a,state in history.items():
            for q,k in list(state):
                at,_=state[q,k]
                if k not in live or t-at>=10*fps or (q,k) in recent_roots:
                    del state[q,k]
            site=now_plan.get(t)
            if site is not None:
                k=site['k']
                for q in site[a]:
                    assert (q,k) not in recent_roots
                    state[q,k]=(t,bool(y[q,where[k]]))
            for (q,k),(_,value) in state.items():
                scoped[a][q,where[k]]=True
                labels[a][q,where[k]]=value
        segment={k:segment[k] for k in where}
        previous_loc=where
        previous=t
    masks={}
    audit={}
    for a,ok in scoped.items():
        masks[a+'_ANSWER']=np.where(ok,labels[a],base)
        masks[a+'_ROW']=np.where(ok,y,base)
        audit[a]=dict(coverage=int(ok.sum()),captured_fp=int((ok&base&~y).sum()),
                      captured_fn=int((ok&~base&y).sum()),
                      wrong_after_anchor=int(np.count_nonzero(ok & (labels[a]!=y))))
    baseline=prior['tasks']['LOW']
    tasks={'BASE':baseline}
    hashes={'BASE':prior['pins']['LOW']}
    for a,x in masks.items():
        if np.array_equal(x,base):
            tasks[a],hashes[a]=baseline,hashes['BASE']
        else:
            where=OUT/'oracle'/key/a
            gaze.seal_mask(where,md,x.ravel(),target=target,model=gaze.PAIRS[d][0],method=a,
                GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                extra=dict(offline_oracle_uses_GT=True,scope_sha=stamp[1]))
            tasks[a]=dict(folder=str(where),method=a,pair=d,video=v)
            hashes[a]=sha(where/'predictions_seal.json')
    f=OUT/'oracle'/key/'oracle_seal.json'
    write(f,dict(key=key,tasks=tasks,pins=hashes,offline_oracle=True,exposure=exposure,edits=audit,
                 questions=plan['questions'],visual=plan['visual'],scope=stamp))
    return key,pin(f)


def oracle():
    p=OUT/'plan.json'
    z=read(p)
    assert not z['GT_open_attempts'] and len(z['units'])==148
    assert all(sha(Path(f))==h for f,h in z['inputs'].items())
    with ProcessPoolExecutor(16) as pool:
        parts=dict(pool.map(diagnose_unit,z['units'].values()))
    write(OUT/'before_oracle.json',dict(units=parts,plan=pin(p),offline_oracle=True))
    print('SEALED ORACLE DIAGNOSTICS',len(parts),flush=True)


def evaluate():
    from scripts.a800_face_dividend_neighbors import uncached_oracle
    from scripts.a800_face_visual_credit_validation import cluster

    start=perf_counter()
    docket=OUT/'before_oracle.json'
    plan=read(docket)
    assert plan['offline_oracle'] and len(plan['units'])==148
    verify(plan['plan'])
    units={k:verify(v) for k,v in plan['units'].items()}
    local,orig={},{}
    for u in units.values():
        assert u['offline_oracle']
        for m,t in u['tasks'].items():
            path=official.stamp_for(t)
            assert u['pins'][m]==sha(path)
            (local if path.is_relative_to(OUT) else orig)[Path(t['folder'])]=t
    with ProcessPoolExecutor(24) as pool:
        exact={f:sha(Path(f)/'official_completion.json') for f in pool.map(uncached_oracle,local.values())}
    numbers,uncertainty={},{}
    summary=defaultdict(Counter)
    exposed=defaultdict(lambda:defaultdict(Counter))
    capture=defaultdict(lambda:defaultdict(Counter))
    with TemporaryDirectory(prefix='tta-exposure-eval-',dir='/dev/shm') as folder:
        tasks={}
        for dest,t in orig.items():
            path=official.stamp_for(t)
            x=official.compact.rehydrate(t,Path(folder)/sha(path)[:16])
            if path.name=='packed.json':
                assert official.context.balance.restore_official(t,x)
            tasks[dest]=x
        tasks.update(local)
        for d,(_,target) in gaze.PAIRS.items():
            packets=[v for k,v in units.items() if k.startswith(d+'/')]
            row,video={},{}
            for m in packets[0]['tasks']:
                arm=[tasks[Path(u['tasks'][m]['folder'])] for u in packets]
                row[m],video[m],error=official.fair.result(arm)
                assert error==0.
            numbers[d]=row
            if target!='KITTI-V2':
                uncertainty[d]=cluster(video,row,[('DISPUTE_ANSWER','ORIGINAL_ANSWER'),('DISPUTE_ANSWER','UNIFORM_ANSWER'),
                    ('DISPUTE_ANSWER','BASE'),('DISPUTE_ROW','ORIGINAL_ROW')])
            for u in packets:
                summary[d].update(questions=u['questions'],visual=u['visual'],units=1)
                for k,z in u['exposure'].items():
                    exposed[d][k].update(z)
                for k,z in u['edits'].items():
                    capture[d][k].update(z)
    macro={m:float(np.mean([x[m]['HOTA'] for x in numbers.values()])) for m in next(iter(numbers.values()))}
    gate=macro['DISPUTE_ANSWER']>=48.819819 and min(macro['DISPUTE_ANSWER']-macro[x+'_ANSWER'] for x in ('ORIGINAL','UNIFORM'))>=.20
    write(OUT/'RESULT.json',dict(metrics=numbers,macro=macro,counts=summary,exposure=exposed,coverage=capture,
          oracle_seal=pin(docket),GT_free_plan=plan['plan'],official=exact,exact_error=0.,seconds=perf_counter()-start,
          graduate=gate,intervals=uncertainty,offline_oracle=True))
    print('EXPOSURE OFFICIAL',macro,'real acquisition gate',gate,flush=True)


if __name__=='__main__':
    name=sys.argv[1]
    if name not in ('prepare','oracle','evaluate'):
        raise ValueError(name)
    globals()[name]()
