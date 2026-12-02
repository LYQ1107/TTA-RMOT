"""Review weak retained members using a protected, strictly causal clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit

from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_colour_constancy import frame_index, read_features
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_physical_nomination import OUT as PHYSICAL, descriptors, load_signal, measure
from scripts.a800_face_road_motion import OUT as ROAD
from scripts.a800_face_team_side_diagnostic import OUT as TEAM
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, seal_mask,
)

NAME='face_rebuttal_roster_20261202'
OUT=CLOCK.parent/NAME
ARMS=('DONOR','UNIFORM','SOURCE','REBUTTAL','SHAM')
POSITIVE=.90


def contrast(rules, physical, obs, cols, types):
    real=np.full(len(cols),np.nan)
    sham=np.full(len(cols),np.nan)
    if rules:
        for kind in np.unique(types[cols]):
            members=np.flatnonzero(types[cols]==kind)
            if len(members)<2:
                continue
            p=measure(rules,cols[members],physical)
            local=members[np.isfinite(p)]
            p=p[np.isfinite(p)]
            if len(local)>1 and np.ptp(p)>1e-8:
                real[local]=p.max()-p
                by_track=local[np.argsort(obs[cols[local],1])]
                sham[by_track]=np.roll(real[by_track],1)
    return real,sham


def cheap_risk(strength,leftover):
    return np.where(np.isfinite(leftover),.5*(strength+leftover),strength)


def schedule(video, obs, base, source, actions, rules, types, physical, ttl):
    frames=frame_index(obs)
    batches=defaultdict(list)
    for t,q,k,prob,view in actions:
        batches[t].append((q,k,prob,view))
    seen_positive={}
    prev={}
    before=np.empty((len(base),0),int)
    last=-2
    output=[]
    for t,cols in frames.items():
        live=obs[cols,1]
        age=np.zeros((len(base),len(cols)),dtype=np.int16)
        if t==last+1:
            local=[(i,prev[k]) for i,k in enumerate(live) if k in prev]
            if local:
                dst,old=np.asarray(local).T
                age[:,dst]=before[:,old]
        current=batches.get(t,())
        reserved={(q,k) for q,k,_,_ in current}
        issued={arm:set() for arm in ARMS[1:]}
        contrasts={}
        for slot,(q,donor,_,view) in enumerate(current):
            columns=np.flatnonzero(age[q]>0)
            pool=np.asarray([j for j in columns if (q,live[j]) not in reserved
                and t-seen_positive.get((q,live[j]),-10*ttl)>=ttl],int)
            arms=dict.fromkeys(ARMS,donor)
            if len(pool):
                seed=int(sha256(f'0/{video}/{t}/{q}/{slot}'.encode()).hexdigest()[:8],16)
                canon=pool[np.argsort(live[pool])]
                random=np.random.RandomState(seed).permutation(canon)
                if q not in contrasts:
                    contrasts[q]=contrast(rules[q],physical,obs,cols,types)
                phys,wrong=contrasts[q]
                r=expit(-source[q,cols[pool]])
                weight=np.sqrt(1+np.minimum(age[q,pool],ttl))
                choices={'UNIFORM':random}
                for tag,score in (('SOURCE',r),('REBUTTAL',cheap_risk(r,phys[pool])),
                                  ('SHAM',cheap_risk(r,wrong[pool]))):
                    choices[tag]=pool[np.lexsort((live[pool],-score*weight))]
                for tag,ranking in choices.items():
                    for j in ranking:
                        k=int(live[j])
                        if (q,k) not in issued[tag]:
                            arms[tag]=k
                            issued[tag].add((q,k))
                            break
            out_phys=contrasts.get(q)
            arms_physical=out_phys is not None and bool(np.any(np.isfinite(out_phys[0][pool])))
            output.append(dict(frame=t,q=q,view=view,tracks=arms,pool=int(len(pool)),
                               physics=arms_physical,kind='+'.join(x[0] for x in rules[q]) or 'unknown'))
        for q,k,p,_ in current:
            if p>=POSITIVE:
                seen_positive[q,k]=t
        before=np.where(base[:,cols],np.minimum(age+1,ttl),0)
        prev={k:i for i,k in enumerate(live)}
        last=t
    return output


def remove_with_protection(base, obs, chosen, answers, positives, ttl):
    """A verified No can affect only later visible observations of its own identity."""
    negatives=defaultdict(list)
    for x,is_true in zip(chosen,answers,strict=True):
        if not is_true:
            t,q,k=x
            negatives[t].append((q,k))
    mask=base.copy()
    active={}
    previous=-2
    for t,cols in frame_index(obs).items():
        present={int(obs[i,1]):i for i in cols}
        active={key:end for key,end in active.items() if t==previous+1 and t<end and key[1] in present}
        active.update({k:t+ttl for k in negatives[t]})
        for k in positives.get(t,()):
            active.pop(k,None)
        for q,k in active:
            mask[q,present[k]]=False
        previous=t
    return mask


def contract():
    obs=np.array([(f,t) for f in (0,1,2,4) for t in (2,5,6)])
    base=np.array([[True,True,False]*4])
    score=np.zeros_like(base,float)
    actions=[(0,0,6,.2,'crop'),(1,0,6,.2,'crop'),(2,0,2,1.,'crop')]
    rules=[()]
    dummy=(None,)*4
    s=schedule('test',obs,base,score,actions,rules,np.zeros(len(obs)),dummy,5)
    assert s[0]['tracks']['REBUTTAL']==6 and s[1]['tracks']['REBUTTAL']==2
    assert s[2]['tracks']['REBUTTAL']==5
    r=schedule('test',obs[:6],base[:,:6],score[:,:6],actions[:2],rules,np.zeros(6),dummy,5)
    assert r==s[:2]
    hold=remove_with_protection(base,obs,[(1,0,2)],[False],{2:[(0,2)]},5)
    np.testing.assert_array_equal(np.flatnonzero(base&~hold),[3])
    unprotected=remove_with_protection(base,obs,[(1,0,2)],[False],{},5)
    np.testing.assert_array_equal(np.flatnonzero(base&~unprotected),[3,6])
    np.testing.assert_allclose(cheap_risk(np.array([.4,.7]),np.array([np.nan,.1])),[.4,.4])
    pixels=np.zeros((len(obs),3,9))
    pixels[:3,0,4]=[.9,.4,.1]
    real,wrong=contrast((('color',[(0,4)]),),(pixels,None,None,None),obs,np.arange(3),np.array([1]*len(obs)))
    np.testing.assert_allclose(real,[0,.5,.8])
    np.testing.assert_allclose(wrong,[.8,0,.5])
    print('past-only roster, donor exclusion, protected answer, retention durations and gap contracts pass',flush=True)


def prepare_unit(item):
    case,name,digest=item
    guard=generation_guard()
    begin=perf_counter()
    r=Path(name)
    assert file_sha(r)==digest
    record=read(r)
    d,v,t=record['direction'],record['video'],case['target']
    assert not record['GT_open_attempts']
    old=Path(record['journal'])
    assert file_sha(old)==record['journal_sha']
    assert file_sha(Path(record['parent']['folder'])/'predictions_seal.json')==record['parent_sha']
    _,_,md,ids,obs,base,_,_=load_unit(d,v,record['parent'])
    text=Path(case['temporal_queries'])
    assert file_sha(text)==case['temporal_queries_sha256']
    q=read(text)['queries']
    assert [a['query_id'] for a in q]==list(ids)
    rules=[descriptors(a['query_text'],t) for a in q]
    middle=int((obs[:,0].min()+obs[:,0].max())//2)
    early=obs[:,0]<=middle
    data,_,photo=read_features(t,v,obs,middle)
    typ=np.zeros(len(obs),int)
    team=road=horizontal=None
    pins=dict(color=photo)
    if t=='KITTI-V2':
        bank=md['videos'][v]
        (road,obs_ref,types),pins['road']=load_signal(
            ROAD,['scores','obs','types'],v,'evidence.npz','sha','pins','seal.json')
        typ,_=typed_candidates(bank)
        np.testing.assert_array_equal(obs_ref,obs)
        np.testing.assert_array_equal(types,typ)
        with Image.open(Path(bank['image_root'])/f'{int(obs[:,0].min()):06d}.png') as im:
            width=im.width
        boxes=np.array([line.split(',')[2:6] for line in bank['lines']],float)
        horizontal=np.clip(2*(boxes[:,0]+.5*boxes[:,2])/width-1,-1,1)
    if t=='SportsMOT':
        (team,),pins['team']=load_signal(TEAM,['prefix'],v,'signals.npz','data','outputs','sealed.json')
        assert team.shape==(len(obs),)
    physical=(data[-1],team,road,horizontal)
    p_short=tuple(None if a is None else a[...,early] if j==2 else a[early]
                  for j,a in enumerate(physical))
    source=native_scores(d,v,md)
    assert source.shape==base.shape and np.isfinite(source).all()
    journal=read(old)
    assert all(a['frame_id']>=max(a['causal_frames']) for a in journal)
    clock=[(a['frame_id'],ids[a['query_id']],a['track_id'],float(a['probability']),a['view']) for a in journal]
    ttl=round(2.4*FPS[t])
    result=schedule(v,obs,base,source,clock,rules,typ,physical,ttl)
    short=schedule(v,obs[early],base[:,early],source[:,early],[z for z in clock if z[0]<=middle],
                   rules,typ[early],p_short,ttl)
    assert short==[z for z in result if z['frame']<=middle]
    assert not guard and len(result)==len(clock)==record['calls']
    out=OUT/'schedule'/d/(v+'.json')
    atomic_json(out,dict(GT_open_attempts=0,prefix=True,input=[name,digest],parent=record['parent_sha'],
                         units=len(ids),slots=result,physical=pins,wall=perf_counter()-begin))
    return str(out),file_sha(out),len(ids),len(result)


def prepare():
    guard=generation_guard()
    now=perf_counter()
    clock=CLOCK/'before_GT.json'
    root=read(clock)
    prior=read(PHYSICAL/'before_GT.json')
    assert root['GT_open_attempts']==prior['GT_open_attempts']==0 and prior['clock']==file_sha(clock)
    for x in prior['margins'].values():
        assert file_sha(Path(x['path']))==x['sha']
    cases={(x['pair'],x['evaluated_video']):x for x in cohort('full')}
    tasks=[]
    for fname,digest in root['units'].items():
        row=read(Path(fname))
        tasks.append((cases[row['direction'],row['video']],fname,digest))
    with ProcessPoolExecutor(12) as p:
        plans=list(p.map(prepare_unit,tasks))
    assert len(plans)==148 and sum(x[2] for x in plans)==3506 and sum(x[3] for x in plans)==14038
    assert not guard
    atomic_json(OUT/'before_GT.json',dict(gt=0,plans={p:h for p,h,*_ in plans},calls=14038,
                 clock=file_sha(clock),margin_hashes=prior['margins'],wall=perf_counter()-now))
    print('14038 original-clock slots across 148 retained-roster units sealed',flush=True)


def oracle_unit(task):
    from scripts.a800_face_proxy_risk import truth

    path,digest=task
    p=Path(path)
    assert file_sha(p)==digest
    req=read(p)
    assert not req['GT_open_attempts'] and req['prefix']
    fname,h=req['input']
    assert file_sha(Path(fname))==h
    old=read(Path(fname))
    d,v=old['direction'],old['video']
    m,t,md,ids,obs,base,_,_=load_unit(d,v,old['parent'])
    assert file_sha(Path(old['parent']['folder'])/'predictions_seal.json')==old['parent_sha']==req['parent']
    journal=Path(old['journal'])
    assert file_sha(journal)==old['journal_sha']
    positives=defaultdict(list)
    for row in read(journal):
        if row['probability']>=POSITIVE:
            positives[row['frame_id']].append((ids[row['query_id']],row['track_id']))
    y=truth(md,t,v)
    pointer={(int(f),int(k)):i for i,(f,k) in enumerate(obs)}
    slots=req['slots']
    midpoint=int((obs[:,0].min()+obs[:,0].max())//2)
    mask=obs[:,0]<=midpoint
    q=np.asarray([a['q'] for a in slots],int)
    stats={}
    tasks=[dict(old['parent'],method='BASE')]
    folder=OUT/'oracle'/d/v
    for a in ARMS:
        chosen=[[s['frame'],s['q'],s['tracks'][a]] for s in slots]
        col=np.asarray([pointer[f,k] for f,_,k in chosen],int)
        correct=y[q,col]
        ttl=round(2.4*FPS[t])
        out=remove_with_protection(base,obs,chosen,correct,positives,ttl)
        active=np.count_nonzero(mask[col])
        short=remove_with_protection(base[:,mask],obs[mask],chosen[:active],correct[:active],positives,ttl)
        np.testing.assert_array_equal(short,out[:,mask])
        dropped=base&~out
        donor=[s['tracks']['DONOR'] for s in slots]
        alternate=np.asarray([k!=r for (_,_,k),r in zip(chosen,donor,strict=True)],bool)
        current_parent=base[q,col]
        stats[a]=dict(calls=len(slots),retargeted=int(alternate.sum()),witness_available=sum(s['physics'] for s in slots),
                      selected_now=int(current_parent.sum()),false_now=int((~correct&current_parent).sum()),
                      true_in_replace=int((correct&alternate).sum()),false_in_replace=int((~correct&alternate).sum()),
                      true_removed=int((dropped&y).sum()),false_removed=int((dropped&~y).sum()),
                      base_false=int((base&~y).sum()),base_true=int((base&y).sum()))
        r=folder/a
        tag=a+'_ORACLE'
        seal_mask(r,md,out.ravel(),target=t,model=m,method=tag,GT_open_attempts=len(md['episodes']),
            status='SEALED_ORACLE_AFTER_GT',extra=dict(offline_oracle_uses_GT=True,schedule_sha256=digest))
        tasks.append(dict(pair=d,video=v,method=a,folder=str(r)))
    stamp=folder/'sealed.json'
    atomic_json(stamp,dict(pair=d,video=v,source=digest,tasks=tasks,stats=stats,oracle=True))
    return str(stamp),file_sha(stamp)


def oracle():
    now=perf_counter()
    pin=OUT/'before_GT.json'
    root=read(pin)
    assert not root['gt'] and len(root['plans'])==148
    with ProcessPoolExecutor(12) as p:
        paths=dict(p.map(oracle_unit,root['plans'].items()))
    atomic_json(OUT/'before_eval.json',dict(schedule=file_sha(pin),receipts=paths,wall=perf_counter()-now))
    print('sealed 740 ORACLE outputs for independent TrackEval',flush=True)


def report():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    stamp=OUT/'before_eval.json'
    root=read(stamp)
    plans=OUT/'before_GT.json'
    assert root['schedule']==file_sha(plans)
    units=[]
    for name,h in root['receipts'].items():
        p=Path(name)
        assert file_sha(p)==h
        items=read(p)
        assert items['oracle']
        units.append(items)
    tasks=[t for r in units for t in r['tasks'] if t['method']!='BASE']
    assert len(tasks)==740
    now=perf_counter()
    with ProcessPoolExecutor(14) as p:
        paths=list(p.map(oracle_evaluate,tasks))
    official=OUT/'official.json'
    atomic_json(official,dict(source=file_sha(stamp),
            receipts={p:file_sha(Path(p)/'official_completion.json') for p in paths},wall=perf_counter()-now))
    rows,details,zero={},{},[]
    for d,(_,target) in PAIRS.items():
        subset=[x for x in units if x['pair']==d]
        metrics={}
        clusters=defaultdict(dict)
        for a in ('BASE',*ARMS):
            tt=[t for x in subset for t in x['tasks'] if t['method']==a]
            data,stats,err=result(tt)
            zero.append(err)
            metrics[a]=data
            for v,w in stats.items():
                code=v.rsplit('_c',1)[0] if target=='SportsMOT' else v
                clusters[code][a]=clusters[code].get(a,np.zeros_like(w))+w
        rows[d]=metrics
        grouped={}
        for a in ARMS:
            c=Counter()
            for x in subset:
                c.update(x['stats'][a])
            grouped[a]=dict(c)
        details[d]=dict(events=grouped,paired={a:intervals(clusters,'REBUTTAL',a,target=='KITTI-V2')
                    for a in ('BASE','DONOR','UNIFORM','SOURCE','SHAM')})
    macro={a:float(np.mean([x[a]['HOTA'] for x in rows.values()])) for a in ('BASE',*ARMS)}
    effects={a:macro['REBUTTAL']-macro[a] for a in ('DONOR','SOURCE')}
    n=sum(r['events']['REBUTTAL']['false_removed']>r['events']['SOURCE']['false_removed'] and
          r['events']['REBUTTAL']['true_removed']<=r['events']['SOURCE']['true_removed'] for r in details.values())
    passed=min(effects.values())>=.2 and n>=4
    costs=dict(plan=read(plans)['wall'],oracle=root['wall'],official=read(official)['wall'],
               new_calls=0,new_gpu=0)
    output=dict(metrics=rows,macro=macro,detail=details,effects=effects,consistent_wins=n,passed=passed,
                costs=costs,max_error=max(zero),official=file_sha(official),plan=file_sha(plans),units=units)
    atomic_json(PUBLIC/(NAME+'.json'),output)
    fields=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50')
    keys=('calls','retargeted','selected_now','false_now','true_in_replace','false_in_replace',
          'true_removed','false_removed','base_false','base_true')
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 父名单内误选提议与原时钟的可修正空间',
        f'全 148 个单元、3,506 表达、14,038 个原询问槽。生成 GT 打开 0 次。先封存提议，再构造完美回答诊断。'
        f'官评独立数值复算最大误差 {max(zero):.12g}。真实核验准入 {passed}。',
        table(['方法','六向 HOTA'],list(macro.items())),
        table(['方向','方法',*fields],[[d,a,*[z[k] for k in fields]]
               for d,s in rows.items() for a,z in s.items()]),
        table(['方向','方法',*keys],[[d,a,*[z[k] for k in keys]]
               for d,r in details.items() for a,z in r['events'].items()]),
        table(['方向','REBUTTAL 减去','HOTA 差','95% 区间'],
              [[d,a,z['delta'],z['ci95']] for d,r in details.items() for a,z in r['paired'].items()]),
        f'选址、ORACLE 构造和官评分别为 {costs["plan"]:.2f} / {costs["oracle"]:.2f} / {costs["official"]:.2f} 秒。'
        '该实验未采购新教师，GT 生成的事后名单仅作诊断，尚未测量真实视觉 token 或冷启动。',
        '[预登记](face_rebuttal_roster_protocol_20261202.md) · [机器表](face_rebuttal_roster_20261202.json)',
    ])+'\n')
    print(macro,effects,n,passed,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('contract','prepare','oracle','report'))
    globals()[cli.parse_args().phase]()
