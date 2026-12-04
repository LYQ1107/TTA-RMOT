"""Causal replay and separately evaluated official results for shared scene evidence."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

import a800_face_crop_ablation_scope as s

OUT=s.OUT
METHODS=s.METHODS
ARMS=('ATTENTION','RAW','CORRECTED','SHAM')


def scene_scores(row):
    logits=np.asarray(row['scene_logit'])
    d=logits[:,None]-np.asarray(row['removed_logits'])
    assert d.shape==(len(row['q'])+1,4)
    corr=d[1:]-d[0]
    return np.stack((np.asarray(row['mass'])[1:],d[1:],corr,np.roll(corr,1,axis=1)),axis=-1),expit(logits[1:])


def as_events(rows):
    sums=defaultdict(dict)
    for z in rows:
        t=z['t']
        scores,p=scene_scores(z)
        for i,q in enumerate(z['q']):
            for j,k in enumerate(z['tracks']):
                item=np.r_[scores[i,j],p[i],1.]
                address=(q,k)
                if address not in sums[t]:
                    sums[t][address]=item
                else:
                    sums[t][address]+=item
    return {t:{a:r[:-1]/r[-1] for a,r in group.items()} for t,group in sums.items()}


def priority(facets, reference, ids, place):
    k=int(reference.sum())
    # A tied neural score uses the track ID; the spatial score makes no existence assumption.
    order=np.lexsort((ids,-facets[:,place]))
    mask=np.zeros(len(reference),dtype=bool)
    mask[order[:k]]=True
    return mask


def replay(obs, baseline, ranks, existing, rows, fps, audit=False):
    events=as_events(rows)
    answers={m:baseline.copy() for m in METHODS}
    history={}
    last=None
    carry=set()
    counts=Counter()
    for t,cols in s.gaze.by_frame(obs).items():
        active={int(obs[j,1]):int(j) for j in cols}
        if last is None or t!=last+1:
            history.clear()
        else:
            for k in carry-active.keys():
                history.pop(k,None)
        last=t
        carry=set(active)
        local=events.get(t,{})
        paid=existing.get(t,set())
        scene=defaultdict(list)
        for (q,k),r in local.items():
            history.setdefault(k,{})[q]=(t,r)
            if (q,k) not in paid:
                scene[q].append((k,r))
        for q,root in scene.items():
            ids=np.array([k for k,_ in root])
            ix=np.array([active[k] for k,_ in root])
            directions=np.array([r for _,r in root])
            if baseline[q,ix].any() and not baseline[q,ix].all():
                for a,mode in enumerate(ARMS):
                    answers[mode][q,ix]=priority(directions,baseline[q,ix],ids,a)
                counts['point_lists']+=1
            present=answers['CORRECTED_NATIVE'][q,ix].copy()
            present[directions[:,-1]<=.1]=False
            present[(directions[:,-1]>=.9)&(directions[:,2]>=s.THRESHOLD)]=True
            answers['CORRECTED_NATIVE'][q,ix]=present
            counts['at_observed_cells']+=len(ix)
            if np.count_nonzero(present)!=baseline[q,ix].sum():
                open_positions=[j for j in cols if (q,int(obs[j,1])) not in paid]
                locked_selected=sum(bool(baseline[q,j]) for j in cols if (q,int(obs[j,1])) in paid)
                desired=int(answers['CORRECTED_NATIVE'][q,cols].sum())-locked_selected
                if open_positions:
                    pool=np.asarray(open_positions,dtype=int)
                    selected=np.lexsort((obs[pool,1],-ranks[q,pool],~baseline[q,pool]))[:desired]
                    answers['BASE_AT_CORRECTED'][q,pool]=False
                    answers['BASE_AT_CORRECTED'][q,pool[selected]]=True
        group=defaultdict(list)
        for k,data in list(history.items()):
            for q,(at,evidence) in list(data.items()):
                if t-at>fps:
                    del data[q]
                    continue
                if (q,k) not in paid:
                    group[q].append((k,evidence[2]))
        for q,options in group.items():
            ids=np.array([i for i,_ in options])
            cols2=np.array([active[k] for k in ids])
            if len(cols2)<2 or not baseline[q,cols2].any() or baseline[q,cols2].all():
                continue
            values=np.array([score for _,score in options])[:,None]
            answers['CORRECTED_HOLD'][q,cols2]=priority(values,baseline[q,cols2],ids,0)
            counts['hold_lists']+=1
        if audit:
            for name in METHODS[:5]:
                np.testing.assert_array_equal(answers[name][:,cols].sum(1),baseline[:,cols].sum(1))
            np.testing.assert_array_equal(answers['BASE_AT_CORRECTED'][:,cols].sum(1),
                                          answers['CORRECTED_NATIVE'][:,cols].sum(1))
            for q,k in paid:
                if k in active:
                    j=active[k]
                    assert all(x[q,j]==baseline[q,j] for x in answers.values())
    return answers,dict(counts)


def contract():
    obs=np.array([(t,i) for t in (1,2,4) for i in (1,2,3,4)])
    base=np.tile([[False, True, False, False]],(1,3))
    raw=np.zeros_like(base,dtype=float)
    p={'q':[0],'t':1,'tracks':[1,2,3,4],'removed_logits':[[0.,0.,0.,0.],[0.,3.,3.,3.]],
       'mass':[[.1,.1,.1,.1],[.25,.5,.1,.15]],'scene_logit':[0.,3.]}
    out,checks=replay(obs,base,raw,{},[p],2,True)
    np.testing.assert_equal(out['CORRECTED_HOLD'],[[True,False,False,False,True,False,False,False,False,True,False,False]])
    np.testing.assert_equal(out['SHAM'],base)
    kept,_=replay(obs,base,raw,{1:{(0,2)}},[p],2,True)
    assert kept['CORRECTED'][0,1]
    short,_=replay(obs[:8],base[:,:8],raw[:,:8],{},[p],2,True)
    for name in METHODS:
        np.testing.assert_equal(short[name],out[name][:,:8])
    assert checks['point_lists']==1 and checks['hold_lists']==2
    print('PASS absorbing gaps, protected roots, count match and causal prefix',flush=True)


def generate_unit(inputs):
    guard=s.gaze.generation_guard()
    key,plan,receipt,base_pin=inputs
    design=s.verify(plan)
    trial=s.verify(receipt) if receipt else None
    base_task=s.verify(base_pin)
    r=s.verify(design['plan'])
    d,v,_,target,md,obs,_,raw=s.metadata(r)
    tasks={'BASE':base_task['tasks']['BASE']}
    baseline=s.official.fair.source_mask(tasks['BASE'],base_task['pins']['BASE'],md)
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=base_task['pins']['BASE'])
    rows=s.verify(trial['rows']) if trial else []
    assert len(rows)==len(design['rows'])
    cut=r['prefix_cut']
    inn=obs[:,0]<=cut
    paid=defaultdict(set)
    for t,q,k,*_ in s.verify(r['clock'])['paid']:
        paid[t].add((q,k))
    new,audit=replay(obs,baseline,raw,paid,rows,s.archive.FPS[target],True)
    half,_=replay(obs[inn],baseline[:,inn],raw[:,inn],paid,[a for a in rows if a['t']<=cut],s.archive.FPS[target])
    folder=OUT/'tracking'/'masks'/key
    seen={np.packbits(baseline).tobytes():tasks['BASE']}
    for name,data in new.items():
        np.testing.assert_array_equal(half[name],data[:,inn])
        z=np.packbits(data).tobytes()
        if z not in seen:
            seen[z]=s.official.compact.save_mask(folder/name,md,data.ravel(),card,name,tasks['BASE'])
        tasks[name]=seen[z]
    assert not guard
    return s.official.seal(folder,dict(key=key,tasks=tasks,audit=dict(evidence=receipt,plan=plan,base=base_pin,
                                                       queries=len(md['episodes']),prefix=True,counts=audit)))


def generate():
    start=perf_counter()
    plan,evidence,formal=OUT/'plan.json',OUT/'evidence.json',s.FORMAL/'tracking'/'before_GT.json'
    claims=s.read(evidence); design=s.read(plan)
    keys={
       f'{Path(f).parent.parent.name}/{Path(f).parent.name}':(f,h) for f,h in s.read(formal)['units'].items()}
    assert set(keys)==set(design['units']) and not claims['GT_open_attempts']
    jobs=[(k,z,claims['units'].get(k),keys[k]) for k,z in design['units'].items()]
    with ProcessPoolExecutor(18) as pool:
        units=dict(pool.map(generate_unit,jobs))
    assert len(units)==148 and sum(s.verify(u)['audit']['queries'] for u in units.items())==3506
    s.write(OUT/'tracking'/'before_GT.json',dict(units=units,
       totals=dict(videos=148,queries=3506),GT_open_attempts=0,seconds=perf_counter()-start,
       sources=dict(map(s.pin,(plan,evidence,formal,OUT/'PROTOCOL.md')))))
    print('PREDICTIONS SEALED',len(units),flush=True)


def diagnostic(stamp):
    from scripts.a800_face_proxy_risk import truth
    u=s.verify(stamp)
    design=s.verify(u['audit']['plan'])
    if not u['audit']['evidence']:
        return design['key'], {}
    trial=s.verify(u['audit']['evidence'])
    old=s.verify(design['reference'])
    source=s.verify(design['plan'])
    d,v,_,target,md,_,_,raw=s.metadata(source)
    y=truth(md,target,v)
    base=s.official.fair.source_mask(u['tasks']['BASE'],u['pins']['BASE'],md)
    notes=defaultdict(Counter)
    unique=set()
    old_unique=set()
    for record,r,legacy in zip(s.verify(trial['rows']),design['rows'],s.verify(old['rows']),strict=True):
        a,_=scene_scores(record)
        q=record['q']; ids=record['tracks']; cols=r['cols']
        labels=y[np.ix_(q,cols)]
        nominal=base[np.ix_(q,cols)]
        common=legacy['queries'][0][0]
        j=q.index(common)
        historic,repeated=s.view.k4_common_scores(legacy,common)
        notes['same_as_k4_coverage']['repeated_k4_answers']+=repeated
        for i,key in enumerate(q):
            values={m:a[i,:,j0] for j0,m in enumerate(ARMS)}
            values['SOURCE']=raw[key,cols]
            values['BASE']=nominal[i].astype(float)
            values['K4']=historic if i==j else None
            for scope in ('all','same_as_k4') if i==j else ('all',):
                flags=labels[i]
                n=np.count_nonzero(flags)*(len(flags)-np.count_nonzero(flags))
                k=int(nominal[i].sum())
                z=notes[scope+'_coverage']
                z.update(lists=1,positives=int(flags.sum()),mixed=int(bool(n)))
                for m,score in values.items():
                    if score is None or (scope=='all' and m=='K4'):
                        continue
                    sel=np.lexsort((ids,-score))[:k]
                    pair=score[flags,None]-score[None,~flags]
                    notes[scope+'_'+m].update(positions=k,correct_topk=int(flags[sel].sum()),
                                     pairs=n,correct_pairs=float((pair>0).sum()+.5*(pair==0).sum()))
            for col in cols:
                unique.add((key,col))
        for idx,key,_ in legacy['arms']['K4']['answers']:
            old_unique.add((key,cols[idx]))
    count=unique-old_unique
    notes['addresses'].update(new=len(unique),old=len(old_unique),new_only=len(count),
       new_only_matches=sum(bool(y[q,j]) for q,j in count),new_only_base_misses=sum(bool(y[q,j] and not base[q,j]) for q,j in count))
    return design['key'],notes


def evaluate():
    # Keep GT offline and bind it to the already sealed complete predictions.
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    methods = tuple(METHODS)
    pairs=tuple((x,'BASE') for x in methods)+(('CORRECTED','ATTENTION'),('CORRECTED','SHAM'))
    folder=OUT/'tracking'
    r=s.official.evaluate(folder, methods=methods, expected_units=148, comparisons=pairs,
                          aggregate_existing=(folder/'official_receipts.json').exists())
    with ProcessPoolExecutor(18) as pool:
        details=dict(pool.map(diagnostic,s.read(folder/'before_GT.json')['units'].items()))
    collapsed=defaultdict(lambda:defaultdict(Counter))
    for unit,stats in details.items():
        for k,data in stats.items():
            collapsed[unit.split('/')[0]][k].update(data)
    scores=r['metrics']['native']
    exact=s.read(s.FORMAL/'RESULT.json')['result']['metrics']['native']
    for d,table in scores.items():
        assert abs(table['BASE']['HOTA']-exact[d]['BASE']['HOTA'])<1e-9
    macro={a:mean(t[a]['HOTA'] for t in scores.values()) for a in ('BASE',*methods)}
    deltas={d:{m:r[m]['HOTA']-r['BASE']['HOTA'] for m in methods} for d,r in scores.items()}
    ok=macro['CORRECTED_NATIVE']>=macro['BASE']+.30 and sum(t['CORRECTED_NATIVE']>0 for t in deltas.values())>=4
    ok=ok and macro['CORRECTED']>max(macro['BASE'],macro['SHAM'])
    ok=bool(ok and max(deltas[k]['CORRECTED_NATIVE'] for k in ('C2','C5'))>=.25)
    s.write(OUT/'RESULT.json',dict(result=r,macro=macro,delta=deltas,mechanism=collapsed,
         by_video=details,promote=ok,predictions=s.pin(folder/'before_GT.json')))
    print('FULL OFFICIAL',macro,deltas,ok,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
