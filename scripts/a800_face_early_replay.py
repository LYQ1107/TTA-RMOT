"""Replay cached early scene evidence, sink teacher responses and score official masks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

import a800_face_early_branch as s

OUT=s.OUT
ARMS=('EARLY_RAW','EARLY_CORRECTED','EARLY_SHAM','SOURCE','HALF','EVOLVE')
METHODS=(*ARMS,'EARLY_NATIVE','BASE_AT_EARLY')
PRIOR=4.
DELTA=float(np.log(2.))


def features(row):
    x=np.asarray(row['logits'])
    assert x.shape==(len(row['q'])+1,5)
    raw=x[:1,1:]-x[1:,1:]
    raw+=x[1:,0,None]-x[0,0]
    support=x[1:,0,None]-x[1:,1:]
    np.testing.assert_allclose(raw,support-(x[0,0]-x[0,1:]),atol=1e-12)
    return support,raw,np.roll(raw,1,axis=1),expit(x[1:,0])


def events(rows):
    proposed=defaultdict(dict)
    for e in rows:
        scores,norm,wrong,scene=features(e)
        for i,q in enumerate(e['q']):
            for j,identity in enumerate(e['tracks']):
                ballot=np.array([scores[i,j],norm[i,j],wrong[i,j],scene[i],1.])
                address=(q,identity)
                group=proposed[e['t']]
                if address not in group:
                    group[address]=ballot
                else:
                    group[address]+=ballot
    return {t:{k:x[:-1]/x[-1] for k,x in v.items()} for t,v in proposed.items()}


class Correctness:
    """One online least-squares fit per class, subtracting the scored track."""
    def __init__(self):
        self.total=defaultdict(lambda:np.zeros(3))
        self.records=defaultdict(lambda:np.zeros(3))
        self.used=set()

    def weights(self,cls,tracks):
        total=self.total[cls]
        histories=np.array([total-self.records[cls,k] for k in tracks])
        numer=histories[:,1]
        denom=histories[:,2]
        return np.clip(numer/(PRIOR+denom),0,1)

    def update(self,cls,query,track,p_source,p_early,target_probability):
        key=query,track
        if key in self.used:
            return False
        self.used.add(key)
        change=p_early-p_source
        result=np.array([1.,(target_probability-p_source)*change,change*change])
        self.total[cls]+=result
        self.records[cls,track]+=result
        return True


def assign(row,base,scores,ids):
    keep=int(base.sum())
    place=np.lexsort((ids,-scores))
    row[:]=False
    row[place[:keep]]=True
    return row


def replay(obs,reference,raw,classes,roots,purchased,fps):
    outputs={a:reference.copy() for a in METHODS}
    requests=events(purchased)
    fit=Correctness()
    state={}
    before=set()
    previous=None
    stats=Counter()
    for t,packed in s.gaze.by_frame(obs).items():
        candidates={int(obs[j,1]):int(j) for j in packed}
        now=set(candidates)
        if previous is None or t!=previous+1:
            state.clear()
        else:
            for missing in before-now:
                state.pop(missing,None)
        before,previous=now,t
        blocked=roots.get(t,{})
        considered=defaultdict(list)
        pending=[]
        for (q,k),z in requests.get(t,{}).items():
            j=candidates[k]
            source=expit(raw[q,j])
            calibrated=expit(raw[q,j]+z[1])
            pending.append((k,q,(t,source,calibrated)))
            if (q,k) not in blocked:
                considered[q].append((k,j,z,source,calibrated))
        for q,group in considered.items():
            ids=np.asarray([k for k,_,_,_,_ in group])
            where=np.asarray([j for _,j,_,_,_ in group])
            z=np.asarray([row for _,_,row,_,_ in group])
            base=reference[q,where]
            stats['cells']+=len(where)
            if 0<base.sum()<len(base):
                s0,e0=np.asarray([(ps,pe) for _,_,_,ps,pe in group]).T
                w=fit.weights(classes[q],ids)
                for a,values in zip(ARMS,(*z[:,:3].T,s0,.5*(e0+s0),s0+w*(e0-s0)),strict=True):
                    if a=='EVOLVE' and not w.any():
                        continue
                    out=np.empty(len(where),bool)
                    outputs[a][q,where]=assign(out,base,values,ids)
                stats.update(lists=1,evolve_positive=int((w>0).sum()),evolve_available=len(w),
                             weights=float(w.sum()),weight_0_to_10=int(((w>0)&(w<=.10)).sum()),
                             weight_10_to_25=int(((w>.10)&(w<=.25)).sum()),weight_above_25=int((w>.25).sum()))
                stats['max_weight']=max(stats['max_weight'],float(w.max()))
            keep=base.copy()
            keep[(z[:,3]<=.1)&(z[:,1]<=0)]=False
            keep[(z[:,3]>=.9)&(z[:,1]>=DELTA)]=True
            outputs['EARLY_NATIVE'][q,where]=keep
            if base.sum()!=keep.sum():
                free=np.asarray([j for j in packed if (q,int(obs[j,1])) not in blocked])
                fixed=int(reference[q,packed].sum())-int(reference[q,free].sum())
                desired=int(outputs['EARLY_NATIVE'][q,packed].sum())-fixed
                order=np.lexsort((obs[free,1],-raw[q,free],~reference[q,free]))
                outputs['BASE_AT_EARLY'][q,free]=False
                outputs['BASE_AT_EARLY'][q,free[order[:desired]]]=True
        for (q,k),a in blocked.items():
            old=state.get(k,{}).get(q)
            if old and 0<t-old[0]<=fps:
                count=fit.update(classes[q],q,k,old[1],old[2],a)
                stats['root_updates']+=int(count)
        for k,q,prediction in pending:
            state.setdefault(k,{})[q]=prediction
        for a in ARMS:
            np.testing.assert_array_equal(outputs[a][:,packed].sum(1),reference[:,packed].sum(1))
        np.testing.assert_array_equal(outputs['BASE_AT_EARLY'][:,packed].sum(1),
                                      outputs['EARLY_NATIVE'][:,packed].sum(1))
        for q,k in blocked:
            if k in candidates:
                j=candidates[k]
                assert all(mask[q,j]==reference[q,j] for mask in outputs.values())
    return outputs,dict(stats)


def contract():
    f=Correctness()
    for i in range(16):
        assert f.update(1,i,1,.20,.95,1.)
        assert not f.update(1,i,1,.20,.95,1.)
    assert f.weights(1,[1])[0]==0
    assert f.weights(1,[2])[0]>.5
    obs=np.array([(t,k) for t in (1,2,3,5) for k in (1,2,3,4)])
    reference=np.tile([[False,True,False,False]],(1,4))
    raw=np.zeros_like(reference,dtype=float)
    e={'q':[0],'t':1,'tracks':[1,2,3,4],'logits':[[0.,0.,0.,0.,0.],[3.,-2.,3.,3.,3.]]}
    roots={2:{(0,1):.99},3:{(0,1):.98}}
    out,stats=replay(obs,reference,raw,np.array([1]),roots,[e],2)
    np.testing.assert_equal(out['EARLY_CORRECTED'][0,:4],[True,False,False,False])
    np.testing.assert_equal(out['EVOLVE'],reference)
    assert stats['root_updates']==1
    z,_=replay(obs[:8],reference[:,:8],raw[:,:8],np.array([1]),roots,[e],2)
    for k in METHODS:
        np.testing.assert_array_equal(out[k][:,:8],z[k])
    print('PASS held-out sufficient statistics, target-after-forecast and deterministic fixed counts',flush=True)


def generate_unit(job):
    guard=s.gaze.generation_guard()
    key,design,evidence,anchor=job
    plan=s.verify(design)
    src=s.verify(plan['plan'])
    current=s.verify(anchor)
    d,v,_,target,md,obs,_,raw=s.p.metadata(src)
    n=len(md['episodes'])
    cls=np.array([s.p.intent(q['query_text'])[0] for q in md['episodes']]) if target=='KITTI-V2' else np.zeros(n,dtype=int)
    tasks={'BASE':current['tasks']['BASE']}
    parent=tasks['BASE']
    pi=current['pins']['BASE']
    original=s.official.fair.source_mask(parent,pi,md)
    paid=defaultdict(dict)
    for t,q,track,_sensor,probability,*_ in s.verify(src['clock'])['paid']:
        paid[t][q,track]=float(probability)
    now=s.verify(evidence) if evidence else None
    measurement=s.verify(now['rows']) if now else []
    assert len(measurement)==len(plan['rows'])
    fps=s.archive.FPS[target]
    stop=src['prefix_cut']
    keep=obs[:,0]<=stop
    outputs,audit=replay(obs,original,raw,cls,paid,measurement,fps)
    short,_=replay(obs[keep],original[:,keep],raw[:,keep],cls,paid,[e for e in measurement if e['t']<=stop],fps)
    folder=OUT/'tracking'/'masks'/key
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pi)
    aliases={np.packbits(original).tobytes():parent}
    for name,x in outputs.items():
        np.testing.assert_equal(x[:,keep],short[name])
        bits=np.packbits(x).tobytes()
        if bits not in aliases:
            aliases[bits]=s.official.compact.save_mask(folder/name,md,x.ravel(),card,name,parent)
        tasks[name]=aliases[bits]
    assert not guard
    return s.official.seal(folder,dict(key=key,tasks=tasks,audit=dict(evidence=evidence,plan=design,anchor=anchor,
                                                              queries=n,prefix=True,counts=audit)))


def generate():
    clock=perf_counter()
    plan,evidence,anchor=OUT/'plan.json',OUT/'evidence.json',s.BASE/'tracking'/'before_GT.json'
    registry=s.read(plan)['units']
    tape=s.read(evidence)
    parents={f'{Path(path).parent.parent.name}/{Path(path).parent.name}':(path,sha)
             for path,sha in s.read(anchor)['units'].items()}
    assert set(parents)==set(registry) and not tape['GT_open_attempts']
    work=[(key,x,tape['units'].get(key),parents[key]) for key,x in registry.items()]
    with ProcessPoolExecutor(18) as pool:
        units=dict(pool.map(generate_unit,work))
    assert len(units)==148 and sum(s.verify(x)['audit']['queries'] for x in units.items())==3506
    s.write(OUT/'tracking'/'before_GT.json',dict(units=units,totals=dict(videos=148,queries=3506),
                  sources=dict(map(s.pin,(plan,evidence,anchor,OUT/'PROTOCOL.md'))),
                  seconds=perf_counter()-clock,GT_open_attempts=0))
    print('SEALED PREDICTIONS',len(units),flush=True)


def diagnostic(pointer):
    from scripts.a800_face_proxy_risk import truth
    doc=s.verify(pointer)
    audit=doc['audit']
    design=s.verify(audit['plan'])
    if not audit['evidence']:
        return doc['key'],{}
    src=s.verify(design['source'])
    old=s.verify(src['reference'])
    records=s.verify(old['rows'])
    measured=s.verify(s.verify(audit['evidence'])['rows'])
    previous=s.verify(s.read(s.PAST/'evidence.json')['units'][doc['key']])
    late_tape=s.verify(previous['rows'])
    d,v,_,target,md,_,_,raw=s.p.metadata(s.verify(design['plan']))
    labels=truth(md,target,v)
    baseline=s.official.fair.source_mask(doc['tasks']['BASE'],doc['pins']['BASE'],md)
    out=defaultdict(Counter)
    unique=set()
    historic=set()
    for row,legacy,planned,late in zip(measured,records,design['rows'],late_tape,strict=True):
        support,corrected,sham,_=features(row)
        cols=planned['cols']
        common=legacy['queries'][0][0]
        k4,repeated=s.render.k4_common_scores(legacy,common)
        out['coverage']['k4_repeats']+=repeated
        assert (row['t'],row['tracks'],row['pixel'])==(late['t'],late['tracks'],late['pixel'])
        late_idx=1+late['q'].index(common)
        late_logits=np.array(late['scene_logit'])
        late_all=late_logits[:,None]-np.asarray(late['removed_logits'])
        late_score=late_all[late_idx]-late_all[0]
        for i,q in enumerate(row['q']):
            flags=labels[q,cols]
            k=int(baseline[q,cols].sum())
            pos=int(flags.sum())
            good={'EARLY_RAW':support[i],'EARLY_CORRECTED':corrected[i],
                  'EARLY_SHAM':sham[i],'SOURCE':raw[q,cols], 'BASE':baseline[q,cols].astype(float)}
            if q==common:
                good['K4']=k4
                good['LATE_CORRECTED']=late_score
            for subset in (('all','common') if common==q else ('all',)):
                for name,x in good.items():
                    if subset=='all' and name in ('K4','LATE_CORRECTED'):
                        continue
                    pair=x[flags,None]-x[None,~flags]
                    order=np.lexsort((row['tracks'],-x))
                    out[subset+'_'+name].update(lists=1,pairs=pos*(4-pos),mixed=int(0<pos<4),
                       hits=float((pair>0).sum()+.5*(pair==0).sum()),choices=k,top=int(flags[order[:k]].sum()))
            unique.update((q,j) for j in cols)
        historic.update((q,cols[i]) for i,q,_ in legacy['arms']['K4']['answers'])
    new=unique-historic
    out['coverage'].update(new=len(unique),old=len(historic),novel=len(new),
              new_matches=sum(bool(labels[q,j]) for q,j in new),
              new_misses=sum(bool(labels[q,j] and not baseline[q,j]) for q,j in new))
    return doc['key'],out


def evaluate():
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    folder=OUT/'tracking'
    details=s.official.evaluate(folder,methods=METHODS,expected_units=148,
                  comparisons=(*((x,'BASE') for x in METHODS),('EVOLVE','HALF'),('EARLY_CORRECTED','EARLY_SHAM')),
                  aggregate_existing=(folder/'official_receipts.json').exists())
    pred=folder/'before_GT.json'
    units=s.read(pred)['units']
    with ProcessPoolExecutor(18) as pool:
        outcomes=dict(pool.map(diagnostic,units.items()))
    collapse=defaultdict(lambda:defaultdict(Counter))
    for key,z in outcomes.items():
        for label,counts in z.items():
            collapse[key.split('/')[0]][label].update(counts)
    data=details['metrics']['native']
    authority=s.read(s.BASE/'RESULT.json')['result']['metrics']['native']
    assert all(abs(x['BASE']['HOTA']-authority[d]['BASE']['HOTA'])<1e-9 for d,x in data.items())
    macro={a:mean(x[a]['HOTA'] for x in data.values()) for a in ('BASE',*METHODS)}
    changes={d:{a:z[a]['HOTA']-z['BASE']['HOTA'] for a in METHODS} for d,z in data.items()}
    cond=dict(native=macro['EARLY_NATIVE']-macro['BASE'],
              domains=sum(x['EARLY_NATIVE']>0 for x in changes.values()),
              kitti=max(changes[x]['EARLY_NATIVE'] for x in ('C2','C5')),
              fixed=max(macro[k] for k in ('EARLY_CORRECTED','EVOLVE'))-max(macro['BASE'],macro['EARLY_SHAM']))
    passed=cond['native']>=.30 and cond['domains']>=4 and cond['kitti']>=.25 and cond['fixed']>0
    s.write(OUT/'RESULT.json',dict(result=details,macro=macro,changes=changes,check=cond,promote=passed,
                     diagnostics=collapse,by_video=outcomes,predictions=s.pin(pred)))
    print('OFFICIAL',macro,cond,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
