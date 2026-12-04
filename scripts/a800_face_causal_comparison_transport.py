"""Compare already paid same-query single crops carried to a common causal clock."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import argparse

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.special import expit, logit

import a800_face_original_purchase as crop

OUT=Path('/dev/shm/face_causal_comparison_transport_20261204')
REAL=crop.OUT/'tracking'/'before_GT.json'
KIT=crop.OUT/'evidence.json'
OTHER=crop.prior.recent.OUT/'evidence.json'
MODES=('ABS','TRANSPORT','RSI')
read,write,verify,pin,sha=crop.read,crop.write,crop.verify,crop.pin,crop.sha
gaze,official=crop.gaze,crop.official
review=crop.prior.recent.review


def inputs(task,source):
    parent=verify(task)
    d,v=parent['key'].split('/')
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    mask=official.fair.source_mask(parent['tasks']['CROP_10'],parent['pins']['CROP_10'],md)
    raw=review.atoms.margin_cube(target,model,md,v)
    report=verify(source)
    assert not parent['GT_open_attempts'] and not report['GT_open_attempts']
    if target=='KITTI-V2':
        prep=verify(report['plan'])
        card=prep['card']
        txt=[r['query_text'] for r in md['episodes']]
        funding=verify(card['funding'])
        _,kind,_,root=crop.prior.addresses(card,target,md,txt,funding)
        values={r['t']:[(q,r['k'],p) for q,p in zip(r['queries'],r['prob'],strict=True)] for r in verify(report['data'])}
    else:
        values={}
        root={}
        for f in verify(report['data']):
            r=f['arms']['RANDOM']
            values[f['t']]=r['extra']
            root[f['t']]={(q,k):p for q,k,p in r['roots']}
        kind=np.ones(len(obs),int)
    return md,obs,mask,raw,np.asarray(kind),root,values,review.archive.FPS[target]


def swaps(pairs):
    taken=set()
    chosen=[]
    for value,a,b in sorted(pairs,key=lambda z:(-z[0],z[1],z[2])):
        if value>np.log(2.) and not (a in taken or b in taken):
            taken.update((a,b))
            chosen.append((a,b))
    return chosen


class Feedback:
    """Cache reproducible one-time wins from distinct historical real tracks and queries."""
    def __init__(self):
        self.rows={}

    def record(self,v,q,a,b,gain):
        pair=(v,q,min(a,b),max(a,b))
        if pair in self.rows:
            return False
        self.rows[pair]=gain
        return True

    def prefer(self,v,q,a,b):
        pairs=set()
        gain=0.
        for (v0,q0,k0,k1),value in self.rows.items():
            if q==q0 or (v0==v and (a in (k0,k1) or b in (k0,k1))):
                continue
            pair=v0,k0,k1
            if pair in pairs:
                continue
            pairs.add(pair)
            gain+=value
        return len(pairs)>=4 and gain>0.


def replay(key,obs,base,raw,kind,root,answers,text,fps,learner):
    _,v=key.split('/')
    outputs={a:base.copy() for a in MODES}
    registry={}
    past={}
    ancestry=set()
    previous=None
    waiting={}
    stats=Counter()
    edges=[]
    for t,cols in gaze.by_frame(obs).items():
        now={int(obs[j,1]):int(j) for j in cols}
        alive=now.keys()&ancestry if previous is not None and t==previous+1 else set()
        for table in (registry,past):
            for cell,(at,*_) in list(table.items()):
                if cell[1] not in alive or t-at>2*fps:
                    del table[cell]
        direct=root.get(t,{})
        for cell in direct:
            registry.pop(cell,None)
            past.pop(cell,None)
        for q,k,p in answers.get(t,()):
            assert (q,k) not in direct and k in now
            n=float(logit(np.clip(p,1e-6,1-1e-6)))
            j=now[k]
            registry[q,k]=(t,n,float(raw[q,j]))
            past[q,k]=(t,n)
        stale=[]
        feedback=[]
        for (q,a,b),(t0,p0,p1) in waiting.items():
            if t-t0>2*fps or a not in alive or b not in alive:
                stale.append((q,a,b))
            elif (q,a) in past and (q,b) in past:
                ma,ea=past[q,a]
                mb,eb=past[q,b]
                if min(ma,mb)>t0 and abs(ma-mb)<=fps:
                    target=float(expit(ea-eb))
                    gain=(p0-target)**2-(p1-target)**2
                    feedback.append((q,a,b,gain))
                    stale.append((q,a,b))
        # Later witnesses are applied after the current outputs have been committed.
        available=defaultdict(list)
        for (q,k),(tm,l,save) in registry.items():
            j=now[k]
            innovation=float(np.clip(raw[q,j]-save,-1.,1.))
            available[q,int(kind[j])].append((k,j,tm,l,l+innovation))
        conflicts=defaultdict(list)
        complete=[]
        newer={}
        for (q,_),rows in available.items():
            if len(rows)<2:
                continue
            kept=[r for r in rows if base[q,r[1]]]
            notkept=[r for r in rows if not base[q,r[1]]]
            for a,ia,ta,x,ax in notkept:
                for b,ib,tb,y,by in kept:
                    if abs(ta-tb)>fps:
                        continue
                    absolute=x-y
                    motion=ax-by
                    prefer=learner.prefer(v,text[q],a,b) if learner.rows else False
                    stats['uses_feedback']+=prefer
                    stats['competing_edges']+=1
                    complete.append([q,ia,ib])
                    for arm,score in zip(MODES,(absolute,motion,motion if prefer else absolute),strict=True):
                        conflicts[arm,q].append((score,ia,ib))
                    witness=(q,a,b)
                    if witness not in waiting:
                        newer[witness]=(t,float(expit(absolute)),float(expit(motion)))
        for (a,q),opts in conflicts.items():
            keep=swaps(opts)
            for u,w in keep:
                outputs[a][q,u]=True
                outputs[a][q,w]=False
            stats[a+'_swaps']+=len(keep)
        if complete:
            edges.append([t,complete])
        for q,a,b,gain in feedback:
            if learner.record(v,text[q],a,b,gain):
                stats['feedback']+=1
                stats['feedback_gain_basis_points']+=int(round(10000*gain))
        for pair in stale:
            waiting.pop(pair,None)
        waiting.update(newer)
        ancestry=set(now)
        previous=t
    return outputs,edges,stats


def test():
    obs=np.array([[0,3],[0,8],[1,3],[1,8],[2,3],[2,8],[4,3],[4,8]])
    base=np.array([[0,1,0,1,0,1,0,1]],bool)
    raw=base.astype(float)
    e={0:[(0,3,.95)],1:[(0,8,.1)]}
    root={2:{(0,3):.9}}
    res,edges,_=replay('C2/clip',obs,base,raw,np.ones(len(obs),int),root,e,['query'],1,Feedback())
    assert res['ABS'][0].tolist()==[False,True,True,False,False,True,False,True]
    assert edges==[[1,[[0,2,3]]]]
    b=Feedback()
    for i in range(4):
        b.record(f'd{i}',f'q{i}',1,2,.01)
    assert b.prefer('new','new',1,2)
    assert not b.prefer('d0','q3',1,2)
    print('PASS adjacent-frame competition, protected roots, track gap, leave-out',flush=True)


def generate_one(card,learn):
    guard=gaze.generation_guard()
    k,old,e=card
    d,v=k.split('/')
    source=verify(old)
    md,obs,base,raw,kind,root,answers,fps=inputs(old,e)
    text=[r['query_text'] for r in md['episodes']]
    shorter=deepcopy(learn)
    out,edges,stats=replay(k,obs,base,raw,kind,root,answers,text,fps,learn)
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    cut=obs[:,0]<=mid
    small,edges2,_=replay(k,obs[cut],base[:,cut],raw[:,cut],kind[cut],root,answers,text,fps,shorter)
    # Row indices are globally canonical and may be ordered by track, so compare physical keys.
    n=np.flatnonzero(cut)
    mapped=[[t,[[q,int(n[a]),int(n[b])] for q,a,b in e]] for t,e in edges2]
    assert mapped==[r for r in edges if r[0]<=mid] and not guard
    path=OUT/'real'/'masks'/k
    task=source['tasks']['CROP_10']
    folder=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=source['pins']['CROP_10'])
    tasks=dict(BASE=task)
    for a,y in out.items():
        np.testing.assert_array_equal(y[:,cut],small[a])
        for ix in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(y[:,ix].sum(axis=1),base[:,ix].sum(axis=1))
        tasks[a]=task if np.array_equal(y,base) else official.compact.save_mask(path/a,md,y.ravel(),folder,a,task)
    f=path/'edges.json'
    write(f,edges)
    return official.seal(path,dict(key=k,tasks=tasks,audit=dict(prefix=True,counts=stats,costs={},
                                 comparable=pin(f),evidence=e,primary=old)))


def generate_dir(cards):
    learner=Feedback()
    return [generate_one(c,learner) for c in sorted(cards)]


def generate():
    t=perf_counter()
    test()
    src,a,b=map(read,(REAL,KIT,OTHER))
    assert not any(x['GT_open_attempts'] for x in (src,a,b))
    directions=defaultdict(list)
    for record in src['units'].items():
        k=verify(record)['key']
        pool=a if k[:2] in ('C2','C5') else b
        directions[k[:2]].append((k,record,pool['units'][k]))
    assert sum(map(len,directions.values()))==148
    with ProcessPoolExecutor(6) as pool:
        results=dict(x for direction in pool.map(generate_dir,directions.values()) for x in direction)
    write(OUT/'real'/'before_GT.json',dict(units=results,totals=dict(videos=148,queries=3506),
          seconds=perf_counter()-t,GT_open_attempts=0,sources=dict(map(pin,(REAL,KIT,OTHER,OUT/'PROTOCOL.md')))))
    print('SEALED CAUSAL SAME-QUERY COMPARISONS',len(results),flush=True)


def best_swaps(rows):
    w=sorted({a for a,b in rows})
    loser=sorted({b for a,b in rows})
    wi={a:j for j,a in enumerate(w)}
    li={a:j for j,a in enumerate(loser)}
    a,b=zip(*((wi[a],li[b]) for a,b in rows),strict=True)
    graph=csr_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(len(w),len(loser)))
    matched=maximum_bipartite_matching(graph,perm_type='column')
    return [(a,loser[i]) for a,i in zip(w,matched,strict=True) if i>=0]


def oracle_unit(stamp):
    from scripts.a800_face_proxy_risk import truth

    record=verify(stamp)
    assert not record['GT_open_attempts']
    d,v=record['key'].split('/')
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    base_task=record['tasks']['BASE']
    base=official.fair.source_mask(base_task,record['pins']['BASE'],md)
    label=truth(md,target,v)
    y=base.copy()
    reality=Counter(
        false_rows=int((base&~label).sum()),
        missed_rows=int((~base&label).sum()),
    )
    explored=set()
    for t,all_edges in verify(record['audit']['comparable']):
        success=defaultdict(list)
        for q,u,w in all_edges:
            reality['edges']+=1
            assert not base[q,u] and base[q,w]
            if label[q,u]:
                explored.add((q,u))
            if label[q,u] and not label[q,w]:
                success[q].append((u,w))
                reality['correctable_edge']+=1
        for q,options in success.items():
            for a,b in best_swaps(options):
                y[q,a]=True
                y[q,b]=False
                reality['fully_correct_swaps']+=1
    reality['true_candidates_in_pool']=len(explored)
    for a in MODES:
        mask=official.fair.source_mask(record['tasks'][a],record['pins'][a],md)
        reality[a+'_gained']=int((mask&~base&label).sum())
        reality[a+'_lost']=int((base&~mask&label).sum())
    folder=OUT/'oracle'/'masks'/record['key']
    if np.array_equal(y,base):
        task=base_task
        check=record['pins']['BASE']
    else:
        gaze.seal_mask(folder,md,y.ravel(),target=target,model=model,method='ORACLE',
                       GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                       extra=dict(offline_oracle_uses_GT=True,source=stamp))
        task=dict(folder=str(folder),method='ORACLE',pair=d,video=v)
        check=sha(folder/'predictions_seal.json')
    f=folder/'oracle.json'
    write(f,dict(key=record['key'],tasks=dict(BASE=base_task,ORACLE=task),
         pins=dict(BASE=record['pins']['BASE'],ORACLE=check),offline_oracle=True,stats=reality,source=stamp))
    return record['key'],pin(f)


def oracle():
    p=OUT/'real'/'before_GT.json'
    z=read(p)
    assert len(z['units'])==148 and not z['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in z['sources'].items())
    with ProcessPoolExecutor(15) as pool:
        records=dict(pool.map(oracle_unit,z['units'].items()))
    write(OUT/'oracle'/'before_eval.json',dict(units=records,source=pin(p),offline_oracle=True))
    print('SEALED DIAGNOSTIC MAXIMUM MATCHES',len(records),flush=True)


def oracle_metrics():
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    stamp=OUT/'oracle'/'before_eval.json'
    h=read(stamp)
    verify(h['source'])
    assert h['offline_oracle'] and len(h['units'])==148
    units={k:verify(s) for k,s in h['units'].items()}
    targets={}
    for u in units.values():
        assert u['offline_oracle']
        for a,t in u['tasks'].items():
            f=official.stamp_for(t)
            assert sha(f)==u['pins'][a]
            targets[Path(t['folder'])]=t
    isolated={f:t for f,t in targets.items() if f.is_relative_to(OUT)}
    with ProcessPoolExecutor(24) as pool:
        checks={x:sha(Path(x)/'official_completion.json') for x in pool.map(uncached_oracle,isolated.values())}
    selected={}
    truth_scope=defaultdict(Counter)
    with TemporaryDirectory(prefix='face-transport-oracle-',dir='/dev/shm') as tmp:
        tasks=dict(isolated)
        for f,t in targets.items():
            if f in isolated:
                continue
            signature=official.stamp_for(t)
            pooled=official.compact.rehydrate(t,Path(tmp)/sha(signature)[:16])
            if signature.name=='packed.json':
                assert official.context.balance.restore_official(t,pooled)
            tasks[f]=pooled
        for d in gaze.PAIRS:
            obs=[u for k,u in units.items() if k.startswith(d+'/')]
            selected[d]={}
            for a in ('BASE','ORACLE'):
                row=[tasks[Path(v['tasks'][a]['folder'])] for v in obs]
                r,_,error=official.fair.result(row)
                assert error==0.
                selected[d][a]=r
            for v in obs:
                truth_scope[d].update(v['stats'])
    return dict(metrics=selected,proofs=checks,source=pin(stamp),coverage=truth_scope,exact_recompute_error=0.)


def evaluate():
    start=perf_counter()
    folder=OUT/'real'
    real=official.evaluate(folder,methods=MODES,expected_units=148,
        comparisons=[(a,'BASE') for a in MODES]+[('TRANSPORT','ABS'),('RSI','ABS')],
        aggregate_existing=(folder/'official_receipts.json').exists())
    bounds=oracle_metrics()
    m=real['metrics']['native']
    scores={a:float(np.mean([x[a]['HOTA'] for x in m.values()])) for a in ('BASE',*MODES)}
    assert abs(scores['BASE']-48.09818987694035)<1e-10
    before=read(folder/'before_GT.json')
    counts=defaultdict(Counter)
    for stamp in before['units'].items():
        r=verify(stamp)
        counts[r['key'][:2]].update(r['audit']['counts'])
    o={a:float(np.mean([v[a]['HOTA'] for v in bounds['metrics'].values()])) for a in ('BASE','ORACLE')}
    assert abs(o['BASE']-scores['BASE'])<1e-10
    write(OUT/'RESULT.json',dict(real=real,means=scores,oracle=bounds,oracle_means=o,counts=counts,
         source=pin(folder/'before_GT.json'),seconds=perf_counter()-start,GT_free_generation=True))
    print('CAUSAL PAID PAIR TRACKING',scores,o,counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('generate','oracle','evaluate'))
    globals()[cli.parse_args().phase]()
