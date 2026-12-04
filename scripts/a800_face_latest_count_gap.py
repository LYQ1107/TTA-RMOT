"""Measure separable oracle interventions on the best sealed six-direction roster."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import a800_face_conjunction_budget as current

gaze, official = current.gaze,current.official
read,write,pin,verify,sha=current.read,current.write,current.pin,current.verify,current.sha
OUT=Path('/dev/shm/face_latest_count_gap_20261204')
ARMS=('COUNT_ONLY','RANK_ONLY','ADD_ONLY','REMOVE_ONLY','BOTH_COUNTS','DIRECT_ONLY','FULL_MATCH')


def direct_scope(obs, shape, roots, extra, schedule, fps):
    active=defaultdict(dict)
    direct=np.zeros(shape,dtype=bool)
    previous=None
    last=set()
    for t,cols in gaze.by_frame(obs).items():
        ids={int(obs[j,1]):int(j) for j in cols}
        live=set(ids)&last if previous==t-1 else set()
        current.expire(active,live,t,10*fps)
        for q,k in roots.get(t,{}):
            active[k][q]=(t,)
        for q,k,_ in extra.get(t,[]):
            active[k][q]=(t,)
        new=schedule.get(t)
        if new is not None:
            active[new['k']].update(dict.fromkeys(new['whole'],(t,)))
        for k,qs in active.items():
            if qs:
                direct[list(qs),ids[k]]=True
        previous,last=t,set(ids)
    return direct


def contract():
    b=np.array([[1,0,0],[1,1,0],[0,0,0],[1,0,1]],dtype=bool)
    y=np.array([[0,1,1],[0,1,0],[0,0,1],[0,1,1]],dtype=bool)
    score=np.tile(np.array([0.,2.,-2.]),(4,1))
    t=treat(b,y,score,np.arange(3))
    k=b.sum(1)
    g=y.sum(1)
    np.testing.assert_array_equal(t['COUNT_ONLY'].sum(1),g)
    np.testing.assert_array_equal(t['RANK_ONLY'].sum(1),k)
    np.testing.assert_array_equal((t['RANK_ONLY']&y).sum(1),np.minimum(k,g))
    np.testing.assert_array_equal(t['ADD_ONLY']&b,b)
    np.testing.assert_array_equal(t['REMOVE_ONLY']|b,b)
    np.testing.assert_array_equal(t['BOTH_COUNTS'].sum(1),g)
    obs=np.array([[0,1],[1,1],[3,1],[3,2]])
    p=direct_scope(
             obs,(2,4),{0:{(0,1):.6}},{},{3:dict(k=2,whole=[1])},2)
    assert p.tolist()==[[True,True,False,False],[False,False,False,True]]
    print('PASS cardinality, maximal fixed-count overlap and causal evidence expiry',flush=True)


def gather(job):
    guard=gaze.generation_guard()
    entry=verify(job)
    key=entry['key']
    plan=verify(entry['audit']['source'])
    p=verify(plan['parent'])
    md,obs,_,raw,kind,roots,extra,fps=current.parent.old.inputs(p['before'],p['evidence'])
    schedule={int(t):x for t,x in plan['schedule'].items()}
    d,v=key.split('/')
    _,target=gaze.PAIRS[d]
    _,required,_,qt=current.parent.text_bank(md,target)
    direct=direct_scope(obs,raw.shape,roots,extra,schedule,fps)
    # Track the broader support of the actually scheduled atom questions separately.
    from a800_face_preserved_attribute_capacity import scope
    semantic=scope(obs,raw.shape,kind,qt,required,roots,extra,schedule,fps)
    partial=semantic['NECESSARY']&~direct
    cut=obs[:,0]<=(obs[:,0].min()+obs[:,0].max())//2
    np.testing.assert_array_equal(direct[:,cut],direct_scope(obs[cut],raw[:,cut].shape,roots,extra,schedule,fps))
    f=OUT/'input'/key/'scope.npz'
    f.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f,shape=raw.shape,direct=np.packbits(direct.ravel()),partial=np.packbits(partial.ravel()))
    assert not guard
    dst=f.with_name('seal.json')
    write(dst,dict(key=key,source=job,scope=pin(f),parent=plan['parent'],
              coverage=dict(direct=int(direct.sum()),partial=int(partial.sum()),candidates=int(direct.size)),
              queries=len(md['episodes']),GT_open_attempts=0))
    return key,pin(dst)


def prepare():
    begin=perf_counter()
    contract()
    f=current.OUT/'tracking'/'before_GT.json'
    a=read(f)
    assert not a['GT_open_attempts']
    with ProcessPoolExecutor(20) as pool:
        units=dict(pool.map(gather,a['units'].items()))
    assert len(units)==148 and sum(verify(a)['queries'] for a in units.values())==3506
    write(OUT/'before_GT.json',dict(units=units,sources=dict(map(pin,(f,OUT/'PROTOCOL.md'))),
                                      GT_open_attempts=0,wall=perf_counter()-begin))
    print('SEALED LATEST CANDIDATE FOOTPRINTS',len(units),flush=True)


def select(order,n):
    ranked=np.arange(order.shape[1])[None,:]<n[:,None]
    y=np.zeros(order.shape,dtype=bool)
    np.put_along_axis(y,order,ranked,axis=1)
    return y


def treat(b,y,m,tracks):
    k=b.sum(1)
    g=y.sum(1)
    ids=np.broadcast_to(tracks,b.shape)
    have=np.lexsort((ids,-m,~b),axis=1)
    gold=np.lexsort((ids,-m,~b,~y),axis=1)
    hidden=np.lexsort((ids,-m,~(y&~b)),axis=1)
    mistaken=np.lexsort((ids,m,~(b&~y)),axis=1)
    add=select(hidden,np.maximum(0,g-k))
    remove=select(mistaken,np.maximum(0,k-g))
    return dict(COUNT_ONLY=select(have,g),RANK_ONLY=select(gold,k),
        ADD_ONLY=b|add,REMOVE_ONLY=b&~remove,BOTH_COUNTS=(b|add)&~remove,FULL_MATCH=y)


def build(x):
    from scripts.a800_face_proxy_risk import truth

    e=verify(x)
    assert not e['GT_open_attempts']
    key=e['key']
    d,v=key.split('/')
    model,target=gaze.PAIRS[d]
    main=verify(e['source'])
    p=verify(e['parent'])
    md,obs,_,raw,_,_,_,_=current.parent.old.inputs(p['before'],p['evidence'])
    base_task=main['tasks']['MIXED_RSI']
    base_hash=main['pins']['MIXED_RSI']
    b=official.fair.source_mask(base_task,base_hash,md)
    y=truth(md,target,v)
    path,expected=e['scope']
    assert sha(Path(path))==expected
    with np.load(path) as f:
        assert tuple(f['shape'])==b.shape
        scope={a:np.unpackbits(f[a],count=b.size).reshape(b.shape).astype(bool) for a in ('direct','partial')}
    new={k:np.zeros_like(b) for k in ARMS}
    groups=defaultdict(Counter)
    list_size=Counter()
    for t,idx in gaze.by_frame(obs).items():
        base_slice=b[:,idx]
        gold=y[:,idx]
        runs=treat(base_slice,gold,raw[:,idx],obs[idx,1])
        runs['DIRECT_ONLY']=np.where(scope['direct'][:,idx],gold,base_slice)
        k=base_slice.sum(1)
        g=gold.sum(1)
        same=(base_slice&gold).sum(1)
        list_size.update(all=len(k),size_excess=int((k>g).sum()),size_shortage=int((k<g).sum()),
             no_matching_candidate_but_prediction=int(((g==0)&(k>0)).sum()),
             empty_prediction_with_matching_candidate=int(((k==0)&(g>0)).sum()),
             shortage=int(np.maximum(0,g-k).sum()),excess=int(np.maximum(0,k-g).sum()),
             swap_potential=int((np.minimum(g,k)-same).sum()))
        for a,z in runs.items():
            new[a][:,idx]=z
        assert np.array_equal(runs['COUNT_ONLY'].sum(1),g) and np.array_equal(runs['RANK_ONLY'].sum(1),k)
        assert np.array_equal(runs['BOTH_COUNTS'].sum(1),g)
    for s,area in (*scope.items(),('unqueried',~(scope['direct']|scope['partial']))):
        groups[s].update(candidates=int(area.sum()),matched=int((area&y).sum()),
                         missed=int((area&y&~b).sum()),false_selected=int((area&~y&b).sum()))
    folder=OUT/'oracle'/key
    tasks=dict(BASE=base_task)
    pins=dict(BASE=base_hash)
    stats={}
    for a,row in new.items():
        stats[a]=[int(m.sum()) for m in (row&~b&y,b&~row&y,row&~b&~y,b&~row&~y)]
        if np.array_equal(row,b):
            tasks[a],pins[a]=base_task,base_hash
            continue
        dst=folder/a
        gaze.seal_mask(dst,md,row.ravel(),target=target,model=model,method=a,GT_open_attempts=len(md['episodes']),
                       status='SEALED_ORACLE_AFTER_GT',extra=dict(offline_oracle_uses_GT=True,source=x))
        tasks[a]=dict(folder=str(dst),method=a,pair=d,video=v)
        pins[a]=sha(dst/'predictions_seal.json')
    seal=folder/'seal.json'
    write(seal,dict(key=key,input=x,tasks=tasks,pins=pins,edits=stats,scope=groups,cardinality=list_size,
                   offline_oracle=True))
    return key,pin(seal)


def build_all():
    begin=perf_counter()
    f=OUT/'before_GT.json'
    p=read(f)
    assert not p['GT_open_attempts'] and all(sha(Path(s))==h for s,h in p['sources'].items())
    with ProcessPoolExecutor(20) as pool:
        records=dict(pool.map(build,p['units'].values()))
    assert len(records)==148
    write(OUT/'oracle'/'complete.json',dict(units=records,source=pin(f),
                                             offline_oracle=True,wall=perf_counter()-begin))
    print('SEALED ALL COUNT AND RANK ORACLES',len(records),flush=True)


def evaluate():
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    begin=perf_counter()
    f=OUT/'oracle'/'complete.json'
    p=read(f)
    assert p['offline_oracle'] and len(p['units'])==148
    verify(p['source'])
    units=[verify(r) for r in p['units'].values()]
    new,previous={},{}
    for u in units:
        for arm,task in u['tasks'].items():
            q=official.stamp_for(task)
            assert sha(q)==u['pins'][arm]
            (new if q.is_relative_to(OUT) else previous)[q.parent]=task
    with ProcessPoolExecutor(24) as pool:
        receipts={r:sha(Path(r)/'official_completion.json') for r in pool.map(uncached_oracle,new.values())}
    scores=defaultdict(dict)
    scopes=defaultdict(lambda:defaultdict(Counter))
    edits=defaultdict(lambda:defaultdict(Counter))
    counts=defaultdict(Counter)
    with TemporaryDirectory(prefix='face-count-gap-',dir='/dev/shm') as tmp:
        resolved=dict(new)
        for k,s in previous.items():
            p=official.stamp_for(s)
            trial=official.compact.rehydrate(s,Path(tmp)/sha(p)[:16])
            if p.name=='packed.json':
                assert official.context.balance.restore_official(s,trial)
            resolved[k]=trial
        for d in gaze.PAIRS:
            some=[u for u in units if u['key'].startswith(d+'/')]
            for arm in ('BASE',*ARMS):
                items=[resolved[Path(u['tasks'][arm]['folder'])] for u in some]
                z,_,err=official.fair.result(items)
                assert err==0.
                scores[d][arm]=z
            for u in some:
                for a, v in u['scope'].items():
                    scopes[d][a].update(v)
                for a,h in u['edits'].items():
                    edits[d][a].update(dict(zip(('added_true','removed_true','added_false','removed_false'),h,strict=True)))
                counts[d].update(u['cardinality'])
    macro={a:float(np.mean([u[a]['HOTA'] for u in scores.values()])) for a in ('BASE',*ARMS)}
    assert abs(macro['BASE']-48.173563384988476)<1e-10
    out=dict(metrics=scores,macro=macro,scopes=scopes,counts=counts,edits=edits,receipts=receipts,
             oracle=True,receipt=pin(f),wall=perf_counter()-begin,exact_recompute_error=0.)
    write(OUT/'RESULT.json',out)
    print('OFFICIAL COUNT GAP',macro,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=('test','prepare','oracle','evaluate'))
    dict(test=contract,prepare=prepare,oracle=build_all,evaluate=evaluate)[parser.parse_args().step]()
