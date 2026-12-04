"""Apply causal binary transition costs and a coupled cardinality choice to F25."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_age10_pareto as f25
from scripts import a800_face_entry_budget as book
from scripts import a800_face_shared_predicates as predicates
from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics

OUT = f25.OUT.with_name('face_causal_roster_tv_20261204')
SRC = f25.OUT/'current'/'before_GT.json'
CLOCK = book.OUT/'before_GT.json'
METHODS = ('TV_FIXED_LAMBDA','TV_ADAPT','COUPLED','COUPLED_AT_BASE','BASE_AT_COUPLED')
gaze,official,FPS = f25.gaze,f25.official,f25.FPS
read,write,sha = f25.read,f25.write,f25.sha
VOLATILE = re.compile(r'\b(run(?:s|ning)?|kick(?:s|ing)?|jump(?:s|ing)?|pass(?:es|ing)?|'
                      r'serv(?:e|es|ing)|block(?:s|ing)?|hit(?:s|ting)?|shoot(?:s|ing)?|spik(?:e|es|ing))\b',re.I)


def step(emission, last, strength, force, parent):
    state = emission + np.clip(last,-strength,strength)
    choice = (state>0) | ((state==0)&parent)
    return np.where(force,parent,choice),np.where(force,np.where(parent,np.inf,-np.inf),state)


def order_visible(rank, base, allowed, tracks, parent_first=False):
    keys = [np.broadcast_to(tracks,rank.shape)]
    keys.extend((-rank,~base) if parent_first else (~base,-rank))
    keys.append(~allowed)
    return np.lexsort(tuple(keys),axis=1)


def fill(rank, base, allowed, tracks, desired, parent_first=False):
    indexed = order_visible(rank,base,allowed,tracks,parent_first=parent_first)
    masks = np.zeros(base.shape,bool)
    admissible = desired-(base&~allowed).sum(1)
    assert ((0<=admissible)&(admissible<=allowed.sum(1))).all()
    np.put_along_axis(masks,indexed,np.arange(base.shape[1])[None,:]<admissible[:,None],axis=1)
    return np.where(allowed,masks,base)


def choose_count(rank, base, feasible, anchor, preferred, tracks):
    order = order_visible(rank,base,feasible,tracks)
    allowed = np.take_along_axis(feasible,order,axis=1)
    value = np.take_along_axis(rank,order,axis=1)
    prefix = np.c_[np.zeros(len(base)),np.cumsum(np.where(allowed,value,0.),axis=1)]
    k = np.arange(prefix.shape[1])[None,:]
    objective = prefix-.75*np.abs(k-anchor[:,None])
    objective = np.where(k<=feasible.sum(1)[:,None],objective,-np.inf)
    delta = np.abs(k-preferred[:,None])
    chosen = np.lexsort((np.broadcast_to(k,objective.shape),delta,-objective),axis=1)[:,0]
    result = np.zeros_like(base,dtype=bool)
    np.put_along_axis(result,order,np.arange(base.shape[1])[None,:]<chosen[:,None],axis=1)
    return np.where(feasible,result,base)


def timed(obs, base, raw, groups, paid, fps, lag_record=True):
    _, ids = np.unique(obs[:,1],return_inverse=True)
    nq = base.shape[0]
    n = ids.max()+1
    outcomes = {a:base.copy() for a in METHODS}
    shape = (nq,n)
    run_since = np.full(n,-10,np.int32)
    prev_parent = np.zeros(shape,bool)
    prev_coupled = np.zeros(shape,bool)
    rolling = {a:np.zeros(shape) for a in ('fixed','adapt')}
    totals = np.zeros((4,2))
    personal = np.zeros((n,4,2))
    sampled = set()
    stats = Counter()
    replay = []
    for t,ix in gaze.by_frame(obs).items():
        t = int(t)
        trackindex = ids[ix]
        tracks = obs[ix,1]
        live = run_since[trackindex]==t-1
        qloc = {int(k):i for i,k in enumerate(tracks)}
        current,margin = base[:,ix],raw[:,ix]
        selected = paid.get(t,{})
        forced = np.broadcast_to(~live,current.shape).copy()
        for q,k in selected:
            forced[q,qloc[k]] = True
        free = ~forced
        history = prev_parent[:,trackindex]
        slots = 2*groups[:,None]+history
        own = totals - personal[trackindex]
        at = np.arange(len(ix))[None,:]
        per_frame = own[at,slots]
        gain = np.clip((1.+per_frame[:,:,0])/(2.+per_frame[:,:,1]),0.,1.)
        strength = .75+1.5*gain
        emission = np.where(current,1.,-1.)*(
                       1+np.minimum(abs(margin),2.)*((margin>0)==current))
        prev = np.where(live,rolling['adapt'][:,trackindex],0.)
        fixed, ds = step(emission,np.where(live,rolling['fixed'][:,trackindex],0.),1.5,forced,current)
        adapted, da = step(emission,prev,strength,forced,current)
        past = prev_coupled[:,trackindex]
        coupled = choose_count(da,current,free,(past&free).sum(1),(adapted&free).sum(1),tracks)
        c_count = coupled.sum(1)
        p_count = current.sum(1)
        equal = fill(da,current,free,tracks,p_count)
        count_only = fill(margin,current,free,tracks,c_count,parent_first=True)
        for a,value in zip(METHODS,(fixed,adapted,coupled,equal,count_only),strict=True):
            assert np.array_equal(value[forced], current[forced])
            outcomes[a][:,ix] = value
        np.testing.assert_array_equal(equal.sum(1),p_count)
        np.testing.assert_array_equal(count_only.sum(1),c_count)
        stats.update(continued=int(live.sum())*nq, paid=len(selected),
            base_switch=int(((current!=history)&live).sum()),
            coupled_switch=int(((coupled!=past)&live).sum()),
            cardinality_changed=int((c_count!=p_count).sum()),
            cardinality_absolute=int(abs(c_count-p_count).sum()),
            edits=int((coupled!=current).sum()))
        for (q,k),target in sorted(selected.items()):
            j=qloc[k]
            if not live[j]:
                continue
            group=int(slots[q,j])
            tr=trackindex[j]
            key=(int(tr),group,t//fps)
            if key in sampled:
                continue
            sampled.add(key)
            f=float(expit(margin[q,j]))
            h=float(expit(np.clip(prev[q,j],-3,3)))
            m=float(f+(h-f)*gain[q,j])
            update=((h-f)*(target-f),(h-f)**2)
            personal[tr,group]+=update
            totals[group]+=update
            if lag_record:
                replay.append([t,q,int(k),float(target),f,h,m,int(group)])
            stats['feedback']+=1
        rolling['fixed'][:,trackindex] = ds
        rolling['adapt'][:,trackindex] = da
        prev_parent[:,trackindex] = current
        prev_coupled[:,trackindex] = coupled
        run_since[trackindex] = t
    return outcomes,replay,dict(stats)


def contract():
    old = np.array([0.,0.])
    literal = np.zeros((2,2))
    data = [(np.array([1.,-1.5]),1.),(np.array([-1.3,-2.]),2.),
            (np.array([1.75,1.2]),.75),(np.array([1.,1.]),1.5)]
    for s,penalty in data:
        _, old = step(s,old,penalty,np.zeros(2,bool),s>0)
        a,b = literal
        literal = np.stack((np.maximum(a,b-penalty),s+np.maximum(b,a-penalty)))
        np.testing.assert_allclose(old,literal[1]-literal[0])
    a=np.array([[True,False,False],[True,True,False]])
    available=np.array([[True,True,False],[False,True,True]])
    r=np.array([[-2.,1.,0.],[1.,-.2,.1]])
    x=choose_count(r,a,available,np.array([1,1]),np.array([1,1]),np.arange(3))
    np.testing.assert_array_equal(x,[[False,True,False],[True,False,True]])
    obs=np.array([[t,i] for t in (1,2,3,6) for i in (1,2,3)])
    base=np.array([[t!=3 and i==1 for t,i in obs]])
    z=np.zeros_like(base,float)
    paid={3:{(0,1):.02},6:{(0,1):.91}}
    u=timed(obs,base,z,np.array([0]),paid,10)
    part=obs[:,0]<=3
    v=timed(obs[part],base[:,part],z[:,part],np.array([0]),paid,10)
    for k in METHODS:
        np.testing.assert_array_equal(u[0][k][:,part],v[0][k])
        assert not u[0][k][0,6] and u[0][k][0,9]
    assert u[1]==v[1]
    print('PASS exact prefix DP, roster minimizer, birth/gap, root protection and prefix',flush=True)


def paid_book(ptr, queries):
    tape = f25.verified(ptr)
    assert not tape['GT_open_attempts']
    path = Path(tape['book'])
    assert sha(path)==tape['answers_sha']
    ids = {q['expression_id']:i for i,q in enumerate(queries)}
    rows = read(path)
    seq = defaultdict(dict)
    for r in rows:
        t=int(r['frame_id'])
        assert max(r['causal_frames'])<=t
        pair=(ids[r['query_id']],int(r['track_id']))
        assert pair not in seq[t]
        seq[t][pair]=float(r['probability'])
    assert len(rows)==tape['calls']
    return seq,tape,[(r['frame_id'],ids[r['query_id']],r['track_id'],r['view'],float(r['probability'])) for r in rows]


def unit(job):
    ref, clock_stamp = job
    guard = gaze.generation_guard()
    parent = f25.verified(ref)
    assert not parent['GT_open_attempts']
    key = parent['key']
    d,v = key.split('/')
    source,target = gaze.PAIRS[d]
    md = gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    queries = md['episodes']
    texts = [q['query_text'] for q in queries]
    current = parent['tasks']['BASE']
    digest = parent['pins']['BASE']
    base = official.fair.source_mask(current,digest,md)
    raw = predicates.margin_cube(target,source,md,v)
    attrs = parse_v4_query_semantics(texts)
    groups = np.array([bool(a['mot'] or a['side'] or a['hdir'] or VOLATILE.search(x))
                       for a,x in zip(attrs,texts,strict=True)],dtype=np.int32)
    paid,tape,orders = paid_book(parent['audit']['root'],queries)
    charged = f25.verified(clock_stamp)
    billed = charged['unit']
    assert billed['seal_sha256']==digest and [list(x) for x in orders]==charged['paid']
    assert billed['calls']==tape['calls'] and tape['cost'].get('tokens',billed['tokens'])==billed['tokens']
    out = OUT/'tracking'/'masks'/key
    done = out/'sealed.json'
    if done.exists():
        old = read(done)
        assert old['audit']['source']==list(ref) and not old['GT_open_attempts']
        assert old['audit']['costs']==dict(calls=billed['calls'],visual=billed['tokens'])
        for a,task in old['tasks'].items():
            assert sha(official.stamp_for(task))==old['pins'][a]
        assert not guard
        return str(done),sha(done)
    full,journal,counts = timed(obs,base,raw,groups,paid,FPS[target])
    mid = int((obs[0,0]+obs[-1,0])//2)
    prefix = obs[:,0]<=mid
    short,control,_ = timed(obs[prefix],base[:,prefix],raw[:,prefix],groups,paid,FPS[target])
    assert control==[x for x in journal if x[0]<=mid]
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=digest)
    tasks, seen = {'BASE':current},{}
    for a,x in full.items():
        np.testing.assert_array_equal(x[:,prefix],short[a])
        signature = np.packbits(x).tobytes()
        if np.array_equal(x,base):
            tasks[a] = current
        elif signature in seen:
            tasks[a] = seen[signature]
        else:
            tasks[a] = official.compact.save_mask(out/a,md,x.ravel(),card,a,current)
            seen[signature] = tasks[a]
    assert not guard and counts['paid']==tape['calls']
    print('SEALED',key,counts['edits'],counts['feedback'],flush=True)
    return official.seal(out,dict(key=key,tasks=tasks,audit=dict(source=ref,counts=counts,forecasts=journal,
             costs=dict(calls=tape['calls'],visual=billed['tokens']),queries=len(queries),prefix=True)))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    source = read(SRC)
    assert not source['GT_open_attempts'] and source['totals']['videos']==148
    books = {}
    invoice = read(CLOCK)
    assert not invoice['GT_open_attempts']
    for f,h in invoice['plans'].items():
        card = f25.verified((f,h))['unit']['task']
        books[f"{card['pair']}/{card['video']}"] = (f,h)
    jobs = [(ref,books[f25.verified(ref)['key']]) for ref in source['units'].items()]
    with ProcessPoolExecutor(16) as pool:
        units = dict(pool.map(unit,jobs))
    assert not guard and len(units)==148
    summary = [f25.verified(x)['audit'] for x in units.items()]
    assert sum(x['queries'] for x in summary)==3506 and sum(x['costs']['calls'] for x in summary)==14038
    write(OUT/'tracking'/'before_GT.json',dict(units=units,totals=dict(videos=148,queries=3506),
           sources={str(f):sha(f) for f in (SRC,CLOCK,OUT/'PROTOCOL.md')},
           seconds=perf_counter()-start,GT_open_attempts=0))


def inspect(stamp):
    from scripts.a800_face_proxy_risk import truth

    u = f25.verified(stamp)
    key = u['key']
    d,v = key.split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    index = {tuple(r):i for i,r in enumerate(md['videos'][v]['observations'])}
    losses = np.zeros((2,3))
    for t,q,k,p,src,past,adapt,_ in u['audit']['forecasts']:
        a = np.array([src,past,adapt])
        losses[0] += (a-p)**2
        losses[1] += (a-int(y[q,index[t,k]]))**2
    return d,losses.tolist(),len(u['audit']['forecasts'])


def evaluate():
    from scripts.a800_face_single_ledger import canonical_oracle

    canonical_oracle()
    out = OUT/'tracking'
    r = official.evaluate(out,methods=METHODS,expected_units=148,
                           comparisons=[(a,'BASE') for a in METHODS],
                           aggregate_existing=(out/'official_receipts.json').exists())
    native = r['metrics']['native']
    average = {a:float(np.mean([m[a]['HOTA'] for m in native.values()])) for a in ('BASE',*METHODS)}
    assert abs(average['BASE']-45.16985835044164)<1e-9
    gate = (average['COUPLED']-average['BASE']>=.30 and average['COUPLED']>average['TV_FIXED_LAMBDA']
            and sum(m['COUPLED']['HOTA']>m['BASE']['HOTA'] for m in native.values())>=4
            and average['COUPLED_AT_BASE']>=average['BASE'])
    print('OFFICIAL', {d:{a:x['HOTA'] for a,x in m.items()} for d,m in native.items()},average,gate,flush=True)
    with ProcessPoolExecutor(12) as pool:
        slices=list(pool.map(inspect,read(out/'before_GT.json')['units'].items()))
    counts=Counter()
    sum_loss=defaultdict(lambda:np.zeros((2,3)))
    for d,z,n in slices:
        sum_loss[d]+=z
        counts[d]+=n
    losses={d:dict(count=counts[d],teacher_and_GT_Brier=(z/max(counts[d],1)).tolist())
            for d,z in sum_loss.items()}
    write(OUT/'RESULT.json',dict(result=r,gate=gate,macro=average,forecasts=losses,
                                predictions=[str(out/'before_GT.json'),sha(out/'before_GT.json')]))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
