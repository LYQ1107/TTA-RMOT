"""Replay exact visual credits with query-specific rather than track-wide coverage."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from flex_uda.active.foveated_closed_form_core import build_v4_signed_query_kernel
from scripts import a800_face_priced_temporal_coverage as shared

OUT = shared.OUT.with_name(shared.OUT.name + '_slots')
PROTO = OUT / 'PROTOCOL.md'
ARMS = shared.ARMS
gaze, review, run = shared.gaze, shared.review, shared.run
read, write, pin, verify, sha = shared.read, shared.write, shared.pin, shared.verify, shared.sha
KINDS = ('AT_PURCHASE', 'ROW_IDEAL')
MODES = tuple(f'{a}_{m}' for a in ARMS for m in KINDS)


def posterior(kernel, candidate, receipts, time, fps):
    prior = kernel[np.ix_(candidate,candidate)]
    if not receipts:
        return np.full(len(candidate),.5),prior
    qs, ts, p = map(np.asarray,zip(*receipts,strict=True))
    qs = qs.astype(int)
    block = kernel[np.ix_(qs,qs)] * np.exp(-np.abs(ts[:,None]-ts[None,:])/fps)
    block.flat[::len(qs)+1] += .2
    ch = np.linalg.cholesky(block)
    train = kernel[np.ix_(qs,candidate)] * np.exp((ts[:,None]-time)/fps)
    z = solve_triangular(ch,train,lower=True,check_finite=False)
    y = solve_triangular(ch,2*p-1,lower=True,check_finite=False)
    return (1 + np.clip(z.T@y,-1,1)) / 2,prior - z.T@z


def slate(kernel,candidate,receipts,t,fps,before):
    probability,covariance = posterior(kernel,candidate,receipts,t,fps)
    multiplier = .5 + np.where(before,1-probability,probability)
    start = None
    questions = []
    for _ in range(min(4,len(candidate))):
        gain = np.sqrt(np.maximum(0.,np.diag(covariance))) * multiplier
        j = int(np.argmax(gain))
        if start is None:
            start = float(gain[j])
        questions.append(int(candidate[j]))
        multiplier[j] = -np.inf
        cross = covariance[:,j].copy()
        covariance -= np.outer(cross,cross)/(covariance[j,j]+.2)
    return start,questions


def compute(key,obs,anchor,raw,kinds,qt,replies,credit,fps,kernel):
    seen = {a:defaultdict(set) for a in ARMS}
    past = defaultdict(dict)
    rows, stats, age = {},Counter(),{}
    previous, last = {},None
    balance = 0
    classes = {x:np.flatnonzero(qt==x) for x in np.unique(qt)}
    for t, ids in gaze.by_frame(obs).items():
        now = {int(obs[j,1]): int(j) for j in ids}
        continuing = now.keys() & previous.keys() if last==t-1 else set()
        age = {k:age[k]+1 if k in continuing else 1 for k in now}
        booked = replies.get(t,{})
        for a in ARMS:
            seen[a] = defaultdict(set,{k:q for k,q in seen[a].items() if k in continuing})
            for q,k in booked:
                seen[a][k].add(q)
        past = defaultdict(dict,{k:s for k,s in past.items() if k in continuing})
        balance += credit.get(t,0)
        stats['release'] += credit.get(t,0)
        if balance >= 100:
            eligible = {a:{k:np.asarray([q for q in classes.get(kinds[j],[]) if q not in seen[a][k]],dtype=int)
                           for k,j in now.items()} for a in ARMS}
            options = {}
            for arm in ARMS:
                valid = [(k,qs) for k,qs in eligible[arm].items() if len(qs)]
                if not valid:
                    break
                if arm=='RANDOM':
                    seed = int.from_bytes(sha256(f'{key}/{t}/physical'.encode()).digest()[:4],'big')
                    random = np.random.RandomState(seed)
                    k,qs = valid[random.randint(len(valid))]
                    questions = random.permutation(qs)[:4].tolist()
                else:
                    ranked = []
                    for k,qs in valid:
                        history = [(q,t0,p) for q,(t0,p) in past[k].items()]
                        history = sorted(history,key=lambda a:(-a[1],a[0]))[:8]
                        before = anchor[qs,previous[k]] if k in continuing else raw[qs,now[k]]>0
                        highest,question_set = slate(kernel,qs,history,t,fps,before)
                        priority = highest * (1.25 if age[k]<=fps else 1.)
                        ranked.append((-priority,k,question_set))
                    _,k,questions = min(ranked)
                options[arm] = dict(track=k,queries=questions,first_second=age[k]<=fps,
                                    first_frame=age[k]==1)
            if len(options)==len(ARMS):
                n=min(len(r['queries']) for r in options.values())
                for a,r in options.items():
                    q = r['queries'][:n]
                    r['queries'] = q
                    seen[a][r['track']].update(q)
                    stats[a+'_first_second'] += r['first_second']
                rows[int(t)] = options
                stats.update(crops=1,questions=n,outside_release=int(t not in credit))
                balance-=100
        for (q,k),p in booked.items():
            past[k][q]=(t,p)
        previous,last=now,t
    assert 100*len(rows)+balance==stats['release']
    stats['unspent']=balance
    return rows,dict(stats)


def hook(key,obs,anchor,raw,kinds,qt,root_tracks,replies,credit,fps):
    d,v=key.split('/')
    md=gaze.subset_metadata(gaze.PAIRS[d][1],v)
    kernel,*_=build_v4_signed_query_kernel([q['query_text'] for q in md['episodes']],np.zeros(0))
    scale = np.sqrt(np.diag(kernel))
    kernel /= scale[:,None]*scale[None,:]
    return compute(key,obs,anchor,raw,kinds,qt,replies,credit,fps,kernel)


def prepare():
    k=np.array([[1.,.5],[.5,1.]])
    p,c=posterior(k,[0,1],[(0,3,1.)],3,1)
    np.testing.assert_allclose(p, [.5+1/2.4,.5+.5/2.4])
    np.testing.assert_allclose(c,k-np.outer(k[:,0],k[:,0])/1.2)
    obs=np.array([[0,1],[1,1],[2,1]])
    raw=np.ones((2,len(obs)))
    ids=np.ones(2,int)
    root={0:{(0,1):.99}}
    def run_schedule(n):
        return compute('contract',obs[:n],raw[:,:n]>0,raw[:,:n],ids[:n],ids,root,{0:100},1,k)
    out,_=run_schedule(3)
    assert out[0]['COVERAGE']['queries']==[1] and out==run_schedule(1)[0]
    shared.OUT=OUT
    shared.PROTOCOL=PROTO
    shared.crop_schedule=hook
    shared.prepare()


def labels_for(item):
    from scripts.a800_face_proxy_risk import truth

    unit=verify(item)
    assert not unit['GT_open_attempts']
    key=unit['key']
    d,v=key.split('/')
    origin,target,md,obs,base,_,source=shared.model_inputs(key,unit)
    y=truth(md,target,v)
    held={a:np.zeros_like(base) for a in ARMS}
    output={a:base.copy() for a in MODES}
    replies=review.original_replies(source,md)
    histories={a:{} for a in ARMS}
    lifespan=10*review.archive.FPS[target]
    previous=None
    for t,ids in gaze.by_frame(obs).items():
        now={int(obs[j,1]):int(j) for j in ids}
        active = unit['schedule'].get(str(t),{})
        for a in ARMS:
            state=histories[a]={p:(at,ans) for p,(at,ans) in histories[a].items()
                                if previous==t-1 and p[1] in now and t-at<lifespan and p not in replies.get(t,{})}
            if a in active:
                k=active[a]['track']
                for q in active[a]['queries']:
                    at=(q,k)
                    assert at not in replies.get(t,{})
                    state[at]=t,bool(y[q,now[k]])
            for (q,k),(_,p) in state.items():
                j=now[k]
                held[a][q,j]=True
                output[a+'_AT_PURCHASE'][q,j]=p
                output[a+'_ROW_IDEAL'][q,j]=y[q,j]
        previous=t
    base_task=origin['tasks']['COVER_FIXED']
    ref=origin['pins']['COVER_FIXED']
    tasks={'BASE':base_task}
    pins={'BASE':ref}
    stat={}
    shared_masks={}
    for a in ARMS:
        h=held[a]
        stat[a] = dict(covered=int(h.sum()), missed=int((h&~base&y).sum()), wrong=int((h&base&~y).sum()))
    for a,new in output.items():
        stat[a]=dict(added=int((new&~base&y).sum()),false_added=int((new&~base&~y).sum()),
                     removed=int((~new&base&~y).sum()),false_removed=int((~new&base&y).sum()))
        if np.array_equal(new,base):
            tasks[a],pins[a]=base_task,ref
            continue
        digest=sha256(np.packbits(new.ravel())).hexdigest()
        if digest not in shared_masks:
            folder=OUT/'oracle'/key/a
            gaze.seal_mask(folder,md,new.ravel(),target=target,model=gaze.PAIRS[d][0],method=a,
                           GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                           extra=dict(offline_oracle_uses_GT=True,source_scope=item[1]))
            task=dict(folder=str(folder),method=a,pair=d,video=v)
            shared_masks[digest]=task,sha(folder/'predictions_seal.json')
        tasks[a],pins[a]=shared_masks[digest]
    p=OUT/'oracle'/key/'seal.json'
    write(p,dict(key=key,tasks=tasks,pins=pins,stats=stat,offline_oracle_uses_GT=True))
    return key,pin(p)


def diagnose():
    p=OUT/'plan.json'
    source=read(p)
    assert len(source['units'])==148 and source['protocol']==list(pin(PROTO)) and not source['GT_open_attempts']
    with ProcessPoolExecutor(16) as pool:
        masks=dict(pool.map(labels_for,source['units'].values()))
    write(OUT/'before_eval.json',dict(units=masks,source=pin(p),offline_oracle_uses_GT=True))
    print('ORACLE MASKS SEALED',len(masks),flush=True)


def evaluate():
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    begin=perf_counter()
    path=OUT/'before_eval.json'
    plan=read(path)
    assert len(plan['units'])==148 and not verify(plan['source'])['GT_open_attempts']
    units={k:verify(x) for k,x in plan['units'].items()}
    new,old={},{}
    for a in units.values():
        for m,t in a['tasks'].items():
            folder=Path(t['folder'])
            assert sha(run.official.stamp_for(t))==a['pins'][m]
            (new if folder.is_relative_to(OUT) else old)[folder]=t
    with ProcessPoolExecutor(24) as pool:
        proofs={p:sha(Path(p)/'official_completion.json') for p in pool.map(uncached_oracle,new.values())}
    metrics,stat={},{}
    with TemporaryDirectory(prefix='face-query-slots-',dir='/dev/shm') as temp:
        providers={}
        for folder,t in old.items():
            p=run.official.stamp_for(t)
            single=run.official.compact.rehydrate(t,Path(temp)/sha(p)[:16])
            if p.name=='packed.json':
                assert run.official.context.balance.restore_official(t,single)
            providers[folder]=single
        for d in gaze.PAIRS:
            group=[a for k,a in units.items() if k.startswith(d+'/')]
            metrics[d],stat[d]={},{}
            for m in ('BASE',*MODES):
                files=[providers.get(Path(a['tasks'][m]['folder']),a['tasks'][m]) for a in group]
                metrics[d][m],_,error=result(files)
                assert error==0
            for m in (*ARMS,*MODES):
                totals=Counter()
                for a in group:
                    totals.update(a['stats'][m])
                stat[d][m]=totals
    macro={m:float(np.mean([v[m]['HOTA'] for v in metrics.values()])) for m in ('BASE',*MODES)}
    live,all_rows=macro['COVERAGE_AT_PURCHASE'],macro['COVERAGE_ROW_IDEAL']
    gate=live>=48.81981876959 and all_rows-macro['RANDOM_ROW_IDEAL']>=.25 and all(
        metrics[d]['COVERAGE_AT_PURCHASE']['HOTA']>=metrics[d]['BASE']['HOTA'] for d in ('C2','C5'))
    write(OUT/'RESULT.json',dict(macro=macro,metrics=metrics,edits=stat,proofs=proofs,
              source=pin(path),gate=gate,seconds=perf_counter()-begin,exact_recompute_error=0.0))
    print('ORACLE QUERY SCOPE',macro,gate,flush=True)


if __name__=='__main__':
    cmd=ArgumentParser()
    cmd.add_argument('phase')
    globals()[cmd.parse_args().phase]()
