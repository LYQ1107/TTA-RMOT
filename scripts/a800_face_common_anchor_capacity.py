"""Register common-anchor opportunities, then measure their offline membership capacity."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts.a800_face_pair_rank_graph import (
    CLOCK, FPS, PAIRS, PUBLIC, atomic_json, by_frame, file_sha, generation_guard,
    hota, load_unit, native_scores, read, seal_mask,
)

NAME = 'face_common_anchor_capacity_20261202'
OUT = CLOCK.parent / NAME
CAPS = {'CAP20': .2, 'CAP100': 1.}


def plan(obs, logits, roster, original, window, cap, call_count):
    """Spend existing slots at the current tick; future slots are unavailable."""
    frames = by_frame(obs)
    scores = expit(logits)
    remaining = int(cap * call_count) // 2
    pending, previous = None, {}
    completed, bookings, trials = [], [], []
    closed = 0
    prev = None
    for f, cols in frames.items():
        current = {int(obs[i, 1]): int(i) for i in cols}
        if prev is not None and f != prev + 1:
            pending, previous = None, {}
            completed.clear()
        prior = [a for a in completed if f-a[0] <= window and set(a[2:]) <= current.keys()]
        completed = prior
        if pending and (f-pending[0]>window or not set(pending[2:]) <= current.keys()):
            pending = None
        booked = original.get(f, [])
        reserved = {(q, tr) for q, tr, _ in booked}
        crop = [i for i, (_, _, view) in enumerate(booked) if view == 'CROP']
        noncrop = {(q, tr) for q, tr, view in booked if view != 'CROP'}
        question = None
        if remaining and len(crop) >= 2:
            if pending:
                _, q, _, y, z = pending
                if (q, y) not in noncrop and (q, z) not in noncrop:
                    question = (q, y, z)
                    completed.append(pending)
                    closed += 1
                    pending = None
            elif remaining >= 2 and len(current) >= 3 and len(previous) >= 2:
                offers = []
                stable = sorted(current.keys() & previous.keys())
                for q in sorted({booked[i][0] for i in crop}):
                    ids = sorted(current)
                    values = {k: float(scores[q, current[k]]) for k in ids}
                    for x in stable:
                        if not roster[q, previous[x]] or (q, x) in noncrop:
                            continue
                        for y in stable:
                            if roster[q, previous[y]]:
                                continue
                            center = (values[x]+values[y])/2
                            others = [k for k in ids if k not in (x, y) and (q, k) not in noncrop]
                            if not others:
                                continue
                            z = min(others, key=lambda k: (-abs(values[k]-center), k))
                            offers.append((abs(values[x]-values[y]), -abs(values[z]-center), q,x,y,z))
                if offers:
                    _, _, q, x, y, z = min(offers)
                    pending = (f, q, x, y, z)
                    question = (q, x, z)
            if question:
                q, a, b = question
                desired = {(q, a), (q, b)}
                # A slot on an unchanged address is used whenever possible.
                donor = sorted(crop, key=lambda i: ((booked[i][0],booked[i][1]) not in desired,
                                                    booked[i][0] != q, i))[:2]
                withdrawn = sorted({booked[i][:2] for i in donor}-desired)
                reserved = {x[:2] for i, x in enumerate(booked) if i not in donor} | desired
                # An unchanged non-donor slot can never give a second identical answer.
                if len(reserved) != len(booked):
                    raise RuntimeError('planned duplicate paid address')
                bookings.append([f,q,a,b,withdrawn])
                remaining -= 1
        opportunities = set()
        for _, q, x, y, _ in completed:
            if (q,x) in reserved or (q,y) in reserved:
                continue
            a,b = current[x],current[y]
            if roster[q,a] != roster[q,b]:
                opportunities.add((q,b,a) if roster[q,a] else (q,a,b))
        trials.extend((f,*row) for row in sorted(opportunities))
        previous, prev = current, f
    return bookings, trials, closed


def reg_one(item):
    guard = generation_guard()
    path,pin = Path(item[0]),item[1]
    assert file_sha(path)==pin
    r=read(path)
    d,v,j,old=r['direction'],r['video'],Path(r['journal']),Path(r['parent']['folder'])
    assert file_sha(j)==r['journal_sha'] and file_sha(old/'predictions_seal.json')==r['parent_sha']
    m,t,meta,ids,obs,base,_,_=load_unit(d,v,r['parent'])
    original=defaultdict(list)
    for a in read(j):
        f=a['frame_id']
        assert f>=max(a['causal_frames'])
        original[f].append((ids[a['query_id']],a['track_id'],a['view']))
    logits=native_scores(d,v,meta)
    frames=by_frame(obs)
    cut=(min(frames)+max(frames))//2
    keep=obs[:,0]<=cut
    loc=np.flatnonzero(keep)
    h=round(2.4*FPS[t])
    data={}
    for name, fraction in CAPS.items():
        # The per-video scalar admission count is fixed before frame processing.
        # Keep it fixed in the truncated run without revealing future positions.
        original_count=sum(len(w) for w in original.values())
        a,b,closed=plan(obs,logits,base,original,h,fraction,original_count)
        partial={f:w for f,w in original.items() if f<=cut}
        aa,bb,_=plan(obs[keep],logits[:,keep],base[:,keep],partial,h,fraction,original_count)
        assert aa==[row for row in a if row[0]<=cut]
        assert [(f,q,int(loc[i]),int(loc[k])) for f,q,i,k in bb]==[r for r in b if r[0]<=cut]
        assert 2*len(a)<=fraction*original_count
        data[name]=dict(bookings=a,trials=b,closed=closed)
    assert not guard
    output=OUT/'schedules'/d/(v+'.json')
    atomic_json(output,dict(reference=r,clock_pin=pin,schedules=data,GT_open_attempts=0))
    return str(output),file_sha(output)


def register():
    start=perf_counter()
    guard=generation_guard()
    src=CLOCK/'before_GT.json'
    r=read(src)
    assert not r['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(reg_one, sorted(r['units'].items())))
    assert len(units)==148 and not guard
    atomic_json(OUT/'registered.json',dict(units=units,clock_sha=file_sha(src),paid=r['calls'],
                                           GT_open_attempts=0,seconds=perf_counter()-start))
    print('SEALED prospective schedule geometry',len(units),flush=True)


def favorable(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin=Path(item[0]),item[1]
    assert file_sha(path)==pin
    r=read(path)
    old=r['reference']
    d,v=old['direction'],old['video']
    assert not r['GT_open_attempts']
    m,t,meta,_,obs,base,_,_=load_unit(d,v,old['parent'])
    y=truth(meta,t,v)
    loc={(f,tr):c for c,(f,tr) in enumerate(obs)}
    rows={}
    for name,data in r['schedules'].items():
        out=base.copy()
        counts=Counter(alt_pair_slots=2*len(data['bookings']),edge_bookings=len(data['bookings']),closed=data['closed'])
        lists, rows_seen=set(), set()
        for f,q,a,b in data['trials']:
            lists.add((f,q))
            if y[q,a] and not y[q,b] and (f,q) not in rows_seen:
                out[q,a],out[q,b]=True,False
                counts['recovered']+=1
                rows_seen.add((f,q))
        counts['eligible_lists']=len(lists)
        for f,q,a,b,withdrawn in data['bookings']:
            counts['new_addresses']+=len(withdrawn)
            counts['withdrawn_gt_positive']+=sum(int(y[j,loc[f,k]]) for j,k in withdrawn)
            counts['positive_negative_failure']+=int(y[q,loc[f,a]]==y[q,loc[f,b]])
        root=OUT/'oracle'/d/v/name
        mode=name+'_ORACLE'
        seal_mask(root,meta,out.ravel(),target=t,model=m,method=mode,status='SEALED_ORACLE_AFTER_GT',
                  GT_open_attempts=len(meta['episodes']),extra=dict(offline_oracle_uses_GT=True,source_plan_sha=pin))
        rows[name]=dict(task=dict(pair=d,video=v,method=mode,folder=str(root)),counts=counts)
    return d,v,dict(old['parent'],method='PARENT'),rows


def evaluate():
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start=perf_counter()
    src=OUT/'registered.json'
    r=read(src)
    assert not r['GT_open_attempts'] and len(r['units'])==148
    with ProcessPoolExecutor(10) as pool:
        replies=list(pool.map(favorable, sorted(r['units'].items())))
    tasks=[details['task'] for _,_,_,arms in replies for details in arms.values()]
    atomic_json(OUT/'oracle_seal.json',dict(offline_oracle_uses_GT=True, source=file_sha(src),
        tasks=tasks, hashes={x['folder']:file_sha(Path(x['folder'])/'predictions_seal.json') for x in tasks}))
    with ProcessPoolExecutor(15) as pool:
        finished=list(pool.map(oracle_evaluate,tasks))
    by=defaultdict(list)
    results,boot_all=defaultdict(dict),defaultdict(list)
    for d,v,p,details in replies:
        by[d].append((v,p,details))
    for d,group in sorted(by.items()):
        base,x,e=result([p for _,p,_ in group])
        for name in CAPS:
            z,cols,err=result([a[name]['task'] for _,_,a in group])
            assert base['rows']==z['rows']
            diff=z['HOTA']-base['HOTA']
            stats=defaultdict(list)
            for v in x:
                cluster=v.rsplit('_c',1)[0] if PAIRS[d][1]=='SportsMOT' else v
                stats[cluster].append(np.stack([x[v],cols[v]]))
            arr=np.stack([sum(rows) for _,rows in sorted(stats.items())])
            k=len(arr)
            boot=hota(arr[np.random.RandomState(0).randint(k,size=(2000,k))].sum(1))
            delta=boot[:,1]-boot[:,0]
            boot_all[name].append(delta)
            n=Counter()
            for _,_,a in group:
                n.update(a[name]['counts'])
            results[d][name]=dict(parent=base,metrics=z,counts=n,delta=diff,error=max(e,err),
                                 interval=np.quantile(delta,[.025,.975]).tolist() if k>4 else None)
    macro={}
    for name in CAPS:
        values=[result[name]['delta'] for result in results.values()]
        macro[name]=dict(delta=float(np.mean(values)),positive=int(sum(x>0 for x in values)),
            interval=np.quantile(np.mean(boot_all[name],axis=0),[.025,.975]).tolist())
    limited=macro['CAP20']
    gate=limited['delta']>=.30 and limited['positive']>=4
    atomic_json(PUBLIC/(NAME+'.json'),dict(macro=macro,directions=results,passed=bool(gate),
         paid=r['paid'],plan=file_sha(src),oracle_seal=file_sha(OUT/'oracle_seal.json'),
         generation_GT_opens=0,oracle_uses_GT=True,teacher_new=0,official_tasks=len(finished),
         planning_seconds=r['seconds'],eval_seconds=perf_counter()-start))
    print('ORACLE',macro,'new measurement eligible=',gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['register','evaluate'])
    globals()[parser.parse_args().phase]()
