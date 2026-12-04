"""Audit additional reachable rows when only the incoming identity is observed."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

import a800_face_third_object_rank as parent

OUT = parent.OUT/'one_side'
read, write, pin, verify = parent.read, parent.write, parent.pin, parent.verify
gaze, official = parent.gaze, parent.official


def plan(obs, types, anchors, roots, offers, fps):
    seen={}
    result=[]
    previous=set()
    last_t=None
    for t,c in gaze.by_frame(obs).items():
        t=int(t)
        location={int(obs[j,1]):int(j) for j in c}
        continuous=set(location)&previous if last_t==t-1 else set()
        seen={(q,k):f for (q,k),f in seen.items() if k in continuous and t-f<10*fps}
        for addr in roots.get(t,{}):
            seen.pop(addr,None)
        for q,k,kind,p in offers.get(t,()):
            if kind=='THIRD':
                seen[q,k]=t
            else:
                seen.pop((q,k),None)
        eligible=defaultdict(list)
        for (q,k),at in sorted(seen.items()):
            z=location[k]
            hit=tuple(bool(x[q,z]) for x in anchors)
            if not all(hit):
                eligible[q,int(types[z])].append([k,t-at,*hit])
        for (q,typ),rows in eligible.items():
            donor=[[k,*[bool(x[q,j]) for x in anchors]] for k,j in location.items()
                    if types[j]==typ and (q,k) not in roots.get(t,{}) and any(x[q,j] for x in anchors)]
            result.append([t,q,typ,rows,donor])
        last_t=t
        previous=set(location)
    return result


def generate_one(stamp):
    guard=gaze.generation_guard()
    r=verify(stamp)
    key=r['key']
    root=verify(r['audit']['parent'])
    stream=verify(root['audit']['source'])
    sp=verify(stream['source'])
    _,_,(_,md,obs,_,_,_,_,fps,_,roots,mid)=parent.previous.inputs(key,sp['input'])
    types=parent._types(md,key.split('/')[1])
    choices=parent.offers(stream)
    anchors=[official.fair.source_mask(r['tasks'][a],r['pins'][a],md) for a in ('BASE','COMMON')]
    result=plan(obs,types,anchors,roots,choices,fps)
    cut=obs[:,0]<=mid
    short=plan(obs[cut],types[cut],[a[:,cut] for a in anchors],roots,choices,fps)
    assert short==[e for e in result if e[0]<=mid] and not guard
    p=OUT/'units'/key/'sealed.json'
    write(p,dict(key=key,scope=result,prefix=True,prior=stamp,fps=fps,GT_open_attempts=0))
    return pin(p)


def generate():
    src=parent.OUT/'tracking'/'before_GT.json'
    data=read(src)
    guard=gaze.generation_guard()
    assert not data['GT_open_attempts']
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(generate_one,data['units'].items()))
    assert not guard and len(units)==8
    write(OUT/'before_GT.json',dict(units=units,prior=pin(src),protocol=pin(parent.OUT/'ONE_SIDE_PROTOCOL.md'),
          seconds=perf_counter()-start,scope=data['totals'],GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def age_group(age,fps):
    if age==0:
        return 'current'
    if age<=fps:
        return '0_to_1'
    if age<=2*fps:
        return '1_to_2'
    if age<=5*fps:
        return '2_to_5'
    return '5_to_10'


def audit(stamp):
    from scripts.a800_face_proxy_risk import truth

    data=verify(stamp)
    d,v=data['key'].split('/')
    target=gaze.PAIRS[d][1]
    m=gaze.subset_metadata(target,v)
    y=truth(m,target,v)
    loc={tuple(x):i for i,x in enumerate(m['videos'][v]['observations'])}
    fps=data['fps']
    details=defaultdict(lambda:defaultdict(Counter))
    for t,q,category,acts,donors in data['scope']:
        for i,regime in enumerate(parent.DONORS):
            candidates=Counter()
            invalid=sum(r[1+i] and not y[q,loc[t,r[0]]] for r in donors)
            for row in acts:
                k,age,*on=row
                if on[i]:
                    continue
                target_row=bool(y[q,loc[t,k]])
                scope=age_group(age,fps)
                details[regime][scope].update(available=1,true_incoming=target_row,
                    active_truth_persistence=target_row and bool(y[q,loc[t-age,k]]))
                if target_row:
                    candidates[scope]+=1
            details[regime]['all'].update(recoverable_count=min(invalid,candidates.total()),
                    immediate=min(invalid,candidates['current']),
                    later=min(invalid,candidates.total()-candidates['current']))
    return data['key'],{k:dict(v) for k,v in details.items()}


def evaluate():
    parent.ledger.canonical_oracle()
    source=OUT/'before_GT.json'
    master=read(source)
    assert not master['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        details=dict(pool.map(audit,master['units'].items()))
    results=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for item,v in details.items():
        for k,z in v.items():
            for age,r in z.items():
                results[item.split('/')[0]][k][age].update(r)
    write(OUT/'RESULT.json',dict(per_video=details,directions=results,source=pin(source),
                                reported_as='fixed-match row opportunity only'))
    print('ONE SIDE', {d:{k:dict(z['all']) for k,z in v.items()} for d,v in results.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('generate','evaluate'))
    globals()[parser.parse_args().stage]()
