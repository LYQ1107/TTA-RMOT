"""Check where the same visual budget can support a genuine later answer."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

import a800_face_abstention_feedback as method

gaze=method.gaze
read,write,pin,verify=method.read,method.write,method.pin,method.verify
OUT=method.OUT


def select(obs,roots,paid,plan,fps):
    min_lag=max(2,int(np.ceil(.2*fps)))
    updates=defaultdict(dict)
    old=None
    prev=set()
    out=[]
    stock=Counter()
    for t,cols in gaze.by_frame(obs).items():
        tracks={int(obs[j,1]) for j in cols}
        live=tracks&prev if old==t-1 else set()
        method.audit.current.expire(updates,live,t,10*fps)
        current=plan.get(t)
        if current is not None:
            k=current['k']
            cap=len(current['atom'])+len(current['whole'])
            same=set(current['root'])
            earlier=[(t-at,abs(p-.5),q,at) for q,(at,p) in updates[k].items() if t-at>=min_lag and q not in same]
            stock.update(sites=1,slots=cap,possible_sites=int(bool(earlier)))
            # Fixed chronological queue. When possible use the earliest unrestated answer first.
            winner=sorted(earlier,key=lambda a:(-a[0],a[1],a[2]))[:cap]
            if winner:
                out.append(dict(frame=t,track=k,queries=[q for _,_,q,_ in winner],
                                original_frames=[at for _,_,_,at in winner],replace_slots=len(winner)))
                stock['candidates']+=len(winner)
                for _,_,q,_ in winner:
                    updates[k].pop(q)
        for (q,k),p in {**roots.get(t,{}),**{(q,k):p for q,k,p in paid.get(t,())}}.items():
            if method.uncert(p):
                updates[k][q]=(t,p)
            else:
                updates[k].pop(q,None)
        old,prev=t,tracks
    return out,stock


def case(x):
    guard=gaze.generation_guard()
    e,main,old,target,v,md,obs,raw,kind,roots,paid,fps,_=method.audit.inputs(x)
    scope=verify(main['audit']['source'])
    plan={int(t):r for t,r in scope['schedule'].items()}
    out,counts=select(obs,roots,paid,plan,fps)
    middle=(obs[:,0].min()+obs[:,0].max())//2
    prefix,_=select(obs[obs[:,0]<=middle],roots,paid,plan,fps)
    assert prefix==[r for r in out if r['frame']<=middle] and not guard
    return e['key'],dict(events=out,source=x,counts=counts)


def main():
    f=method.audit.gap.OUT/'before_GT.json'
    p=read(f)
    with ProcessPoolExecutor(20) as pool:
        a=dict(pool.map(case,p['units'].values()))
    overall=defaultdict(Counter)
    for k,r in a.items():
        overall[k[:2]].update(r['counts'])
    write(OUT/'feedback_budget.json',dict(source=pin(f),cohort=148,units=a,counts=overall,
                  GT_open_attempts=0,scope='Opportunity check. New teacher outputs have not been read or created.'))
    print('EXISTING SLOT CAPACITY FOR REVISITING UNCERTAIN QUERIES',dict(overall),flush=True)


if __name__=='__main__':
    main()
