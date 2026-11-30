"""Causal scheduling witness for acquiring and revisiting two different identities at a true source boundary."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.a800_face_conditional_transfer import PUBLIC,PAIRS,RAW,atomic_json,cases,generation_guard,margin_bank,metadata,read


def unit(c):
    guard=generation_guard()
    pair,v=c['pair'],c['evaluated_video']
    model,target=PAIRS[pair]
    meta=metadata(target)
    obs=np.asarray(meta['videos'][v]['observations'])
    eps=[e for e in meta['episodes'] if e['video_id']==v]
    start=np.array([e['start'] for e in eps])
    native=margin_bank(target,model)
    opened=set()
    pending={}
    seen=set()
    completed=Counter()
    visits=Counter()
    stats=Counter()
    spent=issued=0
    for now in np.unique(obs[:,0]):
        idx=np.flatnonzero(obs[:,0]==now)
        ids=obs[idx,1]
        present=set(ids.tolist())
        seen.update(present)
        cap=max(1,round(.075*len(eps)*len(seen)))
        issued+=min(4,len(eps)*len(ids),cap-issued)
        available=min(4,issued-spent)
        if available<2:
            continue
        m=native[start[:,None]+idx]
        k=(m>0).sum(1)
        orders=np.argsort(-m,axis=1,kind='stable')
        pool=[]
        for q in np.flatnonzero((k>0)&(k<len(idx))):
            i,j=orders[q,k[q]-1:k[q]+1]
            edge=int(q),int(min(ids[i],ids[j])),int(max(ids[i],ids[j]))
            if edge not in opened:
                pool.append((visits[int(q)],float(m[q,i]-m[q,j]),edge))
        # The current frame's hypothetical answers are unknown to this capacity test.
        frame_cells=set()
        for edge,first in list(pending.items()):
            q,a,b=edge
            cells={(q,a),(q,b)}
            if available>=2 and first<now and a in present and b in present and not (cells & frame_cells):
                frame_cells.update(cells)
                del pending[edge]
                completed[q]+=1
                spent+=2
                available-=2
        for _,_,edge in sorted(pool):
            q,a,b=edge
            cells={(q,a),(q,b)}
            if available>=2 and not (cells & frame_cells):
                frame_cells.update(cells)
                opened.add(edge)
                visits[q]+=1
                pending[edge]=int(now)
                spent+=2
                available-=2
        if available>=2:  # No available pair. One ordinary presence observation leaves a credit for a later eye movement.
            stats['singles']+=1
            spent+=1
        assert len(frame_cells)<=4 and spent<=issued
    actual=read(RAW/pair/v/'sealed.json')['stats']['actual_calls']
    assert issued==actual and not guard,(pair,v,cap,issued,actual,guard)
    return pair,dict(video=v,queries=len(eps),existing_budget=actual,hypothetical_spend=spent,
        started=len(opened),revisited=sum(completed.values()),still_open=len(pending),potential_verified_queries=len(completed),
        absolute_ceiling=issued//4,singles=stats['singles'])


def main():
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(unit,cases()))
    totals=defaultdict(Counter)
    for p,r in rows:
        totals[p].update({k:v for k,v in r.items() if k!='video'})
    assert len(rows)==148 and sum(r['existing_budget'] for _,r in rows)==14038
    atomic_json(PUBLIC/'face_revisit_capacity_20261201.json',dict(results=totals,units={p+'/'+r['video']:r for p,r in rows},
        new_teacher_calls=0,reads_GT=False,interpretation='Feasible causal schedule only. No teacher votes, selection gains or speed gains measured.'))


if __name__=='__main__':
    main()
