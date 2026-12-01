"""Check whether a kit contrast relative to team-mates identifies the libero."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from scripts.a800_face_chromatic import Reader
from scripts.a800_face_team_occupancy import (
    OUT as PARENT, atomic_json, cohort, keep_count, official_part, report, side_groups, unit,
)

NAME='face_libero_20261202'
OUT=PARENT.parent/NAME
ARMS=('SIDE_ONLY','KIT_SORT','ROLE_COUNT_ONLY','KIT_ROLE')


def jersey_oddness(colours):
    """Leave the individual out of its team-mates' typical distance estimate."""
    d=np.sqrt(np.square(colours[:,None]-colours[None,:]).sum(-1)/2)
    n=len(d)
    off=np.triu_indices(n-1,1)
    ranks=np.zeros(n)
    for i in range(n):
        remaining=np.delete(np.arange(n),i)
        pool=d[np.ix_(remaining,remaining)][off]
        low,high=np.quantile(pool,[.25,.75])
        ranks[i]=np.median(d[i,remaining])-high-1.5*(high-low)
    return ranks


def predict(base,obs,frozen,signal,team_queries,paid,*,features):
    output={m:base.copy() for m in ARMS}
    known=defaultdict(set)
    use=Counter()
    for f in np.unique(obs[:,0]):
        frame=np.flatnonzero(obs[:,0]==f)
        ids=obs[frame,1]
        where=side_groups(signal[frame])
        for q,tr in paid.get(f,()):
            known[q].add(tr)
        for side in (-1,1):
            queries=[q for q,s in team_queries.items() if s==side]
            if not queries:
                continue
            valid=(where==side) & (features[frame,9]>0)
            kit=np.zeros(len(ids))
            active=np.flatnonzero(valid)
            if len(active)>=4:
                kit[active]=jersey_oddness(features[frame[active],:9])
            if len(active)>=4:
                order=active[np.lexsort((ids[active],-kit[active]))]
                best=order[0]
                strong=kit[best]>.05 and kit[best]-kit[order[1]]>.05
            else:
                strong=False
            for q in queries:
                free=np.array([t not in known[q] for t in ids],bool)
                ix=frame[free]
                before=base[q,ix]
                a=keep_count(side*signal[ix],where[free]==side,ids[free],int(before.sum()))
                # Equal membership quota. Confident same-team identities remain the first rank group.
                b=keep_count(kit[free]+1e-9*side*signal[ix],where[free]==side,ids[free],int(before.sum()))
                output['SIDE_ONLY'][q,ix]=a
                output['KIT_SORT'][q,ix]=b
                y=before
                if strong and (free[best] or base[q,frame[best]]):
                    y=np.zeros(len(ix),bool)
                    fixed_positive=(~free&base[q,frame]).any()
                    if free[best] and not fixed_positive:
                        y[frame[best]==ix]=True
                output['KIT_ROLE'][q,ix]=y
                output['ROLE_COUNT_ONLY'][q,ix]=keep_count(frozen[q,ix],before,ids[free],int(y.sum()))
                use.update(free=len(ix),covered=len(ix) if strong else 0,
                           adds=int(np.count_nonzero(y&~before)),drops=int(np.count_nonzero(before&~y)),
                           old_empty=int(not base[q,frame].any()),new_empty=int(not output['KIT_ROLE'][q,frame].any()))
        for m in ARMS[:2]:
            np.testing.assert_array_equal(output[m][:,frame].sum(1),base[:,frame].sum(1))
        np.testing.assert_array_equal(output['ROLE_COUNT_ONLY'][:,frame].sum(1),output['KIT_ROLE'][:,frame].sum(1))
    return output,use


def decoder(c,obs):
    x=Reader(c)
    assert np.array_equal(x.obs,obs) and (x.times[x.index]<=obs[:,0]).all()
    hist=x.hist[x.index,0].astype(float)
    counts=hist[:,:9]+.5
    desc=np.column_stack((np.sqrt(counts/counts.sum(1,keepdims=True)),hist[:,10]))
    def current(base,o,*args):
        if len(o)!=len(obs):
            cut=o[:,0].max()
            keep=obs[:,0]<=cut
            np.testing.assert_array_equal(obs[keep],o)
            use=desc[keep]
        else:
            use=desc
        return predict(base,o,*args,features=use)
    return current


def contract():
    a=np.vstack((np.tile([1.,0.],(4,1)),[0.,1.]))
    v=jersey_oddness(a)
    assert v.argmax()==4 and v[4]==1 and np.all(v[:4]<=0)


def generate():
    contract()
    targets=[c for c in cohort('full') if c['pair'] in ('C3','C4')]
    params=partial(unit,destination=OUT,phrase='the libero of the SIDE_TEAM',decoder=decoder)
    with ProcessPoolExecutor(8) as pool:
        z=list(pool.map(params,targets))
    assert len(z)==90
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in z},tasks=[t for _,_,items in z for t in items]))
    print(len(z),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('generate','official','report'))
    m=p.parse_args().mode
    if m=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    elif m=='report':
        report(destination=OUT,name=NAME,arms=ARMS,count=24,full_method='KIT_ROLE',
               title='区分球队侧向与自由人球衣',
               context='只修改 24 个明确自由人表达，依据同侧队友的相对球衣反差。')
    else:
        generate()
