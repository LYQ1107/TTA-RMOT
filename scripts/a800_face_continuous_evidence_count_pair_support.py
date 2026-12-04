"""Count actual same-query pair supervision without opening any evaluation labels."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
import a800_face_continuous_evidence as r


def unit(job):
    guard = r.gaze.generation_guard()
    u, source, _, _ = job
    c = u['case']
    d,v,target = c['pair'],c['evaluated_video'],c['target']
    s = r.verify(source)
    rows = r.verify((s['book'],s['answers_sha']))
    md = r.gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    events = r.main.events(rows,ids)
    recent = {}
    live,previous=set(),None
    total=Counter()
    for t, ix in r.gaze.by_frame(obs).items():
        here = set(map(int,obs[ix,1]))
        keep = here & live if previous==t-1 else set()
        for key in list(recent):
            if key[1] not in keep or t-recent[key][0]>2*r.FPS[target]:
                del recent[key]
        live,previous=here,t
        incoming = events.get(t,())
        if not incoming:
            continue
        by=defaultdict(list)
        for q,k,p in incoming:
            by[q].append((k,p))
            total['answers'] += 1
        for q, present in by.items():
            answered = {k for k,_ in present}
            for (i,a),(j,b) in combinations(present,2):
                assert i!=j
                total['exact_pairs'] += 1
                total['exact_gap_ge_025'] += abs(a-b)>=.25
            for (oldq,k),(_,p) in recent.items():
                if oldq==q and k not in answered:
                    for _,pnow in present:
                        total['causal_pairs'] += 1
                        total['causal_gap_ge_025'] += abs(pnow-p)>=.25
        for q,k,p in incoming:
            recent[q,k] = (t,p)
    assert total['answers']==s['calls'] and not guard
    return d,v,total


if __name__=='__main__':
    jobs,sources=r.scope(False)
    directions,all_rows=defaultdict(Counter),{}
    with ProcessPoolExecutor(12) as pool:
        for d,v,counts in pool.map(unit,jobs):
            directions[d].update(counts)
            all_rows[f'{d}/{v}']=counts
    assert len(all_rows)==148
    r.write(r.OUT/'PAIR_SUPPORT.json',dict(directions=directions,by_video=all_rows,
           rule='same frame or older within 2 seconds and both continuously visible',GT_open_attempts=0,
           inputs=dict(map(r.pin,sources))))
    print(dict(directions),flush=True)
