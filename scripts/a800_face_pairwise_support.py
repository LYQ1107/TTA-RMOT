"""Measure observed pair topology and teacher ranking accuracy after sealing."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import a800_face_pairwise_readout as r


def groups(edges):
    links={}
    for i,j in edges:
        links.setdefault(i,set()).add(j)
        links.setdefault(j,set()).add(i)
    remaining=set(links)
    counts=[]
    while remaining:
        start=remaining.pop()
        agenda=[start]
        n=1
        while agenda:
            next_id=agenda.pop()
            more=links[next_id]&remaining
            agenda.extend(more)
            n+=len(more)
            remaining-=more
        counts.append(n)
    return counts


def classify(labels, probabilities):
    if labels[0]==labels[1]:
        return 'same_label'
    signed=(bool(labels[0])-bool(labels[1]))*(probabilities[0]-probabilities[1])
    return 'correct' if signed>0 else ('wrong' if signed<0 else 'tie')


def unit(stamp):
    from scripts.a800_face_proxy_risk import truth

    sealed=r.verify(stamp)
    assert not sealed['GT_open_attempts']
    d,video=sealed['key'].split('/')
    _,target=r.gaze.PAIRS[d]
    md=r.gaze.subset_metadata(target,video)
    capture=r.verify(sealed['audit']['source'])
    source=r.verify(capture['source'])
    rows=r.verify((source['book'],source['answers_sha']))
    obs=np.asarray(md['videos'][video]['observations'])
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    events=r.main.events(rows,ids)
    by=r.gaze.by_frame(obs)
    pinned=sealed['pins']['P_NATIVE']
    native=r.official.fair.source_mask(sealed['tasks']['P_NATIVE'],pinned,md)
    labels=truth(md,target,video)
    counts=Counter()
    graphs=defaultdict(set)
    for t,incoming in events.items():
        ind={int(obs[j,1]):j for j in by[t]}
        queries=defaultdict(list)
        for q,k,p in incoming:
            queries[q].append((k,p))
        for q, records in queries.items():
            visit = np.array([ind[k] for k,_ in records],dtype=int)
            selected = native[q,visit]
            matched = labels[q,visit]
            if len(visit)>1:
                counts['oracle_swaps_in_exact_groups'] += int(min(np.count_nonzero(selected & ~matched),
                                                                   np.count_nonzero(~selected & matched)))
            for (i,p),(j,z) in combinations(records,2):
                counts['pairs']+=1
                graphs[q].add(r.pair_key(i,j))
                flag=classify((labels[q,ind[i]],labels[q,ind[j]]),(p,z))
                outside=bool(native[q,ind[i]]!=native[q,ind[j]])
                counts[flag]+=1
                counts['roster_boundary']+=outside
                if outside:
                    counts['boundary_'+flag]+=1
                if abs(p-z)>=.25:
                    counts['strong_'+flag]+=1
    expected_tracks=len(np.unique(obs[:,1]))*len(ids)
    for edges in graphs.values():
        components=groups(edges)
        counts['vertices']+=sum(components)
        counts['edges']+=len(edges)
        counts['components']+=len(components)
        counts['largest_component_vertices']+=max(components)
    counts['query_count']=len(ids)
    counts['queries_with_pair']=len(graphs)
    counts['all_query_track_vertices']=expected_tracks
    return sealed['key'],counts


if __name__=='__main__':
    root=r.OUT/'tracking'/'before_GT.json'
    p=r.read(root)
    assert not p['GT_open_attempts'] and len(p['units'])==148
    assert all(r.sha(Path(f))==h for f,h in p['sources'].items())
    d=defaultdict(Counter)
    with ProcessPoolExecutor(12) as pool:
        values=dict(pool.map(unit,p['units'].items()))
    for key,a in values.items():
        d[key[:2]].update(a)
    assert sum(a['pairs'] for a in d.values())==3977
    r.write(r.OUT/'PAIR_QUALITY.json',dict(directions=d,by_video=values,source=r.pin(root),
                  scope='observed active exact pairs only; cohort is DEV; GT used after seal'))
    print({k:{m:v[m] for m in ('pairs','correct','wrong','tie','same_label','roster_boundary')}
           for k,v in d.items()},flush=True)
