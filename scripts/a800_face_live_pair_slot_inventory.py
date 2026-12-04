"""Inventory the nominal scheduling support before changing another query."""

from collections import Counter, defaultdict
from itertools import combinations

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
import a800_face_live_pair_boundary as r


def unit(job):
    u,source,_,_=job
    c=u['case']
    original=r.verify(source)
    tape=r.verify((original['book'],original['answers_sha']))
    signature={}
    counts=Counter()
    for rows in r.tape_runner.batches(tape).values():
        if len(rows)<2:
            continue
        flags=set()
        for x,y in combinations(rows,2):
            one=(x['view'],x['query_text'])
            two=(y['view'],y['query_text'])
            for view,text in (one,two):
                if (view,text) not in signature:
                    signature[view,text]=(view,classify_semantic_cortical_route(text,view)[0])
            if signature[one]!=signature[two]:
                continue
            label='same_query' if x['query_id']==y['query_id'] else 'different_query'
            counts['pairs_'+label]+=1
            flags.add(label)
        for label in flags:
            counts['frames_'+label]+=1
        counts['frames_with_more_than_one']+=1
    return r.old.identify(job),counts


if __name__=='__main__':
    guard=r.gaze.generation_guard()
    jobs,sources=r.old.scope(False)
    all_=dict(map(unit,jobs))
    totals=defaultdict(Counter)
    for key,value in all_.items():
        totals[key[:2]].update(value)
    assert not guard and len(all_)==148
    r.write(r.OUT/'SLOT_INVENTORY.json',dict(directions=totals,units=all_,sources=dict(map(r.pin,sources)),
         note='nominal view and semantic route match; actual processor costs for cross-query replacement are not established',
         GT_open_attempts=0))
    print(dict(totals),flush=True)
