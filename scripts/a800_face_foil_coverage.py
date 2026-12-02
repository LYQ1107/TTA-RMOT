"""Inventory how much of the complete sealed clock can use predicate-focused views."""
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from flex_uda.active.foveal_foil import foil
from scripts import a800_face_foil_foveation as run


def main():
    live,bank=run.live,run.bank
    guard=bank.generation_guard()
    pin,clock=run.depth.pins()
    coverage=defaultdict(Counter)
    units={}
    for c in live.cohort('full'):
        d,t,v=(c[k] for k in ('pair','target','evaluated_video'))
        p=Path(c['temporal_queries'])
        assert live.sha(p)==c['temporal_queries_sha256']
        queries={q['query_id']:foil(q['query_text']) for q in bank.read(p)['queries']}
        meta=live.subset_metadata(t,v)['videos'][v]
        tracks=defaultdict(list)
        for f,tr in meta['observations']:
            tracks[tr].append(f)
        p=Path(pin[d,v]['journal'])
        assert live.sha(p)==pin[d,v]['journal_sha']
        old=bank.read(p)
        counts=Counter(episodes=len(queries),understood=sum(x is not None for x in queries.values()),calls=len(old))
        for row in old:
            choice=queries[row['query_id']]
            if choice is None:
                counts['no_foil']+=1
                continue
            kind=choice[0]
            if kind=='motion':
                f=row['frame_id']
                timestamps=tracks[row['track_id']]
                i=bisect_right(timestamps,f-2)-1
                if i<0 or f-timestamps[i]>6:
                    counts['no_motion_history']+=1
                    continue
            counts[kind]+=1
            counts['usable']+=1
        assert counts['calls']==counts['no_foil']+counts['no_motion_history']+counts['usable']
        coverage[d].update(counts)
        units[f'{d}/{v}']=counts
    assert len(units)==148 and sum(x['calls'] for x in coverage.values())==14038
    assert sum(x['episodes'] for x in coverage.values())==3506 and not guard
    bank.atomic_json(bank.PUBLIC/'face_foil_coverage_20261202.json',dict(
        clock=clock,GT_open_attempts=0,directions=coverage,units=units))
    print(dict(coverage),flush=True)


if __name__=='__main__':
    main()
