"""Paired video-cluster differences and coverage of changed fixation targets."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.a800_face_balanced_gaze import OUT, PUBLIC, VIDEO, LAST, PAIRS, KD, POLICIES, read, atomic_json, file_sha, master_path, cohort
from scripts.a800_face_stream25_report import official,hota

REFERENCES = ('FIXED4800_SOFT_KD_SINGLE_MATCH25','FIXED4800_SOFT_KD_FACE_MATCH25','FIXED4800_POOLED_FACE_MATCH25')


def official_comparisons(files, bootstrap):
    methods = files[0].keys()
    array = {m:np.stack([f[m] for f in files]) for m in methods}
    aggregate = {m:float(hota(x.sum(0))) for m,x in array.items()}
    strongest = max(REFERENCES,key=aggregate.get)
    diffs = [(pl+'_MIXED',baseline) for pl in POLICIES for baseline in ('PREVIOUS',*REFERENCES)]
    diffs += [('FOCUS_MIXED','SURVEY_MIXED'),('FOCUS_MIXED','FOCUS_DIRECT'),('FOCUS_MIXED','FOCUS_OWN_SIGN')]
    draws = np.random.RandomState(0).randint(len(files), size=(2000,len(files))) if bootstrap else None
    result = {}
    for a,b in diffs:
        row = dict(delta=aggregate[a]-aggregate[b])
        if bootstrap:
            sample=hota(array[a][draws].sum(1))-hota(array[b][draws].sum(1))
            row['CI95']=np.quantile(sample,[.025,.975]).tolist()
        result[a+' minus '+b]=row
    return dict(HOTA=aggregate,strongest=strongest,compared=result,videos=len(files))


def report(scope):
    results=read(PUBLIC/f'face_balanced_gaze_{scope}_20261201.json')
    prior={(c['pair'],c['evaluated_video']) for c in cohort()}
    groups=defaultdict(lambda:defaultdict(list))
    rows={}
    for name,u in sorted(results['units'].items()):
        p,v=name.split('/')
        original=LAST/('pilot' if v==VIDEO[PAIRS[p][1]] else 'full')/p/v
        refs=read(KD/'units'/p/v/'sealed.json')['tasks']
        tasks=[(t['method'],t) for t in refs if t['method'] in REFERENCES]
        tasks.append(('PREVIOUS',next(t for t in read(original/'sealed.json')['tasks'] if t['method']=='VERIFIED')))
        cost={}
        for pl in POLICIES:
            unit=read(OUT/pl/p/v/'sealed.json')
            tasks.extend((pl+'_'+t['method'],t) for t in unit['tasks'])
            cost[pl]={**unit['cost'], 'wall':unit['wall'],'adapt':unit['stats']['adapt_and_emit_sec'],
                      'asked_queries':unit['asked_queries'],'queries':unit['queries'],'trust':unit['trust'],
                      'ranker_backend':unit.get('ranker_backend','cuda_reference')}
        local={m:official([t]) for m,t in tasks}
        groups[p]['all'].append(local)
        if (p,v) not in prior: groups[p]['added'].append(local)
        streams=[[json.loads(line) for line in (OUT/pl/p/v/'choices.jsonl').read_text().splitlines()] for pl in POLICIES]
        aligned=[(a,b) for a,b in zip(*streams,strict=True) if a['track']==b['track']]
        attention = dict(only_one_choice=sum(r['available_size']==1 for r in streams[1]),
            no_trust_with_choice=sum(r['available_size']>1 and r['trust_before']==0 for r in streams[1]),
            same_track=len(aligned), same_track_different_probability=sum(a['teacher']!=b['teacher'] for a,b in aligned),
            same_track_different_propensity=sum(a['pi']!=b['pi'] for a,b in aligned))
        rows[name]=dict(cost=cost, changed_tracks=u['changed_tracks'], previous_asked=u['previous_asked'],attention=attention)
    stats={p:{sub:official_comparisons(units,scope=='full' and p not in ('C2','C5'))
           for sub,units in group.items()} for p,group in groups.items()}
    for p,data in stats.items():
        for m,x in data['all']['HOTA'].items():
            other='PREVIOUS_VERIFIED' if m=='PREVIOUS' else m
            assert abs(results['results'][p][other]-x)<1.e-10
    atomic_json(PUBLIC/f'face_balanced_{scope}_summary_20261201.json',dict(
        paired=stats,video_cost=rows,seal_sha=file_sha(master_path(scope)),
        bootstrap='2000 resamples of videos, seed 0; full Dance/Sports only. KITTI point estimates.'))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('scope',choices=['pilot','full'])
    report(a.parse_args().scope)

