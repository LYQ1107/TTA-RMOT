"""Matched expression and rank-band opportunities with real frozen-teacher observations."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import softmax

from flex_uda.active.balanced_gaze import BalancedGaze,rank_bands
from scripts.a800_face_conditional_transfer import (OUT as LAST,PUBLIC,VIDEO,FEATURES,KD,PAIRS,RAW,CurrentFrameTeacher,
    cases,configure_worker,read,file_sha,atomic_json,generation_guard,stream,subset_metadata,seal_mask,verify_predictions)
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

OUT=LAST.parent/'face_balanced_gaze_20261201'
POLICIES=('SURVEY','FOCUS')


def cohort():
    all_cases=cases()
    second={target:min(c['evaluated_video'] for c in all_cases if c['target']==target and c['evaluated_video']!=v)
            for target,v in VIDEO.items()}
    chosen=[c for c in all_cases if c['evaluated_video'] in (VIDEO[c['target']],second[c['target']])]
    assert len(chosen)==12
    return chosen


def contract():
    def run(steps,policy):
        rng=np.random.RandomState(3)
        r=BalancedGaze(['red shirt','blue shirt','white player','a player'],rng.rand(4,2,64),None,
                       video='synthetic',policy=policy,device='cpu')
        scores=[]
        for t in range(steps):
            ids=np.arange(5*t,5*t+7)
            scores.append(r.step(t,ids,rng.rand(7,4),rng.rand(7,768),np.ones(7,bool),rng.randn(4,7),
                lambda q,k:((q+k+t)%5)/4))
        assert max(x['weight'] for x in r.journal)<=2+1e-9
        count=np.bincount([x['q'] for x in r.journal],minlength=4)
        assert count.max()-count.min()<=1
        assert sum(count)==r.count and np.isfinite(r.forecast_loss).all()
        return r,scores
    s,sv=run(12,'SURVEY'); f,fv=run(12,'FOCUS')
    short,small=run(6,'FOCUS')
    assert all(np.array_equal(a,b) for a,b in zip(small,fv))
    slots=lambda r:[(e['frame'],e['q'],e['planned_band'],e['draw']) for e in r.journal]
    assert slots(s)==slots(f) and short.journal==f.journal[:len(short.journal)]
    assert np.array_equal(rank_bands(np.array([[2.,2.,1.]])),[[0,0,1]])
    probabilities=np.array([.2,.3,.5]);y=np.array([1.,0.,.9])
    assert np.isclose(sum(probabilities*y/(3*probabilities)),y.mean())
    print('PASS equal slots, known design weights, fresh-batch forecasts and exact output prefixes')


def unit(case,policy,teacher,guard,*,fast_cpu=False):
    pair,v=case['pair'],case['evaluated_video']
    dest=OUT/policy/pair/v
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'sealed.json').exists():
        validate(dest)
        return
    model,target=PAIRS[pair]
    assert file_sha(Path(case['temporal_queries']))==case['temporal_queries_sha256']
    f=FEATURES/target/v
    assert file_sha(f/'features.npy')==read(f/'receipt.json')['fresh_sha']
    before=dict(teacher.client.stats) if teacher.client else {}
    teacher.batches=[]
    states=[]
    def factory(*args):
        if fast_cpu:
            from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
            r=FastBalancedGaze(*args,video=v,policy=policy,device="cpu")
        else:
            r=BalancedGaze(*args,video=v,policy=policy)
        states.append(r)
        return r
    extra={}
    start=time.perf_counter()
    main,answers,stats=stream(case,teacher,dest,ranker_class=factory,external_budget=False,feature_root=FEATURES,
        extra_readouts=extra)
    wall=time.perf_counter()-start
    r,=states
    old=read(RAW/pair/v/'sealed.json')
    assert stats['actual_calls']==len(answers)==old['stats']['actual_calls']==read(KD/'units'/pair/v/'sealed.json')['calls']
    cost={k:x-before.get(k,0) for k,x in teacher.client.stats.items()}
    assert cost['new_calls']==len(answers) and cost['cache_hits']==0
    assert [a['key'] for a in answers]==[k for b in teacher.batches for k in b['keys']]
    queries=read(Path(case['temporal_queries']))['queries']
    for x,a in zip(r.journal,answers,strict=True):
        assert x['frame']==a['frame_id'] and x['track']==a['track_id'] and queries[x['q']]['query_id']==a['query_id']
        assert max(a['causal_frames'])<=a['frame_id'] and x['weight']<=2+1e-9
    extra.pop('diagnostic')
    tasks=[]
    md=subset_metadata(target,v)
    for m,z in dict(MIXED=main,**extra).items():
        assert np.isfinite(z).all()
        folder=dest/m
        folder.mkdir(exist_ok=True)
        seal_mask(folder,md,(z>0).ravel(),target=target,model=model,method=m,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=v,method=m,folder=str(folder)))
    hashes={}
    for fname,rows in [('answers',answers),('choices',r.journal)]:
        file=dest/(fname+'.jsonl')
        file.write_text(''.join(json.dumps(a)+'\n' for a in rows))
        hashes[fname]=file_sha(file)
    assert not guard
    atomic_json(dest/'sealed.json',dict(tasks=tasks,policy=policy,GT_open_attempts=0,sha256=hashes,
        cost=cost,stats=stats,wall=wall,ranker_backend="cpu_fast" if fast_cpu else "cuda_reference",trust=r.trust,mix=softmax(-r.forecast_loss).tolist(),
        weight_sha=EXPECTED_WEIGHT_SHA,queries=len(queries),asked_queries=len({x['q'] for x in r.journal}),
        distinct_query_track=len(r.verified_pairs)))


def validate(dest):
    u=read(dest/'sealed.json')
    for f,sha in u['sha256'].items():
        assert file_sha(dest/(f+'.jsonl'))==sha
    for t in u['tasks']:
        verify_predictions(Path(t['folder']))
    assert not u['GT_open_attempts'] and u['cost']['cache_hits']==0
    return u


def run(shard,workers,scope="pilot",fast_cpu=False):
    configure_worker()
    guard=generation_guard()
    jobs=[(c,p) for c in (cohort() if scope=="pilot" else cases()) for p in POLICIES]
    if scope=="full":
        pilot=read(OUT/"all_sealed_before_GT.json")["units"]
        jobs=[(c,p) for c,p in jobs if str(OUT/p/c["pair"]/c["evaluated_video"]) not in pilot]
    bins=[[] for _ in range(workers)]
    weights=np.zeros(workers)
    for c,p in sorted(jobs,key=lambda k:-k[0]['logical_budget']):
        j=int(np.argmin(weights))
        bins[j].append((c,p));weights[j]+=150+c['logical_budget']
    OUT.mkdir(exist_ok=True,parents=True)
    teacher=CurrentFrameTeacher(OUT/f'{scope}_worker_{shard}.sqlite')
    for c,p in bins[shard]:
        unit(c,p,teacher,guard,fast_cpu=fast_cpu)
        print(c['pair'],c['evaluated_video'],p,flush=True)
    if teacher.client:
        teacher.client.close()


def master_path(scope):
    return OUT/("all_sealed_before_GT.json" if scope=="pilot" else "full_all_sealed_before_GT.json")


def seal(scope="pilot"):
    all_sealed={}
    for c in (cohort() if scope=="pilot" else cases()):
        pair,v=c['pair'],c['evaluated_video']
        slots=[]
        for p in POLICIES:
            path=OUT/p/pair/v
            u=validate(path)
            all_sealed[str(path)]=file_sha(path/'sealed.json')
            rows=[json.loads(line) for line in (path/'choices.jsonl').read_text().splitlines()]
            slots.append([(x['frame'],x['q'],x['planned_band'],x['draw']) for x in rows])
            counts=np.bincount([x['q'] for x in rows],minlength=u['queries'])
            assert counts.max()-counts.min()<=1
        assert slots[0]==slots[1]
    assert len(all_sealed)==(24 if scope=="pilot" else 296)
    atomic_json(master_path(scope),dict(units=all_sealed,GT_open_attempts=0))


def evaluate(scope="pilot"):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    master=master_path(scope)
    grouped=defaultdict(dict)
    tasks=[]
    for path,sha in read(master)['units'].items():
        path=Path(path)
        assert file_sha(path/'sealed.json')==sha
        u=validate(path)
        tasks+=u['tasks']
        grouped[path.parent.name,path.name][u['policy']]=u
    evaluate_many(tasks,max_workers=12)
    directions=defaultdict(lambda:defaultdict(list))
    units={}
    for (p,v),policies in sorted(grouped.items()):
        ta=[]
        detail={}
        for name,u in policies.items():
            ta.extend((name+'_'+t['method'],t) for t in u['tasks'])
            detail[name]={k:u[k] for k in ('cost','stats','wall','trust','mix','asked_queries','distinct_query_track','queries')}
        original=LAST/('pilot' if v==VIDEO[PAIRS[p][1]] else 'full')/p/v
        ta.extend(('PREVIOUS_'+t['method'],t) for t in read(original/'sealed.json')['tasks'] if t['method'] in ('VERIFIED','SELF','DIRECT'))
        ta.extend((t['method'],t) for t in read(KD/'units'/p/v/'sealed.json')['tasks'] if t['method'].endswith('MATCH25'))
        scores={}
        for name,t in ta:
            stat=official([t])
            scores[name]=float(hota(stat))
            directions[p][name].append(stat)
        streams=[[json.loads(line) for line in (OUT[tag]/p/v/'choices.jsonl').read_text().splitlines()] for tag in POLICIES]
        different=sum(a['track']!=b['track'] for a,b in zip(*streams,strict=True))
        units[p+'/'+v]=dict(HOTA=scores,detail=detail,changed_tracks=different,
            previous_asked=len({json.loads(l)['query_id'] for l in (original/'answers.jsonl').read_text().splitlines()}))
    results={p:{m:float(hota(np.sum(v,axis=0))) for m,v in grouped.items()} for p,grouped in directions.items()}
    atomic_json(PUBLIC/f'face_balanced_gaze_{scope}_20261201.json',dict(results=results,units=units,
        source=str(master),sha256=file_sha(master),directions=6,physical_videos=len({v for _,v in grouped}),DEV=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['contract','run','seal','evaluate'])
    p.add_argument('--shard',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    p.add_argument("--scope", choices=["pilot","full"],default="pilot")
    p.add_argument("--fast-cpu",action="store_true")
    args=p.parse_args()
    if args.phase=='run': run(args.shard,args.workers,args.scope,args.fast_cpu)
    elif args.phase=='contract': contract()
    else: globals()[args.phase](args.scope)
