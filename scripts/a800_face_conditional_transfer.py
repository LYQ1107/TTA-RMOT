"""Matched causal replays, fresh closed-loop observations and isolated official evaluation."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import generation_guard,margin_bank,metadata,PAIRS
from flex_uda.active.conditional_query_transfer import ConditionalTransfer,VerifiedGaze
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_audited_counts import VIDEO,FEATURES,CurrentFrameTeacher
from scripts.a800_face_prefix_pilot import frame_one_pcd,stream
from scripts.a800_face_stream25 import cases,PUBLIC,V6,read
from scripts.a800_face_stream25_counts import RAW,KD,CONTROLS
from scripts.a800_face_paid_prevalence import OUT as PREVALENCE

OUT=V6.parent/'face_conditional_transfer_20261201'


def contract():
    kernel=np.array([[1,.8,-.6],[.8,1.,-.3],[-.6,-.3,1.]])
    state=ConditionalTransfer(kernel,kernel<0)
    q=k=np.array([0])
    tracks=np.array([2,8])
    source=np.array([[-4.,3.],[5.,-4.],[-2.,1.]])
    direct=np.array([[2.,3.],[-4.,-2.],[-3.,3.]])
    for a in state.counts(source,direct).values():
        assert np.array_equal(a,(direct>0).sum(1))
    state.observe(1,tracks,source,q,k,np.array([0.]))
    assert state.rel_n[2].sum()==0 and np.isclose(state.rel_n[1,1],.64)
    state.observe(2,tracks,source,q,k,np.array([1.]))
    assert np.isclose(state.rel_n[2,0],.6) and state.rel_y[2].sum()==0
    assert state.rel_n[0].sum()==0 and state.weight==0
    state.observe(3,tracks,source,np.array([1,2]),np.array([0,0]),np.array([.7,.2]))
    assert all(row['weight_before']==0 and row['first_query'] for row in state.receipts[-2:])
    before=state.precision
    state.observe(4,tracks,source,np.array([1]),k,np.array([.4]))
    assert state.precision==before
    def run(n):
        rng=np.random.RandomState(7)
        r=VerifiedGaze(['red shirt','blue shirt','red person','blue person'],rng.rand(4,5,64),None,device='cpu')
        rows=[]
        for t in range(1,n+1):
            ts=np.arange(7)+3*t
            rows.append(r.step(t,ts,rng.rand(7,4),rng.rand(7,768),np.ones(7,bool),rng.randn(4,7),
                               lambda q,k: ((q+k+t)%3)/2))
        return r,rows
    r,full=run(12)
    _,short=run(6)
    assert all(np.array_equal(a,b) for a,b in zip(full,short))
    assert r.proposed>0 and r.transfer.receipts and r.count==len(r.transfer.receipts)
    print('PASS directional propagation, recipient score bin, no false complement, batch honesty, prefix invariance')


def store_unit(path,pair,v,md,masks,state,guard,receipt):
    path.mkdir(parents=True,exist_ok=True)
    model,target=PAIRS[pair]
    tasks=[]
    for name,bits in masks.items():
        dest=path/name
        dest.mkdir(exist_ok=True)
        seal_mask(dest,md,bits.ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
        tasks.append(dict(folder=str(dest),method=name,pair=pair,video=v))
    with (path/'forecasts.jsonl').open('w') as f:
        for row in state.receipts:
            f.write(json.dumps(row)+'\n')
    assert not guard and len(state.receipts)==receipt['calls']
    atomic_json(path/'sealed.json',dict(tasks=tasks,forecasts_sha=file_sha(path/'forecasts.jsonl'),
                final_weight=state.weight,GT_open_attempts=0,queries=len(md['episodes']),**receipt))


def validate_unit(p):
    unit=read(p/'sealed.json')
    assert unit['forecasts_sha']==file_sha(p/'forecasts.jsonl') and not unit['GT_open_attempts']
    if 'answers_sha' in unit:
        assert unit['answers_sha']==file_sha(p/'answers.jsonl') and unit['batches_sha']==file_sha(p/'batches.json')
    for t in unit['tasks']:
        verify_predictions(Path(t['folder']))
    return unit


def replay(case, *, directory=None, make_state=ConditionalTransfer.from_queries, readouts=('SELF','RELATION','VERIFIED')):
    guard=generation_guard()
    pair,v=case['pair'],case['evaluated_video']
    dest=(OUT/'replay' if directory is None else directory)/pair/v
    if (dest/'sealed.json').exists():
        validate_unit(dest)
        return
    model,target=PAIRS[pair]
    src=RAW/pair/v
    old=read(src/'sealed.json')
    assert old['scores_sha']==file_sha(src/'scores.npy') and old['answers_sha']==file_sha(src/'answers.jsonl')
    assert old['fresh_same_frame'] and old['frame_appearance'] and not old['GT_open_attempts']
    scores=np.load(src/'scores.npy',mmap_mode='r')
    assert file_sha(Path(case['temporal_queries']))==case['temporal_queries_sha256']
    queries=read(Path(case['temporal_queries']))['queries']
    md=subset_metadata(target,v)
    assert [r['query_id'] for r in queries]==[e['expression_id'] for e in md['episodes']]
    qi={r['query_id']:i for i,r in enumerate(queries)}
    observations=np.asarray(md['videos'][v]['observations'])
    native=margin_bank(target,model)
    starts=np.array([e['start'] for e in metadata(target)['episodes'] if e['video_id']==v])
    first=observations[observations[:,0]==observations[:,0].min()]
    pcd=frame_one_pcd(target,model,v,queries,first)
    state=make_state([q['query_text'] for q in queries],pcd)
    events=defaultdict(list)
    with (src/'answers.jsonl').open() as f:
        for line in f:
            a=json.loads(line)
            assert a['target']==target and a['video_id']==v and max(a['causal_frames'])<=a['frame_id']
            events[a['frame_id']].append((qi[a['query_id']],a['track_id'],a['probability']))
    masks={name:np.zeros(scores.shape,bool) for name in readouts}
    tic=time.perf_counter()
    for t in np.unique(observations[:,0]):
        idx=np.flatnonzero(observations[:,0]==t)
        tracks=observations[idx,1]
        source=native[starts[:,None]+idx]
        batch=events.pop(t,[])
        if batch:
            lookup={int(track):i for i,track in enumerate(tracks)}
            q=np.array([a for a,_,_ in batch])
            k=np.array([lookup[b] for _,b,_ in batch])
            state.observe(t,tracks,source,q,k,np.array([y for _,_,y in batch]))
        direct=scores[:,idx]
        rank=np.argsort(np.argsort(-direct,axis=1,kind='stable'),axis=1)
        counts=state.counts(source,direct)
        for name in readouts:
            masks[name][:,idx]=rank<counts[name][:,None]
    assert not events
    store_unit(dest,pair,v,md,masks,state,guard,dict(calls=old['stats']['actual_calls'],
        input_answers_sha=old['answers_sha'],input_scores_sha=old['scores_sha'],readout_seconds=time.perf_counter()-tic))


def configure_worker():
    import torch
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.16)


def live_case(case,path,teacher,guard):
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
    pair,v=case['pair'],case['evaluated_video']
    model,target=PAIRS[pair]
    path.mkdir(parents=True,exist_ok=True)
    if (path/'sealed.json').exists():
        validate_unit(path)
        return
    assert file_sha(Path(case['temporal_queries']))==case['temporal_queries_sha256']
    fp=FEATURES/target/v
    assert file_sha(fp/'features.npy')==read(fp/'receipt.json')['fresh_sha']
    prior_cost=dict(teacher.client.stats) if teacher.client else {}
    teacher.batches=[]
    holder=[]
    def factory(*args):
        r=VerifiedGaze(*args)
        holder.append(r)
        return r
    outputs={}
    tic=time.perf_counter()
    main,answers,stats=stream(case,teacher,path,ranker_class=factory,external_budget=False,
                              extra_readouts=outputs,feature_root=FEATURES)
    wall=time.perf_counter()-tic
    r,=holder
    outputs.pop('diagnostic')
    masks={m:a>0 for m,a in dict(VERIFIED=main,**outputs).items()}
    assert all(np.isfinite(a).all() for a in [main,*outputs.values()])
    cost={k:value-prior_cost.get(k,0) for k,value in teacher.client.stats.items()}
    assert cost['new_calls']==stats['actual_calls']==len(answers) and cost['cache_hits']==0
    assert [x['key'] for x in answers]==[k for b in teacher.batches for k in b['keys']]
    assert stats['actual_calls']==read(KD/'units'/pair/v/'sealed.json')['calls']
    with (path/'answers.jsonl').open('w') as f:
        for a in answers:
            f.write(json.dumps(a)+'\n')
    atomic_json(path/'batches.json',teacher.batches)
    store_unit(path,pair,v,subset_metadata(target,v),masks,r.transfer,guard,dict(calls=stats['actual_calls'],
        proposals=r.proposed,replaced=r.replaced,cost=cost,wall=wall,stats=stats,weight_sha=EXPECTED_WEIGHT_SHA,
        answers_sha=file_sha(path/'answers.jsonl'),batches_sha=file_sha(path/'batches.json')))


def live(pair):
    configure_worker()
    guard=generation_guard()
    v=VIDEO[PAIRS[pair][1]]
    case,=[c for c in cases() if c['pair']==pair and c['evaluated_video']==v]
    path=OUT/'pilot'/pair/v
    teacher=CurrentFrameTeacher(path/'teacher.sqlite')
    live_case(case,path,teacher,guard)
    if teacher.client:
        teacher.client.close()


def full(shard,workers):
    configure_worker()
    guard=generation_guard()
    directory=OUT/'full'
    directory.mkdir(parents=True,exist_ok=True)
    teacher=CurrentFrameTeacher(directory/f'worker_{shard}.sqlite')
    groups=[[] for _ in range(workers)]
    budgets=np.zeros(workers)
    for c in sorted(cases(),key=lambda item:-item['logical_budget']):
        if c['evaluated_video']==VIDEO[c['target']]:
            continue
        slot=int(np.argmin(budgets))
        groups[slot].append(c)
        budgets[slot]+=100+c['logical_budget']
    for c in groups[shard]:
        path=directory/c['pair']/c['evaluated_video']
        live_case(c,path,teacher,guard)
        print(c['pair'],c['evaluated_video'],flush=True)
    if teacher.client:
        teacher.client.close()


def all_units(mode):
    items=cases()
    if mode=='pilot':
        items=[c for c in items if c['evaluated_video']==VIDEO[c['target']]]
    return [OUT/('pilot' if mode=='full' and c['evaluated_video']==VIDEO[c['target']] else mode)
            /c['pair']/c['evaluated_video'] for c in items]


def seal(mode):
    paths=all_units(mode)
    units=[validate_unit(p) for p in paths]
    assert len(units)==(6 if mode=='pilot' else 148)
    assert sum(u['calls'] for u in units)==(996 if mode=='pilot' else 14038)
    atomic_json(OUT/mode/'all_sealed_before_GT.json',dict(units={str(p):file_sha(p/'sealed.json') for p in paths}))


def summarize(mode):
    from scripts.a800_face_stream25_report import official,hota
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    master=OUT/mode/'all_sealed_before_GT.json'
    groups=defaultdict(list)
    tasks=[]
    for name,digest in read(master)['units'].items():
        path=Path(name)
        assert file_sha(path/'sealed.json')==digest
        u=validate_unit(path)
        tasks+=u['tasks']
        groups[u['tasks'][0]['pair']].append((path,u))
    evaluate_many(tasks,max_workers=14)
    results={}
    for pair,units in sorted(groups.items()):
        sums=defaultdict(list)
        all_rows=defaultdict(list)
        coverage=defaultdict(int)
        costs=[]
        for path,u in sorted(units):
            v=path.name
            rows=[json.loads(l) for l in (path/'forecasts.jsonl').read_text().splitlines()]
            for name,subset in [('first_pair',[r for r in rows if r['first_pair'] and r['supported']]),
                                ('first_query',[r for r in rows if r['first_query'] and r['supported']])]:
                all_rows[name]+=subset
            coverage['calls']+=len(rows)
            coverage['queries']+=u['queries']
            coverage['proposals']+=u.get('proposals',0)
            coverage['replaced']+=u.get('replaced',0)
            costs.append({k:u[k] for k in ['wall','readout_seconds','cost','final_weight'] if k in u})
            compares=list(u['tasks'])
            compares+= [dict(t,method='ORIGINAL') for t in read(RAW/pair/v/'sealed.json')['tasks'] if t['method']=='DIRECT']
            for m in ('OWN_EVIDENCE','PAID_QUERY'):
                compares.append(dict(method=m,pair=pair,video=v,folder=str(PREVALENCE/pair/v/m)))
            if mode in ('pilot','full'):
                for m in ('SELF','RELATION','VERIFIED'):
                    folder=OUT/'replay'/pair/v/m
                    compares.append(dict(method='OLD_GAZE_'+m,pair=pair,video=v,folder=str(folder)))
            kd=read(KD/'units'/pair/v/'sealed.json')
            assert kd['calls']==u['calls']
            compares+=[t for t in kd['tasks'] if t['method'] in {f'FIXED4800_{n}_MATCH25' for n in CONTROLS.values()}]
            for t in compares:
                sums[t['method']].append(official([t]))
        n=len(units)
        weights=np.stack([np.bincount(x,minlength=n) for x in np.random.RandomState(0).randint(0,n,(2000,n))]) if n>4 else None
        sampled={}
        point={}
        for m,z in sums.items():
            z=np.stack(z)
            point[m]=float(hota(z.sum(0)))
            if weights is not None:
                sampled[m]=hota(np.einsum('bv,vij->bij',weights,z))
        metrics={}
        for name,rows in all_rows.items():
            metrics[name]=dict(count=len(rows))
            if rows:
                metrics[name].update({m:float(np.mean([(r[m]-r['teacher'])**2 for r in rows])) for m in ['self','relation','mixed']})
        ci={m:np.percentile(sampled['VERIFIED']-x,[2.5,97.5]).tolist() for m,x in sampled.items()}
        results[pair]=dict(HOTA=point,verified_minus_95=ci or None,coverage=coverage,forecast=metrics,costs=costs)
    atomic_json(PUBLIC/f'face_conditional_transfer_{mode}_20261201.json',
                dict(results=results,path=str(master),sha=file_sha(master),mode=mode))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['contract','replay','pilot','full','seal','evaluate'])
    p.add_argument('--mode',choices=['replay','pilot','full'],default='replay')
    p.add_argument('--pair',choices=sorted(PAIRS))
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    if args.phase=='contract':
        contract()
    elif args.phase=='replay':
        with ProcessPoolExecutor(8) as proc:
            list(proc.map(replay,cases()))
    elif args.phase=='pilot':
        live(args.pair)
    elif args.phase=='full':
        full(args.shard,args.workers)
    elif args.phase=='seal':
        seal(args.mode)
    else:
        summarize(args.mode)
