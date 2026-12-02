"""Compare split acquisition and ranking against two previously sealed paid streams."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, time

import numpy as np
import torch

from flex_uda.active.representative_fixation import covariance
from flex_uda.active.schur_fixation import SchurStream
from flex_uda.active.split_fixation import SplitFixation, count_design, count_projection, projected_covariance
from flex_uda.presence.predictions import seal_mask, verify_predictions
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_representative_fixation as parent

ref=parent.ref
NAME='face_split_fixation_20261202'
OUT=parent.OUT.parent/NAME
METHODS=('LOCAL','DESIGN','ROUTED_ALL','SPLIT','SPLIT_AT_LOCAL','LOCAL_AT_SPLIT')
PLANNED=(*METHODS[2:],'ROUTED_AT_LOCAL')


def contract():
    rng=np.random.RandomState(7)
    a=rng.normal(size=(3,3))
    kernel=a@a.T+.3*np.eye(len(a))
    s=SchurStream(kernel,'cpu')
    tracks=np.array([4,18,21,22])
    x=rng.normal(size=(len(tracks),3))
    s.append([1,2],tracks[:2],x[:2],[-.1,.7])
    points=np.array([(q,k) for q in range(len(kernel)) for k in range(len(tracks))])
    p=rng.uniform(size=(len(kernel),len(tracks)))
    proj=count_projection(points,p,p>.6)
    candidates=[0,2,4,7]
    full=covariance(s,tracks,x,s.track_cross(tracks,x),points).numpy()
    a, b=projected_covariance(s,tracks,x,s.track_cross(tracks,x),points,candidates,s.tensor(proj))
    np.testing.assert_allclose(a,full[np.ix_(candidates,candidates)],atol=1e-12)
    np.testing.assert_allclose(b,proj@full[:,candidates],atol=1e-12)
    chosen,gains=count_design(a[None],b[None],s.tensor([1]),[[0,1,2],[1,2,3]],
                             s.tensor([.15]),points[candidates])
    z=[list(map(tuple,points)).index(qk) for qk in map(tuple,chosen.T)]
    assert len(set(z))==2
    h=proj @ full[:,z]
    assert abs(sum(gains)-np.trace(h@np.linalg.solve(full[np.ix_(z,z)]+.15*np.eye(2),h.T)))<1e-10
    control=object.__new__(SplitFixation)
    control.types=np.array(['DORSAL_SPATIAL','FOVEAL_CLEAN','FOVEAL_CLEAN'])
    control.dorsal_left=1
    control.selected_pairs=[]
    q,k=control.fit_aperture_budget(np.array([0,0]),np.array([0,1]),np.full((3,2),.5))
    assert q.tolist()==[0,1] and k.tolist()==[0,0] and control.dorsal_left==0
    print('PASS projected count covariance, conditional gain, separate rank scoring, and per-video cap',flush=True)


def root_for(scope):
    return OUT/scope


def plan(scope):
    guard=ref.generation_guard()
    prior=parent.OUT/('pilot' if scope=='cap4' else scope)/'plan.json'
    raw=ref.read(prior)
    assert not raw['GT_open_attempts'] and len(raw['rows'])==(148 if scope=='full' else 24)
    src=parent.OUT/'pilot'/'before_GT.json'
    sealed=ref.read(src)
    assert not sealed['GT_open_attempts']
    if scope!='full':
        assert sealed['plan']==ref.file_sha(prior)
    if scope=='cap4':
        raw['rows']=[dict(c,i=i) for i,c in enumerate(c for c in raw['rows'] if c['pair']=='C4')]
        assert len(raw['rows'])==4
    dest=root_for(scope)
    dest.mkdir(exist_ok=True,parents=True)
    ref.atomic_json(dest/'plan.json',dict(raw,previous=ref.file_sha(src),
                                          dataset_plan=ref.file_sha(prior)))
    assert not guard


def old_unit(case):
    d,v=case['pair'],case['evaluated_video']
    f=parent.OUT/'pilot'/'units'/d/v/'sealed.json'
    if not f.is_file():
        return None
    raw=ref.read(parent.OUT/'pilot'/'before_GT.json')
    assert raw['units'][str(f.parent)]==ref.file_sha(f)
    return ref.read(f)


def stream_case(case,dest,teacher,guard,scope):
    d,v,t=case['pair'],case['evaluated_video'],case['target']
    root=dest/'units'/d/v
    root.mkdir(exist_ok=True,parents=True)
    finish=root/'sealed.json'
    if finish.is_file():
        record=ref.read(finish)
        assert not record['GT_open_attempts'] and all(ref.file_sha(root/f)==h for f,h in record['files'].items())
        for task in record['tasks']:
            if task['method'] in PLANNED:
                verify_predictions(Path(task['folder']))
        return str(root),ref.file_sha(finish)
    old=old_unit(case)
    assert old is not None or scope=='full'
    parent.student_features(case)
    feature=parent.STUDENT/'student'/d
    fs=feature/t/v/'sealed.json'
    feature_sha=ref.file_sha(fs)
    query_file=Path(case['temporal_queries'])
    assert ref.file_sha(query_file)==case['temporal_queries_sha256']
    qt=ref.read(query_file)['queries']
    types=[classify_semantic_cortical_route(q['query_text'],q['view'])[0] for q in qt]
    held=[]
    dual_cap=None
    if scope=='cap4':
        baseline=old['unit']['LOCAL']['cost']
        assert set(types)<= {'FOVEAL_CLEAN','DORSAL_SPATIAL'} and 'FOVEAL_CLEAN' in types
        dual_cap,residual=divmod(baseline['tokens']-100*baseline['calls'],264)
        assert dual_cap>=0 and not residual

    def builder(*args):
        agent=SplitFixation(*args,types=types,dorsal_cap=dual_cap)
        held.append(agent)
        return agent
    readouts={}
    teacher.start()
    torch.cuda.reset_peak_memory_stats()
    tick=perf_counter()
    scores,actions,stats=parent.stream(case,teacher,root,ranker_class=builder,extra_readouts=readouts,
                                      external_budget=False,feature_root=feature)
    wall=perf_counter()-tick
    assert stats['actual_calls']==len(actions)==teacher.usage['calls']
    assert not guard and not any(a['cache_hit'] for a in actions)
    if scope=='cap4':
        assert teacher.usage['tokens']<=baseline['tokens']
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in actions)
    calls=dict(held[-1].tally)
    assert sum(calls.values())==len(actions)
    md=ref.subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'])
    cutoff=int(np.quantile(obs[:,0],.5,method='lower'))
    part={}
    prefix,_,audit=parent.stream(case,None,root,cutoff=cutoff,journal=actions,ranker_class=builder,
                               extra_readouts=part,external_budget=False,feature_root=feature)
    keep=obs[:,0]<=cutoff
    np.testing.assert_allclose(scores[:,keep],prefix[:,keep],atol=1e-6,rtol=0)
    for mode in ('ANCHOR_ORDER','ALL_ORDER'):
        np.testing.assert_allclose(readouts[mode][:,keep],part[mode][:,keep],atol=1e-6,rtol=0)
    assert audit['actual_calls']==sum(a['frame_id']<=cutoff for a in actions)
    names=('actions.json','batches.json','acquisition.json','readouts.npz')
    ref.atomic_json(root/'actions.json',actions)
    ref.atomic_json(root/'batches.json',teacher.batches)
    ref.atomic_json(root/'acquisition.json',held[0].acquisitions)
    np.savez_compressed(root/'readouts.npz',anchor=readouts['ANCHOR_ORDER'],all=readouts['ALL_ORDER'])
    outputs={'ROUTED_ALL':readouts['ALL_ORDER']>0,'SPLIT':scores>0}
    np.testing.assert_array_equal(parent.project_framewise(readouts['ANCHOR_ORDER'],outputs['ROUTED_ALL'],obs), outputs['SPLIT'])
    tasks=[]
    if old:
        assert len(qt)==old['queries'] and feature_sha==old['features_sha']
        prior=parent.OUT/'pilot'/'units'/d/v/'LOCAL'
        old_actions=prior/'actions.json'
        assert ref.file_sha(old_actions)==old['unit']['LOCAL']['artifacts']['actions.json']
        assert Counter(a['frame_id'] for a in actions)==Counter(a['frame_id'] for a in ref.read(old_actions))
        old_scores=prior/'scores.npy'
        assert ref.file_sha(old_scores)==old['unit']['LOCAL']['artifacts']['scores.npy']
        base=np.load(old_scores,mmap_mode='r')
        outputs['SPLIT_AT_LOCAL']=parent.project_framewise(readouts['ANCHOR_ORDER'],base>0,obs)
        outputs['LOCAL_AT_SPLIT']=parent.project_framewise(base,outputs['SPLIT'],obs)
        if scope=='cap4':
            outputs['ROUTED_AT_LOCAL']=parent.project_framewise(readouts['ALL_ORDER'],base>0,obs)
        tasks=[r for r in old['tasks'] if r['method'] in ('LOCAL','DESIGN')]
    for method,mask in outputs.items():
        r=root/method
        seal_mask(r,md,mask.ravel(),target=t,model=ref.PAIRS[d][0],method=method,GT_open_attempts=len(guard))
        verify_predictions(r)
        tasks.append(dict(pair=d,video=v,method=method,folder=str(r)))
    assert not guard
    ref.atomic_json(finish,dict(files={f:ref.file_sha(root/f) for f in names},features_sha=feature_sha,
             GT_open_attempts=0,tasks=tasks,cost=teacher.usage,roles=calls,queries=len(qt),wall=wall,
             unique=len({(a['query_id'],a['track_id']) for a in actions})))
    print(d,v,dict(calls),f'{wall:.1f}s',flush=True)
    return str(root),ref.file_sha(finish)


def worker(scope,idx):
    ref.configure_worker()
    guard=ref.generation_guard()
    root=root_for(scope)
    a=root/'admission.json'
    alloc=ref.read(a)
    assert alloc['plan']==ref.file_sha(root/'plan.json')
    rows=ref.read(root/'plan.json')['rows']
    t=parent.MeteredTeacher(root/f'worker_{idx}.sqlite')
    t.client=ref.PeripheralFovealTeacher(ref.ROOT,[],t.cache_path,pf_mode='FACE_V6')
    files=dict(stream_case(rows[i],root,t,guard,scope) for i in alloc['shards'][idx])
    proof=parent.close_teacher(t)
    assert not guard
    ref.atomic_json(root/f'worker_{idx}.json',dict(files=files,admission=ref.file_sha(a),
               proof=proof,gpu=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=0))


def launch(scope):
    guard=ref.generation_guard()
    root=root_for(scope)
    file=root/'admission.json'
    plan_file=root/'plan.json'
    plan=ref.read(plan_file)
    assert not plan['GT_open_attempts']
    cards,audit=ref.admit()
    assert cards
    if not file.exists():
        cards=cards[:len(plan['rows'])]
        shards=[[] for _ in cards]
        costs=[0]*len(cards)
        for r in sorted(plan['rows'],key=lambda x:-x['logical_budget']):
            idx=int(np.argmin(costs))
            shards[idx].append(r['i'])
            costs[idx]+=r['logical_budget']
        ref.atomic_json(file,dict(shards=shards,audit=audit,cards=cards,plan=ref.file_sha(plan_file)))
    alloc=ref.read(file)
    assert alloc['plan']==ref.file_sha(plan_file)
    pending=[i for i in range(len(alloc['shards'])) if not (root/f'worker_{i}.json').exists()]
    assert len(pending)<=len(cards)
    def go(x):
        i,c=x
        cmd=[sys.executable,'-m','scripts.a800_face_split_fixation','worker',scope,'--shard',str(i)]
        with (root/f'worker_{i}.log').open('a') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=c))
    if pending:
        with ThreadPoolExecutor(max_workers=len(pending)) as pool:
            list(pool.map(go,zip(pending,cards,strict=False)))
    units={}
    tasks=[]
    for i in range(len(alloc['shards'])):
        r=ref.read(root/f'worker_{i}.json')
        assert not r['GT_open_attempts'] and r['admission']==ref.file_sha(file)
        assert r['proof']['final_parameter_sha256']==ref.EXPECTED_WEIGHT_SHA
        for p,digest in r['files'].items():
            unit=Path(p)/'sealed.json'
            assert ref.file_sha(unit)==digest
            units[p]=digest
            tasks.extend(z for z in ref.read(unit)['tasks'] if z['method'] in PLANNED)
    assert not guard and len(units)==len(plan['rows'])
    ref.atomic_json(root/'before_GT.json',dict(units=units,tasks=tasks,plan=alloc['plan'],GT_open_attempts=0,
                    wall=time()-file.stat().st_mtime))
    print('sealed',len(units),len(tasks),flush=True)


def evaluate(scope):
    root=root_for(scope)
    p=root/'before_GT.json'
    source=ref.read(p)
    assert not source['GT_open_attempts']
    parent.official_part(p,root/'official.json')
    dirs=defaultdict(list)
    for f,h in source['units'].items():
        s=Path(f)/'sealed.json'
        assert ref.file_sha(s)==h
        u=ref.read(s)
        assert not u['GT_open_attempts']
        dirs[u['tasks'][0]['pair']].append(u)
    args=ref.read(parent.OUT/'pilot'/'before_GT.json')
    assert not args['GT_open_attempts']
    earlier=ref.read(ref.PUBLIC/(parent.NAME+'_pilot.json'))
    assert earlier['seal']==ref.file_sha(parent.OUT/'pilot'/'before_GT.json')
    scored,draws={},defaultdict(list)
    for d,units in sorted(dirs.items()):
        by=defaultdict(list)
        for r in units:
            for t in r['tasks']:
                by[t['method']].append(t)
        if scope=='cap4':
            pilot_dir=OUT/'pilot'
            pilot=ref.read(pilot_dir/'before_GT.json')
            vids={r['video'] for r in by['LOCAL']}
            for v in sorted(vids):
                spot=pilot_dir/'units'/d/v
                receipt=spot/'sealed.json'
                assert ref.file_sha(receipt)==pilot['units'][str(spot)]
                t=next(t for t in ref.read(receipt)['tasks'] if t['method']=='ROUTED_ALL')
                by['ROUTED_UNCAPPED'].append(dict(t,method='ROUTED_UNCAPPED'))
        summary,vals={},{}
        for m,ts in by.items():
            metrics,rows,error=parent.result(ts)
            summary[m]=dict(metrics,recompute_error=error)
            groups=defaultdict(lambda:np.zeros((2,19)))
            for v,a in rows.items():
                groups[v.rsplit('_c',1)[0] if d in ('C3','C4') else v]+=a
            vals[m]=groups
        compare=[('SPLIT','ROUTED_ALL')]
        if scope!='full':
            expected=set(METHODS)|({'ROUTED_AT_LOCAL','ROUTED_UNCAPPED'} if scope=='cap4' else set())
            assert expected==set(summary)
            compare += [('SPLIT','LOCAL'),('ROUTED_ALL','LOCAL'),('SPLIT','DESIGN'),
                        ('SPLIT_AT_LOCAL','LOCAL'),('SPLIT','LOCAL_AT_SPLIT')]
        if scope=='cap4':
            compare += [('ROUTED_AT_LOCAL','LOCAL'),('ROUTED_ALL','LOCAL_AT_SPLIT'),('ROUTED_ALL','ROUTED_UNCAPPED')]
        delta={}
        for m,b in compare:
            vids=sorted(vals[b])
            assert vids==sorted(vals[m])
            draws_index=np.random.RandomState(0).randint(len(vids),size=(2000,len(vids)))
            def stat(y):
                num,den=np.stack([vals[y][v] for v in vids])[draws_index].sum(1).transpose(1,0,2)
                return 100*np.sqrt(num/np.maximum(den,1)).mean(1)
            boot=stat(m)-stat(b)
            key=m+'-'+b
            draws[key].append(boot)
            delta[key]=dict(delta=summary[m]['HOTA']-summary[b]['HOTA'],
                            CI=None if d in ('C2','C5') else np.quantile(boot,[.025,.975]).tolist())
        usage=Counter()
        role=Counter()
        for u in units:
            usage.update({k:v for k,v in u['cost'].items() if k!='peak'})
            usage['peak']=max(usage['peak'],u['cost']['peak'])
            usage.update(stream_wall=u['wall'],unique=u['unique'])
            role.update(u['roles'])
        scored[d]=dict(metrics=summary,delta=delta,cost=usage,alloc=role,queries=sum(u['queries'] for u in units),
                        reference_cost=earlier['results'][d]['costs'] if scope!='full' else None)
        print(d,{m:round(v['HOTA'],5) for m,v in summary.items()},flush=True)
    macro={k:dict(delta=float(np.mean([r['delta'][k]['delta'] for r in scored.values()])),
                   CI=np.quantile(np.mean(x,axis=0),[.025,.975]).tolist()) for k,x in draws.items()}
    gate=None
    if scope=='pilot':
        plus=lambda c:sum(r['delta'][c]['delta']>0 for r in scored.values())
        gate=dict(average=macro['SPLIT-LOCAL']['delta']>=.5, directions=plus('SPLIT-LOCAL')>=4,
                  same_count_both=all(macro[k]['delta']>0 for k in ('SPLIT_AT_LOCAL-LOCAL','SPLIT-LOCAL_AT_SPLIT')),
                  visual=all(r['cost']['tokens']<=1.03*r['reference_cost']['LOCAL']['tokens'] for r in scored.values()))
    ref.atomic_json(ref.PUBLIC/(NAME+'_'+scope+'.json'),dict(seal=ref.file_sha(p),results=scored,macro=macro,
                   gate=gate,passed=bool(gate and all(gate.values())),wall=source['wall']))
    print(macro,gate,flush=True)


def audit_unit(job):
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_temporal_coordinate import family

    p,digest=job
    root=Path(p)
    d,v=root.parts[-2:]
    _,t=ref.PAIRS[d]
    f=root/'sealed.json'
    assert ref.file_sha(f)==digest
    u=ref.read(f)
    assert not u['GT_open_attempts']
    md=ref.subset_metadata(t,v)
    obs=md['videos'][v]['observations']
    y=truth(md,t,v)
    queries={r['expression_id']:i for i,r in enumerate(md['episodes'])}
    columns={tuple(a):i for i,a in enumerate(obs)}
    frames=defaultdict(list)
    for i,(frame,_) in enumerate(obs):
        frames[frame].append(i)
    assert ref.file_sha(root/'acquisition.json')==u['files']['acquisition.json']
    roles={a['frame']:a['role'] for a in ref.read(root/'acquisition.json')}
    x=defaultdict(Counter)
    assert ref.file_sha(root/'actions.json')==u['files']['actions.json']
    for r in ref.read(root/'actions.json'):
        key=r['query_id']
        f,tr=r['frame_id'],r['track_id']
        target=bool(y[queries[key],columns[f,tr]])
        role=roles[f]
        group=family(t,r['query_text']) or 'other'
        for g in ('all',group):
            x[role,g].update(n=1,true_cells=int(target),hard_correct=int((r['probability']>.5)==target),
                             brier=(r['probability']-target)**2)
    assert ref.file_sha(root/'readouts.npz')==u['files']['readouts.npz']
    file=np.load(root/'readouts.npz')
    all_order=file['all']
    anchor=file['anchor']
    file.close()
    studies={z:Path(q['folder']).parents[0]/'scores.npy' for z in ('LOCAL','DESIGN')
             for q in u['tasks'] if q['method']==z}
    if studies:
        pin=old_unit(dict(pair=d,evaluated_video=v))
        assert all(ref.file_sha(f)==pin['unit'][m]['artifacts']['scores.npy'] for m,f in studies.items())
    from_refs={m:np.load(f,mmap_mode='r') for m,f in studies.items()}
    masks={m0:order>0 for m0,order in from_refs.items()}
    masks['NEW']=all_order>0
    count=defaultdict(Counter)
    for ix in frames.values():
        gt=y[:,ix].sum(1)
        for arm,m in masks.items():
            n=m[:,ix].sum(1)
            z=count[arm]
            z.update(query_frames=len(gt),mae=int(abs(n-gt).sum()),zero_gt=int((gt==0).sum()),zero_est=int((n==0).sum()),
                     total_est=int(n.sum()),total_gt=int(gt.sum()),over_empty=int(n[gt==0].sum()),
                     exact=int((n==gt).sum()),nonempties=int((gt>0).sum()),
                     mae_nonempty=int(abs(n-gt)[gt>0].sum()))
    anchor_read=parent.project_framewise(anchor,masks['NEW'],np.asarray(obs))
    same=dict(batches=len(roles),output_rows=int(anchor_read.sum()),
              hits_anchor=int((anchor_read&y).sum()),hits_all=int((masks['NEW']&y).sum()))
    return d,x,count,same


def audit(scope):
    root=root_for(scope)
    mark=root/'before_GT.json'
    src=ref.read(mark)
    assert not src['GT_open_attempts']
    official=ref.read(root/'official.json')
    assert official['seal']==ref.file_sha(mark)
    qa=defaultdict(Counter)
    count=defaultdict(Counter)
    match=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=8) as p:
        for d,qs,cs,m in p.map(audit_unit,src['units'].items()):
            match[d].update(m)
            for k,v in qs.items():
                qa[(d,*k)].update(v)
            for k,v in cs.items():
                count[d,k].update(v)
    ref.atomic_json(ref.PUBLIC/(NAME+'_'+scope+'_audit.json'),
        dict(seal=ref.file_sha(mark),qa=[dict(key=k,**v) for k,v in sorted(qa.items())],
             counts=[dict(key=k,**v) for k,v in sorted(count.items())],equal_count=match))
    for d,row in sorted(match.items()):
        print(d,row['hits_anchor']-row['hits_all'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('contract','plan','launch','worker','evaluate','audit'))
    p.add_argument('scope',choices=('pilot','full','cap4'),nargs='?',default='pilot')
    p.add_argument('--shard',type=int)
    z=p.parse_args()
    if z.stage=='contract':
        contract()
    elif z.stage=='worker':
        worker(z.scope,z.shard)
    else:
        globals()[z.stage](z.scope)
