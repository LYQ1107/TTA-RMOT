"""Cold paid comparison of representative Schur gaze on causal tracking streams."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter, time
import os
import subprocess
import sys

import numpy as np
import torch

from flex_uda.active.representative_fixation import RepresentativeFixation, covariance, weighted_design
from flex_uda.active.schur_fixation import SchurStream
from flex_uda.presence.predictions import seal_mask
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_joint_answers as runtime
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_generic_reassign import MeteredTeacher
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_set_checks import OUT as STUDENT, student_features
from scripts.a800_face_prefix_pilot import stream
from scripts.a800_face_stream25 import cases
from scripts.a800_face_stream25_counts import project_framewise

ref = runtime.ref
NAME = 'face_representative_fixation_20261202'
OUT = runtime.OUT.parent/NAME
MODES = ('LOCAL','DESIGN')
MODULE = 'scripts.a800_face_representative_fixation'


def contract():
    g = torch.tensor([[[1.,.7,.25],[.7,1.,.45],[.25,.45,1.]]],dtype=torch.float64)
    r = torch.tensor([.05,.20,1.],dtype=g.dtype)
    inds = np.array([[0,0],[0,1],[0,2]])
    out,gains = weighted_design(g,r,torch.ones(1),[[0,1,2],[0,1]],inds,[2,1],torch.tensor([.15]))
    assert out[1,0]==2 and out[1,0]!=out[1,1] and all(x>0 for x in gains)
    dense = g.numpy()[0]
    ix = out[1]
    both = (np.linalg.solve(dense[np.ix_(ix,ix)]+.15*np.eye(2),dense[ix])*dense[ix]).sum(0)
    np.testing.assert_allclose(sum(gains),both@r.numpy())
    k = [[1.,-.3],[-.3,1.]]
    ids = np.array([1,2])
    data = np.array([[0.],[1.]])
    s = SchurStream(k,'cpu')
    points = np.array([[0,0],[0,1],[1,0],[1,1]])
    unobserved = covariance(s,ids,data,s.track_cross(ids,data),points)
    s.append([0],ids[:1],data[:1],[.5])
    observed = covariance(s,ids,data,s.track_cross(ids,data),points)
    np.testing.assert_allclose(observed,unobserved-torch.outer(unobserved[:,0],unobserved[0])/1.15)
    assert observed[0,2]<0 and observed[0,0]>0
    print('PASS exact signed posterior covariance, greedy Schur deflation versus joint inverse, no duplicate slots',flush=True)


def priority(c):
    return sha256(('0/'+c['target']+'/'+c['evaluated_video']).encode()).hexdigest()


def plan(scope):
    guard = ref.generation_guard()
    p = OUT/scope
    by = defaultdict(list)
    for c in cases():
        by[c['pair']].append(c)
    rows = []
    for d,cs in sorted(by.items()):
        cs = sorted(cs,key=priority)
        if scope=='pilot':
            cs = cs[:4]
        for c in cs:
            item = dict(c)
            queries = Path(c['temporal_queries'])
            assert ref.file_sha(queries)==c['temporal_queries_sha256']
            item['i'] = len(rows)
            rows.append(item)
    assert len(rows)==(24 if scope=='pilot' else 148) and not guard
    p.mkdir(exist_ok=True,parents=True)
    ref.atomic_json(p/'plan.json',dict(rows=rows,cohort=scope,GT_open_attempts=0))


def close_teacher(t):
    frozen = t.client.backend.seal_frozen()
    assert frozen['initial_parameter_sha256']==frozen['final_parameter_sha256']==ref.EXPECTED_WEIGHT_SHA
    t.client.close()
    return frozen


def unit(c, mode, teacher, guard, p, feature_root):
    d,v = c['pair'],c['evaluated_video']
    root = p/'units'/d/v
    dest = root/mode
    dest.mkdir(exist_ok=True,parents=True)
    finished = dest/'receipt.json'
    if finished.is_file():
        old = ref.read(finished)
        assert not old['GT_open_attempts'] and all(ref.file_sha(dest/f)==h for f,h in old['artifacts'].items())
        return old
    target = c['target']
    texts = Path(c['temporal_queries'])
    assert ref.file_sha(texts)==c['temporal_queries_sha256']
    observed = ref.read(texts)['queries']
    types = [classify_semantic_cortical_route(r['query_text'],r['view'])[0] for r in observed]
    agents = []

    def factory(*a):
        agent = RepresentativeFixation(*a,types=types,enabled=(mode=='DESIGN'))
        agents.append(agent)
        return agent

    teacher.start()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    scores,actions,stats = stream(c,teacher,dest,ranker_class=factory,external_budget=False,
                                  feature_root=feature_root)
    timing = perf_counter()-start
    assert scores.dtype==np.float32 and np.isfinite(scores).all()
    assert stats['actual_calls']==len(actions)==teacher.usage['calls'] and not guard
    assert not any(a['cache_hit'] for a in actions)
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in actions)
    np.save(dest/'scores.npy',scores)
    ref.atomic_json(dest/'actions.json',actions)
    ref.atomic_json(dest/'batches.json',teacher.batches)
    ref.atomic_json(dest/'selection_log.json',agents[0].acquisitions)
    art = {f:ref.file_sha(dest/f) for f in ('scores.npy','actions.json','batches.json','selection_log.json')}
    ref.atomic_json(finished,dict(artifacts=art,cost=teacher.usage,time=timing,stats=stats,GT_open_attempts=0))
    return ref.read(finished)


def seal_unit(c,p,method,teacher,guard):
    d,v,t = c['pair'],c['evaluated_video'],c['target']
    root = p/'units'/d/v
    dest = root/'sealed.json'
    if dest.is_file():
        old = ref.read(dest)
        assert not old['GT_open_attempts']
        for m,h in old['receipts'].items():
            assert ref.file_sha(root/m/'receipt.json')==h
        return str(dest),ref.file_sha(dest)
    student_features(c)
    feature_root=STUDENT/'student'/d
    feats=feature_root/t/v/'sealed.json'
    ok = {}
    order = MODES if c['i']%2==0 else MODES[::-1]
    for m in order:
        ok[m]=unit(c,m,teacher,guard,p,feature_root)
    control,design = [ref.read(root/m/'actions.json') for m in MODES]
    assert Counter(a['frame_id'] for a in control)==Counter(a['frame_id'] for a in design)
    meta = ref.subset_metadata(t,v)
    obs = np.asarray(meta['videos'][v]['observations'])
    masks = dict(zip(MODES,[np.load(root/m/'scores.npy',mmap_mode='r') for m in MODES],strict=True))
    # Check an actual truncated rerun with the bought live answers.
    cutoff = int(np.quantile(obs[:,0],.5,method='lower'))
    actions=design
    query = ref.read(Path(c['temporal_queries']))['queries']
    types = [classify_semantic_cortical_route(r['query_text'],r['view'])[0] for r in query]
    pred, _, stat = stream(c,None,root/'DESIGN',cutoff=cutoff,journal=actions,
                          ranker_class=lambda *a: RepresentativeFixation(*a,types=types,enabled=True),
                          external_budget=False,feature_root=feature_root)
    np.testing.assert_allclose(pred[:,obs[:,0]<=cutoff],masks['DESIGN'][:,obs[:,0]<=cutoff],rtol=0,atol=1e-6)
    assert not guard and stat['actual_calls']==sum(a['frame_id']<=cutoff for a in actions)
    comparable = {m:x>0 for m,x in masks.items()}
    for a,b in (('DESIGN','LOCAL'),('LOCAL','DESIGN')):
        comparable[a+'_AT_'+b] = project_framewise(masks[a],masks[b]>0,obs)
    tasks = []
    for m,pred in comparable.items():
        folder = root/m/'predictions'
        folder.mkdir(exist_ok=True,parents=True)
        seal_mask(folder,meta,pred.ravel(),target=t,model=ref.PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        tasks.append(dict(pair=d,video=v,method=m,folder=str(folder)))
    fp = [{k:r[k] for k in ('frame_id','query_id','track_id')} for r in control]
    fa = [{k:r[k] for k in ('frame_id','query_id','track_id')} for r in design]
    n = lambda rows: len({(a['query_id'],a['track_id']) for a in rows})
    ref.atomic_json(dest,dict(tasks=tasks,receipts={m:ref.file_sha(root/m/'receipt.json') for m in MODES},
             GT_open_attempts=0,queries=len(meta['episodes']),scope=method,unit=ok,
             features_sha=ref.file_sha(feats), unique={m:n(r) for m,r in zip(MODES,(fp,fa),strict=True)},
             same_addresses=sum(a==b for a,b in zip(fp,fa,strict=True))))
    print(d,v,'calls',len(design),'local/design seconds',round(ok['LOCAL']['time']),round(ok['DESIGN']['time']),flush=True)
    return str(dest),ref.file_sha(dest)


def worker(shard, scope):
    ref.configure_worker()
    guard = ref.generation_guard()
    root = OUT/scope
    a = root/'admission.json'
    alloc = ref.read(a)
    assert ref.file_sha(root/'plan.json')==alloc['plan']
    rows = ref.read(root/'plan.json')['rows']
    start = perf_counter()
    t=MeteredTeacher(root/f'worker_{shard}.sqlite')
    t.client = ref.PeripheralFovealTeacher(ref.ROOT,[],t.cache_path,pf_mode='FACE_V6')
    files = dict(seal_unit(rows[i],root,scope,t,guard) for i in alloc['shards'][shard])
    proof=close_teacher(t)
    assert not guard
    ref.atomic_json(root/f'worker_{shard}.json',dict(files=files,proof=proof,seconds=perf_counter()-start,
                     admission=ref.file_sha(a),gpu=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=0))


def launch(scope):
    guard = ref.generation_guard()
    root = OUT/scope
    a = root/'admission.json'
    p = root/'plan.json'
    plan = ref.read(p)
    cards,audit=ref.admit()
    assert cards and not plan['GT_open_attempts']
    if not a.exists():
        s = [[] for _ in cards]
        load = [0]*len(s)
        for c in sorted(plan['rows'],key=lambda r:-r['logical_budget']):
            i = min(range(len(s)),key=lambda k:load[k])
            s[i].append(c['i'])
            load[i]+=c['logical_budget']
        ref.atomic_json(a,dict(plan=ref.file_sha(p),shards=s,cards=cards,audit=audit,estimate=load))
    alloc = ref.read(a)
    assert alloc['plan']==ref.file_sha(p)
    pending = [i for i in range(len(alloc['shards'])) if not (root/f'worker_{i}.json').is_file()]
    assert len(pending)<=len(cards)

    def run(arg):
        i,gpu = arg
        with (root/f'worker_{i}.log').open('a') as f:
            command = [sys.executable,'-m',MODULE,'worker',scope,'--shard',str(i)]
            subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)

    if pending:
        with ThreadPoolExecutor(max_workers=len(pending)) as pool:
            list(pool.map(run,zip(pending,cards)))
    workers=[ref.read(root/f'worker_{i}.json') for i in range(len(alloc['shards']))]
    assert all(w['proof']['frozen_parameters_unchanged'] and w['proof']['final_parameter_sha256']==ref.EXPECTED_WEIGHT_SHA
               and w['admission']==ref.file_sha(a) and not w['GT_open_attempts'] for w in workers)
    receipts={p:h for w in workers for p,h in w['files'].items()}
    assert len(receipts)==len(plan['rows']) and not guard
    units,tasks = {},[]
    for p,h in receipts.items():
        f = Path(p)
        assert ref.file_sha(f)==h
        units[str(f.parent)]=h
        tasks.extend(ref.read(f)['tasks'])
    worker_seconds = defaultdict(float)
    for worker in workers:
        worker_seconds[worker['gpu']] += worker['seconds']
    ref.atomic_json(root/'before_GT.json',dict(units=units,tasks=tasks,wall=time()-a.stat().st_mtime,
                    workers=worker_seconds,GT_open_attempts=0,plan=ref.file_sha(root/'plan.json')))
    print('sealed',len(units),len(tasks),flush=True)


def evaluate(scope):
    root=OUT/scope
    p=root/'before_GT.json'
    seal=ref.read(p)
    assert not seal['GT_open_attempts']
    official_part(p,root/'official.json')
    group=defaultdict(dict)
    for path,h in seal['units'].items():
        f=Path(path)/'sealed.json'
        assert ref.file_sha(f)==h
        d,v=f.parts[-3:-1]
        group[d][v]=ref.read(f)
    output={}
    draws=defaultdict(list)
    for d,sets in sorted(group.items()):
        methods={m:[a for r in sets.values() for a in r['tasks'] if a['method']==m] for m in
                 (*MODES,'DESIGN_AT_LOCAL','LOCAL_AT_DESIGN')}
        scored={}
        groups={}
        for m,data in methods.items():
            mval,vids,error=result(data)
            scored[m]=dict(mval,recompute_error=error)
            s=defaultdict(lambda:np.zeros((2,19)))
            for v,row in vids.items():
                key=v.rsplit('_c',1)[0] if d in ('C3','C4') else v
                s[key]+=row
            groups[m]=s
        keys=sorted(groups['LOCAL'])
        draw=np.random.RandomState(0).randint(len(keys),size=(2000,len(keys)))
        def metric(m):
            a=np.stack([groups[m][v] for v in keys])[draw].sum(1)
            return 100*np.sqrt(a[:,0]/np.maximum(a[:,1],1)).mean(axis=1)
        effects={}
        for l,r in (('DESIGN','LOCAL'),('DESIGN_AT_LOCAL','LOCAL'),('DESIGN','LOCAL_AT_DESIGN')):
            z=metric(l)-metric(r)
            contrast=l+'-'+r
            draws[contrast].append(z)
            effects[contrast]=dict(delta=scored[l]['HOTA']-scored[r]['HOTA'],
                        CI=None if d in ('C2','C5') else np.quantile(z,[.025,.975]).tolist())
        costs={}
        for m in MODES:
            totals=Counter()
            for row in sets.values():
                cost=row['unit'][m]['cost']
                totals.update({k:n for k,n in cost.items() if k!='peak'})
                totals['peak']=max(totals['peak'],cost['peak'])
                totals['time']+=row['unit'][m]['time']
                totals['unique']+=row['unique'][m]
            costs[m]=totals
        output[d]=dict(metrics=scored,effects=effects, costs=costs,videos=list(sets),episodes=sum(r['queries'] for r in sets.values()))
        print(d, {m:round(a['HOTA'],4) for m,a in scored.items()},flush=True)
    delta=np.mean([x['effects']['DESIGN-LOCAL']['delta'] for x in output.values()])
    passed=delta>=.5 and sum(x['effects']['DESIGN-LOCAL']['delta']>0 for x in output.values())>=4 and (
        all(x['costs']['DESIGN']['tokens']<=1.03*x['costs']['LOCAL']['tokens'] for x in output.values()))
    macro={k:dict(delta=float(np.mean([v['effects'][k]['delta'] for v in output.values()])),
                  CI=np.quantile(np.mean(x,axis=0),[.025,.975]).tolist()) for k,x in draws.items()}
    ref.atomic_json(ref.PUBLIC/(NAME+'_'+scope+'.json'),dict(passed=passed,delta=delta,macro=macro,results=output,
                   seal=ref.file_sha(p),runtime=seal['wall'],GPU_seconds=seal['workers']))
    print('promotion',passed,'macro difference',float(delta),flush=True)


def analyze_unit(job):
    from scipy.special import expit
    from scripts.a800_face_causal_count_transport import native_scores
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_temporal_coordinate import family

    direction, video, path, expected = job
    t = ref.PAIRS[direction][1]
    root = Path(path)
    assert ref.file_sha(root/'sealed.json')==expected
    status = ref.read(root/'sealed.json')
    md = ref.subset_metadata(t,video)
    obs = md['videos'][video]['observations']
    columns = {tuple(r):i for i,r in enumerate(obs)}
    query_ids = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
    y = truth(md,t,video)
    native = native_scores(direction,video,md)
    result = defaultdict(Counter)
    for m in MODES:
        seen = set()
        f = root/m/'actions.json'
        assert ref.file_sha(f)==status['unit'][m]['artifacts']['actions.json']
        for r in ref.read(f):
            q = query_ids[r['query_id']]
            f,tr = r['frame_id'],r['track_id']
            col = columns[f,tr]
            is_new = (q,tr) not in seen
            category = family(t,r['query_text']) or 'other'
            label = bool(y[q,col])
            p = r['probability']
            for name in ('all',category if category!='all' else 'alternate'):
                k = result[m,name]
                k.update(calls=1,true_addresses=int(label),unique_first=int(is_new),
                         unique_first_true=int(is_new and label),answer_brier=(p-label)**2,
                         source_brier=(float(expit(native[q,col]))-label)**2,
                         positive_answers=int(p>=.5),high_yes_correct=int(label and p>=.9),
                         high_yes_wrong=int(not label and p>=.9), misses=int(label and p<.5))
            seen.add((q,tr))
    return direction, result


def analysis(scope):
    root=OUT/scope
    seal_file = root/'before_GT.json'
    seal = ref.read(seal_file)
    assert not seal['GT_open_attempts'] and (root/'official.json').is_file()
    jobs = [(*Path(f).parts[-2:],f,h) for f,h in seal['units'].items()]
    scores=defaultdict(Counter)
    with ProcessPoolExecutor(8) as pool:
        for d,rows in pool.map(analyze_unit,jobs):
            for (m,k),stats in rows.items():
                scores[d,m,k].update(stats)
    output = [dict(key=k,**v) for k,v in sorted(scores.items())]
    ref.atomic_json(ref.PUBLIC/(NAME+'_'+scope+'_audit.json'),dict(seal=ref.file_sha(seal_file),data=output))
    for x in output:
        if x['key'][-1]=='all':
            print(x['key'][:2],x['calls'],x['true_addresses'],x['unique_first_true'],flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('contract','plan','launch','worker','evaluate','analysis'))
    ap.add_argument('scope',choices=('pilot','full'),nargs='?',default='pilot')
    ap.add_argument('--shard',type=int)
    a=ap.parse_args()
    if a.stage=='contract':
        contract()
    elif a.stage=='worker':
        worker(a.shard,a.scope)
    else:
        globals()[a.stage](a.scope)
