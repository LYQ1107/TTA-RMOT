"""Measure the effect of fixation and query selection with paired real Qwen replies."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import fcntl
from itertools import groupby
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_wide_matched_uniform_plan as random_plan
from scripts import a800_face_wide_matched_uniform_cost as cost_audit
from scripts import a800_face_wide_query_live as live
from scripts import a800_face_wide_shared_tape_controls as controls
from scripts.a800_face_causal_pareto_counts import factorial, operational_order
from scripts.a800_face_measurement_tables import table

NAME = 'face_wide_randomized_live_20261204'
OUT = Path('/dev/shm')/NAME
PUBLIC = live.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
MODULE = 'scripts.a800_face_wide_randomized_live'
PILOT = ('C1/dancetrack0004','C2/0005','C3/v_00HRwkvvjtQ_c001')
SIDES = ('ACTIVE','RANDOM')
DECODERS = ('KD','POOLED')
ARMS = tuple(f'{a}_{k}{suffix}' for k in DECODERS for a in SIDES for suffix in ('','_AT_OTHER'))
clock, gaze, archive = live.clock, live.gaze, live.archive
official = clock.official
read, write, sha = live.read, live.write, live.sha


def verified(pin):
    name,h = pin
    path = Path(name)
    assert sha(path)==h
    return read(path)


def pinned(path):
    return str(path),sha(path)


def registration():
    guard = gaze.generation_guard()
    random_plan.contract()
    live.tree.contract()
    controls.contract()
    registry = controls.OUT/'registration.json'
    units = read(registry)['units']
    address_book = random_plan.OUT/'plan.json'
    random_addresses = read(address_book)['units']
    meter = cost_audit.OUT/'sealed.json'
    costs = read(meter)
    assert costs['source']==sha(address_book) and costs['exact_visual'] and not costs['GT_open_attempts']
    result = {}
    for p,h in costs['units'].items():
        cost = verified((p,h))
        r,h0 = cost['source']
        assert random_addresses[r]==h0 and not cost['GT_open_attempts']
        row = verified((r,h0))
        key = cost['key']
        assert row['key']==key and not row['GT_open_attempts']
        prior = units[key]
        assert prior['evidence']==row['source']
        stats = cost['stats']
        assert stats['roots']==prior['calls']==stats['exact_slots']
        assert stats['original_visual']==stats['random_visual']==prior['tokens']
        assert stats['questions']==stats['random_questions']==prior['calls']+prior['additional']
        result[key] = dict(pin=prior,random=(r,h0),cost=(p,h))
    assert not guard and set(result)==set(units) and len(result)==148 and set(PILOT)<=set(result)
    assert sum(r['pin']['queries'] for r in result.values())==3506
    payload = dict(units=result,protocol=sha(PROTOCOL),reference=sha(registry),cpu_cost=sha(meter),GT_open_attempts=0)
    path = OUT/'registration.json'
    if path.exists():
        assert payload==read(path)
    else:
        write(path,payload)
    print('PAIRED LIVE ADDRESS BOOK',len(result),flush=True)


def addresses(unit):
    plan = verified(unit['pin']['plan'])
    source = verified(plan['src'])
    scope = verified(plan['scope'])
    peers = dict(verified((str(Path(plan['scope'][0]).with_name('addresses.json')),scope['address'])))
    active = [[t,q,k,view,peers.get(i,[])] for i,(t,q,k,view,_) in enumerate(source['paid'])]
    random = verified(unit['random'])['slots']
    assert [(t,view,len(extra)) for t,q,k,view,extra in active]==[(t,view,len(extra)) for t,q,k,view,extra in random]
    return plan,source,{'ACTIVE':active,'RANDOM':random}


def observation_paths(key):
    folder = OUT/'evidence'/key
    return folder/'sealed.json',folder/'scores.npz'


def score_group(teacher,md,v,target,slot):
    frame,q,track,view,others = slot
    key,images,prompt,info = clock.prepare_for(teacher,md,v,target,frame,track,view,q)
    frames = info['clip']['causal_frames']
    assert frames and max(frames)<=frame
    size = teacher.views.frame((target,v),frame)[0].size
    template = teacher.prompts['official_single']
    episodes = md['episodes']
    assert live.prompt_for(info,episodes[q],size,template)==(key,prompt)
    suffix = [live.prompt_for(info,episodes[i],size,template) for i in others]
    prompts = [prompt,*[text for _,text in suffix]]
    return key,images,prompts,frames


def observe_unit(key,unit,teacher,guard,*,address_loader=addresses,cost_loader=None):
    marker,output = observation_paths(key)
    registry = sha(OUT/'registration.json')
    if marker.exists():
        saved = read(marker)
        assert saved['registration']==registry and saved['scores']==sha(output) and not saved['GT_open_attempts']
        return
    start = perf_counter()
    d,v = key.split('/')
    plan,source,slots = address_loader(unit)
    arms = tuple(slots)
    ref = verified(plan['book'])
    if cost_loader is None:
        expected = verified(unit['cost'])['stats']
        costs = {a:(expected['roots'],expected[side+'_visual'],expected['questions'],expected[side+'_tree_text'])
                 for a,side in zip(arms,('original','random'),strict=True)}
    else:
        costs = cost_loader(unit)
    _,_,_,target,metadata,obs,_,_ = archive.bank(source['unit'])
    video = metadata['videos'][v]
    boxes = np.array([line.split(',')[2:6] for line in video['lines']],float)
    history = []
    spec = dict(target=target,video_id=v,image_root=video['image_root'],observations=history,image_offset=0,
                extension='.jpg' if target=='SportsMOT' else '.png',
                delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    teacher.set_videos([spec])
    budget = {a:Counter() for a in arms}
    probabilities = {a:[] for a in arms}
    frontier = {a:[] for a in arms}
    errors = {a:[] for a in arms}
    cursor = 0
    for i,observations in enumerate(zip(*slots.values(),strict=True)):
        t = observations[0][0]
        end = obs[:,0].searchsorted(t,side='right')
        if end!=cursor:
            history.extend(dict(frame_id=int(f),track_id=int(k),bbox_xywh=b.tolist()) for (f,k),b in
                           zip(obs[cursor:end],boxes[cursor:end],strict=True))
            teacher.set_videos([spec])
            cursor = end
        paired = dict(zip(arms,observations,strict=True))
        before = {}
        for arm in arms[::1 if i%2==0 else -1]:
            tick = perf_counter()
            token,images,prompts,frames = score_group(teacher,metadata,v,target,paired[arm])
            if arm=='ACTIVE':
                assert token==ref[i]['key'] and frames==ref[i]['causal_frames']
            prepare = perf_counter()-tick
            result = live.tree.timed(teacher.backend,'TREE',images,prompts)
            ps = result['p']
            assert len(ps)==len(prompts) and all(0<=p<=1 for p in ps)
            probabilities[arm].extend(ps)
            frontier[arm].append(max(frames))
            before[arm] = result['visual_tokens']
            budget[arm].update(calls=1,tokens=result['visual_tokens'],answers=len(ps),
                               language=result['language_tokens'],prepare_seconds=prepare,score_seconds=result['seconds'])
            if i%64==0:
                check = live.tree.timed(teacher.backend,'TREE',images,prompts[:1])
                errors[arm].append(abs(ps[0]-check['p'][0]))
                assert check['visual_tokens']==result['visual_tokens']
                budget[arm].update(audit_calls=1,audit_tokens=check['visual_tokens'],audit_seconds=check['seconds'])
        assert len(set(before.values()))==1
    teacher.backend.check_versions()
    for arm in arms:
        b=budget[arm]
        assert (b['calls'],b['tokens'],b['answers'],b['language'])==costs[arm]
    assert not guard
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix('.tmp.npz')
    probabilities = {arm:np.asarray(p,np.float32) for arm,p in probabilities.items()}
    limits = {arm+'_frontier':np.asarray(last,np.int32) for arm,last in frontier.items()}
    np.savez_compressed(temp,**probabilities,**limits)
    temp.replace(output)
    write(marker,dict(key=key,registration=registry,scores=sha(output),budget=budget,errors=errors,
                      seconds=perf_counter()-start,device=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=0))
    print('PAIRED REAL REPLIES SEALED',key,{a:b['answers'] for a,b in budget.items()},flush=True)


def scout(gpu,wave,*,collector=observe_unit):
    import torch
    from scripts.a800_face_raw_reuse import IncrementalTeacher

    guard = gaze.generation_guard()
    controls.kd.configure()
    plan = read(OUT/f'admission_{wave}.json')
    assert plan['registration']==sha(OUT/'registration.json')
    units = read(OUT/'registration.json')['units']
    worker = OUT/'workers'/wave
    worker.mkdir(parents=True,exist_ok=True)
    teacher = IncrementalTeacher(controls.kd.ROOT,[],worker/f'teacher_{gpu}.sqlite',pf_mode='FACE_V6')
    live.packed.PADDED=live.packed.CANONICAL=live.packed.FP32_HEAD=True
    start = perf_counter()
    for key in plan['cards'][gpu]:
        collector(key,units[key],teacher,guard)
    locked = teacher.close()
    assert locked['backend_unmodified'] and not locked['cache_hits'] and not guard
    assert locked['teacher_weight_sha256']==controls.kd.EXPECTED_WEIGHT_SHA
    write(worker/f'{gpu}.json',dict(teacher=locked,seconds=perf_counter()-start,
                                    peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))


def admit(keys,wave,mode,scope=None):
    from scripts.a800_face_causal_cold import snapshot

    registry = OUT/'registration.json'
    units = read(registry)['units']
    usage = snapshot()
    gpus = [g for g,z in sorted(usage.items(),key=lambda x:len(x[1]['jobs']))
            if 'A800' in z['name'] and int(z['memory.free'])>=30*1024]
    assert gpus
    slots = [g for g in gpus for _ in range(2 if mode=='train_worker' and not usage[g]['jobs'] and
                                                  int(usage[g]['memory.free'])>=48*1024 else 1)]
    loads = np.zeros(len(slots))
    cards = [[] for _ in slots]
    weight = lambda key: units[key]['pin']['calls'] + (500 if mode=='train_worker' else 0)
    for key in sorted(keys,key=lambda k:(-weight(k),k)):
        index = int(loads.argmin())
        cards[index].append(key)
        loads[index] += weight(key)
    if mode=='scout':
        write(OUT/f'admission_{wave}.json',dict(registration=sha(registry),usage=usage,
                                              cards={g:k for g,k in zip(slots,cards,strict=True) if k}))
    workers = [(g,rows) for g,rows in zip(slots,cards,strict=True) if rows]
    if mode=='train_worker':
        write(OUT/f'admission_{wave}.json',dict(registration=sha(registry),usage=usage,
                                              workers=workers,evidence=pinned(OUT/f'evidence_{scope}.json')))
    print('PAIRED A800 ADMISSION',wave,len(keys),len(workers),len({g for g,_ in workers}),flush=True)
    logs = OUT/'logs'
    logs.mkdir(exist_ok=True)

    def run(item):
        index,(gpu,work)=item
        with (logs/f'{wave}_{gpu}_{index}.log').open('a') as log:
            command = [gpu,wave] if mode=='scout' else [scope,*work]
            subprocess.run([sys.executable,'-u','-m',MODULE,mode,*command],check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(len(workers)) as pool:
        list(pool.map(run,enumerate(workers)))


def summarize_observations(keys,arms=SIDES):
    result,stats,parity = {},defaultdict(lambda:defaultdict(Counter)),defaultdict(lambda:defaultdict(list))
    for key in keys:
        f,prob=observation_paths(key)
        r=read(f)
        assert r['scores']==sha(prob) and not r['GT_open_attempts'] and r['registration']==sha(OUT/'registration.json')
        result[str(f)]=sha(f)
        d=key.split('/')[0]
        for arm in arms:
            stats[d][arm].update(r['budget'][arm])
            parity[d][arm].extend(r['errors'][arm])
    checks = {d:{a:dict(n=len(x),mean=float(np.mean(x)),p99=float(np.quantile(x,.99)),max=max(x))
                 for a,x in by_arm.items()} for d,by_arm in parity.items()}
    passed=all(x['mean']<=.015 and x['p99']<=.075 for row in checks.values() for x in row.values())
    return dict(units=result,cost=stats,parity=checks,passed=passed,GT_open_attempts=0)


def check_active_repeat(items):
    guard = gaze.generation_guard()
    deltas = defaultdict(list)
    for key,unit in items:
        _,_,slots = addresses(unit)
        original_path = Path(unit['pin']['evidence'][0])
        original = verified(unit['pin']['evidence'])
        old = original_path.with_name('scores.json')
        reference = {x['slot']:x for x in verified((str(old),original['scores']))}
        p,output = observation_paths(key)
        assert read(p)['scores']==sha(output)
        with np.load(output,allow_pickle=False) as data:
            values = data['ACTIVE']
            start = 0
            for i,(t,q,k,_,peers) in enumerate(slots['ACTIVE']):
                stop = start+len(peers)+1
                if peers:
                    record = reference[i]
                    assert (record['t'],record['q'],record['track'])==(t,q,k)
                    assert [x[0] for x in record['probabilities']]==[q,*peers]
                    earlier = np.asarray([x[2] for x in record['probabilities']])
                    deltas[key.split('/')[0]].extend(np.abs(values[start:stop]-earlier).tolist())
                start = stop
            assert start==len(values)
    assert not guard
    return {d:dict(n=len(x),mean=float(np.mean(x)),p99=float(np.quantile(x,.99)),max=max(x))
            for d,x in deltas.items()}


def check_overlap(items):
    guard = gaze.generation_guard()
    by_direction = defaultdict(list)
    for key,unit in items:
        _,_,slots = addresses(unit)
        marker,path = observation_paths(key)
        assert read(marker)['scores']==sha(path)
        with np.load(path,allow_pickle=False) as p:
            books = []
            for arm in SIDES:
                positions = ((t,k,q,view) for t,root,k,view,others in slots[arm] for q in (root,*others))
                books.append(dict(zip(positions,p[arm],strict=True)))
        a,b = books
        by_direction[key.split('/')[0]].extend(abs(float(a[k])-float(b[k])) for k in a.keys() & b.keys())
    assert not guard
    return {d:dict(n=len(x),mean=float(np.mean(x)),p99=float(np.quantile(x,.99)),max=max(x))
            for d,x in by_direction.items()}


def design_unit(item):
    guard=gaze.generation_guard()
    key,unit=item
    _,v=key.split('/')
    _,source,slots=addresses(unit)
    _,_,_,target,md,obs,_,_=archive.bank(source['unit'])
    kind=clock.KINDS.typed_candidates(md['videos'][v])[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    groups=[tuple(clock.shared.query_family(e['query_text'],view) for view in random_plan.VIEWS)
            for e in md['episodes']]
    sizes=Counter(groups)
    frames=gaze.by_frame(obs)
    total=Counter(population=len(groups)*len(obs))
    for t,paired in groupby(zip(*slots.values(),strict=True),key=lambda x:x[0][0]):
        cols=frames[t]
        typed=dict(zip(obs[cols,1],kind[cols],strict=True))
        counts=Counter(typed.values())
        stratum={a:Counter() for a in SIDES}
        for arms in paired:
            for arm,(_,q,k,_,extras) in zip(SIDES,arms,strict=True):
                stratum[arm].update((typed[k],groups[i]) for i in (q,*extras))
        assert stratum['ACTIVE']==stratum['RANDOM']
        for (category,g),n in stratum['ACTIVE'].items():
            eligible=counts[category]*sizes[g]
            assert 0<n<=eligible
            total.update(support=eligible,observed=n,weight_square=eligible**2/n)
        total.update(clock_population=len(cols)*len(groups),clock_frames=1)
    assert total['observed']==unit['pin']['calls']+unit['pin']['additional'] and not guard
    return key,total


def design():
    guard=gaze.generation_guard()
    path=OUT/'registration.json'
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(design_unit,read(path)['units'].items()))
    assert len(units)==148 and not guard
    groups=defaultdict(Counter)
    for key,row in units.items():
        groups[key.split('/')[0]].update(row)
    for stats in groups.values():
        stats['effective_samples']=stats['support']**2/stats['weight_square']
    write(OUT/'design.json',dict(source=sha(path),groups=groups,units=units,GT_open_attempts=0))
    print('CONDITIONAL RANDOM DESIGN',dict(groups),flush=True)


def observe():
    guard = gaze.generation_guard()
    start = perf_counter()
    path = OUT/'registration.json'
    keys = list(read(path)['units'])
    for tag,items in (('pilot',PILOT),('all',keys)):
        pending = [k for k in items if not observation_paths(k)[0].exists()]
        if pending:
            admit(pending,tag,'scout')
        measured = summarize_observations(items)
        measured.update(registration=sha(path),wall=perf_counter()-start)
        for arm in SIDES:
            if tag=='all':
                assert [sum(row[arm][x] for row in measured['cost'].values()) for x in ('calls','tokens','answers')]==[
                    14038,2422554,146857]
        assert not guard
        write(OUT/f'evidence_{tag}.json',measured)
        print('PAIRED MEASUREMENT',tag,len(items),measured['passed'],flush=True)
        assert measured['passed'], measured['parity']


def replies(slots,prob,frontier,episodes,v,target):
    rows = []
    assert len(slots)==len(frontier)
    cursor = 0
    for (t,q,k,view,extra),last in zip(slots,frontier,strict=True):
        assert int(last)<=t
        for index in (q,*extra):
            episode = episodes[index]
            rows.append(dict(frame_id=t,track_id=k,query_id=episode['expression_id'],
                             query_text=episode['query_text'],view=view,video_id=v,target=target,
                             probability=float(prob[cursor]),causal_frames=[int(last)]))
            cursor += 1
    assert cursor==len(prob)==len({(r['frame_id'],r['track_id'],r['query_id']) for r in rows})
    return rows


def matched_pair(active,random,obs):
    native = [r>0 for r in (active,random)]
    unbound = np.zeros_like(native[0])
    rank = [operational_order(x,b,obs) for x,b in zip((active,random),native,strict=True)]
    for score,donor in zip(rank,native,strict=True):
        np.testing.assert_array_equal(controls.project(score,donor,unbound,obs),donor)
    yield native[0]
    yield controls.project(rank[0],native[1],unbound,obs)
    yield native[1]
    yield controls.project(rank[1],native[0],unbound,obs)


def train_unit(key,unit,evidence,guard):
    import torch

    notes = OUT/'training'/key/'sealed.json'
    obs_pin = pinned(observation_paths(key)[0])
    assert evidence['units'][obs_pin[0]]==obs_pin[1]
    if notes.exists():
        prior = read(notes)
        assert prior['input']==list(obs_pin) and verified(prior['output'])['key']==key
        assert not prior['GT_open_attempts']
        return
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    d,v = key.split('/')
    case = unit['pin']['case']
    plan,source,slots = addresses(unit)
    reference = verified(unit['pin']['predictions'])
    _,_,_,target,metadata,obs,_,_ = archive.bank(source['unit'])
    queries = verified((case['temporal_queries'],case['temporal_queries_sha256']))['queries']
    assert [q['query_id'] for q in queries]==[q['expression_id'] for q in metadata['episodes']]
    obs_receipt = verified(obs_pin)
    path = observation_paths(key)[1]
    assert sha(path)==obs_receipt['scores']
    by_arm = {}
    fits = {}
    with np.load(path,allow_pickle=False) as captured:
        for arm in SIDES:
            t0=perf_counter()
            labels = replies(slots[arm],captured[arm],captured[arm+'_frontier'],metadata['episodes'],v,target)
            assert len(labels)==obs_receipt['budget'][arm]['answers']
            score,state,diag = controls.fit(case,obs,queries,labels)
            prefix_audit = unit['pin']['audit']
            if prefix_audit:
                mid = plan['mid']
                prefix,repeat,_ = controls.fit(case,obs,queries,labels,cutoff=mid)
                assert state['appearance_sha']==repeat['appearance_sha']
                for full,part in zip(score,prefix,strict=True):
                    np.testing.assert_array_equal(full[:,obs[:,0]<=mid],part[:,obs[:,0]<=mid])
            fits[arm] = dict(steps=state['steps'],features=9352,fit=diag,prefix=prefix_audit,
                             optimizer_seconds=state['cost']['fit_seconds'],wall=perf_counter()-t0)
            by_arm[arm] = score
    folder = OUT/'predictions'/key
    tasks = dict(BASE=reference['tasks']['BASE'],WIDE=reference['tasks']['HOLD'])
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=reference['pins']['BASE'])
    for name,active,random in zip(DECODERS,by_arm['ACTIVE'],by_arm['RANDOM'],strict=True):
        prefix = [f'{a}_{name}{suffix}' for a in SIDES for suffix in ('','_AT_OTHER')]
        for arm,mask in zip(prefix,matched_pair(active,random,obs),strict=True):
            tasks[arm] = official.compact.save_mask(folder/arm,metadata,mask.ravel(),card,arm,tasks['BASE'])
    assert not guard
    result = official.seal(folder,dict(key=key,tasks=tasks,audit=dict(input=obs_pin)))
    write(notes,dict(key=key,input=obs_pin,output=result,fits=fits,device=os.environ['CUDA_VISIBLE_DEVICES'],
                     seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    print('PAIRED KD PREDS SEALED',key,flush=True)


def train_worker(scope,*keys):
    guard = gaze.generation_guard()
    controls.kd.configure()
    units = read(OUT/'registration.json')['units']
    evidence = read(OUT/f'evidence_{scope}.json')
    assert evidence['passed'] and not evidence['GT_open_attempts']
    assert evidence['registration']==sha(OUT/'registration.json')
    for key in keys:
        lock = OUT/'training'/key/'worker.lock'
        lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as hold:
            fcntl.flock(hold,fcntl.LOCK_EX)
            train_unit(key,units[key],evidence,guard)


def train_pilot():
    assert read(OUT/'evidence_pilot.json')['passed']
    keys = [k for k in PILOT if not (OUT/'training'/k/'sealed.json').exists()]
    if keys:
        admit(keys,'paired_fit_pilot','train_worker','pilot')


def train_ready():
    guard = gaze.generation_guard()
    registry = OUT/'registration.json'
    assert read(OUT/'evidence_pilot.json')['passed']
    keys = [k for k in read(registry)['units'] if k not in PILOT and observation_paths(k)[0].exists()
            and not (OUT/'training'/k/'sealed.json').exists()]
    if not keys:
        return
    seal = summarize_observations(keys)
    scope = f'ready_{len(keys)}_{os.getpid()}'
    assert not guard
    write(OUT/f'evidence_{scope}.json',dict(seal,registration=sha(registry)))
    if seal['passed']:
        admit(keys,scope,'train_worker',scope)
    else:
        print('Waiting for the complete reply audit before training',scope,flush=True)


def train_remaining(scope):
    guard = gaze.generation_guard()
    ongoing = read(OUT/f'evidence_{scope}.json')
    registry = OUT/'registration.json'
    assert ongoing['registration']==sha(registry)
    assert ongoing['passed'] and not ongoing['GT_open_attempts']
    reserved = {verified(pin)['key'] for pin in ongoing['units'].items()}
    units = read(registry)['units']
    keys = [k for k in units if k not in reserved and observation_paths(k)[0].exists()
            and not (OUT/'training'/k/'sealed.json').exists()]
    assert not guard
    if keys:
        seal = summarize_observations(keys)
        name = f'remaining_{len(keys)}_{os.getpid()}'
        write(OUT/f'evidence_{name}.json',dict(seal,registration=sha(registry)))
        if seal['passed']:
            admit(keys,name,'train_worker',name)
        else:
            print('Waiting for the complete reply audit before training',name,flush=True)


def train_tail(*scopes):
    guard = gaze.generation_guard()
    registry = OUT/'registration.json'
    source = read(OUT/'evidence_all.json')
    reserved = set()
    for scope in ('pilot',*scopes):
        p = read(OUT/f'evidence_{scope}.json')
        assert p['registration']==source['registration']==sha(registry)
        assert p['passed'] and not p['GT_open_attempts']
        assert all(source['units'][path]==pin for path,pin in p['units'].items())
        reserved.update(verified(pin)['key'] for pin in p['units'].items())
    keys = [k for k in read(registry)['units'] if k not in reserved and not (OUT/'training'/k/'sealed.json').exists()]
    assert not guard
    if keys:
        admit(keys,'paired_fit_tail','train_worker','all')


def train():
    guard = gaze.generation_guard()
    start = perf_counter()
    registry = OUT/'registration.json'
    evidence_file = OUT/'evidence_all.json'
    seal = read(evidence_file)
    assert seal['passed'] and seal['registration']==sha(registry) and not seal['GT_open_attempts']
    units = read(registry)['units']
    sealed = OUT/'before_GT.json'
    if sealed.exists():
        existing = read(sealed)
        assert len(existing['units'])==148 and existing['sources'][str(evidence_file)]==sha(evidence_file)
        return
    keys = [k for k in units if not (OUT/'training'/k/'sealed.json').exists()]
    if keys:
        admit(keys,'paired_fit','train_worker','all')
    predictions, workers, windows = {},{},[]
    for key in units:
        r = OUT/'training'/key/'sealed.json'
        run = read(r)
        f,h = run['output']
        assert verified(run['output'])['key']==key and not run['GT_open_attempts']
        assert seal['units'][run['input'][0]]==run['input'][1]
        assert all(x['steps']==4800 and x['features']==9352 and x['prefix']==units[key]['pin']['audit']
                   for x in run['fits'].values())
        predictions[f] = h
        workers[str(r)]=sha(r)
        ended = r.stat().st_mtime
        windows.append((ended-run['seconds'],ended))
    assert len(predictions)==148 and not guard
    write(sealed,dict(units=predictions,sources=dict([pinned(evidence_file),pinned(registry)]),
                      totals=dict(queries=3506,visual_calls_per_arm=14038,answers_per_arm=146857),
                      training=workers,seconds=perf_counter()-start,
                      overlap_wall=max(b for _,b in windows)-min(a for a,_ in windows),GT_open_attempts=0))
    print('PAIRED TRAINING SEALED',len(predictions),flush=True)


def quality(item):
    from scripts.a800_face_proxy_risk import truth

    key,unit = item
    _,v = key.split('/')
    _,source,slots = addresses(unit)
    _,_,_,target,metadata,obs,base,raw = archive.bank(source['unit'])
    labels = truth(metadata,target,v)
    index = {tuple(o):i for i,o in enumerate(obs.tolist())}
    report = {}
    marker,output = observation_paths(key)
    assert read(marker)['scores']==sha(output)
    with np.load(output,allow_pickle=False) as captured:
        for arm in SIDES:
            probs = captured[arm].astype(float)
            candidates = [(query,index[t,k]) for t,root,k,_,other in slots[arm] for query in (root,*other)]
            q,col = np.asarray(candidates).T
            correct = labels[q,col]
            high = probs>=.9
            report[arm] = dict(n=len(probs),positive=int(correct.sum()),brier=float(np.square(probs-correct).sum()),
                               high=int(high.sum()),high_true=int((high&correct).sum()),
                               missed_covered=int((correct&~base[q,col]).sum()),
                               missed_high=int((high&correct&~base[q,col]).sum()),
                               all_missed=int((labels&~base).sum()))
        paired = same_query_pairs(slots,captured,index,labels,raw)
    return key.split('/')[0],report,paired


def iter_paired_scores(slots,captured):
    offsets = dict.fromkeys(SIDES,0)
    full = {arm:captured[arm] for arm in SIDES}
    for left,right in zip(*slots.values(),strict=True):
        t,q1,k1,view,extra1 = left
        t2,q2,k2,view2,extra2 = right
        assert t==t2 and view==view2
        qa,qb = (q1,*extra1),(q2,*extra2)
        a,b = offsets['ACTIVE'],offsets['RANDOM']
        offsets['ACTIVE'] += len(qa)
        offsets['RANDOM'] += len(qb)
        if k1==k2:
            continue
        pa = dict(zip(qa,full['ACTIVE'][a:offsets['ACTIVE']],strict=True))
        pb = dict(zip(qb,full['RANDOM'][b:offsets['RANDOM']],strict=True))
        for q in pa.keys() & pb.keys():
            yield t,q,k1,k2,view,float(pa[q]-pb[q])
    assert all(offsets[a]==len(full[a]) for a in SIDES)


def same_query_pairs(slots,captured,index,labels,raw):
    totals = Counter()
    for t,q,k1,k2,_,delta in iter_paired_scores(slots,captured):
        col_a,col_b = index[t,k1],index[t,k2]
        y,z = labels[q,col_a],labels[q,col_b]
        totals.update(pairs=1,both_true=int(y and z),both_false=int(not y and not z))
        if y==z:
            continue
        sign=1 if y else -1
        margin=sign*delta
        reference=sign*float(raw[q,col_a]-raw[q,col_b])
        totals.update(opposite=1,teacher_right=float(margin>0)+.5*int(margin==0),
                      frozen_right=float(reference>0)+.5*int(reference==0),
                      teacher_right_frozen_wrong=int(margin>0 and reference<0),
                      frozen_right_teacher_wrong=int(reference>0 and margin<0))
    return totals


def evaluate():
    seal = read(OUT/'before_GT.json')
    assert len(seal['units'])==148 and not seal['GT_open_attempts']
    for path,pin in seal['training'].items():
        verified((path,pin))
    comparisons = [(x,y) for method in DECODERS for x,y in [
        (f'ACTIVE_{method}',f'RANDOM_{method}'),
        (f'ACTIVE_{method}_AT_OTHER',f'RANDOM_{method}'),
        (f'ACTIVE_{method}',f'RANDOM_{method}_AT_OTHER')]]
    scores = official.evaluate(OUT,methods=ARMS,expected_units=148,comparisons=comparisons)
    registry = read(OUT/'registration.json')
    with ProcessPoolExecutor(8) as pool:
        q = list(pool.map(quality,registry['units'].items()))
    gt = defaultdict(lambda:defaultdict(Counter))
    fixed_query = defaultdict(Counter)
    for d,row,paired in q:
        for arm,s in row.items():
            gt[d][arm].update(s)
        fixed_query[d].update(paired)
    metrics = scores['metrics']['native']
    effects = {m:{d:factorial(np.asarray([r[key]['HOTA'] for key in (
        f'RANDOM_{m}',f'ACTIVE_{m}_AT_OTHER',f'RANDOM_{m}_AT_OTHER',f'ACTIVE_{m}')]))
        for d,r in metrics.items()} for m in DECODERS}
    macro = {m:{k:float(np.mean([v[k] for v in rows.values()])) for k in next(iter(rows.values()))} for m,rows in effects.items()}
    observation = read(OUT/'evidence_all.json')
    ablation_repeat = check_active_repeat(registry['units'].items())
    overlap = check_overlap(registry['units'].items())
    support = read(OUT/'design.json')
    assert support['source']==sha(OUT/'registration.json') and not support['GT_open_attempts']
    absolute = [[d,a,r[a]['HOTA'],r[a]['DetA'],r[a]['AssA'],r[a]['IDF1']] for d,r in metrics.items()
                for a in ('WIDE',*ARMS)]
    fit = [read(Path(f)) for f in seal['training']]
    lines = ['# 冻结教师的主动选址与分层随机选址',
             '全量 148 个方向–视频和 3,506 条表达。同画面时刻内配对两种选址，使用同一前缀树'
             '和相同闭合的候选库。每臂 14,038 次主前向，146,857 条真实整句答复，2,422,554 视觉 token。'
             '生成 GT 打开 0 次，全部独立封存并官评，TrackEval 聚合复算误差 0.0。',
             table(['读出','原生主动减随机','随机人数下排序差','主动人数下排序差','人数平均效应'],
                   [[m,*[x[k] for k in ('total','rank_at_other','rank_at_primary','count')]] for m,x in macro.items()]),
             table(['方向','读出','原生主动减随机','随机人数下排序差','主动人数下排序差','人数平均效应'],
                   [[d,m,*[x[k] for k in ('total','rank_at_other','rank_at_primary','count')]]
                    for m,r in effects.items() for d,x in r.items()]),
             table(['方向','方法','HOTA','DetA','AssA','IDF1'],absolute),
             table(['方向','选址','答复','正例','Brier','高置信肯定','真肯定','观察到原漏选','正确肯定原漏选','原漏选'],
                   [[d,a,x['n'],x['positive'],x['brier']/x['n'],x['high'],x['high_true'],x['missed_covered'],
                     x['missed_high'],x['all_missed']] for d,r in sorted(gt.items()) for a,x in r.items()]),
             '每个配对槽同帧同视路。只比较两臂都问到的同一句、不同候选，两者恰一个匹配 GT 时'
             '计算教师和源 margin 的排序正确率，平分同分。',
             table(['方向','同句异轨配对','恰一真匹配','两轨皆真','教师排序正确率','源排序正确率','教师纠正源数','源纠正教师数'],
                   [[d,x['pairs'],x['opposite'],x['both_true'],
                     x['teacher_right']/x['opposite'] if x['opposite'] else None,
                     x['frozen_right']/x['opposite'] if x['opposite'] else None,
                     x['teacher_right_frozen_wrong'],x['frozen_right_teacher_wrong']] for d,x in sorted(fixed_query.items())]),
             table(['方向','选址','语言节点','准备秒','评分秒','额外审计前向','额外审计秒','终点 KL 中位'],
                   [[d,a,x['language'],x['prepare_seconds'],x['score_seconds'],x['audit_calls'],x['audit_seconds'],
                     float(np.median([r['fits'][a]['fit']['excess_kl'] for r in fit if r['key'].startswith(d+'/')]))]
                    for d,r in sorted(observation['cost'].items()) for a,x in r.items()]),
             f'冻结答复调度到全量封存 {observation["wall"]:.2f} 秒，'
             f'两轨学生最早启动到末单元封存 {seal["overlap_wall"]:.2f} 秒，部分训练与推理重叠。'
             '该实验共享原始图像输入，属于 DEV 对照。',
             table(['方向','重算原主动组答复','绝对差均值','绝对差 p99','最大绝对差'],
                   [[d,*[x[k] for k in ('n','mean','p99','max')]] for d,x in sorted(ablation_repeat.items())]),
             '两个选址臂在完全相同的帧、视路、候选和文字上偶有重合。下表核对这些地址在不同同图问题组合中的答复差异。',
             table(['方向','两臂重合答复','绝对差均值','绝对差 p99','最大绝对差'],
                   [[d,*[x[k] for k in ('n','mean','p99','max')]] for d,x in sorted(overlap.items())]),
             '随机化以原时间表为条件。对每个实际有配额的帧、检测类别与查询组，单个候选–表达对的'
             '纳入概率为该组配额除以组大小。下表描述随机对照可以触及的组合范围。'
             '加权有效答复数只反映权重差异，区间仍按视频聚类。',
             table(['方向','所有候选–表达','原时钟帧候选–表达','纳入概率非零','真实答复','加权有效答复数'],
                   [[d,*[x[k] for k in ('population','clock_population','support','observed','effective_samples')]]
                    for d,x in sorted(support['groups'].items())]),
             'WIDE 是已封存主方法的方向参照。当前固定人数的主动与随机之差仅解释两种相同学生读出。',
             f'[登记]({PROTOCOL.name}) · [完整收据、置信区间和结果]({NAME}.json)']
    write(PUBLIC/(NAME+'.json'),dict(scores=scores,macro=macro,effects=effects,quality=gt,fixed_query=fixed_query,
                                    observation=observation,active_probability_repeat=ablation_repeat,
                                    shared_address_probability_repeat=overlap,design=support,
                                    training=fit,before_GT=sha(OUT/'before_GT.json')))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    print('PAIRED ACQUISITION OFFICIAL',macro,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('registration','design','observe','scout','train_pilot','train_ready',
                                      'train_remaining','train_tail','train','train_worker','evaluate'))
    cli.add_argument('extra',nargs='*')
    args=cli.parse_args()
    globals()[args.phase](*args.extra)
