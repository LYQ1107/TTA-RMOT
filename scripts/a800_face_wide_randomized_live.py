"""Measure the effect of fixation and query selection with paired real Qwen replies."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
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

NAME = 'face_wide_randomized_live_20261204'
OUT = Path('/dev/shm')/NAME
PUBLIC = live.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
MODULE = 'scripts.a800_face_wide_randomized_live'
PILOT = ('C1/dancetrack0004','C2/0005','C3/v_00HRwkvvjtQ_c001')
SIDES = ('ACTIVE','RANDOM')
clock, gaze, archive = live.clock, live.gaze, live.archive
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
    return plan,source,dict(zip(SIDES,(active,random),strict=True))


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


def observe_unit(key,unit,teacher,guard):
    marker,output = observation_paths(key)
    registry = sha(OUT/'registration.json')
    if marker.exists():
        saved = read(marker)
        assert saved['registration']==registry and saved['scores']==sha(output) and not saved['GT_open_attempts']
        return
    start = perf_counter()
    d,v = key.split('/')
    plan,source,slots = addresses(unit)
    ref = verified(plan['book'])
    expect = verified(unit['cost'])['stats']
    _,_,_,target,metadata,obs,_,_ = archive.bank(source['unit'])
    video = metadata['videos'][v]
    boxes = np.array([line.split(',')[2:6] for line in video['lines']],float)
    history = []
    spec = dict(target=target,video_id=v,image_root=video['image_root'],observations=history,image_offset=0,
                extension='.jpg' if target=='SportsMOT' else '.png',
                delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    teacher.set_videos([spec])
    budget = {a:Counter() for a in SIDES}
    probabilities = {a:[] for a in SIDES}
    frontier = {a:[] for a in SIDES}
    errors = {a:[] for a in SIDES}
    cursor = 0
    for i,(active,random) in enumerate(zip(*slots.values(),strict=True)):
        t = active[0]
        end = obs[:,0].searchsorted(t,side='right')
        if end!=cursor:
            history.extend(dict(frame_id=int(f),track_id=int(k),bbox_xywh=b.tolist()) for (f,k),b in
                           zip(obs[cursor:end],boxes[cursor:end],strict=True))
            teacher.set_videos([spec])
            cursor = end
        paired = dict(zip(SIDES,(active,random),strict=True))
        before = {}
        for arm in SIDES[::1 if i%2==0 else -1]:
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
        assert before['ACTIVE']==before['RANDOM']
    teacher.backend.check_versions()
    for arm,side in zip(SIDES,('original','random'),strict=True):
        b=budget[arm]
        assert (b['calls'],b['tokens'],b['answers'],b['language'])==(
            expect['roots'],expect[side+'_visual'],expect['questions'],expect[side+'_tree_text'])
    assert not guard
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix('.tmp.npz')
    probabilities = {arm:np.asarray(p,np.float32) for arm,p in probabilities.items()}
    limits = {arm+'_frontier':np.asarray(last,np.int32) for arm,last in frontier.items()}
    np.savez_compressed(temp,**probabilities,**limits)
    temp.replace(output)
    write(marker,dict(key=key,registration=registry,scores=sha(output),budget=budget,errors=errors,
                      seconds=perf_counter()-start,device=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=0))
    print('PAIRED REAL REPLIES SEALED',key,expect['questions'],flush=True)


def scout(gpu,wave):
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
        observe_unit(key,units[key],teacher,guard)
    locked = teacher.close()
    assert locked['backend_unmodified'] and not locked['cache_hits'] and not guard
    assert locked['teacher_weight_sha256']==controls.kd.EXPECTED_WEIGHT_SHA
    write(worker/f'{gpu}.json',dict(teacher=locked,seconds=perf_counter()-start,
                                    peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))


def admit(keys,wave,mode):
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
    print('PAIRED A800 ADMISSION',wave,len(keys),len(workers),len({g for g,_ in workers}),flush=True)
    logs = OUT/'logs'
    logs.mkdir(exist_ok=True)

    def run(item):
        index,(gpu,work)=item
        with (logs/f'{wave}_{gpu}_{index}.log').open('a') as log:
            command = [gpu,wave] if mode=='scout' else work
            subprocess.run([sys.executable,'-u','-m',MODULE,mode,*command],check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(len(workers)) as pool:
        list(pool.map(run,enumerate(workers)))


def summarize_observations(keys):
    result,stats,parity = {},defaultdict(lambda:defaultdict(Counter)),defaultdict(lambda:defaultdict(list))
    for key in keys:
        f,prob=observation_paths(key)
        r=read(f)
        assert r['scores']==sha(prob) and not r['GT_open_attempts'] and r['registration']==sha(OUT/'registration.json')
        result[str(f)]=sha(f)
        d=key.split('/')[0]
        for arm in SIDES:
            stats[d][arm].update(r['budget'][arm])
            parity[d][arm].extend(r['errors'][arm])
    checks = {d:{a:dict(n=len(x),mean=float(np.mean(x)),p99=float(np.quantile(x,.99)),max=max(x))
                 for a,x in by_arm.items()} for d,by_arm in parity.items()}
    passed=all(x['mean']<=.015 and x['p99']<=.075 for row in checks.values() for x in row.values())
    return dict(units=result,cost=stats,parity=checks,passed=passed,GT_open_attempts=0)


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


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('registration','observe','scout'))
    cli.add_argument('extra',nargs='*')
    args=cli.parse_args()
    globals()[args.phase](*args.extra)
