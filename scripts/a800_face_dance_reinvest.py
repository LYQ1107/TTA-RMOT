"""Omit expensive redundant observations or spend the slot on an unverified identity."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts.a800_face_dance_protected_scene import (
    DIRECTIONS, GATED, LOCAL, OUT as PARENT, RSI, ProtectedGaze, Teacher, contract as protected_contract,
    gating, seal_prediction, source,
)
from scripts.a800_face_dance_protected_skip_audit import AnswerTape, OUT as SKIP_ARCHIVE
from scripts.a800_face_generic_reassign import INPUT, Reader, admit, configure_worker, outputs, stream, student_features
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, official_part, read

NAME = 'face_dance_reinvest_20261202'
OUT = PARENT.parent / NAME
SKIP, UNIFORM, REINVEST = 'SKIP','UNIFORM','REINVEST'
ARMS = (LOCAL,SKIP,UNIFORM,REINVEST)
DROPPED = 'PHYSICALLY_OMITTED'


def select_identity(mode,video,frame,ids,candidates,metric):
    if mode==UNIFORM:
        seed = int(sha256(f'0/{video}/{frame}'.encode()).hexdigest()[:8],16)
        return int(np.random.RandomState(seed).choice(candidates))
    j = np.lexsort((ids[candidates],-metric))[0]
    return int(candidates[j])


class ReinvestGaze(ProtectedGaze):
    def __init__(self,*args,requested,**kw):
        self.requested = requested
        super().__init__(*args,policy=LOCAL if requested==LOCAL else RSI,**kw)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if self.route is None or self.requested==SKIP:
            return q,k
        assert self.requested in (UNIFORM,REINVEST)
        target,slot = self.route['scene_query'],self.route['slot']
        candidates = np.array([j for j,t in enumerate(tracks) if int(t) not in self.local[target]],dtype=int)
        assert int(q[slot])==target and len(candidates)>0
        queries = np.full(len(candidates),target,dtype=int)
        uncertainty = sum(w*s.variance(x,queries,candidates) for w,s,x in zip(mix,self.streams,crosses,strict=True))
        utility = prediction[target,candidates]*np.sqrt(np.maximum(0.,uncertainty))
        chosen = select_identity(self.requested,self.video,frame,tracks,candidates,utility)
        track = int(tracks[chosen])
        k = k.copy()
        k[slot] = chosen
        self.prepaid[slot] = None
        self.tested = [x for x in self.tested if slot not in x[1:3]]
        active = set(zip(q,k,strict=True))
        self.selected_pairs = [(i,a,b) for i,a,b in self.selected_pairs if (i,a) in active and (i,b) in active]
        past = self.parents.prev.get(track)
        self.pending[slot] = dict(frame=int(frame),q=target,track=track,
            proposed=bool(past[target]) if past is not None else False,
            fresh=(target,track) not in self.parents.checked,
            parent_mean=float(self.parents.num[target]/self.parents.den[target]))
        self.route.update(track_acquired=track,utility=float(utility[np.flatnonzero(candidates==chosen)[0]]),
                          num_candidates=len(candidates))
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        if self.route and self.requested in (UNIFORM,REINVEST):
            rec = self.route
            i = rec['slot']
            r = int(q[i])
            assert rec['scene_query']==r and rec['track_acquired']==tracks[k[i]] and r not in self.scene
            assert int(tracks[k[i]]) not in self.local[r]
            # Marks the one allowed revisit to this expression. No scene signal is consumed.
            self.scene[r] = .5
            self.routes_log.append(dict(rec,answer=float(y[i]),kind='new_identity'))
            self.route = None
        return super().local_evidence(frame,tracks,q,k,y)


class ActualTeacher(Teacher):
    def start(self,mode):
        super().start(mode)
        self.logical = []

    def scene_flags(self,requests):
        return [False]*len(requests)

    def ask(self,spec,requests):
        route = self.agent.route
        skip = route['slot'] if route and self.mode==SKIP else None
        frame = requests[0]['frame_id']
        issued = [r for i,r in enumerate(requests) if i!=skip]
        if skip is not None:
            assert route['frame']==frame and requests[skip]['query_id']==self.ids[route['scene_query']]
        actual = super().ask(spec,issued) if issued else []
        iterator = iter(actual)
        all_ = [dict(yes_probability=.5,request_id=DROPPED,cache_hit=False,clip=dict(causal_frames=[frame]))
                if i==skip else next(iterator) for i in range(len(requests))]
        assert len(actual)==len(issued)
        self.logical.append(dict(frame=frame,keys=[a['request_id'] for a in all_],forward_batch=len(actual),
                                 visual=[a['visual_tokens'] for a in actual],omitted_slot=skip))
        return all_


def run_case(case,folder,md,obs,mode,*,teacher=None,journal=None,cutoff=None):
    current = []
    def build(*a):
        mind = ReinvestGaze(*a,requested=mode,reader=Reader(case),dest=folder,video=case['evaluated_video'])
        current.append(mind)
        if teacher is not None:
            teacher.agent = mind
            teacher.ids = [m['expression_id'] for m in md['episodes']]
        return mind
    score,answers,stats = stream(case,teacher,folder,cutoff=cutoff,journal=journal,ranker_class=build,
                              feature_root=INPUT/'student'/case['pair'],external_budget=False)
    mind, = current
    held = outputs(case,score>0,mind,md,limit=cutoff)['HOLD']
    ob = obs if cutoff is None else obs[obs[:,0]<=cutoff]
    result = gating(held,ob,mind.signals)['LOCAL_ONLY']
    return result,answers,stats,mind


def contract():
    from types import SimpleNamespace
    from unittest.mock import patch

    protected_contract()
    ids = np.array([99,2,11])
    assert select_identity(REINVEST,'case',4,ids,np.array([0,2]),np.array([.5,.5]))==2
    assert select_identity(UNIFORM,'case',4,ids,np.array([0,2]),np.array([.5,.4])) in (0,2)
    probe = ActualTeacher(Path('unused'))
    probe.start(SKIP)
    probe.ids = ['a','b','c']
    probe.agent = SimpleNamespace(route={'slot':1,'frame':8,'scene_query':1})
    ask = [dict(frame_id=8,query_id=q) for q in probe.ids]
    real = [dict(yes_probability=p,request_id=q,visual_tokens=100) for p,q in ((.1,'a'),(.9,'c'))]
    with patch.object(Teacher,'ask',return_value=real) as spy:
        z = probe.ask({},ask)
        spy.assert_called_once_with({},[ask[0],ask[2]])
    assert [a['request_id'] for a in z]==['a',DROPPED,'c'] and z[1]['yes_probability']==.5
    assert probe.logical[0]['forward_batch']==2
    probe.agent.route = {'slot':0,'frame':8,'scene_query':0}
    with patch.object(Teacher,'ask') as spy:
        z = probe.ask({},[ask[0]])
        spy.assert_not_called()
    assert z[0]['request_id']==DROPPED and probe.logical[-1]['forward_batch']==0


def reproduce():
    guard = generation_guard()
    contract()
    bank = read(SKIP_ARCHIVE/'sealed.json')
    cases = {(c['pair'],c['evaluated_video']):c for c in cohort('full') if c['pair'] in DIRECTIONS}
    proved = []
    for d in DIRECTIONS:
        ordered = [x for x in bank['results'] if f'/RSI/{d}/' in x]
        old = next(q for q in sorted(ordered) if read(Path(q))['omitted_scene']>0)
        assert file_sha(Path(old))==bank['results'][old]
        v = Path(old).parent.name
        case = cases[d,v]
        pin = SKIP_ARCHIVE/'local_transcripts'/'RSI'/d/(v+'.json')
        assert file_sha(pin)==bank['transcripts'][str(pin)]
        a = read(pin)
        md,obs = source(case)
        student_features(case)
        tape = AnswerTape(a['local'])
        dst = OUT/'contract'/d
        dst.mkdir(parents=True,exist_ok=True)
        mask,_,stat,mind = run_case(case,dst,md,obs,SKIP,teacher=tape)
        assert stat['actual_calls']==a['nominal'] and len(mind.routes_log)==tape.skipped>0
        np.testing.assert_array_equal(mask,mask_from_seal(Path(a['terms'][0]['folder']),md))
        proved.append(dict(pair=d,video=v,omitted=tape.skipped,nominal=tape.skipped+tape.consumed))
    assert not guard
    atomic_json(OUT/'cpu_contract.json',dict(gt=0,units=proved,source=file_sha(SKIP_ARCHIVE/'sealed.json')))
    print('Two full CPU replays reproduce prior no-scene masks',proved,flush=True)


def unit(c,mode,teacher,md,obs):
    d,v = c['pair'],c['evaluated_video']
    guard = generation_guard()
    out = OUT/mode/d/v
    end = out/'sealed.json'
    if end.exists():
        z = read(end)
        assert not z['gt'] and all(file_sha(out/f)==h for f,h in z['files'].items())
        return str(out),file_sha(end)
    out.mkdir(parents=True,exist_ok=True)
    record = out/'paid.json'
    if not record.exists():
        teacher.start(mode)
        started = perf_counter()
        mask,journal,stat,mind = run_case(c,out,md,obs,mode,teacher=teacher)
        seconds = perf_counter()-started
        assert len(journal)==stat['actual_calls']
        assert [x for a in teacher.logical for x in a['keys']]==[x['key'] for x in journal]
        assert [x for a in teacher.logical for x in a['visual']]==[100]*teacher.usage['calls']
        skipped = sum(x['key']==DROPPED for x in journal)
        assert skipped+teacher.usage['calls']==stat['actual_calls']
        assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in journal)
        assert skipped==(len(mind.routes_log) if mode==SKIP else 0)
        chunks = {'actions.json':journal,'cost_clock.json':teacher.logical,'batches.json':teacher.batches,
                  'route.json':mind.routes_log,'repeat.json':mind.repeats}
        for f,z in chunks.items():
            atomic_json(out/f,z)
        atomic_json(record,dict(cost=teacher.usage,clock=stat['actual_calls'],omitted=skipped,wall=seconds,
                          timing=stat,files={f:file_sha(out/f) for f in chunks}))
    else:
        old = read(record)
        assert all(file_sha(out/f)==h for f,h in old['files'].items())
        journal = read(out/'actions.json')
        mask,_,_,mind = run_case(c,out,md,obs,mode,journal=journal)
        assert mind.routes_log==read(out/'route.json') and mind.repeats==read(out/'repeat.json')
    end_frame = int((obs[0,0]+obs[-1,0])//2)
    prefix,_,_,short = run_case(c,out,md,obs,mode,journal=journal,cutoff=end_frame)
    np.testing.assert_array_equal(prefix,mask[:,obs[:,0]<=end_frame])
    assert short.routes_log==[x for x in mind.routes_log if x['frame']<=end_frame]
    assert short.repeats==[x for x in mind.repeats if x['frame']<=end_frame]
    assert not guard
    task = seal_prediction(c,mode,mode,mask,out,md,guard)
    last = read(record)
    atomic_json(end,dict(gt=0,task=task,receipt=last,prefix=end_frame,
               files=last['files']|{'paid.json':file_sha(record)}))
    print(d,v,mode,last['clock'],last['cost']['calls'],len(mind.routes_log),round(last['wall'],2),flush=True)
    return str(out),file_sha(end)


def worker(slot):
    configure_worker()
    guard = generation_guard()
    plan = read(OUT/'gpu_plan.json')
    teacher = ActualTeacher(OUT/f'inference-{slot}.sqlite')
    started = perf_counter()
    receipts = {}
    for i,c in plan['shards'][slot]:
        md,obs = source(c)
        student_features(c)
        for j in range(len(ARMS)):
            arm = ARMS[(i+j)%len(ARMS)]
            path,h = unit(c,arm,teacher,md,obs)
            receipts[path] = h
    proof = teacher.client.backend.seal_frozen() if teacher.client else None
    if proof is not None:
        assert proof['frozen_parameters_unchanged']
        teacher.client.close()
    assert not guard
    atomic_json(OUT/f'worker{slot}.json',dict(gt=0,units=receipts,proof=proof,wall=perf_counter()-started))


def launch():
    guard = generation_guard()
    assert len(read(OUT/'cpu_contract.json')['units'])==2
    cases = [x for x in cohort('full') if x['pair'] in DIRECTIONS]
    assert len(cases)==50
    where = OUT/'gpu_plan.json'
    if not where.exists():
        gpus,snapshot = admit()
        assert gpus
        shards = [[] for _ in gpus]
        loads = [0]*len(gpus)
        for i,c in sorted(enumerate(cases),key=lambda x:-x[1]['logical_budget']):
            slot = int(np.argmin(loads))
            shards[slot].append((i,c))
            loads[slot] += c['logical_budget']
        atomic_json(where,dict(gpus=gpus,shards=shards,admission=snapshot,memory_fraction=.16))
    p = read(where)
    waiting = [(i,g) for i,g in enumerate(p['gpus']) if not (OUT/f'worker{i}.json').exists()]
    safe,_ = admit()
    assert all(g in safe for _,g in waiting)
    def work(slot):
        i,g = slot
        with (OUT/f'worker{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_dance_reinvest','worker','--slot',str(i)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    start = perf_counter()
    if waiting:
        with ThreadPoolExecutor(len(waiting)) as pool:
            list(pool.map(work,waiting))
    wall = perf_counter()-start
    branches = [read(OUT/f'worker{i}.json') for i in range(len(p['gpus']))]
    receipts = {k:v for t in branches for k,v in t['units'].items()}
    assert not guard and len(receipts)==200
    parent = read(PARENT/'before_GT.json')
    schedules = defaultdict(dict)
    tasks = []
    counts,real = Counter(),Counter()
    for name,h in receipts.items():
        f = Path(name)
        assert file_sha(f/'sealed.json')==h
        z = read(f/'sealed.json')
        assert not z['gt'] and all(file_sha(f/k)==v for k,v in z['files'].items())
        m,d,v = f.parts[-3:]
        logical = read(f/'cost_clock.json')
        cost = z['receipt']
        assert sum(x['forward_batch'] for x in logical)==cost['cost']['calls']
        assert cost['clock']-cost['cost']['calls']==cost['omitted']
        assert sum(x['omitted_slot'] is not None for x in logical)==cost['omitted']
        assert all(x['visual']==[100]*x['forward_batch'] for x in logical)
        assert sum(x['forward_batch']>0 for x in logical)==len(read(f/'batches.json'))
        assert (m==SKIP or cost['omitted']==0)
        counts[d,m] += cost['clock']
        real[d,m] += cost['cost']['calls']
        schedules[d,v][m] = [(a['frame'],len(a['keys'])) for a in logical]
        tasks.append(z['task'])
    assert len(schedules)==50 and len(counts)==8 and all(n==883 for n in counts.values())
    for (d,v),clocks in schedules.items():
        f = PARENT/LOCAL/d/v
        assert file_sha(f/'sealed.json')==parent['units'][str(f)]
        assert file_sha(f/'batches.json')==read(f/'sealed.json')['files']['batches.json']
        match = [(a['frame'],len(a['keys'])) for a in read(f/'batches.json')]
        assert set(clocks)==set(ARMS) and all(x==match for x in clocks.values())
    costs = [[d,m,counts[d,m],real[d,m]] for d,m in sorted(counts)]
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=receipts,tasks=tasks,costs=costs,gpus=p['gpus'],
        wall_this_launch=wall,worker_wall=[x['wall'] for x in branches],proofs=[x['proof'] for x in branches],
        plan=file_sha(where)))
    print('Sealed',len(tasks),'official predictions, nominal and actual call counts',costs,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','reproduce','launch','worker','evaluate'))
    p.add_argument('--slot',type=int)
    a = p.parse_args()
    if a.phase=='worker':
        worker(a.slot)
    elif a.phase=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[a.phase]()
