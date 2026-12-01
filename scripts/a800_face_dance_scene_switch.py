"""Spend the same online budget on a first scene glance or a local identity."""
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
from PIL import Image, ImageOps
from scipy.special import logit

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_dance_early_presence import DIRECTIONS, OUT as GATED
from scripts.a800_face_generic_reassign import (
    EDGE, INPUT, Reader, ReallocatedGaze, admit, configure_worker, outputs, prune, stream, student_features,
)
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, official_part, read, seal_mask,
    subset_metadata, verify_predictions,
)
from scripts.a800_face_prefix_pilot import ROOT

NAME = 'face_dance_scene_switch_20261202'
OUT = GATED.parent / NAME
LOCAL = 'LOCAL'
SWITCH = 'SCENE_SWITCH'
ARMS = (LOCAL, SWITCH)
DIAGNOSTICS = ('LOCAL_ONLY', 'SCENE_ONLY', 'SCENE_ODDS')
TARGET = 'Dance'
PROMPT = 'In this image, can you see {}? Answer Yes or No.'


def visits(keys, seen, mode):
    """Allocate one whole-scene slot on the first visit to each expression."""
    selected = []
    for key in keys:
        selected.append(mode == SWITCH and key not in seen)
        seen.add(key)
    return selected


class SceneGaze(ReallocatedGaze):
    def __init__(self,*args,switch,**kw):
        super().__init__(*args,mode='KEEP',**kw)
        self.switch = switch
        self.asked = set()
        self.signals = defaultdict(list)

    def local_evidence(self,frame,tracks,q,k,y):
        full = visits(q.tolist(),self.asked,self.switch)
        keep = np.flatnonzero(~np.asarray(full,dtype=bool))
        for a,b,p,is_scene in zip(q,k,y,full,strict=True):
            self.signals[int(frame)].append((int(a),int(tracks[b]),float(p),is_scene))
        if any(full):
            prune(self,keep,q[keep],k[keep])
            self.pending = [self.pending[i] for i in keep]
        return super().local_evidence(frame,tracks,q[keep],k[keep],y[keep])


def logodds(p):
    return logit(np.clip(p,1e-7,1-1e-7))


def gate(held,obs,history):
    by = defaultdict(list)
    for i,t in enumerate(obs[:,0]):
        by[int(t)].append(i)
    local, scene = defaultdict(dict), {}
    masks = {m:held.copy() for m in DIAGNOSTICS}
    opens = np.zeros((len(DIAGNOSTICS),len(held)),bool)
    for t,cols in sorted(by.items()):
        if t in history:
            for q,tr,p,whole in history[t]:
                if whole:
                    assert q not in scene
                    scene[q] = float(p)
                else:
                    local[q][tr] = float(p)
            for q in range(len(held)):
                a = max(local[q].values(),default=.5)
                b = scene.get(q,.5)
                opens[:,q] = (a>.5,b>.5,logodds(a)+np.clip(logodds(b),-2.,2.)>0.)
        for m,z in zip(DIAGNOSTICS,opens,strict=True):
            masks[m][:,cols] &= z[:,None]
    return masks


def picture(path):
    with Image.open(path) as im:
        return ImageOps.pad(im.convert('RGB'),(320,320),method=Image.Resampling.LANCZOS,color=(114,114,114))


def contract():
    chosen = set()
    assert visits([5,5,7],chosen,SWITCH)==[True,False,True]
    assert visits([7,8],chosen,SWITCH)==[False,True]
    assert visits([5,7],set(),LOCAL)==[False,False]
    obs = np.array([[t,k] for t in (5,6,7,8) for k in (1,2)])
    held = np.ones((2,len(obs)),bool)
    actions = {5:[(0,1,.75,True),(1,2,.1,True)],6:[(1,2,.55,False)],7:[(1,2,.95,False),(0,2,.1,False)]}
    z = gate(held,obs,actions)
    assert z['SCENE_ODDS'][0].tolist()==[True]*4+[False]*4
    assert z['SCENE_ODDS'][1].tolist()==[False]*4+[True]*4
    assert z['LOCAL_ONLY'][1].tolist()==[False]*2+[True]*6
    small = gate(held[:,:4],obs[:4],{t:p for t,p in actions.items() if t<=6})
    assert all(np.array_equal(a[:,:4],small[k]) for k,a in z.items())


class Teacher:
    def __init__(self,path):
        self.path = path
        self.client = None

    def start(self,mode):
        self.mode = mode
        self.batches = []
        self.usage = Counter()
        self.seen = set()

    def scene_flags(self,requests):
        return visits([a['query_id'] for a in requests],self.seen,self.mode)

    def ask(self,spec,requests):
        started = perf_counter()
        if self.client is None:
            self.client = PeripheralFovealTeacher(ROOT,[spec],self.path,pf_mode='FACE_V6')
        else:
            self.client.set_videos([spec])
        t = requests[0]['frame_id']
        assert 1 <= len(requests) <= 4 and {a['frame_id'] for a in requests}=={t}
        full = self.scene_flags(requests)
        path = Path(spec['image_root'])/f"{t+spec['image_offset']:06d}{spec['extension']}"
        rgb = picture(path) if any(full) else None
        scene_sha = images_sha([rgb]) if rgb is not None else None
        prepared = []
        for request,scene in zip(requests,full,strict=True):
            if scene:
                text = PROMPT.format(request['query_text'])
                key = sha256(f'{scene_sha}\n{text}\n{EXPECTED_WEIGHT_SHA}'.encode()).hexdigest()
                prepared.append((key,[rgb],text,dict(route='SCENE',causal_frames=[t]),scene_sha))
            else:
                key,ims,text,meta = self.client.prepare(request)
                assert meta['clip']['route']=='FOVEAL_CLEAN'
                prepared.append((key,ims,text,meta['clip'],meta['input']['visual']))
        keys, images,prompts, clips, rendered = zip(*prepared,strict=True)
        raw = self.client.backend.forward(list(images),list(prompts))
        assert len(raw)==len(keys)
        results = []
        for clip,a,k in zip(clips,raw,keys,strict=True):
            assert a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA and a['visual_tokens']==100
            assert max(clip['causal_frames'])==t and a['batch_size']==len(requests)
            results.append(dict(a,clip=clip,request_id=k,cache_hit=False))
        self.batches.append(dict(frame=t,keys=keys,scene=full,rendered=rendered,
            source_file_sha=file_sha(path) if any(full) else None,
            raw=[[a['yes_logit'],a['no_logit']] for a in raw],probs=[a['yes_probability'] for a in raw],
            language=[a['language_tokens'] for a in raw],visual=[a['visual_tokens'] for a in raw],
            forward=raw[0]['batch_forward_seconds']))
        self.usage.update(calls=len(raw),scene=sum(full),forward=raw[0]['batch_forward_seconds'],
                          visual=100*len(raw),language=sum(a['language_tokens'] for a in raw),
                          teacher_path=perf_counter()-started,batches=1)
        self.usage['peak'] = max(self.usage['peak'],raw[0]['allocated_peak_bytes'])
        return results


def source(case):
    video = case['evaluated_video']
    md = subset_metadata(TARGET,video)
    bank = md['videos'][video]
    obs = np.asarray(bank['observations'])
    path = Path(case['temporal_queries'])
    assert file_sha(path)==case['temporal_queries_sha256']
    assert [r['query_id'] for r in read(path)['queries']]==[r['expression_id'] for r in md['episodes']]
    assert len(md['episodes'])==17
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as im:
        bank['width'] = im.width
    return md,obs


def run_stream(case,folder,md,obs,mode,*,teacher=None,journal=None,cutoff=None):
    captured = []
    def build(*args):
        ranker = SceneGaze(*args,reader=Reader(case),dest=folder,video=case['evaluated_video'],switch=mode)
        captured.append(ranker)
        return ranker
    score,actions,stats = stream(case,teacher,folder,journal=journal,ranker_class=build,cutoff=cutoff,
        feature_root=INPUT/'student'/case['pair'],external_budget=False)
    model, = captured
    held = outputs(case,score>0,model,md,limit=cutoff)['HOLD']
    selected = obs if cutoff is None else obs[obs[:,0]<=cutoff]
    masks = gate(held,selected,model.signals)
    masks = {LOCAL:masks['LOCAL_ONLY']} if mode==LOCAL else masks
    assert sum(len(x) for x in model.calls.values()) == sum(not s for group in model.signals.values() for *_,s in group)
    return masks,actions,stats,dict(model.signals)


def reproduce():
    guard = generation_guard()
    contract()
    cases = [c for c in cohort('full') if c['pair'] in DIRECTIONS and c['evaluated_video']=='dancetrack0004']
    assert len(cases)==2
    for c in cases:
        d,v = c['pair'],c['evaluated_video']
        md,obs = source(c)
        path = EDGE/'RSI'/d/v/'actions.json'
        assert file_sha(path)==read(path.with_name('sealed.json'))['files']['actions.json']
        journal = read(path)
        base = read(GATED/d/v/'sealed.json')
        assert base['source']==file_sha(path)
        expected = next(a for a in base['tasks'] if a['method']=='AFFIRMATIVE')
        student_features(c)
        dest = OUT/'contract'/d
        dest.mkdir(parents=True,exist_ok=True)
        z,_,r,sg = run_stream(c,dest,md,obs,LOCAL,journal=journal)
        np.testing.assert_array_equal(z[LOCAL],mask_from_seal(Path(expected['folder']),md))
        assert len(journal)==r['actual_calls'] and all(not s for x in sg.values() for *_,s in x)
    assert not guard
    atomic_json(OUT/'contract.json',dict(gt=0,local_units=2))
    print('Two real historical LOCAL units exact',flush=True)


def seal_prediction(case,mode,method,mask,folder,md,guard):
    p = folder/method
    seal_mask(p,md,mask.ravel(),target=TARGET,model=PAIRS[case['pair']][0],method=method,GT_open_attempts=len(guard))
    verify_predictions(p)
    return dict(pair=case['pair'],video=case['evaluated_video'],method=method,folder=str(p),
                stream=mode,sha=file_sha(p/'predictions_seal.json'))


def unit(case,mode,teacher,md,obs):
    d,v = case['pair'],case['evaluated_video']
    guard = generation_guard()
    folder = OUT/mode/d/v
    seal = folder/'sealed.json'
    if seal.is_file():
        data = read(seal)
        assert not data['gt'] and all(file_sha(folder/n)==h for n,h in data['files'].items())
        return str(folder),file_sha(seal)
    folder.mkdir(parents=True,exist_ok=True)
    live = folder/'live.json'
    if not live.is_file():
        teacher.start(mode)
        start = perf_counter()
        masks,actions,stats,signals = run_stream(case,folder,md,obs,mode,teacher=teacher)
        wall = perf_counter()-start
        assert len(actions)==stats['actual_calls']==teacher.usage['calls']
        assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in actions)
        assert [x for a in teacher.batches for x in a['scene']]==[s for raw in signals.values() for *_,s in raw]
        assert [x for a in teacher.batches for x in a['keys']]==[r['key'] for r in actions]
        atomic_json(folder/'actions.json',actions)
        atomic_json(folder/'batches.json',teacher.batches)
        atomic_json(live,dict(files={n:file_sha(folder/n) for n in ('actions.json','batches.json')},
                            wall=wall,cost=dict(teacher.usage),timing=stats))
    else:
        pin = read(live)
        assert all(file_sha(folder/n)==h for n,h in pin['files'].items())
        actions = read(folder/'actions.json')
        masks,_,_,signals = run_stream(case,folder,md,obs,mode,journal=actions)
    cut = int((obs[0,0]+obs[-1,0])//2)
    short,_,_,prefix = run_stream(case,folder,md,obs,mode,journal=actions,cutoff=cut)
    assert prefix=={t:x for t,x in signals.items() if t<=cut}
    tasks = []
    for method,mask in masks.items():
        np.testing.assert_array_equal(mask[:,obs[:,0]<=cut],short[method])
        tasks.append(seal_prediction(case,mode,method,mask,folder,md,guard))
    record = read(live)
    assert not guard
    atomic_json(seal,dict(gt=0,tasks=tasks,wall=record['wall'],cost=record['cost'],
                          files=record['files']|{'live.json':file_sha(live)},cutoff=cut))
    print(d,v,mode,len(actions),record['cost'].get('scene',0),round(record['wall'],3),flush=True)
    return str(folder),file_sha(seal)


def worker(slot):
    configure_worker()
    guard = generation_guard()
    plan = read(OUT/'gpu_plan.json')
    teacher = Teacher(OUT/f'worker{slot}.sqlite')
    units = {}
    for i,c in plan['shards'][slot]:
        md,obs = source(c)
        student_features(c)
        order = ARMS if i%2==0 else ARMS[::-1]
        for mode in order:
            p,h = unit(c,mode,teacher,md,obs)
            units[p] = h
    proof = teacher.client.backend.seal_frozen() if teacher.client else None
    if proof:
        assert proof['frozen_parameters_unchanged']
        teacher.client.close()
    assert not guard
    atomic_json(OUT/f'worker{slot}.json',dict(gt=0,units=units,frozen=proof))


def launch():
    guard = generation_guard()
    assert read(OUT/'contract.json')=={'gt':0,'local_units':2}
    c = [x for x in cohort('full') if x['pair'] in DIRECTIONS]
    assert len(c)==50
    p = OUT/'gpu_plan.json'
    if not p.exists():
        cards,snapshot = admit()
        assert cards
        shards = [[] for _ in cards]
        loads = [0]*len(cards)
        work = [(x['logical_budget'],i,x) for i,x in enumerate(c)]
        for n,i,case in sorted(work,key=lambda z:-z[0]):
            s = int(np.argmin(loads))
            shards[s].append((i,case))
            loads[s] += n
        atomic_json(p,dict(gpus=cards,snapshot=snapshot,limit=.16,shards=shards,gt=0))
    plan = read(p)
    pending = [(i,g) for i,g in enumerate(plan['gpus']) if not (OUT/f'worker{i}.json').is_file()]
    available,_ = admit()
    assert all(g in available for _,g in pending), 'GPU memory admission changed'
    started = perf_counter()
    def spawn(z):
        i,g = z
        log = OUT/f'worker{i}.log'
        with log.open('a') as fp:
            subprocess.run([sys.executable,'-m','scripts.a800_face_dance_scene_switch','worker','--slot',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=fp,stderr=subprocess.STDOUT,check=True)
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(spawn,pending))
    wall = perf_counter()-started
    workers = [read(OUT/f'worker{i}.json') for i in range(len(plan['gpus']))]
    assert not guard and all(not w['gt'] for w in workers)
    units = {p:h for w in workers for p,h in w['units'].items()}
    assert len(units)==100
    per = defaultdict(dict)
    tasks = []
    counts = Counter()
    for name,h in units.items():
        fold = Path(name)
        m,d,v = fold.parts[-3:]
        assert file_sha(fold/'sealed.json')==h
        r = read(fold/'sealed.json')
        assert not r['gt'] and all(file_sha(fold/key)==sha for key,sha in r['files'].items())
        batches = read(fold/'batches.json')
        per[d,v][m] = [(a['frame'],a['visual']) for a in batches]
        counts[d,m]+=r['cost']['calls']
        tasks.extend(r['tasks'])
    assert len(per)==50 and len(tasks)==200 and len(counts)==4
    for (d,v),modes in per.items():
        assert modes[LOCAL]==modes[SWITCH]
        parent = EDGE/'RSI'/d/v/'actions.json'
        assert file_sha(parent)==read(GATED/d/v/'sealed.json')['source']
        assert [f for f,c in modes[LOCAL] for _ in c]==[a['frame_id'] for a in read(parent)]
    assert all(n==883 for n in counts.values())
    atomic_json(OUT/'before_GT.json',dict(gt=len(guard),units=units,tasks=tasks,logical_calls=sum(counts.values()),
                    wall_this_launch=wall,plan=file_sha(p),worker_proofs=[w['frozen'] for w in workers]))
    print('Sealed two live streams; calls',sum(counts.values()),'tasks',len(tasks),flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('contract','reproduce','launch','worker','evaluate'))
    parser.add_argument('--slot',type=int)
    args = parser.parse_args()
    if args.phase=='worker':
        worker(args.slot)
    elif args.phase=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[args.phase]()
