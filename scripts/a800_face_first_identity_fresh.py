"""Purchase new equal-time visual evidence for a registered static identity rule."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.special import expit

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_delayed_panel import OUT as PANEL
from scripts.a800_face_first_identity_prefix import OUT as PREFIX_STUDY, regret
from scripts.a800_face_generic_reassign import EDGE, admit, configure_worker
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_shared_scene import CORE
from scripts.a800_face_stream25 import CurrentFrameTeacher
from scripts.a800_face_track_allocation import PAIRS, atomic_json, cohort, file_sha, generation_guard, read

NAME = 'face_first_identity_fresh_20261202'
OUT = PREFIX_STUDY.parent / NAME
ARMS = ('ORIGINAL','RANDOM','PREFIX')


def subset():
    c = cohort('full')
    ret = [x for x in c if x['pair'] in ('C2','C5')]
    assert len(ret)==8
    for d in ('C1','C3'):
        eligible = sorted((x for x in c if x['pair']==d),key=lambda z:z['evaluated_video'])
        core = next(x for x in eligible if x['evaluated_video']==CORE[x['target']])
        other = next(x for x in eligible if x!=core)
        ret.extend((core,other))
    return ret


def addresses(case,queries,obs,marg,episodes,events,banned,fps,cut=None):
    frames = defaultdict(list)
    positions = {}
    for i,(t,k) in enumerate(obs):
        frames[int(t)].append(int(k))
        positions[int(t),int(k)] = i
    batches = defaultdict(list)
    for a in events:
        if cut is None or a['frame_id']<=cut:
            batches[a['frame_id']].append(a)
    seen = set()
    output = []
    qidx = {a['query_id']:i for i,a in enumerate(queries)}
    video = case['evaluated_video']
    persistence = int(np.floor(.5*fps+.5))
    for f,actions in sorted(batches.items()):
        if not output or f-output[-1]['frame']>=persistence:
            for req in actions:
                name,track = req['query_id'],req['track_id']
                if (name,track) in seen or (f,name,track) in banned:
                    continue
                ids = [tr for tr in sorted(frames[f]) if (name,tr) not in seen and (f,name,tr) not in banned]
                if len(ids)<2:
                    continue
                assert track in ids
                values = {}
                answer = qidx[name]
                off = episodes[answer]['start']
                for tr in ids:
                    chosen = []
                    for t in range(f,f-persistence,-1):
                        j = positions.get((t,tr))
                        if j is None:
                            break
                        chosen.append(j)
                    native = expit(marg[off+np.array(chosen)].astype(float))
                    values[tr] = float(regret(native.mean(),(native>.5).mean()))
                rand = int(sha256(f'0/{video}/{f}/{name}'.encode()).hexdigest()[:8],16)
                pick = dict(ORIGINAL=track,RANDOM=int(np.random.RandomState(rand).choice(ids)),
                            PREFIX=min(ids,key=lambda tr:(-values[tr],tr!=track,tr)))
                output.append(dict(frame=f,q=answer,query=name,ordered=ids,score=values,chosen=pick,req={
                    k:req[k] for k in ('target','video_id','frame_id','query_id','query_text','view')}))
                break
        seen.update((q['query_id'],q['track_id']) for q in actions)
        if len(output)==24:
            break
    return output


def one_plan(c):
    guard = generation_guard()
    d,v,tgt = c['pair'],c['evaluated_video'],c['target']
    seed = Path(c['temporal_queries'])
    assert file_sha(seed)==c['temporal_queries_sha256']
    queries = read(seed)['queries']
    md = metadata(tgt)
    obs = np.asarray(md['videos'][v]['observations'],dtype=int)
    eps = [x for x in md['episodes'] if x['video_id']==v]
    assert [q['query_id'] for q in queries]==[a['expression_id'] for a in eps]
    old = EDGE/'RSI'/d/v
    archive = old/'actions.json'
    seal = read(old/'sealed.json')
    assert not seal['GT_open_attempts'] and seal['files']['actions.json']==file_sha(archive)
    assert read(EDGE/'full_before_eval.json')['units'][str(old)]==file_sha(old/'sealed.json')
    earlier = read(PANEL/'panel_before_GT.json')
    actual = set()
    for src in sorted(k for k,z in PAIRS.items() if z[1]==tgt):
        p = PANEL/'panel'/src/v
        assert file_sha(p/'sealed.json')==earlier['units'][str(p)]
        z = read(p/'sealed.json')
        assert not z['GT_open_attempts'] and file_sha(p/'panel.json')==z['files']['panel.json']
        panel = read(p/'panel.json')
        actual.update((r['frame'],panel['anchors'][r['anchor']]['query'],r['track']) for r in panel['events'])
    marg = margin_bank(tgt,PAIRS[d][0])
    records = read(archive)
    schedule = addresses(c,queries,obs,marg,eps,records,actual,FPS[tgt])
    cutoff = int((obs[0,0]+obs[-1,0])//2)
    assert addresses(c,queries,obs,marg,eps,records,actual,FPS[tgt],cutoff)==[a for a in schedule if a['frame']<=cutoff]
    assert not guard and schedule
    dst = OUT/'schedule'/d/(v+'.json')
    atomic_json(dst,dict(pair=d,target=tgt,video=v,schedule=schedule,past=file_sha(archive),
                        excluded_archive_addresses=len(actual),config=case_key(c),gt=0))
    return str(dst),file_sha(dst),len(schedule)


def case_key(c):
    return c['pair']+'/'+c['evaluated_video']


def prepare():
    guard = generation_guard()
    work = subset()
    assert len(work)==12
    with ProcessPoolExecutor(8) as pool:
        paths = list(pool.map(one_plan,work))
    assert not guard
    atomic_json(OUT/'registered.json',dict(units={p:h for p,h,_ in paths},
                    anchors=sum(n for _,_,n in paths),gt=0))
    print('Registered fresh addresses',[(Path(p).parent.name,Path(p).stem,n) for p,_,n in paths],flush=True)


def collect(path,client):
    guard = generation_guard()
    record = read(path)
    d,v,tgt = record['pair'],record['video'],record['target']
    folder = OUT/'live'/d/v
    receipt = folder/'sealed.json'
    if receipt.exists():
        r = read(receipt)
        assert file_sha(folder/'answers.json')==r['output'] and r['plan']==file_sha(path)
        return str(folder),file_sha(receipt)
    bank = metadata(tgt)['videos'][v]
    photos = defaultdict(list)
    for (t,k),row in zip(bank['observations'],bank['lines'],strict=True):
        photos[int(t)].append(dict(frame_id=int(t),track_id=int(k),bbox_xywh=list(map(float,row.split(',')[2:6]))))
    history = []
    spec = dict(target=tgt,video_id=v,image_root=bank['image_root'],observations=history,
                image_offset=0,extension='.jpg' if tgt=='SportsMOT' else '.png',
                delta={'Dance':2,'KITTI-V2':1,'SportsMOT':3}[tgt])
    phases = {a['frame']:a for a in record['schedule']}
    answers = []
    start = perf_counter()
    cost = Counter()
    for t,rows in sorted(photos.items()):
        history.extend(rows)
        if t not in phases:
            continue
        item = phases[t]
        j = len(answers)%len(ARMS)
        ordered = ARMS[j:]+ARMS[:j]
        track_ids = list(dict.fromkeys(item['chosen'][arm] for arm in ordered))
        raw = {}
        for tr in track_ids:
            req = dict(item['req'],track_id=tr)
            a, = client.ask(spec,[req])
            assert not a['cache_hit'] and a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA and a['batch_size']==1
            assert max(a['clip']['causal_frames'])<=t
            raw[str(tr)] = a
            cost.update(calls=1,tokens=a['visual_tokens'],seconds=a['batch_forward_seconds'])
            cost['peak'] = max(cost['peak'],a['allocated_peak_bytes'])
        answers.append(dict(tracks=raw,frame=t))
    assert len(answers)==len(phases) and not guard
    atomic_json(folder/'answers.json',answers)
    atomic_json(receipt,dict(gt=0,cost=cost,wall=perf_counter()-start,plan=file_sha(path),
                       output=file_sha(folder/'answers.json'),anchors=len(answers),logical_calls_per_arm=len(answers)))
    print(d,v,len(answers),cost['calls'],flush=True)
    return str(folder),file_sha(receipt)


def worker(i):
    configure_worker()
    guard = generation_guard()
    plan = read(OUT/'gpu_plan.json')
    client = CurrentFrameTeacher(OUT/f'fresh-{i}.sqlite')
    start = perf_counter()
    r = {}
    for path,h in plan['shards'][i]:
        p = Path(path)
        assert file_sha(p)==h
        folder,seal = collect(p,client)
        r[folder] = seal
    proof = client.client.backend.seal_frozen() if client.client else None
    if proof:
        assert proof['frozen_parameters_unchanged']
        client.client.close()
    assert not guard
    atomic_json(OUT/f'worker{i}.json',dict(units=r,proof=proof,wall=perf_counter()-start,gt=0))


def launch():
    g = generation_guard()
    state = OUT/'registered.json'
    old = read(state)
    assert not old['gt'] and len(old['units'])==12
    p = OUT/'gpu_plan.json'
    if not p.exists():
        gpus,device = admit()
        assert gpus
        work = sorted(old['units'].items(),key=lambda x:-len(read(Path(x[0]))['schedule']))
        shards = [work[i::len(gpus)] for i in range(len(gpus))]
        atomic_json(p,dict(gpus=gpus,shards=shards,device=device,pin=file_sha(state),fraction=.16))
    plan = read(p)
    assert plan['pin']==file_sha(state)
    available,_ = admit()
    waiting = [(i,gpu) for i,gpu in enumerate(plan['gpus']) if not (OUT/f'worker{i}.json').exists()]
    assert all(gpu in available for _,gpu in waiting)
    def guard_one(item):
        i,gpu = item
        with (OUT/f'worker{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_first_identity_fresh','worker','--slot',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)
    t = perf_counter()
    if waiting:
        with ThreadPoolExecutor(len(waiting)) as pool:
            list(pool.map(guard_one,waiting))
    elapsed = perf_counter()-t
    s = [read(OUT/f'worker{i}.json') for i in range(len(plan['gpus']))]
    cases = {f:h for z in s for f,h in z['units'].items()}
    assert len(cases)==12 and not g and all(not a['gt'] for a in s)
    atomic_json(OUT/'before_GT.json',dict(units=cases,plan=file_sha(p),registry=file_sha(state),gt=0,
               wall=elapsed,workers=s))
    print('Sealed real fresh identity answers',len(cases),flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('prepare','launch','worker'))
    parser.add_argument('--slot',type=int)
    answer = parser.parse_args()
    if answer.phase=='worker':
        worker(answer.slot)
    else:
        globals()[answer.phase]()
