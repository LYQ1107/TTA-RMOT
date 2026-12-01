"""Verify geometry-guided foveal candidate selection under a shared paid clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit, logit
from scipy.stats import rankdata

from flex_uda.active.team_evidence import ProperMixture
from scripts.a800_face_kitti_type_transfer import (
    ACTIVE, EDGE, INPUT, TARGET, LockedType, MeteredTeacher, Reader, address, admit,
    apply, atomic_json, configure_worker, file_sha, generation_guard, intent, live_masks,
    official_part, outputs, read, stream, student_features, subset_metadata, verify_predictions,
)
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_road_motion import OUT as ROAD, query_group
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_track_allocation import PAIRS, cohort, seal_mask

NAME = 'face_disagreement_gaze_20261202'
OUT = ROAD.parent / NAME
ARMS = ('CLOCK', 'UNIFORM', 'STATIC', 'FEEDBACK')
SIDES = re.compile(r'^(left|right)[- ]|\b(?:on|to|at)\s+(?:(?:our|the)\s+)?(left|right)(?:[- ](?:hand|side))*\b')
OUTCOME = ('fit', 'test', 'allocation', 'allocation', 'allocation')


def absolute_side(text):
    text = text.lower()
    found = list(SIDES.finditer(text))
    if len(found) != 1 or re.match(r'\s+of\b', text[found[0].end():]):
        return 0
    return 1 if 'right' in found[0].groups() else -1


def geometry(text, cols, road, horizontal):
    family, _ = query_group(text)
    if family in ('moving', 'still'):
        selected = cols[np.isfinite(road[[3, 5]][:, cols]).all(0)]
        if len(selected) >= 2:
            a, b = (2*(rankdata(road[i, selected])-.5)/len(selected)-1 for i in (3, 5))
            agree = a*b > 0
            signed = np.sign(a[agree])*np.minimum(np.abs(a[agree]), np.abs(b[agree]))
            if len(signed) >= 2 and np.ptp(signed) >= .25:
                return 'motion', selected[agree], signed * (1 if family=='moving' else -1)
    side = absolute_side(text)
    if side and len(cols) >= 2:
        value = side*horizontal[cols]
        if np.ptp(value) >= .25:
            return 'side', cols, value
    return None


def opportunities(video, actions, obs, types, road, horizontal, texts, ids):
    frames = defaultdict(list)
    for j, (f, _) in enumerate(obs):
        frames[int(f)].append(j)
    keys = {(int(f),int(t)): j for j,(f,t) in enumerate(obs)}
    qids = {key: j for j, key in enumerate(ids)}
    batches = defaultdict(list)
    for a in actions:
        batches[a['frame_id']].append(a)
    seen = set()
    plan = {}
    for frame, batch in sorted(batches.items()):
        present = {(qids[a['query_id']], a['track_id']) for a in batch}
        allow = np.asarray(frames[frame], dtype=int)
        for slot, a in enumerate(batch):
            q, old = qids[a['query_id']], a['track_id']
            tag, generic = intent(texts[q])
            if not tag or generic:
                continue
            eligible = np.asarray([j for j in allow if types[j] == tag and (
                j == keys[frame,old] or (q,int(obs[j,1])) not in seen|present)], int)
            evidence = geometry(texts[q], eligible, road, horizontal)
            if evidence is None:
                continue
            kind, selected, tilt = evidence
            tracks = obs[selected,1].astype(int).tolist()
            token = int(sha256(f'0/{video}/{frame}/{slot}'.encode()).hexdigest()[:8], 16)
            draw = np.random.RandomState(token).randint(len(tracks))
            plan[frame] = dict(slot=slot, q=q, kind=kind, family=OUTCOME[len(plan)%len(OUTCOME)],
                               old=old, options=tracks, tilt=tilt.tolist(), uniform=int(tracks[draw]))
            break
        seen.update(present)
    return plan


def contract():
    assert absolute_side('cars to the left of the cyclist') == 0
    assert absolute_side('cars on our right') == 1
    assert absolute_side('left parked cars') == -1
    obs = np.array([[1,1],[1,2],[1,3],[2,1],[2,2],[2,3]])
    scores = np.tile([.3,.2,.1], (6,2))
    acts = [dict(frame_id=f, track_id=1, query_id='q') for f in (1,2)]
    plan = opportunities('v',acts,obs,np.ones(len(obs)),scores,np.zeros(len(obs)),['moving cars'],['q'])
    assert [o['family'] for o in plan.values()] == ['fit','test']
    prefix = opportunities('v',acts[:1],obs[:3],np.ones(3),scores[:,:3],np.zeros(3),['moving cars'],['q'])
    assert prefix == {1:plan[1]}
    assert plan[1]['uniform'] in plan[1]['options'] and np.argmax(plan[1]['tilt']) == 0
    estimator = ProperMixture()
    estimator.observe(.2,.6,.9)
    assert estimator.weight > .5


def source(case):
    d, v = case['pair'], case['evaluated_video']
    md = subset_metadata(TARGET, v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    p = Path(case['temporal_queries'])
    assert file_sha(p) == case['temporal_queries_sha256']
    queries = read(p)['queries']
    ids = [q['query_id'] for q in queries]
    texts = [q['query_text'] for q in queries]
    assert ids == [e['expression_id'] for e in md['episodes']]
    f = EDGE/'RSI'/d/v/'actions.json'
    prior = read(f.with_name('sealed.json'))
    assert not prior['GT_open_attempts'] and prior['files'][f.name] == file_sha(f)
    old = read(f)
    assert all(max(a['causal_frames']) <= a['frame_id'] for a in old)
    r = ROAD/v/'seal.json'
    assert read(ROAD/'before_GT.json')['pins'][str(r)] == file_sha(r)
    z = read(r)
    road = r.with_name('evidence.npz')
    assert not z['gt'] and z['sha'] == file_sha(road)
    with np.load(road) as a:
        np.testing.assert_array_equal(a['obs'], obs)
        types, vel = a['types'], a['scores']
    np.testing.assert_array_equal(types, typed_candidates(bank)[0])
    first = int(obs[:,0].min())
    with Image.open(Path(bank['image_root'])/f'{first:06d}.png') as image:
        bank['width'] = image.width
    cx = np.array([(float(t[2])+.5*float(t[4]))/bank['width'] for t in (l.split(',') for l in bank['lines'])])
    pos = np.clip(2*cx-1,-1,1)
    return md, obs, types, vel, pos, ids, texts, old, dict(old=file_sha(f), road=file_sha(road))


def register(case):
    guard = generation_guard()
    d,v = case['pair'],case['evaluated_video']
    _,obs,types,vel,cx,ids,texts,old,parents = source(case)
    events = opportunities(v,old,obs,types,vel,cx,texts,ids)
    cutoff = int((obs[:,0].min()+obs[:,0].max())//2)
    j = obs[:,0] <= cutoff
    truncated = opportunities(v,[a for a in old if a['frame_id'] <= cutoff],
                              obs[j],types[j],vel[:,j],cx[j],texts,ids)
    assert truncated == {k:x for k,x in events.items() if k <= cutoff}
    assert not guard
    dest = OUT/'plans'/d/(v+'.json')
    atomic_json(dest,dict(events=events,parents=parents,gt=0,cutoff=cutoff))
    return str(dest),file_sha(dest),Counter((x['kind']+'_'+x['family']) for x in events.values())


def prepare():
    from concurrent.futures import ProcessPoolExecutor

    contract()
    cases = [c for c in cohort('full') if c['pair'] in ACTIVE]
    assert len(cases)==8
    with ProcessPoolExecutor(8) as pool:
        plans = list(pool.map(register,cases))
    atomic_json(OUT/'registered.json',dict(gt=0,cases=cases,plans={p:h for p,h,_ in plans}))
    for case,(_,_,counts) in zip(cases,plans,strict=True):
        print(case['pair'],case['evaluated_video'],dict(counts),flush=True)


class Gaze(LockedType):
    def __init__(self,*args,mode,events,**kw):
        super().__init__(*args,drop=set(),**kw)
        self.gaze_mode = mode
        self.events = events
        self.weights = defaultdict(ProperMixture)
        self.purchases = []

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        self.audit_slot = None
        self.gaze_record = None
        event = self.events.get(str(frame))
        if event is None:
            return q,k
        slot = event['slot']
        row, old = int(q[slot]), int(tracks[k[slot]])
        assert row == event['q'] and old == event['old']
        lookup = {int(t):j for j,t in enumerate(tracks)}
        eligible = np.array([lookup[t] for t in event['options']])
        a = prediction[row,eligible].clip(1e-6,1-1e-6)
        b = expit(logit(a)+2*np.asarray(event['tilt']))
        family = event['family']
        fit = self.weights[event['kind']]
        w = fit.weight if self.gaze_mode=='FEEDBACK' else .5
        merged = a+w*(b-a)
        variation = sum(wi*s.variance(c,np.full(len(eligible),row),eligible)
                        for wi,s,c in zip(mix,self.streams,crosses,strict=True))
        value = (4*merged*(1-merged)) * (1+2*w*np.abs(b-a)) * np.sqrt(np.maximum(0,variation))
        assert np.isfinite(value).all()
        uniform = lookup[event['uniform']]
        static_choice = int(eligible[np.lexsort((tracks[eligible],-value))[0]])
        if family != 'allocation' or self.gaze_mode=='UNIFORM':
            picked = uniform
        elif self.gaze_mode=='CLOCK':
            picked = int(k[slot])
        else:
            picked = static_choice
        tr = int(tracks[picked])
        if tr != old:
            k = k.copy()
            k[slot] = picked
            self.tested = [x for x in self.tested if slot not in x[1:3]]
            active = set(zip(q,k,strict=True))
            self.selected_pairs = [(i,j,l) for i,j,l in self.selected_pairs if (i,j) in active and (i,l) in active]
            past = self.parents.prev.get(tr)
            self.pending[slot] = dict(frame=int(frame),q=row,track=tr,
                proposed=bool(past[row]) if past is not None else False,
                fresh=(row,tr) not in self.parents.checked,parent_mean=float(self.parents.num[row]/self.parents.den[row]))
        if family != 'allocation':
            self.audit_slot = slot
            self.drop.add((frame,row,tr))
        score_index = np.flatnonzero(eligible == picked)
        assert len(score_index) <= 1
        qualities = {}
        if len(score_index):
            j = score_index[0]
            qualities = dict(p0=float(a[j]), p1=float(b[j]), forecast=float(merged[j]), risk=float(value[j]))
        self.gaze_record = dict(frame=int(frame),slot=slot,q=row,old=old,track=tr,kind=event['kind'],
                                family=family,weight=w,variant=static_choice,**qualities)
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        rec = self.gaze_record
        if rec is not None:
            rec['answer'] = float(y[rec['slot']])
            if rec['family']=='fit' and self.gaze_mode=='FEEDBACK':
                self.weights[rec['kind']].observe(rec['p0'],rec['p1'],rec['answer'])
            rec['after'] = self.weights[rec['kind']].weight
            self.purchases.append(rec)
        result = super().local_evidence(frame,tracks,q,k,y)
        if self.audit_slot is not None:
            assert len(result[0]) == len(q)-1
        return result


class SharedClock:
    def __init__(self, teacher, old, fresh):
        self.teacher = teacher
        self.fresh = fresh
        self.old = defaultdict(list)
        for item in old:
            self.old[item['frame_id']].append(item)
        self.receipts = []

    def ask(self,spec,requests):
        frame = requests[0]['frame_id']
        old = self.old[frame]
        event = self.fresh.get(str(frame))
        assert len(old)==len(requests)
        for i,(a,b) in enumerate(zip(old,requests,strict=True)):
            if event is None or i != event['slot']:
                assert address(a)==address(b)
            else:
                assert all(a[k]==b[k] for k in b if k!='track_id')
        if event is None:
            return [dict(yes_probability=a['probability'],request_id=a['key'],cache_hit=True,
                         clip={'causal_frames':a['causal_frames']}) for a in old]
        results = self.teacher.ask(spec,requests)
        self.receipts.append(dict(frame=frame, n=len(results),
                  routes=[a['clip']['route'] for a in results], tokens=[a['visual_tokens'] for a in results]))
        return results


def typed_output(case,md,obs,types,texts,agent,scores,cut=None):
    roster = outputs(case,scores>0,agent,md,limit=cut)
    active = np.ones(len(obs),bool) if cut is None else obs[:,0]<=cut
    local = obs[active]
    cols = {}
    for tr in np.unique(local[:,1]):
        ix = np.flatnonzero(local[:,1]==tr)
        cols[tr] = ix[np.argsort(local[ix,0])]
    _,protect = live_masks(roster['STRICT'],local,agent.calls,cols)
    return apply(roster['HOLD'],protect,types[active],[intent(t) for t in texts])['TYPE_GENERIC']


def unit(case,arm,data,teacher):
    guard = generation_guard()
    d,v = case['pair'],case['evaluated_video']
    md,obs,types,_,_,ids,texts,old,parents = data
    out = OUT/arm/d/v
    destination = out/'sealed.json'
    if destination.exists():
        prior = read(destination)
        assert not prior['gt'] and all(file_sha(out/f)==h for f,h in prior['files'].items())
        return str(out),file_sha(destination)
    out.mkdir(parents=True,exist_ok=True)
    path = OUT/'plans'/d/(v+'.json')
    assert read(OUT/'registered.json')['plans'][str(path)]==file_sha(path)
    plan = read(path)
    assert not plan['gt'] and plan['parents']==parents
    events = plan['events']
    holders = []
    def factory(*args):
        agent = Gaze(*args,mode=arm,reader=Reader(case),dest=out,video=v,answers=old,ids=ids,events=events)
        holders.append(agent)
        return agent

    def walk(umpire,*,cut=None,journal=None):
        return stream(case,umpire,out,cutoff=cut,journal=journal,ranker_class=factory,
                      feature_root=INPUT/'student'/d,external_budget=False)

    teacher.start()
    umpire = SharedClock(teacher,old,events)
    started = perf_counter()
    scores,actions,stats = walk(umpire)
    wall = perf_counter()-started
    agent = holders[-1]
    mask = typed_output(case,md,obs,types,texts,agent,scores)
    assert len(actions)==len(old)==stats['actual_calls']
    assert len(umpire.receipts)==len(events)==len(agent.purchases)
    assert [a['frame_id'] for a in actions]==[a['frame_id'] for a in old]
    assert all(max(a['causal_frames'])<=a['frame_id'] and (a['cache_hit']==(str(a['frame_id']) not in events))
               for a in actions)
    cut = plan['cutoff']
    if events:
        cut = max(cut,min(map(int,events)))
    short,_,_ = walk(None,cut=cut,journal=actions)
    past = holders[-1]
    result = typed_output(case,md,obs,types,texts,past,short,cut)
    np.testing.assert_array_equal(mask[:,obs[:,0]<=cut],result)
    assert past.purchases == [a for a in agent.purchases if a['frame']<=cut]
    for key,obj in [('actions.json',actions), ('choices.json',agent.purchases), ('renders.json',umpire.receipts),
                    ('batches.json',teacher.batches)]:
        atomic_json(out/key,obj)
    assert not guard
    folder = out/'predictions'
    seal_mask(folder,md,mask.ravel(),target=TARGET,model=PAIRS[d][0],method=arm,GT_open_attempts=len(guard))
    verify_predictions(folder)
    costs = {k:teacher.usage[k] for k in ('wall','forward','calls','tokens','batches','peak')}
    assert costs['calls']==sum(b['n'] for b in umpire.receipts)
    assert costs['tokens']==sum(sum(b['tokens']) for b in umpire.receipts)
    atomic_json(destination,dict(gt=0,task=dict(pair=d,video=v,method=arm,folder=str(folder)),
        prediction_sha=file_sha(folder/'predictions_seal.json'), cost=costs, wall=wall, logical=len(actions),cutoff=cut,
        before_GT_plan=file_sha(path), files={k:file_sha(out/k) for k in ('actions.json','choices.json','renders.json','batches.json')}))
    print(d,v,arm,len(events),costs['calls'],round(wall,1),flush=True)
    return str(out),file_sha(destination)


def worker(slot):
    configure_worker()
    plan = read(OUT/'gpu_plan.json')
    teacher = MeteredTeacher(OUT/f'worker{slot}.sqlite')
    units = {}
    for ix,case in plan['shards'][slot]:
        data = source(case)
        student_features(case)
        for j in range(len(ARMS)):
            p,h = unit(case,ARMS[(ix+j)%len(ARMS)],data,teacher)
            units[p] = h
    frozen = teacher.client.backend.seal_frozen() if teacher.client else None
    if teacher.client:
        assert frozen['frozen_parameters_unchanged']
        teacher.client.close()
    atomic_json(OUT/f'worker{slot}.json',dict(units=units,frozen=frozen))


def launch():
    contract()
    guard = generation_guard()
    registration = OUT/'registered.json'
    manifest = read(registration)
    p = OUT/'gpu_plan.json'
    if not p.exists():
        cards,snapshot = admit()
        assert cards
        cards = cards[:4]
        shards = [[] for _ in cards]
        loads = [0]*len(cards)
        cases = sorted(enumerate(manifest['cases']),key=lambda x:-x[1]['logical_budget'])
        for ix,c in cases:
            i = int(np.argmin(loads))
            shards[i].append((ix,c))
            loads[i] += c['logical_budget']
        atomic_json(p,dict(gpus=cards,admission=snapshot,shards=shards,registration=file_sha(registration)))
    plan = read(p)
    assert plan['registration']==file_sha(registration)
    def start(item):
        i,gpu = item
        if (OUT/f'worker{i}.json').exists():
            return
        with (OUT/f'worker{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_disagreement_gaze','worker','--slot',str(i)],
              env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(plan['gpus'])) as pool:
        list(pool.map(start,enumerate(plan['gpus'])))
    units = {p:h for i in range(len(plan['gpus'])) for p,h in read(OUT/f'worker{i}.json')['units'].items()}
    assert not guard and len(units)==len(ARMS)*len(manifest['cases'])
    tasks = []
    grouped = defaultdict(dict)
    for name,h in units.items():
        folder = Path(name)
        assert h==file_sha(folder/'sealed.json')
        s = read(folder/'sealed.json')
        assert not s['gt'] and all(file_sha(folder/k)==v for k,v in s['files'].items())
        t = s['task']
        assert s['prediction_sha']==file_sha(Path(t['folder'])/'predictions_seal.json')
        tasks.append(t)
        choices = read(folder/'choices.json')
        renders = read(folder/'renders.json')
        audit = [(x['frame'],x['q'],x['track']) for x in choices if x['family']!='allocation']
        grouped[t['pair'],t['video']][t['method']] = (s['logical'],renders,audit)
    assert all(len({str(x) for x in item.values()})==1 and len(item)==len(ARMS) for item in grouped.values())
    atomic_json(OUT/'before_GT.json',dict(units=units,tasks=tasks,gt=0,exact_render=True,
                registration=file_sha(registration)))
    print('sealed',len(units),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('prepare','contract','worker','launch','evaluate'))
    parser.add_argument('--slot',type=int)
    args = parser.parse_args()
    if args.operation=='worker':
        worker(args.slot)
    elif args.operation=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[args.operation]()
