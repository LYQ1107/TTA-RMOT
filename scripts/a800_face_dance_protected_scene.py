"""Trade a previously observed identity for current global evidence only when worthwhile."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from flex_uda.active.team_evidence import ProperMixture
from scripts.a800_face_dance_scene_switch import (
    DIRECTIONS, GATED, LOCAL, OUT as PREVIOUS, TARGET, Teacher, logodds,
    seal_prediction, source,
)
from scripts.a800_face_generic_reassign import (
    INPUT, Reader, ReallocatedGaze, admit, configure_worker, outputs, prune, stream, student_features,
)
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, official_part, read

NAME = 'face_dance_protected_scene_20261202'
OUT = PREVIOUS.parent / NAME
FIXED, RSI = 'FIXED', 'RSI'
ARMS = (LOCAL,FIXED,RSI)
READOUTS = ('LOCAL_ONLY','ALL_ODDS','GUARD_ODDS')


def scene_value(p):
    """Expected change in the optimal binary decision under a symmetric .75 observation."""
    return max(0.,min(p,1-p)-.25)


def donor_cost(a,b,w,variance):
    predicted = (1-w)*a+w*b
    risk = 1-predicted if a>.5 else predicted
    return risk*(1+np.sqrt(max(0.,variance)))


class ProtectedGaze(ReallocatedGaze):
    def __init__(self,*args,policy,**kwargs):
        super().__init__(*args,mode='KEEP',**kwargs)
        self.policy = policy
        self.feedback = ProperMixture()
        self.last_frame = None
        self.visible_since = {}
        self.local = [dict() for _ in range(self.nq)]
        self.scene = {}
        self.seen_query = set()
        self.route = None
        self.repeats = []
        self.routes_log = []
        self.signals = defaultdict(list)
        self.options = Counter()

    def descriptors_for_frame(self,frame,tracks,*args):
        old = self.visible_since if self.last_frame == frame-1 else {}
        self.visible_since = {int(t):old.get(int(t),int(frame)) for t in tracks}
        self.last_frame = frame
        return super().descriptors_for_frame(frame,tracks,*args)

    @property
    def weight(self):
        return self.feedback.weight if self.policy==RSI else .5

    def snapshot(self,q,t,score):
        before = self.local[q].get(t)
        if before is not None and before[0]>=self.visible_since[t]:
            f,p = before
            return dict(q=q,track=t,previous_frame=f,prior=p,student=float(score),weight=self.weight)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        picked_q,picked_k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        self.prepaid = [self.snapshot(int(a),int(tracks[b]),prediction[a,b])
                        for a,b in zip(picked_q,picked_k,strict=True)]
        self.route = None
        if self.policy==LOCAL:
            return picked_q,picked_k
        donors = [i for i,entry in enumerate(self.prepaid) if entry and
                  (entry['prior']>=.85 or entry['prior']<=.15)]
        self.options['eligible_donor_slots']+=len(donors)
        if not donors:
            return picked_q,picked_k
        proposals = []
        busy = set(picked_q.tolist())
        for q in sorted(self.seen_query-busy-set(self.scene)):
            winner = max(p for _,p in self.local[q].values())
            if winner>.9:
                continue
            missing = [j for j,tr in enumerate(tracks) if int(tr) not in self.local[q]]
            if missing:
                projected = max(winner,float(prediction[q,missing].max()))
                proposals.append((scene_value(projected),q,projected))
        self.options['eligible_receiver_queries']+=len(proposals)
        if not proposals:
            return picked_q,picked_k
        benefit,target,forecast = max(proposals,key=lambda x:(x[0],-x[1]))
        variance = sum(w*s.variance(k,picked_q[donors],picked_k[donors])
                       for w,s,k in zip(mix,self.streams,crosses,strict=True))
        costs = [donor_cost(self.prepaid[i]['prior'],self.prepaid[i]['student'],self.weight,var)
                 for i,var in zip(donors,variance,strict=True)]
        position = min(range(len(donors)),key=lambda j:(costs[j],donors[j]))
        if benefit<=costs[position]:
            self.options['insufficient_benefit']+=1
            return picked_q,picked_k
        slot = donors[position]
        self.route = dict(frame=int(frame),slot=slot,scene_query=int(target),scene_forecast=forecast,
                          benefit=benefit,cost=float(costs[position]),variance=float(variance[position]),
                          donor=self.prepaid[slot])
        new_q = picked_q.copy()
        new_q[slot] = target
        return new_q,picked_k

    def local_evidence(self,frame,tracks,q,k,y):
        slot = None if self.route is None else self.route['slot']
        for i,(a,b,p) in enumerate(zip(q,k,y,strict=True)):
            a,t,p = int(a),int(tracks[b]),float(p)
            self.signals[int(frame)].append((a,t,p,i==slot))
            if i==slot:
                assert self.route['scene_query']==a and a not in self.scene
                self.scene[a] = p
                self.routes_log.append(dict(self.route,answer=p))
                continue
            entry = self.prepaid[i]
            self.local[a][t] = (int(frame),p)
            self.seen_query.add(a)
            if entry is not None:
                assert entry['q']==a and entry['track']==t and entry['previous_frame']<frame
                self.repeats.append(dict(entry,frame=int(frame),answer=p))
                if self.policy==RSI:
                    self.feedback.observe(entry['prior'],entry['student'],p)
        keep = np.asarray([i for i in range(len(q)) if i!=slot],dtype=int)
        if slot is not None:
            prune(self,keep,q[keep],k[keep])
            self.pending = [self.pending[i] for i in keep]
        return super().local_evidence(frame,tracks,q[keep],k[keep],y[keep])


def gating(held,obs,history):
    columns = defaultdict(list)
    for j,(t,_) in enumerate(obs):
        columns[int(t)].append(j)
    local,scene = defaultdict(dict),{}
    decision = np.zeros((len(READOUTS),len(held)),bool)
    masks = {m:held.copy() for m in READOUTS}
    for t,pos in sorted(columns.items()):
        if t in history:
            for q,tr,p,whole in history[t]:
                if whole:
                    assert q not in scene
                    scene[q] = p
                else:
                    local[q][tr] = p
            for q in range(len(held)):
                a,b = max(local[q].values(),default=.5),scene.get(q,.5)
                influence = np.clip(logodds(b),-2.,2.)
                decision[:,q] = (a>.5,logodds(a)+influence>0.,
                                logodds(a)+(influence if b>=.9 or b<=.1 else 0.)>0.)
        for m,mask in zip(READOUTS,decision,strict=True):
            masks[m][:,pos] &= mask[:,None]
    return masks


def contract():
    from types import SimpleNamespace
    from unittest.mock import patch

    mind = object.__new__(ProtectedGaze)
    mind.last_frame = 4
    mind.visible_since = {11:2,12:3}
    mind.policy = RSI
    mind.feedback = ProperMixture()
    mind.local = [{11:(2,.99)},{12:(3,.40)}]
    mind.seen_query = {0,1}
    mind.scene = {}
    mind.repeats,mind.routes_log = [],[]
    mind.signals = defaultdict(list)
    mind.options = Counter()
    mind.streams = [SimpleNamespace(variance=lambda *_: np.array([.01]))]
    chosen = np.array([0]),np.array([0])
    args = (4,np.array([11,12]),None,None,None,np.array([[.99,.9],[.55,.5]]),
            [None],[1.],1,None,None)
    with patch.object(ReallocatedGaze,'choose',return_value=chosen):
        q,k = mind.choose(*args)
        assert q.tolist()==[1] and k.tolist()==[0] and mind.route['donor']['previous_frame']==2
        mind.visible_since[11] = 3
        q,k = mind.choose(*args)
        assert q.tolist()==[0] and mind.route is None
    assert scene_value(.5)==.25 and scene_value(.9)==0
    assert donor_cost(.9,.75,.5,1)<donor_cost(.9,.3,.5,1)
    obs = np.array([[1,8],[2,8],[3,8]])
    h = np.ones((2,3),bool)
    a = {1:[(0,8,.4,False),(1,8,.6,False)],2:[(0,8,.75,True),(1,8,.04,True)]}
    z = gating(h,obs,a)
    assert z['GUARD_ODDS'].tolist()==[[False]*3,[True,False,False]]
    assert z['ALL_ODDS'].tolist()==[[False,True,True],[True,False,False]]
    assert z['LOCAL_ONLY'].tolist()==[[False]*3,[True]*3]
    past = gating(h[:,:1],obs[:1],{1:a[1]})
    assert all(np.array_equal(b[:,:1],past[m]) for m,b in z.items())


class ProtectedTeacher(Teacher):
    def scene_flags(self,requests):
        route = self.agent.route
        if route:
            assert route['frame']==requests[0]['frame_id']
            k = route['slot']
            assert requests[k]['query_id']==self.ids[route['scene_query']]
            return [i==k for i in range(len(requests))]
        return [False]*len(requests)


def run_case(case,folder,md,obs,mode,*,teacher=None,journal=None,cutoff=None):
    minds = []
    def build(*args):
        mind = ProtectedGaze(*args,reader=Reader(case),dest=folder,
                             video=case['evaluated_video'],policy=mode)
        minds.append(mind)
        if teacher is not None:
            teacher.agent = mind
            teacher.ids = [e['expression_id'] for e in md['episodes']]
        return mind
    s,actions,stats = stream(case,teacher,folder,journal=journal,ranker_class=build,cutoff=cutoff,
                               feature_root=INPUT/'student'/case['pair'],external_budget=False)
    mind, = minds
    held = outputs(case,s>0,mind,md,limit=cutoff)['HOLD']
    use = obs if cutoff is None else obs[obs[:,0]<=cutoff]
    masks = gating(held,use,mind.signals)
    if mode==LOCAL:
        masks = {LOCAL:masks['LOCAL_ONLY']}
    assert sum(len(z) for z in mind.calls.values())==sum(not f for a in mind.signals.values() for *_,f in a)
    assert len(mind.routes_log)==len(mind.scene)
    return masks,actions,stats,mind


def reproduce():
    guard = generation_guard()
    contract()
    selected = [a for a in cohort('full') if a['pair'] in DIRECTIONS and a['evaluated_video']=='dancetrack0004']
    assert len(selected)==2
    parent = read(PREVIOUS/'before_GT.json')
    for c in selected:
        d,v = c['pair'],c['evaluated_video']
        md,obs = source(c)
        path = PREVIOUS/LOCAL/d/v
        assert file_sha(path/'sealed.json')==parent['units'][str(path)]
        ref = read(path/'sealed.json')
        assert file_sha(path/'actions.json')==ref['files']['actions.json']
        acts = read(path/'actions.json')
        student_features(c)
        p = OUT/'contract'/d
        p.mkdir(parents=True,exist_ok=True)
        z,_,r,agent = run_case(c,p,md,obs,LOCAL,journal=acts)
        prior = next(t for t in ref['tasks'] if t['method']==LOCAL)
        assert not agent.routes_log and r['actual_calls']==len(acts)
        np.testing.assert_array_equal(z[LOCAL],mask_from_seal(Path(prior['folder']),md))
    assert not guard
    atomic_json(OUT/'cpu_contract.json',dict(gt=0,real_equal=2,upstream_seal=file_sha(PREVIOUS/'before_GT.json')))
    print('CPU contract passed; 2 historical fresh LOCAL streams exact',flush=True)


def unit(case,mode,teacher,md,obs):
    d,v = case['pair'],case['evaluated_video']
    guard = generation_guard()
    out = OUT/mode/d/v
    final = out/'sealed.json'
    if final.is_file():
        saved = read(final)
        assert not saved['gt'] and all(file_sha(out/f)==h for f,h in saved['files'].items())
        return str(out),file_sha(final)
    out.mkdir(parents=True,exist_ok=True)
    live = out/'live.json'
    if not live.is_file():
        teacher.start(mode)
        start = perf_counter()
        masks,actions,stats,agent = run_case(case,out,md,obs,mode,teacher=teacher)
        wall = perf_counter()-start
        assert len(actions)==stats['actual_calls']==teacher.usage['calls']
        assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in actions)
        assert [x for b in teacher.batches for x in b['keys']]==[r['key'] for r in actions]
        assert [x for b in teacher.batches for x in b['scene']]==[s for b in agent.signals.values() for *_,s in b]
        pairs = {'actions.json':actions,'batches.json':teacher.batches,'choices.json':agent.routes_log,
                 'repeat_predictions.json':agent.repeats}
        for n,z in pairs.items():
            atomic_json(out/n,z)
        atomic_json(live,dict(cost=teacher.usage,wall=wall,timing=stats,options=agent.options,
                              files={n:file_sha(out/n) for n in pairs}))
    else:
        saved = read(live)
        assert all(file_sha(out/n)==h for n,h in saved['files'].items())
        actions = read(out/'actions.json')
        masks,_,_,agent = run_case(case,out,md,obs,mode,journal=actions)
        assert agent.routes_log==read(out/'choices.json') and agent.repeats==read(out/'repeat_predictions.json')
    cut = int((obs[0,0]+obs[-1,0])//2)
    sub,_,_,prefix = run_case(case,out,md,obs,mode,journal=actions,cutoff=cut)
    assert prefix.routes_log==[r for r in agent.routes_log if r['frame']<=cut]
    assert prefix.repeats==[r for r in agent.repeats if r['frame']<=cut]
    assert dict(prefix.signals)=={t:a for t,a in agent.signals.items() if t<=cut}
    tasks = []
    for method,mask in masks.items():
        np.testing.assert_array_equal(mask[:,obs[:,0]<=cut],sub[method])
        if mode!=LOCAL and not agent.routes_log:
            np.testing.assert_array_equal(mask,masks['LOCAL_ONLY'])
        tasks.append(seal_prediction(case,mode,method,mask,out,md,guard))
    saved = read(live)
    assert not guard
    atomic_json(final,dict(gt=0,tasks=tasks,wall=saved['wall'],cost=saved['cost'],
              files=saved['files']|{'live.json':file_sha(live)},cutoff=cut,options=saved['options']))
    print(d,v,mode,len(actions),len(agent.routes_log),round(saved['wall'],2),flush=True)
    return str(out),file_sha(final)


def worker(slot):
    configure_worker()
    guard = generation_guard()
    spec = read(OUT/'gpu_plan.json')
    teacher = ProtectedTeacher(OUT/f'worker{slot}.sqlite')
    units = {}
    start = perf_counter()
    for i,c in spec['shards'][slot]:
        md,obs = source(c)
        student_features(c)
        for j in range(len(ARMS)):
            mode = ARMS[(i+j)%len(ARMS)]
            folder,h = unit(c,mode,teacher,md,obs)
            units[folder] = h
    proof = teacher.client.backend.seal_frozen() if teacher.client else None
    if proof:
        assert proof['frozen_parameters_unchanged']
        teacher.client.close()
    assert not guard
    atomic_json(OUT/f'worker{slot}.json',dict(gt=0,units=units,frozen=proof,wall=perf_counter()-start))


def launch():
    guard = generation_guard()
    assert read(OUT/'cpu_contract.json')['real_equal']==2
    cases = [c for c in cohort('full') if c['pair'] in DIRECTIONS]
    assert len(cases)==50
    path = OUT/'gpu_plan.json'
    if not path.exists():
        cards,snap = admit()
        assert cards
        shards = [[] for _ in cards]
        loads = [0]*len(cards)
        for i,c in sorted(enumerate(cases),key=lambda a:-a[1]['logical_budget']):
            assigned = int(np.argmin(loads))
            loads[assigned] += c['logical_budget']
            shards[assigned].append((i,c))
        atomic_json(path,dict(gpus=cards,admission=snap,limit=.16,shards=shards,gt=0))
    plan = read(path)
    wait = [(i,g) for i,g in enumerate(plan['gpus']) if not (OUT/f'worker{i}.json').exists()]
    available,_ = admit()
    assert all(g in available for _,g in wait), 'A800 memory admission changed'
    start = perf_counter()
    def spawn(item):
        i,g = item
        with (OUT/f'worker{i}.log').open('a') as fd:
            subprocess.run([sys.executable,'-m','scripts.a800_face_dance_protected_scene','worker','--slot',str(i)],
                  env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=fd,stderr=subprocess.STDOUT,check=True)
    if wait:
        with ThreadPoolExecutor(len(wait)) as pool:
            list(pool.map(spawn,wait))
    elapsed = perf_counter()-start
    workers = [read(OUT/f'worker{i}.json') for i in range(len(plan['gpus']))]
    folders = {p:h for w in workers for p,h in w['units'].items()}
    assert not guard and len(folders)==150 and all(not w['gt'] for w in workers)
    parent = read(PREVIOUS/'before_GT.json')
    hist = defaultdict(dict)
    costs = Counter()
    auditions = Counter()
    tasks = []
    for name,h in folders.items():
        p = Path(name)
        assert file_sha(p/'sealed.json')==h
        r = read(p/'sealed.json')
        assert not r['gt'] and all(file_sha(p/n)==v for n,v in r['files'].items())
        mode,d,v = p.parts[-3:]
        batches = read(p/'batches.json')
        hist[d,v][mode] = [(a['frame'],a['visual']) for a in batches]
        tasks.extend(r['tasks'])
        costs[d,mode]+=r['cost']['calls']
        auditions[d,mode]+=r['cost'].get('scene',0)
    assert len(hist)==50 and len(tasks)==350 and len(costs)==6
    for (d,v),values in hist.items():
        old = PREVIOUS/LOCAL/d/v
        assert file_sha(old/'sealed.json')==parent['units'][str(old)]
        pin = read(old/'sealed.json')
        assert file_sha(old/'batches.json')==pin['files']['batches.json']
        old_clock = [(a['frame'],a['visual']) for a in read(old/'batches.json')]
        assert set(values)==set(ARMS) and all(a==old_clock for a in values.values())
    assert all(n==883 for n in costs.values())
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=folders,tasks=tasks,calls=sum(costs.values()),
      audit=[[d,arm,n] for (d,arm),n in sorted(auditions.items())],gpus=plan['gpus'],provision=file_sha(path),
      elapsed_this_launch=elapsed,worker_seconds=[x['wall'] for x in workers],proofs=[x['frozen'] for x in workers]))
    print('sealed',len(tasks),'official predictions',sum(costs.values()),dict(auditions),flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','reproduce','worker','launch','evaluate'))
    p.add_argument('--slot',type=int)
    a = p.parse_args()
    if a.phase=='worker':
        worker(a.slot)
    elif a.phase=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[a.phase]()
