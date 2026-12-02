"""Causal replacement of question and identity under the immutable F25 clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, time_ns

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, classify_semantic_cortical_route
from scripts import a800_face_kitti_nomination_only as fixed
from scripts import a800_face_causal_pareto_counts as swap
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_count_witness import pre_visual
from scripts.a800_face_kitti_nomination_slices import complete_statistics
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_route1_fair_report import independent_cost
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_kitti_joint_clock_20261202'
MODULE = 'scripts.a800_face_kitti_joint_clock'
primary, cold, gaze = fixed.primary, fixed.cold, fixed.gaze
read, write, sha = fixed.read, fixed.write, fixed.sha
OUT = primary.OUT.with_name(NAME)
REPORT = primary.PUBLIC / NAME
ARMS = ('STATIC', 'FEEDBACK')
COMPARISONS = (('STATIC','P'),('FEEDBACK','P'),('FEEDBACK','STATIC'))


def discovery_pool(valid, membership, asked):
    unseen = valid & ~membership & ~asked
    return unseen if unseen.any() else valid


def discovery_priority(source, after_evidence):
    n = source.shape[1]
    rank_source = (rankdata(source, axis=1) - .5)/n
    rank_updated = (rankdata(after_evidence, axis=1) - .5)/n
    return np.sqrt(rank_source*rank_updated)


def observed_motion(video, obs):
    from scripts import a800_face_kitti_motion_witness as witness

    manifest=witness.OUT/'before_GT.json'
    master=read(manifest)
    name,h=master['motion'][video]
    p=Path(name)
    assert not master['GT_open_attempts'] and sha(p)==h
    row=read(p)
    source=p.with_name('evidence.npz')
    assert not row['GT_open_attempts'] and sha(source)==row['sha256']
    with np.load(source) as data:
        np.testing.assert_array_equal(data['obs'],obs)
        score=np.where(data['confirmed'][1],data['signal'][2],np.nan)
    indexed={int(f):{int(obs[i,1]):float(score[i]) for i in ix if np.isfinite(score[i])}
             for f,ix in gaze.by_frame(obs).items()}
    return indexed,dict(path=str(source),sha256=row['sha256'],receipt=h)


def motion_candidate(geometry, tracks, valid, selected, seen, static):
    if selected[static]:
        return static
    scores=np.array([geometry.get(int(t),-np.inf) for t in tracks])
    eligible=valid & ~selected & ~seen & np.isfinite(scores)
    allowed=np.flatnonzero(eligible)
    return int(allowed[np.argmax(scores[allowed])]) if len(allowed) else static


class RiskTable:
    def __init__(self, groups):
        self.groups = np.asarray(groups)
        self.samples = defaultdict(lambda: np.zeros((2, 5), dtype=np.int32))
        self.targets = defaultdict(lambda: np.zeros((2, 5)))

    def predictions(self, base, prior):
        value = prior.copy()
        bins = np.minimum(4, (5*prior).astype(int))
        for name in set(self.groups):
            if name not in self.samples:
                continue
            rows = self.groups == name
            ids = (base[rows].astype(int), bins[rows])
            value[rows] = (8*prior[rows] + self.targets[name][ids])/(8+self.samples[name][ids])
        return value

    def update(self, q, seen_member, prior, answer):
        group = self.groups[q]
        x = int(seen_member), min(4, int(5*prior))
        self.samples[group][x] += 1
        self.targets[group][x] += 1-answer if seen_member else answer


class JointClock(primary.BudgetGaze):
    def __init__(self, *args, clock, routes, groups, types, category, arm, motion=None, views=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock, self.teacher_routes, self.types = clock, np.array(routes), types
        self.category, self.arm = np.array(category), arm
        self.estimate = RiskTable(groups)
        self.groups = groups
        self.views = views
        self.motion = motion
        self.motion_replacements = []
        self.allocation_audit = Counter()
        self.quota = np.zeros(self.nq, dtype=int)
        self.by_age = {}
        self.last_frame = None
        self.chosen = []

    def step(self, frame, tracks, boxes, features, valid, margin, ask):
        previous = self.by_age if self.last_frame == frame-1 else {}
        self.by_age = {int(t): previous.get(t, 0)+1 for t in tracks}
        self.last_frame = frame
        return super().step(frame, tracks, boxes, features, valid, margin, ask)

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        wanted = self.clock.get(frame, ())
        if not wanted:
            return np.empty(0,int), np.empty(0,int)
        assert len(wanted) <= batch <= 4
        original_q, original_k = super().choose(frame, tracks, margin, logits, probs,
                                                prediction, crosses, mix, batch, available, descriptors)
        base, _ = pre_visual(self, margin, prediction)
        source = expit(margin.astype(float))
        raw = np.where(base, 1-source, source)
        calibrated = self.estimate.predictions(base, raw)
        risk = calibrated if self.arm == 'FEEDBACK' else raw
        age = np.array([self.by_age[t] for t in tracks])
        support = np.sqrt(np.minimum(age,20))
        same_type = (self.category[:, None] == 0) | (self.category[:, None] == self.types[frame])
        score = risk*support[None,:]/np.sqrt(1+self.quota[:,None])
        discovery = self.arm == 'DISCOVERY'
        if discovery or self.motion is not None:
            seen = np.zeros_like(base)
        if discovery:
            rank = discovery_priority(source, prediction)
            discovery_score = rank*support[None,:]/np.sqrt(1+self.quota[:,None])
        for (q,tr), records in self.calls.items():
            if tr not in self.edge_ids:
                continue
            j = self.edge_ids[tr]
            when, yes = records[-1]
            if (discovery or self.motion is not None) and frame-when < self.by_age[tr]:
                seen[q,j] = True
            if frame-when<20 and (yes>.5)==base[q,j]:
                score[q,j] *= .25
        qnew, knew = [], []
        available_cells = np.ones_like(base,dtype=bool)
        self.chosen = []
        for slot, (route, old_q, old_id) in enumerate(wanted):
            valid = available_cells & (self.teacher_routes[:,None] == route)
            preferred = valid & same_type
            if preferred.any():
                valid = preferred
            audit = (self.count+slot)%4==0
            explore = discovery and not audit
            pool = discovery_pool(valid, base, seen) if explore else valid
            cells = np.flatnonzero(pool)
            assert len(cells)
            if audit:
                seed = int(sha256(f'{self.video}/{frame}/{slot}/0'.encode()).hexdigest()[:8],16)
                i = int(cells[np.random.RandomState(seed).randint(len(cells))])
            else:
                priority = discovery_score if explore and pool is not valid else score
                i = int(cells[np.argmax(priority.ravel()[cells])])
            q, j = divmod(i,len(tracks))
            if self.motion is not None and not audit and self.groups[q]=='moving':
                chosen=motion_candidate(self.motion.get(frame,{}),tracks,valid[q],base[q],seen[q],j)
                if chosen!=j:
                    self.motion_replacements.append([frame,q,int(tracks[j]),int(tracks[chosen])])
                j=chosen
            qnew.append(q)
            knew.append(j)
            available_cells[q,j]=False
            score[q] *= np.sqrt((1+self.quota[q])/(2+self.quota[q]))
            if discovery:
                discovery_score[q] *= np.sqrt((1+self.quota[q])/(2+self.quota[q]))
                self.allocation_audit.update(first_on_run=int(not seen[q,j]),
                                             first_rescue=int(not seen[q,j] and not base[q,j]),
                                             targeted=int(explore and pool is not valid))
            self.quota[q] += 1
            self.allocation_audit['query_changed'] += q!=old_q
            self.allocation_audit['track_changed'] += int(tracks[j])!=old_id
            self.chosen.append((q,j,audit,bool(base[q,j]),float(raw[q,j]),float(calibrated[q,j])))
        return self.finish_selection(frame, tracks, original_q, original_k, qnew, knew)

    def finish_selection(self, frame, tracks, original_q, original_k, qnew, knew):
        changed = {i for i,(q,k) in enumerate(zip(original_q,original_k))
                   if i>=len(qnew) or (q,k)!=(qnew[i],knew[i])}
        self.tested = [r for r in self.tested if not changed.intersection(r[1:3])]
        paid = set(zip(qnew,knew))
        self.selected_pairs = [(q,a,b) for q,a,b in self.selected_pairs if (q,a) in paid and (q,b) in paid]
        self.pending = []
        for q,j in zip(qnew,knew):
            tr = int(tracks[j])
            old = self.parents.prev.get(tr)
            self.pending.append(dict(frame=int(frame),q=q,track=tr,proposed=bool(old[q]) if old is not None else False,
                                     fresh=(q,tr) not in self.parents.checked,
                                     parent_mean=float(self.parents.num[q]/self.parents.den[q])))
        return np.asarray(qnew),np.asarray(knew)

    def local_evidence(self,frame,tracks,q,k,y):
        for (r,j,audit,member,before,after),i,p,a in zip(self.chosen,q,k,y,strict=True):
            assert r==i and j==p
            if not audit:
                continue
            contradiction = 1-a if member else a
            self.allocation_audit.update(audits=1, source_sq=float((before-contradiction)**2),
                              feedback_sq=float((after-contradiction)**2), contradiction=float(contradiction))
            self.estimate.update(r,member,before,a)
        return super().local_evidence(frame,tracks,q,k,y)


def contract():
    book = RiskTable(['moving','still'])
    current = np.array([[True,False],[True,False]])
    raw = np.full((2,2),.22)
    np.testing.assert_array_equal(book.predictions(current,raw),raw)
    for _ in range(4):
        book.update(0,True,.22,0.)
    a=book.predictions(current,raw)
    np.testing.assert_allclose(a[0,0],(8*.22+4)/12)
    np.testing.assert_array_equal(a[[0,1,1],[1,0,1]],raw[[0,1,1],[1,0,1]])
    print('PASS isolated semantic/sign feedback and fixed initial odds',flush=True)


def input_for(row):
    u = row['unit']
    c = u['case']
    d,v = c['pair'],c['evaluated_video']
    ref = Path(row['reference'])/'sealed.json'
    assert sha(ref)==row['reference_sha256']
    base = read(ref)
    book = Path(base['book'])
    assert sha(book)==base['answers_sha']
    prior = read(book)
    query_file=Path(c['temporal_queries'])
    assert sha(query_file)==c['temporal_queries_sha256']
    queries=read(query_file)['queries']
    ids={r['query_id']:i for i,r in enumerate(queries)}
    routes=[classify_semantic_cortical_route(r['query_text'],r['view'])[0] for r in queries]
    clock=defaultdict(list)
    for a in prior:
        i=ids[a['query_id']]
        assert a['query_text']==queries[i]['query_text'] and a['view']==queries[i]['view']
        clock[a['frame_id']].append((routes[i],i,a['track_id']))
    md=gaze.subset_metadata('KITTI-V2',v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    typ,_=typed_candidates(bank)
    types={f:typ[ix] for f,ix in gaze.by_frame(obs).items()}
    setup=dict(clock=clock,routes=routes,views=np.array([q['view'] for q in queries]),
               groups=[query_group(q['query_text'])[0] for q in queries],
               types=types,category=[intent(q['query_text'])[0] for q in queries])
    return base,book,prior,md,obs,setup


def replay(row, dest, setup, *, teacher=None, journal=None, cutoff=None, arm, ranker=JointClock):
    case=row['unit']['case']
    learner=[]
    output={}
    def factory(*args):
        a=ranker(*args,**setup,arm=arm,reader=gaze.Reader(case),dest=dest,tag='F25',mode='KEEP',
                     video=case['evaluated_video'],record_order=True)
        learner.append(a)
        return a
    _, paid, stats=gaze.stream(case,teacher,dest,cutoff=cutoff,journal=journal,ranker_class=factory,
                              feature_root=gaze.INPUT/'student'/case['pair'],external_budget=False,extra_readouts=output)
    md=gaze.subset_metadata('KITTI-V2',case['evaluated_video'])
    pred=primary.masks(case,md,paid if journal is None else journal,output,learner[0],cutoff)
    a=learner[0]
    audit=dict(a.allocation_audit)
    if a.motion is not None:
        audit['motion_replacements']=a.motion_replacements
    if hasattr(a, 'address_trace'):
        audit['address_trace']=a.address_trace
    return pred,output.get('DEPLOY_ORDER'),paid,stats,audit


def plans():
    guard=gaze.generation_guard()
    out=[]
    for row in fixed.registration():
        base,book,actions,md,obs,setup=input_for(row)
        assert not base['GT_open_attempts']
        available=Counter()
        for f,rows in setup['clock'].items():
            assert 1<=len(rows)<=4
            route=Counter(x[0] for x in rows)
            capacity=Counter(setup['routes'])
            assert all(capacity[k]*len(setup['types'][f])>=n for k,n in route.items())
            available.update(route)
        assert sum(available.values())==len(actions)==row['calls']
        out.append(dict(row, route_counts=available, book_sha=sha(book)))
    assert not guard
    print('PASS eight sealed original clocks, routes and slot capacity',flush=True)
    return out


def one(row,arm,*,root=OUT,ranker=JointClock):
    guard=gaze.generation_guard()
    u=row['unit']
    case=u['case']
    d,v=case['pair'],case['evaluated_video']
    dest=root/'units'/d/v/arm
    marker=dest/'sealed.json'
    if marker.exists():
        saved=read(marker)
        assert not saved['GT_open_attempts'] and saved['parent']==row['reference_sha256']
        assert sha(dest/'actions.json')==saved['actions']
        gaze.verify_predictions(Path(saved['tasks'][0]['folder']))
        return str(dest),sha(marker)
    if dest.exists():
        dest.rename(dest.with_name(arm+'_incomplete_'+str(time_ns())))
    dest.mkdir(parents=True)
    base,book,original,md,obs,setup=input_for(row)
    motion_receipt=None
    if arm=='MOTION_NOMINATION':
        setup['motion'],motion_receipt=observed_motion(v,obs)
    calls=row['calls']
    teacher=gaze.MeteredTeacher(dest/'teacher.sqlite')
    teacher.start()
    start=perf_counter()
    pred,order,paid,stats,audit=replay(row,dest,setup,teacher=teacher,arm=arm,ranker=ranker)
    runtime=perf_counter()-start
    assert stats['actual_calls']==calls==len(paid)==teacher.usage['calls']
    addr=Counter((a['frame_id'],classify_semantic_cortical_route(a['query_text'],a['view'])[0]) for a in paid)
    baseline=Counter((f,x[0]) for f,items in setup['clock'].items() for x in items)
    assert addr==baseline
    assert [a['frame_id'] for a in paid]==[a['frame_id'] for a in original]
    t=teacher.client.close()
    assert t['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and t['backend_unmodified'] and not t['cache_hits']
    assert all(not r['cache_hit'] and max(r['causal_frames'])<=r['frame_id'] for r in paid)
    tip=(int(obs[:,0].max())+int(obs[:,0].min()))//2
    prefix,_,payed,_,prefix_audit=replay(row,dest,setup,journal=paid,cutoff=tip,arm=arm,ranker=ranker)
    assert not payed
    np.testing.assert_array_equal(pred[:,obs[:,0]<=tip],prefix)
    if 'address_trace' in audit:
        assert [r for r in audit['address_trace'] if r['frame']<=tip]==prefix_audit['address_trace']
    order=swap.operational_order(order,pred,obs)
    # Keep continuous scores for a separate CPU count-matched projection.
    np.save(dest/'order.npy',order)
    write(dest/'actions.json',paid)
    write(dest/'batches.json',teacher.batches)
    folder=dest/'predictions'
    gaze.seal_mask(folder,md,pred.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],method=arm,GT_open_attempts=len(guard))
    gaze.verify_predictions(folder)
    assert not guard
    tasks=[dict(pair=d,video=v,method=arm,folder=str(folder))]
    write(marker,dict(tasks=tasks,calls=calls,cost=dict(teacher.usage),original_cost=independent_cost(base,book),
                      teacher=t,actions=sha(dest/'actions.json'),batches=sha(dest/'batches.json'),
                      order=sha(dest/'order.npy'),parent=row['reference_sha256'],original=base['task'],
                      GT_open_attempts=0,seconds=runtime,audit=audit,stats=stats,motion_receipt=motion_receipt))
    print(d,v,arm,calls,teacher.usage['tokens'],round(runtime,2),flush=True)
    return str(dest),sha(marker)


def launch():
    guard=gaze.generation_guard()
    rows=plans()
    snap=cold.snapshot()
    devices=sorted((r for r in snap.values() if cold.admitted(r)),
                   key=lambda r:(len(r['jobs']),int(r['utilization.gpu']),-int(r['memory.free']),int(r['index'])))
    cards=[r['index'] for r in devices]
    assert cards
    work=[(row,arm) for row in rows for arm in ARMS]
    groups=[[] for _ in cards]
    cost=[0 for _ in cards]
    for row,arm in sorted(work,key=lambda w:-w[0]['calls']):
        i=int(np.argmin(cost));groups[i].append((row,arm));cost[i]+=row['calls']
    OUT.mkdir(exist_ok=True,parents=True)
    plan=OUT/'admission.json'
    write(plan,dict(cards=cards,buckets=groups,snapshot=snap,GT_open_attempts=0))
    def start(i):
        gpu=cards[i]
        assert cold.admitted(cold.snapshot()[gpu])
        with (OUT/f'worker_{gpu}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',str(i)],check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(start,[i for i,g in enumerate(groups) if g]))
    units={}
    tasks=[]
    for row,arm in work:
        c=row['unit']['case']
        d=OUT/'units'/c['pair']/c['evaluated_video']/arm
        s=read(d/'sealed.json')
        units[str(d)]=sha(d/'sealed.json')
        assert not s['GT_open_attempts']
        tasks.extend(s['tasks'])
    assert len(tasks)==len(work) and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,GT_open_attempts=0))


def independent_prior(row):
    guard=gaze.generation_guard()
    case=row['unit']['case']
    d,v=case['pair'],case['evaluated_video']
    root=OUT/'prior'/d/v
    root.mkdir(parents=True,exist_ok=True)
    receipt=root/'sealed.json'
    if receipt.exists():
        saved=read(receipt)
        assert saved['input']==row['reference_sha256'] and sha(root/'order.npy')==saved['order']
        assert not saved['GT_open_attempts'] and not guard
        return str(root),sha(receipt)
    swap.OUT=OUT/'replay_prior'
    md,obs,order,output,task,calls=swap.reference_order(row['unit'],'F25',row['reference_sha256'],independent=True)
    assert row['calls']==calls and not guard
    np.save(root/'order.npy',order)
    write(receipt,dict(task=dict(task,method='P'),input=row['reference_sha256'],order=sha(root/'order.npy'),
                       GT_open_attempts=0))
    return str(root),sha(receipt)


def priors():
    guard=gaze.generation_guard()
    with ProcessPoolExecutor(8) as pool:
        receipts=dict(pool.map(independent_prior,fixed.registration()))
    assert len(receipts)==8 and not guard
    write(OUT/'priors.json',dict(units=receipts,GT_open_attempts=0))


def project_unit(job, *, live_root=None, prior_root=None):
    row, live, old=job
    guard=gaze.generation_guard()
    case=row['unit']['case']
    d,v=case['pair'],case['evaluated_video']
    root=OUT/'projections'/d/v
    root.mkdir(parents=True,exist_ok=True)
    marker=root/'sealed.json'
    if marker.exists():
        saved=read(marker)
        assert saved['sources']==live and saved['parent']==old
        assert not saved['GT_open_attempts'] and not guard
        for task in saved['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        return str(root),sha(marker)
    meta=gaze.subset_metadata('KITTI-V2',v)
    obs=np.asarray(meta['videos'][v]['observations'])
    children={a:(live_root or {}).get(a,OUT)/'units'/d/v/a for a in ARMS}
    parent=(prior_root or OUT)/'prior'/d/v
    methods={'P':(parent,old),**{a:(children[a],live[a]) for a in ARMS}}
    orders={}
    outputs={}
    for key,(folder,pin) in methods.items():
        seal=folder/'sealed.json'
        assert sha(seal)==pin
        data=read(seal)
        assert not data['GT_open_attempts']
        order=folder/'order.npy'
        assert sha(order)==data['order']
        target=Path((data['task'] if key=='P' else data['tasks'][0])['folder'])
        orders[key]=np.load(order,mmap_mode='r')
        outputs[key]=gaze.mask_from_seal(target,meta)
        np.testing.assert_array_equal(project_framewise(orders[key],outputs[key],obs),outputs[key])
    tasks=[]
    for s,t in COMPARISONS:
        for a,b in ((s,t),(t,s)):
            label=f'{a}_at_{b}'
            out=project_framewise(orders[a],outputs[b],obs)
            for ix in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(out[:,ix].sum(1),outputs[b][:,ix].sum(1))
            dest=root/label
            gaze.seal_mask(dest,meta,out.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                           method=label,GT_open_attempts=len(guard))
            gaze.verify_predictions(dest)
            tasks.append(dict(pair=d,video=v,method=label,folder=str(dest)))
    assert not guard
    write(marker,dict(tasks=tasks,sources=live,parent=old,GT_open_attempts=0))
    return str(root),sha(marker)


def project():
    guard=gaze.generation_guard()
    base=OUT/'priors.json'
    latest=OUT/'before_GT.json'
    parent,live=read(base),read(latest)
    assert not parent['GT_open_attempts'] and not live['GT_open_attempts']
    jobs=[]
    for row in fixed.registration():
        case=row['unit']['case']
        d,v=case['pair'],case['evaluated_video']
        pins={a:live['units'][str(OUT/'units'/d/v/a)] for a in ARMS}
        jobs.append((row,pins,parent['units'][str(OUT/'prior'/d/v)]))
    with ProcessPoolExecutor(8) as pool:
        projected=dict(pool.map(project_unit,jobs))
    tasks=[t for p,h in projected.items() for t in read(Path(p)/'sealed.json')['tasks']]
    assert not guard and len(tasks)==48
    write(OUT/'complete_before_GT.json',dict(units={**live['units'],**projected},tasks=[*live['tasks'],*tasks],
                                            live=sha(latest),prior=sha(base),GT_open_attempts=0))


def address_diagnostic(video, parent, books):
    from scripts.a800_face_observable_clock import blocks, truth_gains
    from scripts.a800_face_proxy_risk import truth

    meta=gaze.subset_metadata('KITTI-V2',video)
    ids={r['expression_id']:i for i,r in enumerate(meta['episodes'])}
    obs=np.asarray(meta['videos'][video]['observations'])
    by_address={tuple(x):i for i,x in enumerate(obs)}
    runs,groups,_=blocks(obs)
    old=gaze.mask_from_seal(Path(parent['folder']),meta)
    y=truth(meta,'KITTI-V2',video)
    _, gain, _=truth_gains(old,y,runs)
    report={}
    for method,book in books.items():
        counter=Counter()
        best={}
        for a in book:
            q=ids[a['query_id']]
            j=by_address[a['frame_id'],a['track_id']]
            actual=a['probability']>.5
            target=bool(y[q,j])
            membership=bool(old[q,j])
            counter.update(calls=1,target_seen=int(target),old_missed=int(target and not membership),
                           old_false_positive=int(membership and not target),
                           true_yes=int(actual and target),false_yes=int(actual and not target),
                           true_no=int(not actual and not target),false_no=int(not actual and target),
                           brier=(a['probability']-target)**2)
            k=(q,int(groups[j]))
            first = k not in best
            counter.update(first_ask=int(first), repeat_ask=int(not first),
                           first_missed=int(first and target and not membership),
                           repeat_missed=int(not first and target and not membership))
            best[k]=max(best.get(k,0),int(gain[q,j]))
        report[method]=dict(counter, distinct_query_runs=len(best), oracle_net_rows=sum(best.values()))
    return report


def evaluate():
    start=perf_counter()
    final=OUT/'complete_before_GT.json'
    seal=read(final)
    assert not seal['GT_open_attempts'] and seal['live']==sha(OUT/'before_GT.json')
    official=gaze.official_part(final,OUT/'official.json')['official']
    costs=defaultdict(lambda: defaultdict(Counter))
    address_books=defaultdict(dict)
    evidence={}
    parents={}
    full=read(OUT/'before_GT.json')
    for key,pin in sorted(full['units'].items()):
        d=Path(key)
        src=d/'sealed.json'
        assert sha(src)==pin
        s=read(src)
        assert sha(d/'actions.json')==s['actions'] and sha(d/'batches.json')==s['batches']
        assert not s['GT_open_attempts'] and s['teacher']['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
        pair,video,arm=d.parts[-3:]
        parents[pair,video]=dict(s['original'],method='P')
        costs[pair][arm].update(s['cost'])
        costs[pair][arm].update(s['audit'])
        costs[pair][arm]['seconds']+=s['seconds']
        costs[pair]['P'].update(s['original_cost'] if arm==ARMS[0] else {})
        evidence[f'{pair}/{video}/{arm}']=dict(calls=s['calls'],tokens=s['cost']['tokens'],
              source_tokens=s['original_cost']['tokens'],seconds=s['seconds'],
              sha256=pin,fit=s['stats']['adapt_and_emit_sec'],audit=s['audit'])
        address_books[pair,video][arm]=read(d/'actions.json')
    for row in fixed.registration():
        base,book,original,md,obs,setup=input_for(row)
        case=row['unit']['case']
        address_books[case['pair'],case['evaluated_video']]['P']=original
    address_reports={f'{d}/{v}':address_diagnostic(v,parents[d,v],books)
                     for (d,v),books in sorted(address_books.items())}
    address_sum=defaultdict(lambda: defaultdict(Counter))
    for key,items in address_reports.items():
        pair=key.split('/')[0]
        for arm,measure in items.items():
            address_sum[pair][arm].update(measure)
    tasks=[*parents.values(),*seal['tasks']]
    slices, pins=complete_statistics(tasks)
    groups=defaultdict(lambda: defaultdict(list))
    for t in tasks:
        groups[t['pair']][t['method']].append(t)
    values={}
    gate={}
    rows=[]
    diagnostic=[]
    for d,arms in sorted(groups.items()):
        metrics={}
        values[d]=metrics
        for a,job in arms.items():
            x,_,error=result(job)
            assert len(job)==4 and error<=1e-9
            assert abs(x['HOTA']-slices[d,'ALL'][a]['HOTA'])<=1e-9
            x.update({k:slices[d,k][a] for k in ('car','pedestrian','moving','still','side') if (d,k) in slices})
            metrics[a]=x
        for a in ('P',*ARMS):
            x=metrics[a]
            c=costs[d][a]
            rows.append([d,a,x['HOTA'],x['HOTA']-metrics['P']['HOTA'],x['DetA'],x['AssA'],x['IDF1'],x['rows'],
                         *[x[k]['HOTA'] for k in ('moving','still','side')],int(c['calls']),int(c['tokens'])])
        for a,b in COMPARISONS:
            y=lambda m:metrics[m]['HOTA']
            diagnostic.append([d,a,b,y(a)-y(b),y(a+'_at_'+b)-y(b),y(a)-y(b+'_at_'+a)])
        strictly_equal=all(x['tokens']==x['source_tokens'] for a,x in evidence.items() if a.startswith(d+'/'))
        f,p,s=(metrics[k]['HOTA'] for k in ('FEEDBACK','P','STATIC'))
        gate[d]=dict(per_video_token_match=strictly_equal,native=f>max(p,s),
                     bidirectional=metrics['FEEDBACK_at_P']['HOTA']>p and f>metrics['P_at_FEEDBACK']['HOTA'])
    doc='# KITTI 等时钟同时选句和选轨迹\n\n'
    doc+=table(['方向','方法','HOTA','差','DetA','AssA','IDF1','行数','运动','静止','方位','问答','视觉 token'],rows)
    doc+='\n\n'+table(['方向','新方法','对照','原生差','固定对照人数改排序','固定主方法人数改排序'],diagnostic)
    doc+='\n\n'+table(['方向','方法','独立抽查','冻结预报 Brier','反馈预报 Brier','同来源重放之外实际前向秒','选址和跟踪实跑秒'],
                         [[d,a,int(c['audits']),c['source_sq']/c['audits'],c['feedback_sq']/c['audits'],c['forward'],c['seconds']]
                          for d in sorted(values) for a in ARMS for c in (costs[d][a],)])
    doc+='\n\n'+table(['方向','方法','真 GT 地址','命中父漏选','命中父误选','教师真 Yes','教师错 Yes',
                         '当前完美答复净行容量'],
                         [[d,a,*[x[k] for k in ('target_seen','old_missed','old_false_positive','true_yes',
                                               'false_yes','oracle_net_rows')]]
                          for d in sorted(values) for a in ('P',*ARMS) for x in (address_sum[d][a],)])
    passed=all(all(outcomes.values()) for outcomes in gate.values())
    doc+=f"\n\n六方向晋级条件{'满足' if passed else '未满足'}。"
    doc+='两方向各四段，所有新答复均为真实零缓存前向。名单先封存，目标 GT 只在独立官评读取。'
    doc+='地址容量是保留父预测、对已买地址使用完美当前答复的离线诊断。它按每个句–连续段最多写入一次计算。'
    doc+='逐视频视觉预算、硬件和收据见机器记录。此处耗时以已封存的冻结学生输入为起点。\n\n'
    doc+=f'[登记]({NAME}_PROTOCOL.md) · [可复算记录]({NAME}.json)\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(metrics=values,swap=diagnostic,evidence=evidence,costs=costs,gate=gate,
            addresses=address_reports,address_sums=address_sum,
            passed=passed,official=official,official_inputs=pins,same_clock=True,GT_open_attempts=0,
            before_GT=sha(final),seconds=perf_counter()-start))
    print(rows,diagnostic,gate,flush=True)


def worker(index):
    primary.configure_worker()
    for row,arm in read(OUT/'admission.json')['buckets'][index]:
        one(row,arm)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','plans','launch','worker','priors','project','evaluate'))
    parser.add_argument('index',type=int,nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.index)
    else:
        globals()[args.phase]()
