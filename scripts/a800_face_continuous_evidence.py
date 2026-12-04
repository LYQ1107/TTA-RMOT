"""Replay the independent F25 tape with explicit pre-roster evidence probabilities."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit, logit, softmax

import a800_face_independent_rank as parent
from scripts import a800_face_kitti_motion_witness as witness
from scripts import a800_face_road_motion as road
from scripts.a800_face_generic_reassign import parse
from scripts.a800_face_team_occupancy import side_groups

OUT = Path('/dev/shm/face_continuous_evidence_20261204')
read, write, pin, verify, sha = parent.read, parent.write, parent.pin, parent.verify, parent.sha
gaze, official, main = parent.gaze, parent.official, parent.main
FPS = {'KITTI-V2': 10, 'Dance': 20, 'SportsMOT': 25}
VARIANTS = {'A_AT_P': 1, 'G_AT_P': 2, 'V_AT_P': 4, 'FIXED_AT_P': 7, 'RECURSIVE_AT_P': 8}
OPP_SLOTS = {name: 'RECURSIVE_AT_'+name for name in parent.OPPONENTS}
METHODS = ('P_NATIVE', 'P_AT_P', *VARIANTS, 'RECURSIVE_NATIVE',
           *[key for opponent, arm in OPP_SLOTS.items() for key in (opponent, opponent+'_AT_P', arm)])
BITS = np.arange(8)
MOTION_SEAL = witness.OUT/'before_GT.json'


def odds(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


class Capture(parent.BeforeCount):
    def describe(self, margin, prediction):
        anchor = self.old(prediction, margin)
        w = self.trust['REAL'].w[self.rules.group, None] * self.cues['REAL'][1]
        proposal = anchor + w * (self.expert('REAL', anchor) - anchor)
        delta = np.clip(odds(proposal) - odds(anchor), -2., 2.)
        return np.stack((odds(prediction), delta)).astype(np.float32)

    def record_before_questions(self, frame, tracks, margin, prediction):
        self.pending_input = self.describe(margin, prediction)

    def emit(self, margin, prediction):
        after = self.describe(margin, prediction)
        output = super().emit(margin, prediction)
        self.readouts.update(PRE_B=self.pending_input[0], PRE_A=self.pending_input[1],
                             POST_B=after[0], POST_A=after[1])
        return output


def replay(case, md, journal, folder, cutoff=None):
    found = []

    def make(*args):
        agent = Capture(*args, reader=gaze.Reader(case), dest=folder, tag='F25',
                        mode='FEEDBACK' if case['target']=='SportsMOT' else 'KEEP',
                        video=case['evaluated_video'], record_order=False)
        found.append(agent)
        return agent

    folder.mkdir(parents=True, exist_ok=True)
    extra = {}
    _, fresh, stats = gaze.stream(case, None, folder, journal=journal, cutoff=cutoff, ranker_class=make,
                                  feature_root=gaze.INPUT/'student'/case['pair'], extra_readouts=extra,
                                  external_budget=False)
    expected = sum(cutoff is None or a['frame_id']<=cutoff for a in journal)
    assert not fresh and stats['actual_calls']==expected
    roster = main.masks(case, md, journal, extra, found[0], cutoff=cutoff)
    return (extra['PRE_B'], extra['PRE_A']), (extra['POST_B'], extra['POST_A']), roster, extra['BEFORE_COUNT']


def team_odds(points):
    group = side_groups(points)
    if not ((group < 0).any() and (group > 0).any()):
        return np.zeros(len(points), np.float32)
    left, right = points[group < 0], points[group > 0]
    c1, c2 = left.mean(), right.mean()
    variance = max(.02**2, ((left-c1)**2).sum()/len(left)/2 + ((right-c2)**2).sum()/len(right)/2)
    return np.clip(((points-c1)**2 - (points-c2)**2)/(2*variance), -2., 2.)


def geometry(c, md, obs):
    target, video = c['target'], c['evaluated_video']
    bank = md['videos'][video]
    clauses = [q['query_text'] for q in md['episodes']]
    result = np.zeros((len(clauses), len(obs)), np.float32)
    routes = [parse(s) for s in clauses]
    pins = []
    if any(x is not None and x[1]=='location' for x in routes):
        assert bank['width'] > 0
        boxes = np.asarray([row.split(',')[2:6] for row in bank['lines']], float)
        position = np.clip(odds((boxes[:, 0]+.5*boxes[:, 2])/bank['width']), -2, 2)
        for i, part in enumerate(routes):
            if part and part[1]=='location':
                result[i] = position if part[0]=='right' else -position
    if target=='KITTI-V2':
        types, _ = main.typed_candidates(bank)
        master = read(MOTION_SEAL)
        assert not master['GT_open_attempts']
        record = master['motion'][video]
        seal = verify(record)
        mf = Path(record[0]).with_name('evidence.npz')
        assert not seal['GT_open_attempts'] and sha(mf)==seal['sha256']
        pins.extend((pin(MOTION_SEAL), record, pin(mf)))
        with np.load(mf) as z:
            np.testing.assert_array_equal(z['obs'], obs)
            support = z['confirmed'][1].astype(bool)
        for i, text in enumerate(clauses):
            category, bare = main.intent(text)
            if category:
                same = types==category
                result[i] += np.where(same, 2. if bare else 0., -4.)
                mode, _ = road.query_group(text)
                if mode in ('moving', 'still'):
                    result[i, same & support] += 2 if mode=='moving' else -2
    elif target=='SportsMOT':
        marker = main.SIGNALS/video/'sealed.json'
        s = read(marker)
        assert not s['gt'] and read(main.SIGNALS/'before_GT.json')['outputs'][str(marker)]==sha(marker)
        data = marker.with_name('signals.npz')
        assert sha(data)==s['data']
        pins.extend((pin(marker), pin(data)))
        queries = {int(q):(-1 if spec[0]=='left' else 1) for q,spec in s['queries'].items()
                   if spec[2]=='SIDE_TEAM player'}
        with np.load(data) as f:
            signal = f['prefix']
        assert len(signal)==len(obs)
        if queries:
            for cols in gaze.by_frame(obs).values():
                contrast = team_odds(signal[cols])
                for q, sign in queries.items():
                    result[q, cols] += sign*contrast
    return result, pins


class History:
    def __init__(self, fps):
        self.fps = fps
        self.memory = {}
        self.last = set()
        self.last_frame = None
        self.loss = np.zeros((2, 8), dtype=float)
        self.count = np.zeros(2, dtype=int)
        self.track_loss = defaultdict(lambda: np.zeros((2, 8), dtype=float))
        self.track_count = defaultdict(lambda: np.zeros(2, dtype=int))
        self.used = set()

    def advance(self, t, tracks):
        present = set(tracks)
        if self.last_frame != t-1:
            self.memory.clear()
        else:
            live = self.last & present
            for missing in self.memory.keys()-live:
                del self.memory[missing]
        self.last, self.last_frame = present, t

    def latest(self, shape, tracks, t):
        weight = np.zeros(shape)
        prior = np.zeros(shape)
        for j, k in enumerate(tracks):
            for q, (at, p) in self.memory.get(k, {}).items():
                elapsed = (t-at)/self.fps
                if elapsed < 10:
                    weight[q, j] = 2.**(-elapsed/2)
                    prior[q, j] = p
        return weight, prior

    def probabilities(self, b, a, g, evidence, tracks, category):
        weight, direct = evidence
        logits = b[None] + ((BITS&1)!=0)[:,None,None]*a + ((BITS&2)!=0)[:,None,None]*g
        logits[4:] = logits[4:]*(1-weight) + weight*direct
        p = expit(logits)
        log_loss = np.stack([(self.loss-self.track_loss[k])/(16+self.count[:,None]-self.track_count[k][:,None])
                             for k in tracks], axis=1)
        mix = softmax(-8.*log_loss, axis=-1)
        use = np.where(category[None], mix[1].T[:,None,:], mix[0].T[:,None,:])
        return np.concatenate((p, np.sum(p*use, axis=0, keepdims=True)), axis=0)

    def update(self, t, events, index, evidence, prediction, audit):
        for q, track, y in events:
            j = index[track]
            group = int(evidence[q, j])
            loss = (prediction[:, q, j]-y)**2
            for metric, value in zip(('B','A','G','AG','V','AV','GV','FIXED','RECURSIVE'), loss, strict=True):
                audit['brier_sum_'+metric] += float(value)
            audit['answered'] += 1
            if group:
                audit['with_history'] += 1
            key = (q, track, group)
            if key not in self.used:
                self.used.add(key)
                self.loss[group] += loss[:8]
                self.count[group] += 1
                self.track_loss[track][group] += loss[:8]
                self.track_count[track][group] += 1
                audit['updates'] += 1


def combine(obs, pre, post, context, events, fps, through=None):
    n, size = context.shape
    result = np.full((9,n,size), np.nan, np.float32)
    audit = Counter()
    state = History(fps)
    for t, cols in gaze.by_frame(obs).items():
        if through is not None and t>through:
            break
        tracks = list(map(int, obs[cols, 1]))
        index = dict(zip(tracks, range(len(tracks)), strict=True))
        state.advance(t, tracks)
        old = state.latest((n,len(cols)), tracks, t)
        history_available = old[0] > 0
        incoming = events.get(t, ())
        if incoming:
            forecast = state.probabilities(pre[0][:,cols], pre[1][:,cols], context[:,cols],
                                           old, tracks, history_available)
            for q,k,y in incoming:
                state.memory.setdefault(k,{})[q] = (t, float(odds(np.clip(y,.01,.99))))
        current = state.latest((n,len(cols)), tracks, t)
        result[:,:,cols] = state.probabilities(post[0][:,cols], post[1][:,cols], context[:,cols],
                                               current, tracks, history_available)
        if incoming:
            state.update(t,incoming,index,history_available,forecast,audit)
    return result, dict(audit)


def contract():
    obs = np.array([[t,k] for t in (1,2,3,6) for k in (9,10)])
    p = np.zeros((1,len(obs)))
    events = {1:[(0,9,.95)],2:[(0,10,.1)],3:[(0,9,.05)]}
    pre = (p,p)
    result, audit = combine(obs,pre,pre,p,events,1)
    expected,_ = combine(obs,pre,pre,p,events,1,through=2)
    np.testing.assert_array_equal(result[:,:,:4],expected[:,:,:4])
    np.testing.assert_array_equal(result[4,0,[0,3,4,5,6]]>0.5,[True,False,False,False,False])
    np.testing.assert_allclose(result[4,0,6:],.5)
    assert audit['answered']==3 and audit['with_history']==1
    np.testing.assert_allclose(result[8,0,0],.725)
    h=History(1)
    h.loss[0]=8
    h.count[0]=9
    h.track_loss[9][0]=8
    h.track_count[9][0]=9
    x=h.probabilities(np.array([[0.]]),np.array([[1.]]),np.array([[1.]]),
                      (np.array([[0.]]),np.array([[0.]])),[9],np.array([[False]]))
    np.testing.assert_allclose(x[8],x[:8].mean(axis=0))
    assert np.all(team_odds(np.array([-.3,-.2,.2,.3]))*np.array([-1,-1,1,1])>0)
    print('PASS prefix, track gap, fresh-before-current scoring, recurrence and continuous team contrast',flush=True)


def unit(job):
    guard = gaze.generation_guard()
    u, source, control, prefix = job
    c = u['case']
    d, v, target = c['pair'], c['evaluated_video'], c['target']
    folder = OUT/'tracking'/'masks'/d/v
    f = folder/'sealed.json'
    if f.exists():
        row = verify(pin(f))
        assert row['audit']['source']==source and row['audit']['control']==control and not guard
        return pin(f)
    wall = perf_counter()
    original = verify(source)
    action = verify((original['book'], original['answers_sha']))
    assert original['calls']==len(action) and all(max(a['causal_frames'])<=a['frame_id'] for a in action)
    previous = parent.OUT/'tracking'/'masks'/d/v/'sealed.json'
    p = verify(pin(previous))
    assert p['audit']['source']==source and p['audit']['control']==control
    md = gaze.subset_metadata(target, v)
    obs = np.asarray(md['videos'][v]['observations'])
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    events = main.events(action, ids)
    cu = Capture.schur_device=='cuda'
    if cu:
        import torch

        torch.cuda.reset_peak_memory_stats()
    pre, post, bits, raw = replay(c, md, action, folder/'replay')
    baseline = {key:p['tasks'][key] for key in ('P_NATIVE','P_AT_P',*parent.OPPONENTS,
                                                *[a+'_AT_P' for a in parent.OPPONENTS])}
    np.testing.assert_array_equal(bits, official.fair.source_mask(baseline['P_NATIVE'],p['pins']['P_NATIVE'],md))
    np.testing.assert_array_equal(parent.project_framewise(raw,bits,obs),
                                  official.fair.source_mask(baseline['P_AT_P'],p['pins']['P_AT_P'],md))
    context, sensors = geometry(c, md, obs)
    out, audit = combine(obs,pre,post,context,events,FPS[target])
    if prefix:
        cut = int((obs[:,0].min()+obs[:,0].max())//2)
        early=obs[:,0]<=cut
        pre2, post2, bits2, _ = replay(c, md, action, folder/'prefix', cutoff=cut)
        for x, xx in zip((*pre,*post),(*pre2,*post2),strict=True):
            np.testing.assert_array_equal(x[:,early], xx[:,early])
        np.testing.assert_array_equal(bits[:,early],bits2)
        short,_ = combine(obs,pre2,post2,context,events,FPS[target],through=cut)
        np.testing.assert_array_equal(out[:,:,early], short[:,:,early])
    np.save(folder/'recursive_scores.npy',out[8])
    doc = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=p['pins']['P_NATIVE'])
    tasks = dict(baseline)

    def seal(name, mask, reference, default):
        counts[name]=int((mask!=default).sum())
        tasks[name] = reference if np.array_equal(mask,default) else official.compact.save_mask(
            folder/name,md,mask.ravel(),doc,name,reference)

    counts = {}
    for name, column in VARIANTS.items():
        seal(name,parent.project_framewise(out[column],bits,obs),baseline['P_NATIVE'],bits)
    for opponent, purpose in OPP_SLOTS.items():
        donor = official.fair.source_mask(baseline[opponent], p['pins'][opponent], md)
        seal(purpose,parent.project_framewise(out[8],donor,obs),baseline[opponent],donor)
    seal('RECURSIVE_NATIVE',out[8]>.5,baseline['P_NATIVE'],bits)
    assert set(tasks)==set(METHODS) and np.isfinite(out).all() and not guard
    assert audit['answered']==len(action)
    metrics = dict(audit,changes=counts,context_rows=int((context!=0).sum()),
                   appearance_rows=int((post[1]!=0).sum()),query_count=len(ids))
    device = os.environ.get('CUDA_VISIBLE_DEVICES','') if cu else None
    peak = torch.cuda.max_memory_allocated()/(1<<30) if cu else 0
    return official.seal(folder,dict(key=f'{d}/{v}',tasks=tasks,audit=dict(source=source,control=control,
        prior=pin(previous),sensors=sensors,rank=pin(folder/'recursive_scores.npy'),counts=metrics,
        prefix=prefix,costs=dict(gpu=device,wall=perf_counter()-wall,peak_gib=peak))))


def identify(job):
    c=job[0]['case']
    return f"{c['pair']}/{c['evaluated_video']}"


def scope(pilot):
    jobs,sources=parent.jobs()
    return ([x for x in jobs if x[3] or x[0]['case']['target']=='KITTI-V2'] if pilot else jobs), sources


def cuda_case(key):
    import torch

    contract()
    assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>8*(1<<30)
    torch.set_num_threads(1)
    Capture.schur_device='cuda'
    job=next(x for x in scope(False)[0] if identify(x)==key)
    print(unit(job),flush=True)


def run_cuda(job, gpu):
    key=identify(job)
    name=key.replace('/','_')
    folder=OUT/'gpu'
    folder.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu))
    with (folder/(name+'.log')).open('w') as f:
        subprocess.run([sys.executable,__file__,'cuda',key],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    return pin(OUT/'tracking'/'masks'/key/'sealed.json')


def generate(pilot):
    contract()
    start=perf_counter()
    jobs,sources=scope(pilot)
    if not pilot:
        pilot_file=OUT/'pilot.json'
        assert len(read(pilot_file)['units'])==12
        sources=(*sources,pilot_file)
    # The two largest replays and the other KITTI streams are split across admitted devices.
    gpu=[x for x in jobs if x[0]['case']['target']=='KITTI-V2'
         and not (OUT/'tracking'/'masks'/identify(x)/'sealed.json').exists()]
    gpu.sort(key=lambda x:-verify(x[1])['calls'])
    cpu=[x for x in jobs if x not in gpu]
    with ProcessPoolExecutor(20) as cp, ThreadPoolExecutor(7) as gp:
        groups=[cp.submit(unit,x) for x in cpu]
        slots=(0,2,3,4,5,6,7)
        for first in range(0,len(gpu),len(slots)):
            handles=[gp.submit(run_cuda,x,slot) for x,slot in zip(gpu[first:first+len(slots)],slots)]
            groups.extend(x.result() for x in handles)
        receipts=dict(f.result() if hasattr(f,'result') else f for f in groups)
    assert len(receipts)==(12 if pilot else 148)
    queries=sum(verify(x)['audit']['counts']['query_count'] for x in receipts.items())
    assert pilot or queries==3506
    master=OUT/('pilot.json' if pilot else 'tracking/before_GT.json')
    write(master,dict(units=receipts,GT_open_attempts=0,totals=dict(videos=len(receipts),queries=queries),
                      seconds=perf_counter()-start,sources=dict(map(pin,(*sources,OUT/'PROTOCOL.md',Path(__file__))))))
    print('SEALED',len(receipts),queries,flush=True)


def evaluate():
    out=OUT/'tracking'
    before=out/'before_GT.json'
    r=read(before)
    assert not r['GT_open_attempts']
    comparisons=[(m,'P_AT_P') for m in VARIANTS]
    comparisons.extend([('RECURSIVE_AT_P','P_NATIVE'),('RECURSIVE_NATIVE','P_NATIVE')])
    for opponent, label in OPP_SLOTS.items():
        comparisons.extend([(label,opponent),('RECURSIVE_AT_P',opponent+'_AT_P')])
    official.row_edits=parent.edits_with_primary
    report=official.evaluate(out,methods=METHODS,expected_units=148,comparisons=comparisons,
                             aggregate_existing=(out/'official_receipts.json').exists())
    directions=report['metrics']['native']
    means={m:float(np.mean([v[m]['HOTA'] for v in directions.values()])) for m in METHODS}
    assert abs(means['P_NATIVE']-43.650825252083045)<1e-10
    assert abs(means['P_AT_P']-41.45846902435466)<1e-10
    passed={key:all(x[label]['HOTA']>x[key]['HOTA'] and
                   x['RECURSIVE_AT_P']['HOTA']>x[key+'_AT_P']['HOTA'] for x in directions.values())
            for key,label in OPP_SLOTS.items()}
    wins=sum(x['RECURSIVE_AT_P']['HOTA']>x['P_NATIVE']['HOTA'] for x in directions.values())
    advances=wins>=4 and means['RECURSIVE_AT_P']-means['P_NATIVE']>=.25
    write(OUT/'RESULT.json',dict(means=means,passes_independent=passed,passes_native=advances,
                                wins_native=wins,teacher_new_calls=0,official=report,
                                sources=dict(map(pin,(before,out/'official_receipts.json',OUT/'pilot.json')))))
    print('OFFICIAL',means,passed,advances,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','pilot','generate','evaluate','cuda'))
    parser.add_argument('key',nargs='?')
    args=parser.parse_args()
    if args.phase=='contract':
        contract()
    elif args.phase=='cuda':
        cuda_case(args.key)
    elif args.phase=='evaluate':
        evaluate()
    else:
        generate(args.phase=='pilot')
