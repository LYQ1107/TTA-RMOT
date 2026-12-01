"""Replay fixed causal foveal answers while checking evidence at tracker re-entry."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from PIL import Image

from flex_uda.active.chromatic_evidence import observe
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_observable_clock import OUT as CLOCK, by_frame
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, PAIRS, atomic_json, cohort, file_sha, generation_guard, input_data,
    read, seal_mask, verify_predictions,
)
from scripts.a800_face_roster_choice import mask_from_seal

OUT = PRIOR.parent / 'face_reappearance_20261201'
EXPERTS = ('HOLD', 'DROP', 'TIME', 'MOTION', 'VISION')
MODES = (*EXPERTS, 'SHAM', 'RECURSIVE')
CONTROL = dict(HOLD='LAST', DROP='PAID_REAL')


def inputs():
    return cohort('full')


def box_values(boxes):
    return boxes[:, :2] + .5*boxes[:, 2:], np.log(np.prod(boxes[:, 2:], axis=1))/2


def motion_distance(before, older, current, elapsed, fps):
    centers, scales = box_values(np.vstack((before, older, current)))
    displace = (centers[0]-centers[1])*elapsed
    velocity = np.clip(displace, -2*before[2:], 2*before[2:])
    prediction = centers[0] + velocity
    sigma = before[2:] * np.sqrt(1+elapsed/fps)
    center = ((centers[2:]-prediction)/sigma)**2
    scale = ((scales[2:]-scales[0])/.35)**2
    return (center.sum(axis=1)+scale)/2


def texture_distance(first, current):
    first = first[:3]
    current = current[:, :3]
    valid = (first[:,10]>0) & (current[:,:,10]>0)
    fa = first[:,:9]/np.maximum(first[:,10:11],1.)
    ca = current[:,:,:9]/np.maximum(current[:,:,10:11],1.)
    overlap = np.einsum('kq,nkq->nk',np.sqrt(fa),np.sqrt(ca))
    h2 = np.maximum(0.,1.-overlap)
    return (h2*valid).sum(axis=1)/np.maximum(1,valid.sum(axis=1)), valid.any(axis=1)


def gates(old_box, older_box, candidates, earlier, hist, ids, target, gap, fps):
    ids = np.asarray(ids)
    target_row, = np.flatnonzero(ids==target)
    dm = motion_distance(old_box, older_box, candidates, gap, fps)
    da, valid = texture_distance(earlier,hist)
    rotation = np.argsort(ids)
    permutation = np.empty(len(ids),dtype=int)
    permutation[rotation] = np.roll(rotation,-1)
    costs = [dm, dm+4*np.where(valid,da,0.), dm+4*np.where(valid[permutation],da[permutation],0.)]
    choices = []
    if not valid[target_row]:
        costs[1:] = [dm, dm]
    for dist in costs:
        winner = np.lexsort((ids,dist))[0]
        choices.append(bool(ids[winner]==target and dist[winner]<=2 and gap<=2*fps))
    return [bool(2*gap<=fps),*choices], [float(cost[target_row]) for cost in costs]


def features(group):
    guard = generation_guard()
    start = perf_counter()
    cases = group
    c = cases[0]
    t,v = c['target'],c['evaluated_video']
    md, obs, _, bought, tracks = input_data(c)
    earliest = {}
    for i, raw in enumerate(cases):
        if i:
            _, same, _, bought, _ = input_data(raw)
            np.testing.assert_array_equal(same, obs)
        for (_, tr), answers in bought.items():
            earliest[tr] = min(earliest.get(tr, answers[0][0]),answers[0][0])
    bank = md['videos'][v]
    boxes = np.array([line.split(',')[2:6] for line in bank['lines']],float)
    assert np.all(boxes[:,2:]>0)
    ix_frame = by_frame(obs)
    fps = FPS[t]
    used = {}

    @lru_cache(maxsize=24)
    def descriptors(frame):
        suffix = '.jpg' if t == 'SportsMOT' else '.png'
        path = Path(bank['image_root'])/f'{frame:06d}{suffix}'
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'))
        if frame not in used:
            used[frame] = file_sha(path)
        i = ix_frame[frame]
        return observe(rgb,boxes[i]), i

    stats = Counter()
    edges = {}
    for tr, path in tracks.items():
        if tr not in earliest:
            continue
        epochs = obs[path,0]
        for j in np.flatnonzero((np.diff(epochs)>1) & (epochs[1:]>earliest[tr]))+1:
            before, after = int(epochs[j-1]), int(epochs[j])
            assert earliest[tr]<=before<after
            gap = after-before
            old = path[j-1]
            older = path[j-2] if j>=2 and epochs[j-1]-epochs[j-2]==1 else old
            if gap<=2*fps:
                before_hist, before_ix = descriptors(before)
                row, = np.flatnonzero(before_ix==old)
                hist, ix = descriptors(after)
                decision, cost = gates(boxes[old],boxes[older],boxes[ix],before_hist[row],hist,
                                       obs[ix,1],tr,gap,fps)
                stats.update(sampled=1,competing=int(len(ix)>1))
            else:
                decision, cost = [False]*4, []
                stats['long'] += 1
            edges[f'{after}/{tr}'] = dict(before=before, older=int(obs[older,0]), keep=decision, distance=cost)
            stats.update(dict(zip(('time','motion','vision','sham'),map(int,decision))))
    dest = OUT/'measurements'/t/v
    dest.mkdir(parents=True,exist_ok=True)
    assert not guard
    atomic_json(dest/'edges.json',edges)
    atomic_json(dest/'sealed.json',dict(edges=file_sha(dest/'edges.json'),stats=stats,boundaries=len(edges),
                                       image_sha={int(f):h for f,h in used.items()},gt=len(guard),
                                       seconds=perf_counter()-start))
    return str(dest),file_sha(dest/'sealed.json')


def measurements():
    OUT.mkdir(parents=True,exist_ok=True)
    by_video = defaultdict(list)
    for case in inputs():
        by_video[case['target'],case['evaluated_video']].append(case)
    with ProcessPoolExecutor(12) as pool:
        paths = dict(pool.map(features,by_video.values()))
    assert len(paths)==74
    atomic_json(OUT/'image_measurements.json',dict(units=paths,gt=0))


def causal_masks(obs, base, paid, edges, limit=None):
    nquery = len(base)
    ids = np.unique(obs[:,1])
    trmap = {int(tr):j for j,tr in enumerate(ids)}
    phase = (nquery,len(ids))
    known = np.zeros(phase,bool)
    truth_hint = np.zeros(phase,bool)
    crossed = np.zeros(phase,bool)
    keep = np.zeros((len(MODES)-1,*phase),bool)  # the six deterministic controls
    marks = [base.copy() for _ in MODES]
    logw = np.zeros(len(EXPERTS))
    counts = Counter()
    followup = []
    edge_proposals = []
    group = defaultdict(list)
    for (q,tr), answers in paid.items():
        for f, a in answers:
            group[f].append((q,tr,a))
    for f, col in by_frame(obs).items():
        if limit is not None and f > limit:
            break
        tracks = obs[col,1]
        ts = np.array([trmap[int(tr)] for tr in tracks])
        pos = {int(tr):i for i,tr in enumerate(tracks)}
        # by_frame is iterated chronologically. Inputs to every edge log stop at this frame.
        actions = group[f]
        now_paid = {(q,tr) for q,tr,_ in actions}
        for j,tr in enumerate(tracks):
            edge = edges.get(f'{f}/{tr}')
            if edge is None:
                continue
            assert edge['older']<=edge['before']<f
            k = ts[j]
            crossed[:,k] |= known[:,k]
            a,b,c,d = edge['keep']
            keep[:,:,k] &= np.array([True,False,a,b,c,d])[:,None]
        stable = keep[:,:,ts]
        p = np.where(stable,truth_hint[:,ts],base[:,col][None])
        w = np.exp(logw-logw.max())
        w /= w.sum()
        score = np.einsum('i,ijk->jk',w,p[:len(EXPERTS)])
        residual = np.where(score==.5,base[:,col],score>.5)
        for j,tr in enumerate(tracks):
            edge = edges.get(f'{f}/{tr}')
            if edge is None:
                continue
            k = ts[j]; i = col[j]
            active = np.flatnonzero(known[:,k] & (truth_hint[:,k] != base[:,i]))
            for q in active:
                edge_proposals.append(dict(q=int(q),track=int(tr),frame=f,col=int(i),
                    old=bool(truth_hint[q,k]),parent=bool(base[q,i]),available=(int(q),int(tr)) not in now_paid,
                    predictions=[*p[:,q,j].tolist(),bool(residual[q,j])],weight=score[q,j].item(),
                    before=edge['before'],gates=edge['keep']))
        updated = np.zeros_like(logw)
        for q,tr,y in actions:
            j = pos[tr]; k = ts[j]
            if crossed[q,k] and known[q,k]:
                loss = (p[:len(EXPERTS),q,j].astype(float)-y)**2
                followup.append(dict(frame=f,q=q,track=tr,answer=y,expert=p[:len(EXPERTS),q,j].tolist(),
                                     recursive=float(score[q,j]),weights=w.tolist()))
                if y!=.5:
                    updated -= 2*loss
            counts['paid'] += 1
            if y==.5:
                counts['neutral']+=1
                # HOLD exactly matches the older LAST evaluator, which falls back on neutral.
                keep[0,q,k] = False
                p[0,q,j] = base[q,col[j]]
                continue
            p[:,q,j] = y>.5
            residual[q,j] = y>.5
            keep[:,q,k] = True
            crossed[q,k] = False
            known[q,k] = True
            truth_hint[q,k] = y>.5
        logw += updated
        for a,v in zip(marks,(*p,residual),strict=True):
            a[:,col] = v
    return dict(zip(MODES,marks,strict=True)), edge_proposals, followup, counts, logw.tolist()


def contract():
    obs = np.array([[0,1],[0,2],[1,2],[3,1],[3,2],[4,1],[5,1]])
    raw = np.zeros((1,len(obs)),bool)
    paid = {(0,1):[(0,.9),(4,.1)]}
    edges = {'3/1':dict(before=0,older=0,keep=[True,False,True,False])}
    a,b,feedback,count,_ = causal_masks(obs,raw,paid,edges)
    assert [a[k][0,3] for k in MODES] == [True,False,True,False,True,False,True]
    assert feedback[0]['frame']==4 and count['paid']==2 and len(b)==1
    assert not any(mask[0,4] for mask in a.values())
    shortened = causal_masks(obs[:5],raw[:,:5],{(0,1):[(0,.9),(4,.1)]},edges)[0]
    for m in MODES:
        np.testing.assert_array_equal(a[m][:,:5],shortened[m])
    old = np.array([0,0,8,8.])
    new = np.array([[0,0,8,8],[9,0,8,8]])
    f = np.zeros((4,11))
    f[:,[1,10]]=1
    h = np.stack((f,np.roll(f,1,axis=1)))
    assert gates(old,old,new,f,h,[1,2],1,2,10)[0][:3] == [True,True,True]
    np.testing.assert_allclose(texture_distance(f,np.stack([f]))[0],0.)


def evaluate_inputs(c):
    guard = generation_guard()
    start = perf_counter()
    d,t,v = (c[k] for k in ('pair','target','evaluated_video'))
    md, obs, base, paid, _ = input_data(c)
    f = OUT/'measurements'/t/v
    receipt = read(f/'sealed.json')
    assert read(OUT/'image_measurements.json')['units'][str(f)]==file_sha(f/'sealed.json')
    assert not receipt['gt'] and receipt['edges']==file_sha(f/'edges.json')
    edges = read(f/'edges.json')
    a,books,repeats,n,logw = causal_masks(obs,base,paid,edges)
    lim = int(np.median(np.unique(obs[:,0])))
    prior = obs[:,0]<=lim
    prefix,events,rr,_,_ = causal_masks(obs,base,paid,edges,limit=lim)
    assert events==[x for x in books if x['frame']<=lim] and rr==[x for x in repeats if x['frame']<=lim]
    for key in MODES:
        np.testing.assert_array_equal(a[key][:,prior],prefix[key][:,prior])
    folder = OUT/'deploy'/d/v
    folder.mkdir(parents=True,exist_ok=True)
    tasks = []
    for m in MODES:
        if m in CONTROL:
            ref = PRIOR/'live'/d/v/'LAST' if m=='HOLD' else CLOCK/'masks'/d/v/'PAID_REAL'
            np.testing.assert_array_equal(a[m],mask_from_seal(ref,md))
        else:
            ref = folder/m
            seal_mask(ref,md,a[m].ravel(),target=t,model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        s = verify_predictions(ref)
        assert not s['GT_open_attempts']
        tasks.append(dict(pair=d,video=v,folder=str(ref),method=m))
    assert not guard
    atomic_json(folder/'pre_gap.json',books)
    atomic_json(folder/'actual_repeats.json',repeats)
    atomic_json(folder/'sealed.json',dict(tasks=tasks,reappearance=file_sha(folder/'pre_gap.json'),
        repeats=file_sha(folder/'actual_repeats.json'),paid=n['paid'],neutral=n['neutral'],
        queries=len(md['episodes']),prefix_frame=lim,prefix_rows=int(prior.sum())*len(base),
        gate_input=file_sha(f/'sealed.json'),gt=len(guard),seconds=perf_counter()-start,weights=logw,
        prediction={row['method']:file_sha(Path(row['folder'])/'predictions_seal.json') for row in tasks}))
    return str(folder),file_sha(folder/'sealed.json'),tasks


def generate():
    contract()
    t = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        data = list(pool.map(evaluate_inputs,inputs()))
    assert len(data)==148
    event = dict(units={x[0]:x[1] for x in data},tasks=[r for x in data for r in x[2]],gt=0,
                 feature=file_sha(OUT/'image_measurements.json'),seconds=perf_counter()-t)
    assert sum(read(Path(d)/'sealed.json')['paid'] for d in event['units'])==14038
    atomic_json(OUT/'before_GT.json',event)


def sample():
    guard = generation_guard()
    manifest = read(OUT/'before_GT.json')
    plans = {}
    for base,h in manifest['units'].items():
        p = Path(base)
        assert file_sha(p/'sealed.json')==h and not read(p/'sealed.json')['gt']
        assert file_sha(p/'pre_gap.json')==read(p/'sealed.json')['reappearance']
        direction,video = p.parent.name,p.name
        seq = [d for d in read(p/'pre_gap.json') if d['available']]
        seq.sort(key=lambda r:sha256(f'{direction}/{video}/{r["q"]}/{r["track"]}/{r["frame"]}'.encode()).hexdigest())
        plans.setdefault(direction,{})[video] = deque(seq)
    result = {}
    for direction, names in plans.items():
        selected = []
        visited = set()
        while len(selected)<24 and any(names.values()):
            for v,events in sorted(names.items()):
                if len(selected)==24:
                    break
                while events:
                    event = events.popleft()
                    key = v,event['q'],event['track']
                    if key not in visited:
                        visited.add(key)
                        selected.append(dict(event,video=v,pair=direction,target=PAIRS[direction][1]))
                        break
        result[direction] = selected
    assert not guard
    atomic_json(OUT/'probe_plan.json',dict(directions=result,source=file_sha(OUT/'before_GT.json'),gt=len(guard)))


def evaluate():
    from scripts.a800_face_identity_edge_full import official_part
    official_part(OUT/'before_GT.json',OUT/'official.json')


if __name__=='__main__':
    command = sys.argv[1]
    {'contract':contract,'measurements':measurements,'generate':generate,
     'sample':sample,'evaluate':evaluate}[command]()
