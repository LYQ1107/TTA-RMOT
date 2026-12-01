"""Separate fixed-clock selection from the availability of its current answer."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

from scripts.a800_face_fixed_clock_matching import OUT as OLD_CLOCK, matching
from scripts.a800_face_proxy_risk import OUT as FORECAST, truth
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, PAIRS, atomic_json, cohort, file_sha, input_data, read, seal_mask,
)
from scripts.a800_face_delayed_oracle import oracle_evaluate
from scripts.a800_face_stream25 import generation_guard
from scripts.a800_face_roster_choice import mask_from_seal

OUT = PRIOR.parent / 'face_observable_clock_20261201'
PLANS = ('UNIFORM', 'RANK_DISAGREE')
TRACK_NOW = 'TRACK_NOW'
MODES = ('PAID_REAL', 'PAID_NOW', 'MATCH_FREE', 'MATCH_NOW', *PLANS)


def blocks(obs):
    """Each run ends as soon as the tracker ID is absent for a frame."""
    frame, ids = obs.T
    order = np.lexsort((frame, ids))
    starts = (np.diff(ids[order]) != 0) | (np.diff(frame[order]) != 1)
    runs = np.split(order, np.flatnonzero(starts) + 1)
    identifier = np.empty(len(obs), dtype=int)
    entry = np.empty(len(obs), dtype=int)
    for k, ix in enumerate(runs):
        identifier[ix] = k
        entry[ix] = frame[ix[0]]
    return runs, identifier, entry


def by_frame(obs):
    order = np.argsort(obs[:, 0], kind='stable')
    return {int(obs[ix[0], 0]): ix
            for ix in np.split(order, np.flatnonzero(np.diff(obs[order, 0])) + 1)}


def addresses_from_stream(paid, obs):
    by_track = {(int(f), int(track)): i for i, (f, track) in enumerate(obs)}
    records = sorted((f, q, tr, prob) for (q, tr), events in paid.items() for f, prob in events)
    assert len(records) == len({z[:3] for z in records})
    base = np.array([(q, by_track[f, tr]) for f, q, tr, _ in records], dtype=int)
    p = np.array([r[-1] for r in records])
    return base, p, Counter(r[0] for r in records)


def schedules(obs, base, delta, count, seed):
    frames = by_frame(obs)
    runs, identifier, entry = blocks(obs)
    seen = {m: set() for m in PLANS}
    results = {m: [] for m in PLANS}
    prev = -1
    for frame, n in sorted(count.items()):
        ix = frames[frame]
        # Make source rank and rank of the feedback observer comparable despite score saturation.
        ix = ix[np.argsort(obs[ix, 1], kind='stable')]
        pb = base[:, ix]
        pa = pb + delta[:, ix]
        left = np.argsort(np.argsort(-pb, axis=1, kind='stable'), axis=1)
        right = np.argsort(np.argsort(-pa, axis=1, kind='stable'), axis=1)
        q, c = np.indices(pb.shape).reshape(2, -1)
        keys = q*len(runs)+identifier[ix[c]]
        assert n <= len(c)
        random_seed = int(sha256(f'0/{seed}/{frame}'.encode()).hexdigest()[:8], 16)
        random = np.random.RandomState(random_seed).uniform(size=len(c))
        for m in PLANS:
            repeated = np.array([int(key) in seen[m] for key in keys])
            if m == 'UNIFORM':
                order = np.lexsort((random, repeated))
            else:
                order = np.lexsort((obs[ix[c], 1], q, -np.maximum(pb, pa).ravel(),
                                    ~(entry[ix[c]] > prev), -abs(left-right).ravel(), repeated))
            pick = order[:n]
            seen[m].update(keys[pick].tolist())
            results[m].extend(zip(q[pick].tolist(), ix[c[pick]].tolist(), strict=True))
        prev = frame
    return {m: np.array(data, int).reshape(-1,2) for m, data in results.items()}


def truth_gains(base, true, runs):
    """Utility of holding a bit until the run ends, relative to the existing mask."""
    free_gain = np.empty_like(true, dtype=np.int32)
    now_gain = np.empty_like(free_gain)
    free_bit = np.empty_like(true)
    for ix in runs:
        label = true[:, ix]
        error = (base[:, ix] != label).astype(np.int32)
        suffix = np.cumsum(error[:, ::-1], axis=1)[:, ::-1]
        positive = np.cumsum(label[:, ::-1], axis=1)[:, ::-1]
        neg_gain = suffix - positive
        pos_gain = suffix - (len(ix)-np.arange(len(ix))) + positive
        free_gain[:, ix] = np.maximum(neg_gain, pos_gain)
        now_gain[:, ix] = np.where(label, pos_gain, neg_gain)
        free_bit[:, ix] = pos_gain > neg_gain
    return free_gain, now_gain, free_bit


def assignments(gains, obs, runs, identifier, count):
    nrun = len(runs)
    slots = [int(f) for f in sorted(count) for _ in range(count[f])]
    frames = by_frame(obs)
    entries = {}
    for f in count:
        columns = frames[f]
        q, j = np.nonzero(gains[:, columns] > 0)
        pos = columns[j]
        entries[f] = (q*nrun+identifier[pos], gains[q,pos], pos, q)
    groups = [entries[f] for f in slots]
    chosen = matching([(x[0], x[1]) for x in groups], len(gains)*nrun)
    gain = 0
    addresses = []
    for sl, key in chosen:
        keys, vals, pos, q = groups[sl]
        # Each key appears once in an active frame, irrespective of the candidate file ordering.
        j, = np.flatnonzero(keys == key)
        gain += int(vals[j])
        addresses.append([int(q[j]), int(pos[j])])
    return np.array(addresses,int).reshape(-1,2), gain


def hold(base, addresses, values, runs, identifier, obs):
    """Consume purchased labels after the current frame, with validity including that frame."""
    out = base.copy()
    covered = np.zeros_like(base)
    order = np.argsort(obs[addresses[:,1], 0], kind='stable')
    for j in order:
        q, c = addresses[j]
        if values[j] == .5:
            continue
        run = runs[identifier[c]]
        first = np.searchsorted(obs[run,0], obs[c,0])
        ix = run[first:]
        out[q,ix] = values[j] > .5
        covered[q,ix] = True
    return out, covered


def missed_breakdown(base, true, paid, count, obs, runs, identifier):
    covered_at = defaultdict(dict)
    for q, col in paid:
        r = identifier[col]
        covered_at[r].setdefault(q, col)
    clock = np.array(sorted(count))
    missed = true & ~base
    before_clock = 0
    eligible_not_purchased = 0
    no_then_yes, first_no = 0, 0
    purchased = 0
    for r, run in enumerate(runs):
        times = obs[run,0]
        start = np.searchsorted(clock, times[0])
        i = np.searchsorted(times, clock[start]) if start < len(clock) else len(run)
        before_clock += int(missed[:, run[:i]].sum())
        for q, j in covered_at[r].items():
            ix = np.searchsorted(times, obs[j,0])
            assert ix >= i
            considered = run[ix:]
            purchased += int(missed[q,considered].sum())
            first_no += int(not true[q,j])
            no_then_yes += int(not true[q,j] and true[q,considered].any())
    eligible_not_purchased = int(missed.sum()) - before_clock - purchased
    return dict(missed_before_slot=before_clock, missed_possible_but_unpurchased=eligible_not_purchased,
                missed_after_address_purchased=purchased, first_no=first_no, first_no_then_yes=no_then_yes,
                base_missed=int(missed.sum()))


def contract():
    obs = np.array([[3, 1], [3, 9], [4, 1], [4, 9], [6, 1], [6, 9]])
    runs, idx, _ = blocks(obs)
    assert len(runs) == 4 and idx[0] == idx[2] != idx[4]
    # Buying a present-frame No cannot inherit a future Yes.
    y = np.array([[False, False, True, False, False, True]])
    b = np.zeros_like(y)
    free, now, bit = truth_gains(b, y, runs)
    assert free[0,0] == 0 and now[0,0] == 0
    assert free[0,2] == now[0,2] == 1 and bit[0,2]
    a, g = assignments(now,obs,runs,idx,{3:1,4:1,6:1})
    changed, cover = hold(b,a,y[tuple(a.T)],runs,idx,obs)
    assert g == 2 and int(changed.sum()) == int(cover.sum()) == 2
    old = np.array([[.9,.1,.8,.2,.7,.3]])
    change = np.array([[0,0,-.7,.7,-.5,.5]])
    a = schedules(obs, old, change, {3:1,4:1,6:1}, 'protocol')
    z = schedules(obs[:4],old[:,:4],change[:,:4],{3:1,4:1}, 'protocol')
    for m in PLANS:
        np.testing.assert_array_equal(a[m][:2],z[m])
        assert len(set(a[m][:2,1]%2)) == 2
    # The free optimization can exploit a current No followed by two Yes observations.
    run = [np.arange(3)]
    empty = np.zeros((1,3),bool)
    g, h, b = truth_gains(empty, np.array([[False, True, True]]), run)
    assert g[0,0] == 1 and h[0,0] == 0 and b[0,0]


def proposals(case):
    guard = generation_guard()
    d,t,v = (case[k] for k in ('pair','target','evaluated_video'))
    md, obs, base, lp, _ = input_data(case)
    addresses, answers, count = addresses_from_stream(lp,obs)
    p = FORECAST/d/v/'forecasts.npz'
    record = read(p.with_name('seal.json'))
    assert read(FORECAST/'before_GT.json')['units'][str(p.parent)] == file_sha(p.with_name('seal.json'))
    assert record['gt'] == 0 and file_sha(p) == record['sha']
    with np.load(p) as selected:
        prob = selected['base']
        delta = selected['change']
        assert prob.shape == delta.shape == base.shape
        a = set(map(tuple, selected['paid'][:,:2].astype(int)))
        assert a == set(map(tuple, addresses))
    planned = schedules(obs,prob,delta,count,f'{d}/{v}')
    limit = np.median(np.unique(obs[:,0]))
    mask = obs[:,0] <= limit
    shortened = schedules(obs[mask],prob[:,mask],delta[:,mask],
                          {f:n for f,n in count.items() if f <= limit},f'{d}/{v}')
    full_ix = np.flatnonzero(mask)
    for m in PLANS:
        assert Counter(obs[planned[m][:,1],0]) == count
        short = shortened[m].copy()
        short[:,1] = full_ix[short[:,1]]
        np.testing.assert_array_equal(short,planned[m][obs[planned[m][:,1],0]<=limit])
    folder = OUT/'proposals'/d/v
    folder.mkdir(parents=True,exist_ok=True)
    f = folder/'schedule.npz'
    np.savez_compressed(f, **planned)
    runs, tracklet, _ = blocks(obs)
    raw, _ = hold(base, addresses, answers, runs, tracklet, obs)
    dest = OUT/'masks'/d/v/'PAID_REAL'
    seal_mask(dest, md, raw.ravel(), target=t, model=PAIRS[d][0], method='PAID_REAL', GT_open_attempts=len(guard))
    assert not guard
    receipt = dict(gt=len(guard), clock={str(f):n for f,n in count.items()}, schedule=file_sha(f),
                   queries=len(md['episodes']), rows=base.size, budget=len(addresses), source=file_sha(p.with_name('seal.json')),
                   prefix_frame=float(limit), prefix_verified=True, real_prediction=file_sha(dest/'predictions_seal.json'))
    atomic_json(folder/'sealed.json',receipt)
    return d+'/'+v, file_sha(folder/'sealed.json'), len(md['episodes']), len(addresses)


def demonstrate(case):
    d,t,v = (case[k] for k in ('pair','target','evaluated_video'))
    md, obs, base, paid, _ = input_data(case)
    runs, idx, _ = blocks(obs)
    addresses, answers, count = addresses_from_stream(paid, obs)
    p = OUT/'proposals'/d/v
    s = read(p/'sealed.json')
    master = read(OUT/'before_oracle.json')
    assert master['units'][f'{d}/{v}'] == file_sha(p/'sealed.json')
    assert s['gt'] == 0 and s['schedule'] == file_sha(p/'schedule.npz')
    assert s['clock'] == {str(f):n for f,n in count.items()}
    with np.load(p/'schedule.npz') as saved:
        planned = {m:saved[m] for m in PLANS}
    y = truth(md,t,v)
    free, now, bit = truth_gains(base,y,runs)
    assert (free >= now).all()
    mfree, gfree = assignments(free,obs,runs,idx,count)
    mnow, gnow = assignments(now,obs,runs,idx,count)
    assert gfree >= gnow >= 0
    events = dict(PAID_REAL=(addresses,answers), PAID_NOW=(addresses,y[tuple(addresses.T)]),
                  MATCH_FREE=(mfree,bit[tuple(mfree.T)]), MATCH_NOW=(mnow,y[tuple(mnow.T)]))
    events.update({m:(planned[m],y[tuple(planned[m].T)]) for m in PLANS})
    stats, tasks = {}, []
    root = OUT/'masks'/d/v
    started = perf_counter()
    for name, (a, value) in events.items():
        output, cover = hold(base,a,value,runs,idx,obs)
        folder = root/name
        if name == 'PAID_REAL':
            assert s['real_prediction'] == file_sha(folder/'predictions_seal.json')
            np.testing.assert_array_equal(output, mask_from_seal(folder, md))
        else:
            seal_mask(folder,md,output.ravel(),target=t,model=PAIRS[d][0],
                      method=name,status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(md['episodes']),
                      extra=dict(offline_oracle_uses_GT=True, proposal_sha=s['schedule']))
        gain = int(np.count_nonzero(base!=y))-int(np.count_nonzero(output!=y))
        if name in ('MATCH_FREE','MATCH_NOW'):
            assert gain == {'MATCH_FREE':gfree,'MATCH_NOW':gnow}[name]
        stats[name] = dict(paid=s['budget'], active=len(a), first=len({(int(q),int(idx[j])) for q,j in a}),
                           covered=int(cover.sum()), gain=gain,
                           recovered=int((~base & output & y).sum()), lost=int((base & ~output & y).sum()),
                           added_fp=int((~base & output & ~y).sum()), removed_fp=int((base & ~output & ~y).sum()))
        tasks.append(dict(pair=d,video=v,method=name,folder=str(folder)))
    reason = missed_breakdown(base,y,addresses,count,obs,runs,idx)
    atomic_json(root/'assignments.json',{m:a.tolist() for m,(a,_) in events.items()})
    atomic_json(root/'sealed.json',dict(tasks=tasks,stats=stats,missed=reason,sequences=len(md['episodes']),
                clock_sha=file_sha(p/'sealed.json'), assignment_sha=file_sha(root/'assignments.json'),
                seconds=perf_counter()-started,
                predictions={name:file_sha(root/name/'predictions_seal.json') for name in MODES}))
    return str(root), file_sha(root/'sealed.json'), tasks


def whole_track_current(case):
    """Post-hoc control: hold the actual current label across tracker gaps."""
    d,t,v = (case[k] for k in ('pair','target','evaluated_video'))
    md, obs, base, paid, tracks = input_data(case)
    plan = OUT/'before_oracle.json'
    registered = OUT/'proposals'/d/v/'sealed.json'
    assert read(plan)['units'][d+'/'+v] == file_sha(registered)
    assert read(registered)['gt'] == 0
    _, _, count = addresses_from_stream(paid,obs)
    runs = [tracks[k] for k in sorted(tracks)]
    ident = np.empty(len(obs),dtype=int)
    for i,ix in enumerate(runs):
        ident[ix] = i
    y = truth(md,t,v)
    _, now, _ = truth_gains(base,y,runs)
    addresses,gain = assignments(now,obs,runs,ident,count)
    p = OLD_CLOCK/d/v
    old = read(p/'sealed.json')
    assert read(OLD_CLOCK/'sealed.json')['units'][str(p)] == file_sha(p/'sealed.json')
    assert gain <= old['gain']
    output, cov = hold(base,addresses,y[tuple(addresses.T)],runs,ident,obs)
    assert int((base!=y).sum())-int((output!=y).sum()) == gain
    where = OUT/'whole_track'/d/v
    task = dict(pair=d,video=v,method=TRACK_NOW,folder=str(where))
    seal_mask(where,md,output.ravel(),target=t,model=PAIRS[d][0],method=TRACK_NOW,
              GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
              extra=dict(offline_oracle_uses_GT=True, plan_sha=file_sha(registered)))
    atomic_json(where/'sealed.json',dict(paid=sum(count.values()), active=len(addresses), gain=gain,
                free_gain=old['gain'], covered=int(cov.sum()), prediction=file_sha(where/'predictions_seal.json'),
                anchor=file_sha(p/'sealed.json')))
    return task, file_sha(where/'sealed.json')


def whole_track():
    with ProcessPoolExecutor(12) as pool:
        outputs = list(pool.map(whole_track_current,cohort('full')))
    manifest = OUT/'whole_track.json'
    tasks = [t for t,_ in outputs]
    assert len(tasks) == 148
    atomic_json(manifest,dict(tasks=tasks,units={t['folder']:h for t,h in outputs},source=file_sha(OUT/'oracle_seal.json')))
    with ProcessPoolExecutor(16) as pool:
        metrics = dict(pool.map(evaluate_task,tasks,chunksize=1))
    assert len(metrics) == 148
    atomic_json(OUT/'whole_track_official.json',dict(units=metrics,source=file_sha(manifest)))


def generate(stage):
    contract()
    items = cohort('full')
    OUT.mkdir(parents=True,exist_ok=True)
    fn = proposals if stage == 'plan' else demonstrate
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(fn,items))
    assert len(rows) == 148
    if stage == 'plan':
        assert sum(z[2] for z in rows) == 3506 and sum(z[3] for z in rows) == 14038
        atomic_json(OUT/'before_oracle.json',dict(units={z[0]:z[1] for z in rows},gt=0,queries=3506,budget=14038))
    else:
        atomic_json(OUT/'oracle_seal.json',dict(units={z[0]:z[1] for z in rows},tasks=[t for z in rows for t in z[2]],
                                               source=file_sha(OUT/'before_oracle.json')))


def evaluate_task(task):
    folder = Path(task['folder'])
    oracle_evaluate(task)
    return str(folder),file_sha(folder/'official_completion.json')


def evaluate():
    master = read(OUT/'oracle_seal.json')
    assert master['source'] == file_sha(OUT/'before_oracle.json')
    for path,sha in master['units'].items():
        root = Path(path)
        assert sha == file_sha(root/'sealed.json')
        assert all(file_sha(root/m/'predictions_seal.json')==h for m,h in read(root/'sealed.json')['predictions'].items())
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    real = [t for t in master['tasks'] if t['method']=='PAID_REAL']
    evaluate_many(real,max_workers=16)
    result = {t['folder']: file_sha(Path(t['folder'])/'official_completion.json') for t in real}
    with ProcessPoolExecutor(16) as pool:
        result.update(dict(pool.map(evaluate_task,
              (t for t in master['tasks'] if t['method']!='PAID_REAL'),chunksize=1)))
    assert len(result) == 148*len(MODES)
    atomic_json(OUT/'official.json',dict(units=result,source=file_sha(OUT/'oracle_seal.json')))


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'contract':
        contract()
    elif stage == 'evaluate':
        evaluate()
    elif stage == 'whole-track':
        whole_track()
    elif stage in ('plan','oracle'):
        generate(stage)
