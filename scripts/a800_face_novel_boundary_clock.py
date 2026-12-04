"""Hold the paid clock fixed while relocating causal focal comparisons."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from scripts import a800_face_panel_boundary_rank as previous
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_latest_count_identity import visible_age

NAME = 'face_novel_boundary_clock_20261204'
OUT = Path('/dev/shm') / NAME
PROTOCOL = previous.PUBLIC / (NAME + '_PROTOCOL.md')
run = previous.run
read, write, sha = previous.read, previous.write, previous.sha
pinned, verified = previous.pinned, previous.verified
ARMS = ('FOCAL', 'RANDOM', 'MARGIN', 'NOVEL')


def frame_edges(scores, tracks, types, query_types):
    available = []
    for kind in np.unique(types):
        columns = np.flatnonzero(types == kind)
        queries = np.flatnonzero(query_types == kind)
        if len(columns) < 2 or not len(queries):
            continue
        margin = scores[np.ix_(queries, columns)]
        rank = np.argsort(-margin, axis=1, kind='stable')
        cutoff = np.clip((margin > 0).sum(axis=1), 1, len(columns) - 1)
        for i, (q, k) in enumerate(zip(queries, cutoff, strict=True)):
            selected = rank[i, max(0, k - 2):k]
            outside = rank[i, k:k + 2]
            for a in selected:
                for b in outside:
                    available.append((abs(float(margin[i, a]) - float(margin[i, b])),
                                      int(q), int(tracks[columns[a]]), int(tracks[columns[b]])))
    return sorted(available)


def nominate(obs, raw, types, query_types, clock, key, fps):
    result = {arm: [] for arm in ARMS}
    history, recent, visits = {}, deque(), Counter()
    age = visible_age(obs)
    frames = run.gaze.by_frame(obs)
    current = None
    for slot, (t, q, k) in enumerate(clock):
        if t != current:
            current = t
            ix = frames[t]
            tracks = obs[ix, 1]
            assert np.all(np.diff(tracks) > 0)
            local = {int(k):i for i,k in enumerate(tracks)}
            scores = raw[:, ix]
            pool = frame_edges(scores, tracks, types[ix], query_types)
            drawn = {arm: set() for arm in ARMS}
            while recent and t - recent[0][0] >= fps:
                _, a, b = recent.popleft()
                visits[a] -= 1
                visits[b] -= 1
        col = local[k]
        pair = None
        peers = [int(b) for b in tracks
                 if b != k and types[ix[local[b]]] == types[ix[col]]
                 and (q, *sorted((k, int(b)))) not in drawn['FOCAL']]
        if peers:
            z = scores[q, col]
            peer = min(peers, key=lambda b: ((z > 0) == (scores[q, local[b]] > 0),
                                             abs(float(z) - float(scores[q, local[b]])), b))
            pair = (q, *sorted((k, peer)))
            drawn['FOCAL'].add(pair)
        result['FOCAL'].append(pair)
        for arm in ARMS[1:]:
            choices = [e for e in pool if e[1:] not in drawn[arm]]
            if not choices:
                result[arm].append(None)
                continue
            if arm == 'MARGIN':
                row = choices[0]
            elif arm == 'RANDOM':
                token = sha256(f'0/{key}/{t}/{slot}'.encode()).digest()
                rng = np.random.default_rng(int.from_bytes(token[:8], 'little'))
                row = choices[rng.integers(len(choices))]
            else:
                def utility(edge):
                    gap, q0, a, b = edge
                    def fresh(k0):
                        start = max(t - fps + 1, t - age[ix[local[k0]]])
                        return history.get((q0, k0), -np.inf) < start
                    return (-np.exp(-gap) * ((int(fresh(a)) + int(fresh(b))) / 2 + .25)
                            / np.sqrt(1 + visits[a] + visits[b]), q0, a, b)
                row = min(choices, key=utility)
                _, r, a, b = row
                history[r, a] = history[r, b] = t
                recent.append((t, a, b))
                visits.update((a, b))
            drawn[arm].add(row[1:])
            result[arm].append(row[1:])
    return result


def contract():
    obs = np.array([[t,k] for t in range(4) for k in range(1,5)])
    raw = np.tile([[1.,.01,-.01,-.4],[.2,-.12,.1,-.3]], (1,4))
    ty = np.ones(len(obs), dtype=int)
    qt = [1,1]
    clock = [(0,0,2),(1,0,2),(2,0,2),(3,0,2)]
    small = nominate(obs[:8],raw[:,:8],ty[:8],qt,clock[:2],'test',2)
    long = nominate(obs,raw,ty,qt,clock,'test',2)
    assert all(small[a] == long[a][:2] for a in ARMS)
    assert long['MARGIN'] == [(0,2,3)] * 4
    assert len(set(long['NOVEL'])) > 1
    assert all(2 in item[1:] for item in long['FOCAL'])
    assert nominate(obs,raw,ty,[2,2],clock,'test',2)['NOVEL'] == [None] * 4
    print('PASS source boundary, eligible types, chronological prefix and novelty',flush=True)


def plan_unit(proof):
    guard = run.gaze.generation_guard()
    data = verified(proof)
    assert not data['GT_open_attempts']
    d, v = (data['unit']['task'][k] for k in ('pair','video'))
    source,target = run.gaze.PAIRS[d]
    md = run.gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    bank = run.gaze.margin_bank(target,source)
    ep = [e for e in run.gaze.metadata(target)['episodes'] if e['video_id'] == v]
    assert [e['expression_id'] for e in ep] == [e['expression_id'] for e in md['episodes']]
    raw = np.stack([bank[e['start']:e['stop']] for e in ep])
    clock = [(t,q,k) for t,q,k,*_ in data['paid']]
    assert clock == sorted(clock,key=lambda x:x[0])
    if target == 'KITTI-V2':
        ty = typed_candidates(md['videos'][v])[0]
        qt = np.asarray([intent(e['query_text'])[0] for e in md['episodes']])
    else:
        ty = np.ones(len(obs),dtype=int)
        qt = np.ones(len(ep),dtype=int)
    fps = run.archive.FPS[target]
    stop = (int(obs[0,0]) + int(obs[-1,0])) // 2
    early = obs[:,0] <= stop
    prefix = [r for r in clock if r[0] <= stop]
    key = f'{d}/{v}'
    full = nominate(obs,raw,ty,qt,clock,key,fps)
    replay = nominate(obs[early],raw[:,early],ty[early],qt,prefix,key,fps)
    assert all(results[:len(prefix)] == replay[a] for a,results in full.items())
    f = OUT/'schedule'/key/'sealed.json'
    schedule = {arm: [[t,*edge] for (t,_,_),edge in zip(clock,rows,strict=True) if edge is not None]
                for arm,rows in full.items()}
    assert not guard
    write(f,dict(key=key,source=proof,clock=clock,arcs=schedule,GT_open_attempts=0,future_frames=0,
                 cost_upper={a:96*len(rows) for a,rows in schedule.items()},queries=len(ep),
                 query_types=qt.tolist(),prefix=stop))
    return key,pinned(f)


def plan():
    guard = run.gaze.generation_guard()
    start = perf_counter()
    contract()
    archive = run.archive.OUT/'before_GT.json'
    source = read(archive)
    assert len(source['plans']) == 148 and not source['GT_open_attempts']
    assert all(sha(Path(f)) == h for f,h in source['margin_hashes'].items())
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(plan_unit,source['plans'].items()))
    total = Counter()
    for pin in units.values():
        r = verified(pin)
        total.update(slots=len(r['clock']),queries=r['queries'])
        total.update({a:len(arc) for a,arc in r['arcs'].items()})
    assert total['slots'] == 14038 and total['queries'] == 3506 and not guard
    write(OUT/'before_GT.json',dict(units=units,protocol=pinned(PROTOCOL),clock_source=pinned(archive),
                                    counts=dict(total),seconds=perf_counter()-start,GT_open_attempts=0))
    print('CLOCK SEALED',dict(total),flush=True)


def max_swaps(edges):
    if len(edges) < 2:
        return len(edges)
    r = {x:i for i,x in enumerate(sorted({a for a,_ in edges}))}
    c = {x:i for i,x in enumerate(sorted({b for _,b in edges}))}
    rr,cc = zip(*[(r[a],c[b]) for a,b in edges],strict=True)
    graph = csr_matrix((np.ones(len(edges),dtype=np.int8),(rr,cc)),shape=(len(r),len(c)))
    return int((maximum_bipartite_matching(graph,perm_type='column') >= 0).sum())


def count_limits(obs, parent, truth):
    starts = np.r_[0, np.flatnonzero(np.diff(obs[:, 0])) + 1]
    missing = np.add.reduceat(truth & ~parent, starts, axis=1)
    surplus = np.add.reduceat(~truth & parent, starts, axis=1)
    possible = np.minimum(missing, surplus)
    return dict(free_same_count=int(possible.sum()),
                needs_count_increase=int((missing - possible).sum()),
                needs_count_decrease=int((surplus - possible).sum()))


def reachable(obs, where, base, truth, arc, horizon, qt, ty):
    scheduled = defaultdict(list)
    for t,q,a,b in arc:
        scheduled[t].append((q,a,b))
    memory, objects = {}, {}
    seen = set()
    stats = Counter(panels=len(arc),physical_tracks=len({p for _,_,a,b in arc for p in (a,b)}),
                    query_tracks=len({(q,p) for _,q,a,b in arc for p in (a,b)}),
                    missed=int((truth & ~base).sum()),surplus=int((~truth & base).sum()))
    past_frame = None
    for t,ix in where.items():
        loc = {int(obs[i,1]):i for i in ix}
        if past_frame != t-1:
            memory.clear()
            objects.clear()
        changes = defaultdict(set)
        memory = {e:anchor for e,anchor in memory.items()
                  if t-anchor < horizon and e[1] in loc and e[2] in loc}
        objects = {k:anchor for k,anchor in objects.items() if t-anchor < horizon and k in loc}
        for (q,a,b),anchor in memory.items():
            i,j = loc[a],loc[b]
            if base[q,i] == base[q,j]:
                continue
            if base[q,j]:
                i,j = j,i
            stats['available'] += 1
            if truth[q,j]:
                seen.add((q,j))
            if truth[q,j] and not truth[q,i]:
                changes[q].add((i,j))
                old = (truth[q,where[anchor][np.searchsorted(obs[where[anchor],1],obs[i,1])]],
                       truth[q,where[anchor][np.searchsorted(obs[where[anchor],1],obs[j,1])]])
                stats['stale_eligible'] += not (not old[0] and old[1])
        stats['recovered'] += sum(max_swaps(edges) for edges in changes.values())
        for k in objects:
            i = loc[k]
            typed = qt == ty[i]
            stats['broad_missed'] += int((truth[:,i] & ~base[:,i] & typed).sum())
            stats['broad_surplus'] += int((~truth[:,i] & base[:,i] & typed).sum())
        for q,a,b in scheduled[t]:
            memory[(q, *sorted((a,b)))] = t
            objects[a] = objects[b] = t
        past_frame = t
    return dict(stats,reachable_missed=len(seen))


def oracle_unit(proof):
    from scripts.a800_face_proxy_risk import truth

    data = verified(proof)
    assert not data['GT_open_attempts'] and not data['future_frames']
    key = data['key']
    d,v = key.split('/')
    target = run.gaze.PAIRS[d][1]
    md = run.gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    # This arm reuses the complete independent F25 prediction pinned in the
    # existing boundary rank receipt. It is unavailable to the scheduler.
    p = previous.OUT/'predictions'/key/'sealed.json'
    past = verified((str(p),read(previous.OUT/'before_GT.json')['units'][str(p)]))
    origin = verified((str(previous.original.OUT/'units'/key/'sealed.json'),past['inputs']))
    base = run.official.fair.source_mask(origin['tasks']['BASE'],origin['pins']['BASE'],md)
    labels = truth(md,target,v)
    assert base.shape == labels.shape
    ty = typed_candidates(md['videos'][v])[0] if target == 'KITTI-V2' else np.ones(len(obs),int)
    where = run.gaze.by_frame(obs)
    results = {a:reachable(obs,where,base,labels,arc,run.archive.FPS[target],np.asarray(data['query_types']),ty)
               for a,arc in data['arcs'].items()}
    return key,results,count_limits(obs,base,labels)


def oracle():
    start = perf_counter()
    p = OUT/'before_GT.json'
    reg = read(p)
    assert len(reg['units']) == 148 and not reg['GT_open_attempts']
    assert pinned(PROTOCOL) == tuple(reg['protocol'])
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(oracle_unit,reg['units'].values()))
    combined = {d:{a:Counter() for a in ARMS} for d in run.gaze.PAIRS}
    limits = defaultdict(Counter)
    for key, arms, cap in rows:
        direction = key.split('/')[0]
        limits[direction].update(cap)
        for a,values in arms.items():
            combined[direction][a].update(values)
            assert values.get('recovered',0) <= cap['free_same_count']
            assert values['missed'] == cap['free_same_count'] + cap['needs_count_increase']
    sums = {a:sum(c[a]['recovered'] for c in combined.values()) for a in ARMS}
    gate = dict(focal=sums['NOVEL'] >= 2*sums['FOCAL'],random=sums['NOVEL'] >= 1.2*sums['RANDOM'],
                directions=sum(c['NOVEL']['recovered'] > c['FOCAL']['recovered'] for c in combined.values()))
    gate['admit'] = gate['focal'] and gate['random'] and gate['directions'] >= 4
    write(OUT/'oracle.json',dict(input=pinned(p),seconds=perf_counter()-start,totals=sums,
                                 by_direction=combined,units={k:arms for k,arms,_ in rows},gate=gate,
                                 offline_count_limits=dict(limits)))
    print('CLOCK REACH',sums,gate,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('contract','plan','oracle'))
    globals()[parser.parse_args().step]()
