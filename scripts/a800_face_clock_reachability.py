"""Estimate how many existing KITTI selection errors the paid clock can directly reach."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sqlite3
from math import inf
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from scripts import a800_face_boundary_value as value

OUT = value.OUT.with_name('face_clock_reachability_20261204')
ledger, gaze, official = value.ledger, value.gaze, value.official
read, write, pin, verify = value.read, value.write, value.pin, value.verify
ARMS = ('ORACLE_FILL', 'ORACLE_FIXED')


def intervals(obs, roots, prices, payloads, fps):
    tracks = ledger.focus.lifetime.tracks(obs)
    times = {k: obs[ix, 0] for k, ix in tracks.items()}
    gaps = {k: np.r_[np.flatnonzero(np.diff(t) != 1)+1, len(t)] for k, t in times.items()}
    locks = defaultdict(list)
    for t, cells in sorted(roots.items()):
        for q, k in cells:
            locks[q, k].append(t)
    records = []
    for t, k, view, queries in sorted(payloads):
        time = times[k]
        at = int(np.searchsorted(time, t))
        assert time[at] == t
        ends = int(gaps[k][np.searchsorted(gaps[k], at, side='right')])
        windows = []
        for q in queries:
            stops = locks[q, k]
            assert t not in stops
            before = bisect_right(stops, t)
            following = stops[before] if before < len(stops) else inf
            stop = min(ends, int(np.searchsorted(time, min(t+10*fps, following))))
            assert stop > at
            windows.append((q, at, stop))
        records.append((t, k, view, prices[view], windows))
    return records


def bound(gain, events, credit):
    # Keep an explicit balance variable per used frame. This represents all prefix
    # constraints in O(frames + purchases) nonzero entries.
    clock = sorted(set(credit) | {r[0] for r in events})
    if not clock:
        return 0.
    index = {t: i for i,t in enumerate(clock)}
    n = len(events)
    frame = np.arange(len(clock))
    eq = coo_matrix((np.r_[[r[3] for r in events], np.ones(len(clock)), -np.ones(len(clock)-1)],
                    (np.r_[[index[r[0]] for r in events], frame, frame[1:]],
                     np.r_[np.arange(n), n+frame, n+frame[:-1]])),
                    shape=(len(clock), n+len(clock))).tocsr()
    fit = linprog(-np.r_[gain, np.zeros(len(clock))], A_eq=eq,
                  b_eq=[credit.get(t, 0) for t in clock],
                  bounds=[(0, 1)]*n+[(0, None)]*len(clock), method='highs')
    assert fit.success, fit.message
    return max(0., -float(fit.fun))


def contract():
    obs = np.array([[1, 2], [2, 2], [3, 2], [6, 2], [7, 2]])
    a = intervals(obs, {3: {(0, 2): .5}}, {'crop': 100},
                  [(1, 2, 'crop', (0, 1)), (6, 2, 'crop', (1,))], 1)
    assert a == [(1,2,'crop',100,[(0,0,2),(1,0,3)]),(6,2,'crop',100,[(1,3,5)])]
    assert abs(bound([100, 2], a, {6: 50})-1) < 1e-8
    assert abs(bound([100, 2], a, {1: 50, 6: 50})-51) < 1e-8
    print('PASS horizon stops, absence gap, lock precedence, fractional carry and no future borrowing', flush=True)


def scope_data(key, src):
    line, f, c = src
    card, md, obs, base, raw, attrs, groups, fps, books, roots, mid = value.prepare_stream(dict(line,key=key),f,c)
    return card, md, obs, base, raw, groups, fps, books, roots, mid


def scope_unit(job):
    key, line, f, c = job
    guard = gaze.generation_guard()
    _, _, obs, _, _, _, fps, books, roots, mid = scope_data(key, (line,f,c))
    jobs = value.records(books['focus'], books['crop'])
    queue = [(t, *row) for t, rows in jobs.items() for row in rows]
    full = intervals(obs, roots, value.PRICES, queue, fps)
    short = intervals(obs[obs[:,0]<=mid], roots, value.PRICES, [r for r in queue if r[0]<=mid], fps)
    small = ledger.focus.lifetime.tracks(obs[obs[:,0]<=mid])
    prefix = [(t,k,v,c,[(q,at,min(stop,len(small[k]))) for q,at,stop in win])
              for t,k,v,c,win in full if t<=mid]
    assert short == prefix and not guard
    p = OUT/'scope'/key/'seal.json'
    write(p, dict(key=key, source=[line,f,c], scheduled=full, release=value.common_credit(books['focus'],books['crop']),
                  GT_open_attempts=0, prefix=True))
    return pin(p)


def prepare():
    start = perf_counter()
    guard = gaze.generation_guard()
    a = ledger.AUDIT/'RESULT.json'
    f = ledger.focus.OUT/'confirm'/'tracking'/'before_GT.json'
    c = ledger.crop.OUT/'tracking'/'before_GT.json'
    fs, cs = map(ledger.sources, (f,c))
    jobs = [(key,line,fs[key],cs[key]) for key,line in read(a)['units'].items() if key[:2] in ('C2','C5')]
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(scope_unit, jobs))
    assert len(units)==8 and not guard
    write(OUT/'scope.json', dict(units=units, sources=dict(map(pin,(a,f,c,OUT/'PROTOCOL.md'))),
          phase='GT_FREE_SCOPE', GT_open_attempts=0, seconds=perf_counter()-start))
    print('SEALED GT-FREE SCOPE',len(units),flush=True)


def ideal_fixed(obs, raw, base, support, y):
    out = base.copy()
    recover = support & y & ~base
    reject = support & ~y & base
    for _, cols in gaze.by_frame(obs).items():
        for q in np.flatnonzero(recover[:,cols].any(1) & reject[:,cols].any(1)):
            hi = np.asarray(cols)[recover[q,cols]]
            lo = np.asarray(cols)[reject[q,cols]]
            n = min(len(hi),len(lo))
            enter = np.lexsort((obs[hi,1], -raw[q,hi]))[:n]
            leave = np.lexsort((obs[lo,1], raw[q,lo]))[:n]
            out[q,hi[enter]] = True
            out[q,lo[leave]] = False
        np.testing.assert_array_equal(out[:,cols].sum(1),base[:,cols].sum(1))
    return out


def oracle_unit(stamp):
    from scripts.a800_face_proxy_risk import truth

    x = verify(stamp)
    assert not x['GT_open_attempts']
    key = x['key']
    d,v = key.split('/')
    model,target = gaze.PAIRS[d]
    card,md,obs,base,raw,groups, *_ = scope_data(key, x['source'])
    y = truth(md,target,v)
    matched = base & y
    missing = ~base & y
    false = base & ~y
    tracks = ledger.focus.lifetime.tracks(obs)
    reach = np.zeros(base.shape,bool)
    weight = []
    for t,k,view,cost,win in x['scheduled']:
        m, f = 0, 0
        for q,lo,hi in win:
            j = tracks[k][lo:hi]
            assert obs[j[0],0]==t
            reach[q,j] = True
            m += np.count_nonzero(missing[q,j])
            f += np.count_nonzero(false[q,j])
        weight.append((m,f))
    release = {int(t):n for t,n in x['release'].items()}
    gain = np.asarray(weight, dtype=float)
    limits = dict()
    for field, objective, lost in (('missing',gain[:,0],missing),('false',gain[:,1],false),
                                   ('total',gain.sum(1),missing|false)):
        union = int((reach & lost).sum())
        frac = bound(objective, x['scheduled'], release)
        limits[field] = dict(union=union, fractional=frac, cap=min(union,frac),
                             all=int(lost.sum()))
    groupset = {}
    for a in ('side','heading','motion','other'):
        ix = groups==a
        groupset[a] = dict(missed=int(missing[ix].sum()), false=int(false[ix].sum()),
                           missed_reachable=int((reach[ix] & missing[ix]).sum()),
                           false_reachable=int((reach[ix] & false[ix]).sum()))
    ideal = np.where(reach,y,base)
    fixed = ideal_fixed(obs,raw,base,reach,y)
    fixed_pairs = int((fixed & ~base).sum())
    assert np.count_nonzero(fixed & ~y) == np.count_nonzero(false)-fixed_pairs
    assert np.count_nonzero(fixed & y) == np.count_nonzero(matched)+fixed_pairs
    tasks = {}
    for a,prediction in zip(ARMS,(ideal,fixed),strict=True):
        out = OUT/'oracle'/key/a
        gaze.seal_mask(out, md, prediction.ravel(), target=target, model=model, method=a,
                       GT_open_attempts=len(md['episodes']), status='SEALED_ORACLE_AFTER_GT',
                       extra=dict(offline_oracle_uses_GT=True, input_scope_sha=stamp[1],
                                  source_GT_open_attempts=0))
        tasks[a] = dict(pair=d,video=v,method=a,folder=str(out))
    located = OUT/'oracle'/key/'seal.json'
    book = {k: pin(Path(t['folder'])/'predictions_seal.json') for k,t in tasks.items()}
    write(located,dict(key=key, tasks=tasks, scope=stamp, pins=book, limits=limits,
         groups=groupset, fixed_pairs=fixed_pairs, budget=sum(release.values()), matches=int(matched.sum()),
         oracle=True, offline_oracle_uses_GT=True))
    print('ORACLE',key,'reachable',[limits[a]['union'] for a in ('missing','false')],
          'budget bound', [limits[a]['cap'] for a in ('missing','false')],flush=True)
    return pin(located)


def oracle():
    ledger.canonical_oracle()
    start = perf_counter()
    s = OUT/'scope.json'
    book = read(s)
    assert book['GT_open_attempts']==0
    assert all(ledger.focus.sha(f)==h for f,h in book['sources'].items())
    with ProcessPoolExecutor(8) as pool:
        done = dict(pool.map(oracle_unit, book['units'].items()))
    assert len(done)==8
    write(OUT/'before_eval.json',dict(units=done, scope=pin(s), oracle=True, seconds=perf_counter()-start))


def offline_cache():
    return OUT/'evaluation_empty.sqlite'


def evaluate():
    from scripts import a800_face_delayed_oracle as oracle_engine
    from scripts.a800_face_deferred_gaze import result

    with sqlite3.connect(offline_cache()) as db:
        db.execute('CREATE TABLE IF NOT EXISTS episodes(pair TEXT,seq TEXT,prediction TEXT,value BLOB)')
    oracle_engine.cache_path = offline_cache
    start = perf_counter()
    s = OUT/'before_eval.json'
    book = read(s)
    assert book['oracle'] and verify(book['scope'])['GT_open_attempts']==0
    tasks = defaultdict(list)
    units = {}
    for p,h in book['units'].items():
        x = verify((p,h))
        d = x['key'][:2]
        units[x['key']] = x
        for a, task in x['tasks'].items():
            assert x['pins'][a] == list(pin(Path(task['folder'])/'predictions_seal.json'))
            tasks[d,a].append(task)
    with ProcessPoolExecutor(16) as pool:
        paths = list(pool.map(oracle_engine.oracle_evaluate, [t for ts in tasks.values() for t in ts]))
    completion = {}
    for p in map(Path,paths):
        c = p/'official_completion.json'
        data = read(c)
        assert data['offline_oracle_uses_GT'] and data['status']=='PASS'
        assert data['prediction_seal_sha256']==ledger.focus.sha(p/'predictions_seal.json')
        assert data['detailed_sha256']==ledger.focus.sha(p/'results'/'pedestrian_detailed.csv')
        completion.update([pin(c)])
    base_path = value.OUT/'RESULT.json'
    base = read(base_path)['result']['metrics']['native']
    metrics = {d: {'BASE':values['BASE']} for d,values in base.items()}
    for (d,a),tt in tasks.items():
        m, _, err = result(tt)
        assert err==0.
        metrics[d][a] = m
    print('ORACLE OFFICIAL', {d:{a:m['HOTA'] for a,m in r.items()} for d,r in metrics.items()}, flush=True)
    write(OUT/'RESULT.json',dict(units=units, metrics=metrics, completion=completion,
          predictions=pin(s), base=pin(base_path), exact_recompute_error=0.,
          GT_open_attempts_scope=0, offline_oracle_uses_GT=True, eval_seconds=perf_counter()-start))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('contract','prepare','oracle','evaluate'))
    globals()[parser.parse_args().stage]()
