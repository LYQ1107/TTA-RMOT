"""Measure how much of a roster's lifetime can be reached from early, paid slots."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts import a800_face_retention_review as review

bank, live = review.bank, review.live
OUT = review.OUT.parent/'face_first_admission_clock_20261202'
HORIZONS = (2, 8)


def nominate(obs, parent, ids, texts, journal, age_limit):
    frames = review.history.original.reference.frame_index(obs)
    admitted, asked, selected = {}, set(), set()
    result = []
    for f, cols in frames.items():
        f = int(f)
        tracks = set(map(int, obs[cols, 1]))
        current = journal.get(f, [])
        in_batch = {(ids[a['query_id']], a['track_id']) for a in current}
        if current and len(result) < review.LIMIT:
            reachable = [(q, tr, old) for (q, tr), old in admitted.items()
                         if 1 <= f-old <= age_limit and tr in tracks and
                         (q, tr) not in asked and (q, tr) not in in_batch and (q, tr) not in selected]
            options = []
            for idx, donor in enumerate(current):
                route = review.classify_semantic_cortical_route(donor['query_text'], donor['view'])[0]
                for q, tr, admitted_at in reachable:
                    r = review.classify_semantic_cortical_route(texts[q]['query_text'], donor['view'])[0]
                    if r == route:
                        options.append((q != ids[donor['query_id']], f-admitted_at, q, tr, -idx))
            if options:
                _, age, q, tr, ind = min(options)
                result.append(dict(frame=f, query=q, track=tr, admitted_at=f-age,
                                   donor=current[-ind]))
                selected.add((q, tr))
        asked.update(in_batch)
        for q, i in zip(*np.nonzero(parent[:, cols]), strict=True):
            admitted.setdefault((int(q), int(obs[cols[i], 1])), f)
    return result


def footprint(obs, shape, plan, fps):
    outputs = {s: np.zeros(shape, bool) for s in HORIZONS}
    for row in plan:
        f, tr, q = row['frame'], row['track'], row['query']
        for h, dest in outputs.items():
            cols = np.flatnonzero((obs[:, 1] == tr) & (obs[:, 0] >= f) & (obs[:, 0] <= f+h*fps))
            dest[q, cols] = True
    return outputs


def contract():
    obs = np.array([(t, i) for t in range(5) for i in (1, 2)])
    a = dict(query_id='red', query_text='person dressed in red')
    donor = dict(a, view='CROP', track_id=2, frame_id=2)
    journal = {2: [donor]}
    roster = np.zeros((1, 10), bool)
    roster[0, 2] = True
    k = nominate(obs, roster, {'red': 0}, [a], journal, 1)
    assert k == [dict(frame=2, query=0, track=1, admitted_at=1, donor=donor)]
    roster[0, 0] = True
    assert not nominate(obs, roster, {'red': 0}, [a], journal, 1)
    roster[0, 0] = roster[0, 2] = False
    roster[0, 4] = True
    assert not nominate(obs, roster, {'red': 0}, [a], journal, 1)
    assert footprint(obs, (1, 10), k, 1)[2].sum() == 3
    print('PASS first-admission, deadline, and nonretroactive evidence footprints', flush=True)


def build(job):
    guard = bank.generation_guard()
    u, pin, path, seal = job
    d, v, t = (u[k] for k in ('pair', 'video', 'target'))
    f = path/'sealed.json'
    assert live.sha(f) == seal
    entry = bank.read(f)
    tasks = {r['method']: Path(r['folder']) for r in entry['tasks']+entry['reuse']}
    assert live.sha(tasks['PARENT']/'predictions_seal.json') == pin['parent_sha']
    md = live.subset_metadata(t, v)
    obs = np.asarray(md['videos'][v]['observations'])
    parent, retained = (review.history.original.reference.mask_from_seal(tasks[k], md)
                         for k in ('PARENT', 'RETAIN_ONLY'))
    e = md['episodes']
    texts = [{k: row[k] for k in ('query_id', 'query_text')} for row in u['texts']]
    ids = {r['query_id']: i for i, r in enumerate(texts)}
    assert list(ids) == [r['expression_id'] for r in e]
    path = Path(pin['journal'])
    assert live.sha(path) == pin['journal_sha']
    bought = defaultdict(list)
    for item in bank.read(path):
        assert max(item['causal_frames']) <= item['frame_id']
        bought[item['frame_id']].append(item)
    fps = FPS[t]
    half = (int(obs[:, 0].min())+int(obs[:, 0].max()))//2
    prefix = obs[:, 0] <= half
    limited = {frame: a for frame, a in bought.items() if frame <= half}
    first = nominate(obs, parent, ids, texts, bought, fps//2)
    short = nominate(obs[prefix], parent[:, prefix], ids, texts, limited, fps//2)
    assert short == [row for row in first if row['frame'] <= half]
    late = [dict(frame=r['frame'], query=ids[r['review']['query_id']], track=r['review']['track_id'])
            for r in u['rows']]
    n = min(len(first), len(late))
    plans = {'FIRST': first, 'LATE': late, 'FIRST_MATCHED': first[:n], 'LATE_MATCHED': late[:n]}
    coverage = {}
    for method, plan in plans.items():
        result = {}
        for hor, mask in footprint(obs, parent.shape, plan, fps).items():
            result[hor] = dict(parent=int((mask & parent).sum()), extended=int((mask & retained & ~parent).sum()),
                               possible=int(mask.sum()))
        coverage[method] = dict(requests=len(plan), horizons=result)
    assert not guard
    return dict(pair=d, video=v, target=t, selection=plans, counts=coverage, input=seal)


def generate():
    start = perf_counter()
    guard = bank.generation_guard()
    src = review.OUT/'plan.json'
    rr = bank.read(src)
    old = review.history.OUT/'before_GT.json'
    assert not rr['GT_open_attempts'] and rr['retention'] == live.sha(old)
    master = bank.read(old)
    pinned = {tuple(Path(f).parts[-2:]): (Path(f), h) for f, h in master['units'].items()}
    pins, clock = review.history.original.reference.pins()
    assert rr['frozen_clock'] == clock
    cases = {(c['pair'], c['evaluated_video']): c for c in live.cohort('full')}
    jobs = []
    for u in rr['units']:
        k = u['pair'], u['video']
        c = cases[k]
        q = Path(c['temporal_queries'])
        assert live.sha(q) == c['temporal_queries_sha256']
        jobs.append((dict(u, texts=bank.read(q)['queries']), pins[k], *pinned[k]))
    with ProcessPoolExecutor(12) as pool:
        fulfilled = list(pool.map(build, jobs))
    assert len(fulfilled) == 148 and not guard
    OUT.mkdir(exist_ok=True, parents=True)
    plan = OUT/'sealed.json'
    bank.atomic_json(plan, dict(units=fulfilled, input=live.sha(src), GT_open_attempts=0, wall=perf_counter()-start))
    stats = defaultdict(Counter)
    for u in fulfilled:
        for m, item in u['counts'].items():
            stats[(u['pair'], m)]['requests'] += item['requests']
            for h, k in item['horizons'].items():
                stats[(u['pair'], m)].update({f'{name}_{h}s': n for name, n in k.items()})
    summary = {d:{m: item for (p, m), item in stats.items() if p==d} for d in sorted(bank.PAIRS)}
    bank.atomic_json(bank.PUBLIC/'face_first_admission_clock_20261202.json',
                     dict(summary=summary, sha=live.sha(plan), path=str(plan), GT_open_attempts=0))
    for d, m in summary.items():
        print(d, dict(m), flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('contract', 'generate'))
    globals()[ap.parse_args().stage]()
