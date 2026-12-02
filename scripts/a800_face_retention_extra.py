"""Sealed full-cohort consequence of extra direct evidence on optional retention."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts import a800_face_retention_review as review

live, bank = review.live, review.bank
OUT = review.OUT/'extra'
CUTS = {'NO_STRONG': .1, 'NO_MAJORITY': .5}
MODES = ('PARENT', 'RETAIN_ONLY', *CUTS)


def patch(obs, parent, retained, addresses, horizon):
    candidates = retained & ~parent
    affected = {method: np.zeros_like(candidates) for method in CUTS}
    exposed = np.zeros_like(candidates)
    for q, tr, frame, probability in addresses:
        selected = np.flatnonzero((obs[:, 1] == tr) & (obs[:, 0] >= frame) &
                                  (obs[:, 0] <= frame+horizon))
        cols = selected[candidates[q, selected]]
        exposed[q, cols] = True
        for method, cutoff in CUTS.items():
            if probability < cutoff:
                affected[method][q, cols] = True
    return {m: retained & ~removed for m, removed in affected.items()}, exposed


def contract():
    obs = np.array([(f, tr) for f in range(1, 7) for tr in (1, 2)])
    p = np.zeros((2, len(obs)), bool)
    p[1, 4] = True
    h = np.ones_like(p)
    out, x = patch(obs, p, h, [(1, 1, 2, .05), (0, 2, 5, .4)], 2)
    assert x.sum() == 4
    assert np.flatnonzero(~out['NO_STRONG'][1]).tolist() == [2, 6]
    assert np.flatnonzero(~out['NO_MAJORITY'][0]).tolist() == [9, 11]
    assert all(not (p & ~m).any() for m in out.values())
    print('PASS past unaffected, original members protected, and expiry', flush=True)


def unit(arg):
    folder, digest, answers = arg
    guard = bank.generation_guard()
    d, v = folder.parts[-2:]
    model, target = bank.PAIRS[d]
    source = folder/'sealed.json'
    assert live.sha(source) == digest
    entry = bank.read(source)
    task = {t['method']: t for t in entry['tasks']+entry['reuse']}
    md = live.subset_metadata(target, v)
    obs = np.asarray(md['videos'][v]['observations'])
    parent, retained = (review.history.original.reference.mask_from_seal(Path(task[m]['folder']), md)
                        for m in MODES[:2])
    ids = {r['expression_id']: i for i, r in enumerate(md['episodes'])}
    probes = [(ids[r['review']['query_id']], r['review']['track_id'], r['frame'],
               r['answers']['review']['yes_probability_fp32']) for r in answers]
    horizon = 2*FPS[target]
    masks, exposed = patch(obs, parent, retained, probes, horizon)
    cutoff = (int(obs[:, 0].min())+int(obs[:, 0].max()))//2
    keep = obs[:, 0] <= cutoff
    prefix, prefix_exposed = patch(obs[keep], parent[:, keep], retained[:, keep],
                                   [a for a in probes if a[2] <= cutoff], horizon)
    np.testing.assert_array_equal(prefix_exposed, exposed[:, keep])
    dest = OUT/'units'/d/v
    stats = dict(exposed=int(exposed.sum()), retained=int((retained & ~parent).sum()), extra=len(probes))
    new = []
    for method, mask in masks.items():
        np.testing.assert_array_equal(prefix[method], mask[:, keep])
        assert not (parent & ~mask).any()
        root = dest/method
        live.seal_mask(root, md, mask.ravel(), target=target, model=model, method=method,
                       GT_open_attempts=len(guard))
        new.append(dict(pair=d, video=v, method=method, folder=str(root)))
        stats[method] = int((retained & ~mask).sum())
    assert not guard
    bank.atomic_json(dest/'sealed.json', dict(tasks=new, reused=[task[m] for m in MODES[:2]],
                         parent=digest, stats=stats, queries=len(ids), gt=0))
    return str(dest), live.sha(dest/'sealed.json')


def generate():
    started = perf_counter()
    guard = bank.generation_guard()
    src = review.OUT/'before_GT.json'
    approved = bank.read(src)
    assert not approved['GT_open_attempts']
    rows = defaultdict(list)
    for name, digest in approved['files'].items():
        f = Path(name)
        assert live.sha(f) == digest
        for r in bank.read(f)['rows']:
            rows[r['pair'], r['video']].append(r)
    ext = review.history.OUT/'before_GT.json'
    old = bank.read(ext)
    plan = bank.read(review.OUT/'plan.json')
    assert live.sha(ext) == plan['retention'] and live.sha(review.OUT/'plan.json') == approved['plan']
    todo = [(p, digest, rows[tuple(p.parts[-2:])]) for name, digest in old['units'].items()
            for p in [Path(name)]]
    with ProcessPoolExecutor(12) as pool:
        folders = dict(pool.map(unit, todo))
    units = [bank.read(Path(f)/'sealed.json') for f in folders]
    assert len(units) == 148 and sum(s['queries'] for s in units) == 3506
    assert sum(s['stats']['extra'] for s in units) == approved['pairs'] and not guard
    tasks = [t for u in units for t in u['tasks']]
    assert len(tasks) == 296
    bank.atomic_json(OUT/'before_GT.json', dict(units=folders, tasks=tasks, grade=live.sha(src),
                    queries=3506, GT_open_attempts=0, seconds=perf_counter()-started))
    print(len(tasks), 'masks sealed', flush=True)


def measure_unit(arg):
    from scripts.a800_face_proxy_risk import truth

    d, v, unit = arg
    md = live.subset_metadata(bank.PAIRS[d][1], v)
    labels = truth(md, bank.PAIRS[d][1], v)
    tasks = {r['method']: r for r in unit['tasks']+unit['reused']}
    full = review.history.original.reference.mask_from_seal(Path(tasks['RETAIN_ONLY']['folder']), md)
    stats = {}
    for method in CUTS:
        mask = review.history.original.reference.mask_from_seal(Path(tasks[method]['folder']), md)
        removed = full & ~mask
        stats[method] = Counter(removed=int(removed.sum()), tp=int((removed & labels).sum()),
                                fp=int((removed & ~labels).sum()))
    cluster = live.recording(v) if d in ('C3', 'C4') else v
    return d, cluster, tasks, np.stack([live.official([tasks[m]]) for m in MODES]), unit['stats'], stats


def evaluate():
    src = OUT/'before_GT.json'
    sealed = bank.read(src)
    assert not sealed['GT_open_attempts']
    live.official_part(src, OUT/'official.json')
    jobs = []
    for f, digest in sealed['units'].items():
        root = Path(f)
        s = root/'sealed.json'
        assert live.sha(s) == digest
        jobs.append((*root.parts[-2:], bank.read(s)))
    groups = defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for d, *rest in pool.map(measure_unit, jobs):
            groups[d].append(rest)
    result, draws = {}, defaultdict(list)
    for d, rr in sorted(groups.items()):
        tasks, clusters, counts = defaultdict(list), defaultdict(list), defaultdict(Counter)
        coverage = Counter()
        for video, t, stat, footprint, removed in rr:
            clusters[video].append(stat)
            coverage.update(footprint)
            for method in MODES:
                tasks[method].append(t[method])
            for method in CUTS:
                counts[method].update(removed[method])
        values = np.stack([sum(clusters[key]) for key in sorted(clusters)])
        h = live.hota(values.sum(0))
        official = {m: live.metrics(tasks[m]) for m in MODES}
        error = float(np.max(abs(h-np.array([official[m]['HOTA'] for m in MODES]))))
        assert error <= 1e-10
        n = len(values)
        use = np.random.RandomState(0).randint(n, size=(2000, n))
        bootstrap = live.hota(values[use].sum(1))
        changes = {}
        for i, m in enumerate(MODES[2:], start=2):
            change = bootstrap[:, i]-bootstrap[:, 1]
            draws[m].append(change)
            changes[m] = dict(delta=float(h[i]-h[1]), ci=np.quantile(change, [.025, .975]).tolist() if n > 4 else None)
        result[d] = dict(official=official, coverage=coverage, removed=counts, effects=changes,
                         clusters=n, error=error)
        print(d, [round(x, 5) for x in h], dict(coverage), flush=True)
    mean = {m: float(np.mean([v['official'][m]['HOTA'] for v in result.values()])) for m in MODES}
    intervals = {m: np.quantile(np.mean(v, axis=0), [.025, .975]).tolist() for m, v in draws.items()}
    bank.atomic_json(bank.PUBLIC/(review.NAME+'_EXTRA.json'), dict(directions=result, mean=mean,
        intervals=intervals, seal=live.sha(src), extra_questions=sum(r['coverage']['extra'] for r in result.values())))
    print(mean, intervals, flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('contract', 'generate', 'evaluate'))
    globals()[ap.parse_args().stage]()
