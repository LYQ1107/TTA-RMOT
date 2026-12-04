"""Replay direct scores with protected formal rows and sealed official evaluation."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

import a800_face_direct_tree as s

OUT = s.OUT
METHODS = ('OLD_POINT', 'OLD_HOLD', 'OLD_FIXED', 'TREE_POINT', 'TREE_HOLD', 'TREE_FIXED', 'BASE_AT_HOLD')


def events(rows, historic):
    summed = defaultdict(lambda: defaultdict(list))
    for r in rows:
        scores = r['arms']['K4']['answers'] if historic else r['answers']
        for j, q, p in scores:
            summed[r['frame']][q, r['tracks'][j]].append(p)
    return {t: {key: mean(ps) for key, ps in frame.items()} for t, frame in summed.items()}


def select(scores, p):
    keep = scores.copy()
    keep[p >= .9] = True
    keep[p <= .1] = False
    return keep


def by_query(active, scores, protected):
    groups = defaultdict(list)
    for (q, k), p in scores.items():
        if (q, k) not in protected:
            groups[q].append((active[k], k, p))
    for q, options in groups.items():
        ix, ids, p = zip(*options, strict=True)
        yield q, np.asarray(ix), np.asarray(ids), np.asarray(p)


def replay(obs, base, raw, roots, tape, fps, name, count_match=False):
    out = {name + '_' + arm: base.copy() for arm in ('POINT', 'HOLD', 'FIXED')}
    point, hold, fixed = out.values()
    if count_match:
        at_hold = out['BASE_AT_HOLD'] = base.copy()
    before = set()
    previous = None
    history = {}
    for t, col in s.gaze.by_frame(obs).items():
        active = {int(obs[j, 1]): int(j) for j in col}
        if previous is None or t != previous + 1:
            history.clear()
        else:
            for missing in before - active.keys():
                history.pop(missing, None)
        previous, before = t, set(active)
        protected = roots.get(t, set())
        fresh = tape.get(t, {})
        for (q, k), p in fresh.items():
            history.setdefault(k, {})[q] = (t, p)
        for q, where, _, p in by_query(active, fresh, protected):
            point[q, where] = select(base[q, where], p)
        retained = {}
        for k, entries in history.items():
            for q, (when, p) in list(entries.items()):
                if t - when > fps:
                    del entries[q]
                else:
                    retained[q, k] = p
        for q, where, ids, p in by_query(active, retained, protected):
            selected = base[q, where]
            hold[q, where] = keep = select(selected, p)
            n = int(selected.sum())
            if 0 < n < len(where):
                fixed[q, where] = False
                fixed[q, where[np.lexsort((ids, -p))[:n]]] = True
            if count_match and n != keep.sum():
                unlocked = np.asarray([i for k, i in active.items() if (q, k) not in protected], dtype=int)
                need = int(base[q, unlocked].sum() + keep.sum()) - n
                order = np.lexsort((obs[unlocked, 1], -raw[q, unlocked], ~base[q, unlocked]))
                at_hold[q, unlocked] = False
                at_hold[q, unlocked[order[:need]]] = True
        np.testing.assert_array_equal(fixed[:, col].sum(1), base[:, col].sum(1))
        if count_match:
            np.testing.assert_array_equal(at_hold[:, col].sum(1), hold[:, col].sum(1))
        for q, k in protected:
            if k in active:
                assert all(x[q, active[k]] == base[q, active[k]] for x in out.values())
    return out


def contract():
    obs = np.array([(1, 1), (1, 2), (2, 1), (2, 2), (3, 2), (4, 1), (4, 2)])
    base = np.array([[False, True, False, True, True, False, True]])
    raw = np.zeros_like(base, dtype=float)
    tape = {1: {(0, 1): .95, (0, 2): .02}}
    roots = {2: {(0, 2)}}
    out = replay(obs, base, raw, roots, tape, 2, 'TREE', True)
    np.testing.assert_array_equal(out['TREE_POINT'], [[True, False, False, True, True, False, True]])
    np.testing.assert_array_equal(out['TREE_HOLD'], [[True, False, True, True, False, False, True]])
    np.testing.assert_array_equal(out['TREE_FIXED'], [[True, False, False, True, True, False, True]])
    np.testing.assert_array_equal(out['BASE_AT_HOLD'], [[False, True, True, True, False, False, True]])
    short = replay(obs[:4], base[:, :4], raw[:, :4], roots, tape, 2, 'TREE', True)
    for k, mask in out.items():
        np.testing.assert_array_equal(short[k], mask[:, :4])
    print('PASS matched counts, uninterrupted hold, protected observed candidate and prefix', flush=True)


def evidence(key, design, answers, anchor):
    planned = s.verify(design)
    source = s.verify(planned['source'])
    old = s.verify(planned['previous'])
    new = s.verify(answers)
    assert planned['key'] == key and new['plan'] == design and not new['GT_open_attempts']
    d, v, _, target, md, obs, _, raw = s.prior.metadata(source)
    base_seal = s.verify(anchor)
    parent, sha = base_seal['tasks']['BASE'], base_seal['pins']['BASE']
    base = s.official.fair.source_mask(parent, sha, md)
    roots = defaultdict(set)
    for t, q, k, *_ in s.verify(source['clock'])['paid']:
        roots[t].add((q, k))
    return planned, old, new, d, v, target, md, obs, raw, base, parent, sha, roots, source['prefix_cut']


def generate_unit(job):
    guard = s.gaze.generation_guard()
    key, design, answers, anchor = job
    plan, old, new, d, v, target, md, obs, raw, base, parent, sha, roots, stop = evidence(*job)
    fps = s.archive.FPS[target]
    limited = obs[:, 0] <= stop
    outputs = {}
    for name, k4, receipt in (('OLD', True, old), ('TREE', False, new)):
        tape = events(s.verify(receipt['rows']), k4)
        full = replay(obs, base, raw, roots, tape, fps, name, not k4)
        early = replay(obs[limited], base[:, limited], raw[:, limited], roots,
                       {t: x for t, x in tape.items() if t <= stop}, fps, name, not k4)
        for arm, mask in full.items():
            np.testing.assert_array_equal(mask[:, limited], early[arm])
        outputs.update(full)
    dest = OUT / 'tracking' / 'masks' / key
    card = dict(unit=dict(case=dict(pair=d, evaluated_video=v)), baseline_sha=sha)
    tasks = dict(BASE=parent)
    aliases = {np.packbits(base).tobytes(): parent}
    for name, x in outputs.items():
        bits = np.packbits(x).tobytes()
        if bits not in aliases:
            aliases[bits] = s.official.compact.save_mask(dest / name, md, x.ravel(), card, name, parent)
        tasks[name] = aliases[bits]
    assert not guard
    return s.official.seal(dest, dict(key=key, tasks=tasks, audit=dict(design=design, answers=answers,
                           base=anchor, queries=len(md['episodes']), prefix=True, GT_open_attempts=0)))


def generate():
    start = perf_counter()
    path, tape, anchor = OUT / 'plan.json', OUT / 'evidence.json', s.BASE / 'tracking' / 'before_GT.json'
    design, evidence = s.read(path), s.read(tape)
    assert evidence['passed'] and not evidence['GT_open_attempts']
    authorities = {f'{Path(p).parent.parent.name}/{Path(p).parent.name}': (p, sha)
                   for p, sha in s.read(anchor)['units'].items()}
    assert set(authorities) == set(design['units']) == set(evidence['units'])
    tasks = [(k, p, evidence['units'][k], authorities[k]) for k, p in design['units'].items()]
    with ProcessPoolExecutor(18) as pool:
        units = dict(pool.map(generate_unit, tasks))
    assert len(units) == 148 and sum(s.verify(x)['audit']['queries'] for x in units.items()) == 3506
    dst = OUT / 'tracking' / 'before_GT.json'
    s.write(dst, dict(units=units, totals=dict(videos=148, queries=3506),
                     sources=dict(map(s.pin, (path, tape, anchor, OUT / 'PROTOCOL.md'))),
                     seconds=perf_counter() - start, GT_open_attempts=0))
    print('SEALED PREDICTIONS', len(units), flush=True)


def diagnostic(job):
    from scripts.a800_face_proxy_risk import truth
    info = s.verify(job)
    key = info['key']
    audit = info['audit']
    plan, old, new, d, v, target, md, obs, raw, base, *_ = evidence(key, audit['design'], audit['answers'],
                                                                    audit['base'])
    scores = defaultdict(Counter)
    gt = truth(md, target, v)
    covered = set()
    historical = set()
    for pilot, row in zip(s.verify(old['rows']), s.verify(new['rows']), strict=True):
        ix = row['cols']
        ids = row['tracks']
        assert (row['frame'], ix) == (pilot['frame'], pilot['cols'])
        previous = defaultdict(dict)
        for j, q, p in pilot['arms']['K4']['answers']:
            historical.add((q, ix[j]))
            previous[q][j] = p
        current = defaultdict(dict)
        for j, q, p in row['answers']:
            covered.add((q, ix[j]))
            current[q][j] = p
        for q, group in current.items():
            if len(group) != 4:
                continue
            flags = gt[q, ix]
            k, pos = int(base[q, ix].sum()), int(flags.sum())
            both = len(previous[q]) == 4
            metrics = {'SOURCE': raw[q, ix], 'TREE': np.array([group[j] for j in range(4)])}
            if both:
                metrics['K4'] = np.array([previous[q][j] for j in range(4)])
            for name, vals in metrics.items():
                pair = vals[flags, None] - vals[None, ~flags]
                order = np.lexsort((ids, -vals))
                cat = 'shared_' if both else 'extra_'
                scores[cat + name].update(lists=1, mixed=int(0 < pos < 4), pairs=pos * (4 - pos),
                    valid=float((pair > 0).sum() + .5 * (pair == 0).sum()), k=k,
                    k_hits=int(flags[order[:k]].sum()), gt=pos)
            scores['shared_BASE' if both else 'extra_BASE'].update(k=k, k_hits=int((base[q, ix] & flags).sum()))
    assert historical <= covered
    for name, pairs in (('archived', historical), ('tree', covered), ('new', covered - historical)):
        scores['coverage'].update({name: len(pairs), name + '_gt': sum(bool(gt[q, j]) for q, j in pairs),
                               name + '_baseline_missed': sum(bool(gt[q, j] and not base[q, j]) for q, j in pairs)})
    for name in METHODS:
        task = info['tasks'][name]
        pred = s.official.fair.source_mask(task, info['pins'][name], md)
        add, remove = pred & ~base, base & ~pred
        n_a, n_r = int(add.sum()), int(remove.sum())
        t_a, t_r = int((add & gt).sum()), int((remove & gt).sum())
        scores[name].update(added=n_a, removed=n_r, gt_added=t_a, gt_removed=t_r,
                            fp_added=n_a - t_a, fp_removed=n_r - t_r)
    return key, scores


def evaluate():
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    root = OUT / 'tracking'
    pred = root / 'before_GT.json'
    out = s.official.evaluate(root, methods=METHODS, expected_units=148,
                             comparisons=(*((a, 'BASE') for a in METHODS), ('TREE_HOLD', 'OLD_HOLD'),
                                          ('TREE_FIXED', 'OLD_FIXED'), ('TREE_HOLD', 'BASE_AT_HOLD')),
                             aggregate_existing=(root / 'official_receipts.json').exists())
    with ProcessPoolExecutor(18) as pool:
        videos = dict(pool.map(diagnostic, s.read(pred)['units'].items()))
    stats = defaultdict(lambda: defaultdict(Counter))
    for key, report in videos.items():
        for metric, record in report.items():
            stats[key.split('/')[0]][metric].update(record)
    native = out['metrics']['native']
    truth = s.read(s.BASE / 'RESULT.json')['result']['metrics']['native']
    assert all(abs(scores['BASE']['HOTA'] - truth[d]['BASE']['HOTA']) < 1e-9 for d, scores in native.items())
    macro = {arm: mean(scores[arm]['HOTA'] for scores in native.values()) for arm in ('BASE', *METHODS)}
    step = {d: metrics['TREE_HOLD']['HOTA'] - metrics['BASE']['HOTA'] for d, metrics in native.items()}
    criterion = dict(delta=macro['TREE_HOLD'] - macro['BASE'], positive=sum(x > 0 for x in step.values()),
                     kitti=max(step['C2'], step['C5']), fixed=macro['TREE_FIXED'] - max(macro['BASE'], macro['OLD_FIXED']))
    passed = criterion['delta'] >= .30 and criterion['positive'] >= 4 and criterion['kitti'] >= .25 and criterion['fixed'] > 0
    s.write(OUT / 'RESULT.json', dict(result=out, macro=macro, deltas=step, criteria=criterion, passed=passed,
            diagnostics=stats, videos=videos, predictions=s.pin(pred)))
    print('OFFICIAL', macro, criterion, passed, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().stage]()
