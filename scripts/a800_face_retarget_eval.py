"""Seal paid predictions before official evaluation and oracle reach diagnostics."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

import a800_face_retarget as p
import a800_face_direct_replay as r

s, OUT = p.s, p.OUT
ARMS = ('KEEP', *p.MODES)
METHODS = tuple(a + '_' + m for a in ARMS for m in ('POINT', 'HOLD', 'FIXED', 'AT_HOLD'))
ORACLE = tuple(a + '_' + m for a in ARMS for m in ('ORACLE_ASK', 'ORACLE_RANGE'))


def original_mask(task, stamp, md):
    return s.official.fair.source_mask(task, stamp, md)


def stored(work):
    plan = s.verify(work['plan'])
    outcome = s.verify(work['outcome'])
    keep = s.verify(work['keep'])
    assert outcome['plan'] == work['plan'] and plan['design'] == keep['plan']
    assert not plan['GT_open_attempts'] and not outcome['GT_open_attempts'] and not keep['GT_open_attempts']
    know = p.load(plan['design'], plan['formal'])
    return know, dict(KEEP=s.verify(keep['rows']), **s.verify(outcome['answers']))


def save(folder, masks, baseline, task, stamp, md, card):
    tasks = dict(BASE=task)
    aliases = {np.packbits(baseline).tobytes(): task}
    for name, mask in masks.items():
        bits = np.packbits(mask).tobytes()
        if bits not in aliases:
            aliases[bits] = s.official.compact.save_mask(folder / name, md, mask.ravel(), card, name, task)
        tasks[name] = aliases[bits]
    return tasks


def predict_unit(job):
    guard = s.gaze.generation_guard()
    key, work = job
    state, outcomes = stored(work)
    _, source, d, v, target, md, obs, raw, base, roots, task, stamp = state
    assert key == f'{d}/{v}'
    mask = {}
    cut = source['prefix_cut']
    prefix = obs[:, 0] <= cut
    fps = s.archive.FPS[target]
    for arm, data in outcomes.items():
        tape = r.events(data, False)
        full = r.replay(obs, base, raw, roots, tape, fps, arm, count_match=True)
        early = r.replay(obs[prefix], base[:, prefix], raw[:, prefix], roots,
                         {t: z for t, z in tape.items() if t <= cut}, fps, arm, count_match=True)
        for name, x in full.items():
            np.testing.assert_array_equal(x[:, prefix], early[name])
            mask[name if name != 'BASE_AT_HOLD' else arm + '_AT_HOLD'] = x
    folder = OUT / 'tracking' / 'masks' / key
    card = dict(unit=dict(case=dict(pair=d, evaluated_video=v)), baseline_sha=stamp)
    ts = save(folder, mask, base, task, stamp, md, card)
    assert not guard and set(ts) == {'BASE', *METHODS}
    return s.official.seal(folder, dict(key=key, tasks=ts, audit=dict(work=work, queries=len(md['episodes']),
                          prefix=True, GT_open_attempts=0)))


def generate():
    guard = s.gaze.generation_guard()
    t = perf_counter()
    path = OUT / 'plan.json'
    vision, past = OUT / 'evidence.json', s.OUT / 'evidence.json'
    design, measured, old = s.read(path), s.read(vision), s.read(past)
    assert all(not r['GT_open_attempts'] for r in (design, measured, old)) and measured['passed']
    assert len(design['units']) == 148 and set(design['units']) == set(measured['units']) == set(old['units'])
    jobs = [(k, dict(plan=pin, outcome=measured['units'][k], keep=old['units'][k]))
            for k, pin in design['units'].items()]
    with ProcessPoolExecutor(18) as pool:
        units = dict(pool.map(predict_unit, jobs))
    assert not guard and len(units) == 148
    assert sum(s.verify(x)['audit']['queries'] for x in units.items()) == 3506
    s.write(OUT / 'tracking' / 'before_GT.json', dict(units=units, totals=dict(videos=148, queries=3506),
            sources=dict(map(s.pin, (path, vision, past, OUT / 'PROTOCOL.md'))),
            seconds=perf_counter() - t, GT_open_attempts=0))
    print('SEALED PAID PREDICTIONS', len(units), flush=True)


def oracle_support(obs, base, gt, roots, tape, fps):
    """Restrict the oracle to the existing paid scope and continuous track retention."""
    hold, range_ = base.copy(), base.copy()
    events = {}
    previous, before = None, set()
    for t, col in s.gaze.by_frame(obs).items():
        active = {int(obs[i, 1]): int(i) for i in col}
        if previous is None or previous != t - 1:
            events.clear()
        else:
            for lost in before - active.keys():
                events.pop(lost, None)
        previous, before = t, set(active)
        for q, k in tape.get(t, ()):
            events.setdefault(k, {})[q] = t, bool(gt[q, active[k]])
        protection = roots.get(t, ())
        for k, query in events.items():
            i = active[k]
            for q, (bought, at) in list(query.items()):
                if t - bought > fps:
                    del query[q]
                elif (q, k) not in protection:
                    hold[q, i] = at
                    range_[q, i] = gt[q, i]
    return hold, range_


def edits(base, pred, gt):
    added, deleted = pred & ~base, base & ~pred
    n_a, n_d = int(added.sum()), int(deleted.sum())
    a, d = int((added & gt).sum()), int((deleted & gt).sum())
    return dict(gt_add=a, gt_delete=d, fp_add=n_a - a, fp_delete=n_d - d)


def answer_diagnostics(data, obs, gt, base, raw, roots, historic):
    pairs = set()
    clean = set()
    out = Counter()
    for row in data:
        ix = row['cols']
        ids = row['tracks']
        t = row['frame']
        store = defaultdict(dict)
        for j, q, score in row['answers']:
            pairs.add((q, ix[j]))
            if (q, ids[j]) not in roots.get(t, ()):
                clean.add((q, ix[j]))
            store[q][j] = score
        for q, probability in store.items():
            if len(probability) != 4:
                continue
            scores = np.array([probability[j] for j in range(4)])
            flags = gt[q, ix]
            ref = base[q, ix]
            score_pairs = scores[flags, None] - scores[None, ~flags]
            source = raw[q, ix]
            raw_pairs = source[flags, None] - source[None, ~flags]
            n = int(ref.sum())
            order = np.lexsort((ids, -scores))
            order0 = np.lexsort((ids, -source))
            out.update(complete=1, mixed=int(len(score_pairs) > 0 and score_pairs.size > 0),
                       pairs=score_pairs.size, wins=float((score_pairs > 0).sum() + .5 * (score_pairs == 0).sum()),
                       raw_wins=float((raw_pairs > 0).sum() + .5 * (raw_pairs == 0).sum()),
                       k=n, k_base=int((ref & flags).sum()), k_tree=int(flags[order[:n]].sum()),
                       k_raw=int(flags[order0[:n]].sum()))
    new = pairs - historic
    out.update(purchased=len(pairs), unique_vs_keep=len(new), actionable=len(clean),
               actionable_true_missed=sum(bool(gt[q, j] and not base[q, j]) for q, j in clean),
               new_actionable=len(clean & new),
               new_actionable_true_missed=sum(bool(gt[q, j] and not base[q, j]) for q, j in clean & new))
    return out, pairs


def oracle_unit(pointer):
    from scripts.a800_face_proxy_risk import truth
    sealed = s.verify(pointer)
    key = sealed['key']
    state, outcomes = stored(sealed['audit']['work'])
    _, _, d, v, target, md, obs, raw, base, roots, task, stamp = state
    gt = truth(md, target, v)
    fps = s.archive.FPS[target]
    stats = defaultdict(Counter)
    stats['BASE'].update(ref_missed=int((gt & ~base).sum()), ref_bad=int((base & ~gt).sum()))
    outputs, seen = {}, set()
    for arm, data in outcomes.items():
        values, pairs = answer_diagnostics(data, obs, gt, base, raw, roots, seen)
        if arm == 'KEEP':
            seen = pairs
            values['new_actionable'] = values['new_actionable_true_missed'] = values['unique_vs_keep'] = 0
        stats[arm].update(values)
        tape = r.events(data, False)
        ask, rr = oracle_support(obs, base, gt, roots, tape, fps)
        outputs[arm + '_ORACLE_ASK'], outputs[arm + '_ORACLE_RANGE'] = ask, rr
        for mode, mask in (('ORACLE_ASK', ask), ('ORACLE_RANGE', rr)):
            stats[arm + '_' + mode].update(edits(base, mask, gt))
        for suffix in ('POINT', 'HOLD', 'FIXED'):
            name = arm + '_' + suffix
            pred = original_mask(sealed['tasks'][name], sealed['pins'][name], md)
            stats[name].update(edits(base, pred, gt))
    dst = OUT / 'oracle' / 'masks' / key
    card = dict(unit=dict(case=dict(pair=d, evaluated_video=v)), baseline_sha=stamp)
    units = save(dst, outputs, base, task, stamp, md, card)
    return s.official.seal(dst, dict(key=key, tasks=units, audit=dict(paid_prediction=pointer, queries=len(md['episodes']),
                           oracle_only=True))), key, stats


def oracle():
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    source = OUT / 'tracking' / 'before_GT.json'
    master = s.read(source)
    root = OUT / 'oracle' / 'before_GT.json'
    assert not master['GT_open_attempts'] and master['totals'] == dict(videos=148, queries=3506)
    with ProcessPoolExecutor(16) as pool:
        results = list(pool.map(oracle_unit, master['units'].items()))
    units = dict(x for x, _, _ in results)
    stats = defaultdict(lambda: defaultdict(Counter))
    for _, key, record in results:
        for a, values in record.items():
            stats[key.split('/')[0]][a].update(values)
    assert len(units) == 148
    # The attempt count refers to the paid predictions. All masks here explicitly use offline GT.
    s.write(root, dict(units=units, totals=master['totals'], sources=dict([s.pin(source)]), seconds=0.,
                       GT_open_attempts=master['GT_open_attempts'], oracle_only=True))
    s.write(OUT / 'REACH.json', dict(predictions=s.pin(source), oracle=s.pin(root), stats=stats,
                                   videos={k: z for _, k, z in results}))
    print('SEALED ORACLE DIAGNOSTICS', len(units), flush=True)


def official(stage):
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    root = OUT / stage
    methods = METHODS if stage == 'tracking' else ORACLE
    comparisons = (tuple((a + '_HOLD', x + '_HOLD') for a in p.MODES for x in ('KEEP', 'RANDOM') if a != x)
                   + tuple((a + '_HOLD', a + '_AT_HOLD') for a in ARMS)
                   + tuple((a + '_FIXED', 'KEEP_FIXED') for a in p.MODES)
                   if stage == 'tracking' else tuple((a, 'BASE') for a in ORACLE))
    results = s.official.evaluate(root, methods=methods, expected_units=148, comparisons=comparisons,
                                 aggregate_existing=(root / 'official_receipts.json').exists())
    native = results['metrics']['native']
    by_video = {a: mean(z[a]['HOTA'] for z in native.values()) for a in ('BASE', *methods)}
    conditions = {}
    if stage == 'tracking':
        baseline = s.read(s.OUT / 'RESULT.json')
        for d, scores in native.items():
            assert abs(scores['BASE']['HOTA'] - baseline['result']['metrics']['native'][d]['BASE']['HOTA']) < 1e-9
            assert all(abs(scores[a]['HOTA'] - baseline['result']['metrics']['native'][d][b]['HOTA']) < 1e-9
                       for a, b in (('KEEP_POINT', 'TREE_POINT'), ('KEEP_HOLD', 'TREE_HOLD'),
                                    ('KEEP_FIXED', 'TREE_FIXED'), ('KEEP_AT_HOLD', 'BASE_AT_HOLD')))
        for a in ('COVER', 'DEFER'):
            mark = a + '_HOLD'
            delta = {d: z[mark]['HOTA'] - z['KEEP_HOLD']['HOTA'] for d, z in native.items()}
            cond = dict(keep=by_video[mark] - by_video['KEEP_HOLD'],
                        random=by_video[mark] - by_video['RANDOM_HOLD'],
                        positive=sum(x > 0 for x in delta.values()), by_direction=delta,
                        kitti=max(delta['C2'], delta['C5']), fixed=by_video[a + '_FIXED'] - by_video['KEEP_FIXED'])
            cond['passed'] = (min(cond['keep'], cond['random']) >= .30 and cond['positive'] >= 4
                              and cond['kitti'] >= .25 and cond['fixed'] > 0)
            conditions[a] = cond
    name = 'RESULT.json' if stage == 'tracking' else 'ORACLE.json'
    s.write(OUT / name, dict(stage=stage, macro=by_video, checks=conditions, result=results,
                            predictions=s.pin(root / 'before_GT.json')))
    print(stage, by_video, conditions, flush=True)


def contract():
    obs = np.array([(1, 1), (2, 1), (2, 2), (4, 1)])
    base = np.array([[False, True, False, True]])
    gt = np.array([[True, False, True, False]])
    asked = {1: {(0, 1): .995}}
    actual, range_ = oracle_support(obs, base, gt, {}, asked, 2)
    np.testing.assert_array_equal(actual, [[True, True, False, True]])
    np.testing.assert_array_equal(range_, [[True, False, False, True]])
    future = oracle_support(obs, base, gt, {1: {(0, 1)}}, asked, 2)
    assert not future[0][0, 0] and not future[1][0, 0]
    print('PASS postseal oracle purchase times, continuous scope and root protection', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('contract', 'generate', 'tracking', 'oracle', 'oracle_eval'))
    {'contract': contract, 'generate': generate, 'tracking': lambda: official('tracking'),
     'oracle': oracle, 'oracle_eval': lambda: official('oracle')}[cli.parse_args().stage]()
