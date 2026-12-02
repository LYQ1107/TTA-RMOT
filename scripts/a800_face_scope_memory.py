"""Compare observation lifetime and concurrent membership on a fixed causal answer stream."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from flex_uda.active.presence_review_budget import apply
from flex_uda.active.query_entailment import describe
from scripts import a800_face_scene_route as scene
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_roster_choice import mask_from_seal

bank = scene.bank
NAME = 'face_scope_memory_20261202'
OUT = scene.OUT.parent / NAME
ARMS = ('SHORT', 'LONG', 'COEXIST', 'LONG_COEXIST', 'LANGUAGE', 'FEEDBACK')
ALL = ('PARENT', *ARMS)
DECISIONS = (('LONG', 'SHORT'), ('COEXIST', 'SHORT'), ('LONG_COEXIST', 'LONG'),
             ('LANGUAGE', 'LONG_COEXIST'), ('LANGUAGE', 'SHORT'),
             ('FEEDBACK', 'LANGUAGE'), ('FEEDBACK', 'PARENT'))


def stable(text):
    tags = describe(text)
    return bool(tags) and not any(
        k in {'moving', 'stationary', 'dancing', 'goalkeeper', 'libero'}
        or k.startswith(('position:', 'team:')) for k in tags
    )


def intersects(box, others):
    extent = np.maximum(0., np.minimum(box[:2] + box[2:], others[:, :2] + others[:, 2:])
                        - np.maximum(box[:2], others[:, :2]))
    shared = extent.prod(1)
    union = box[2:].prod() + others[:, 2:].prod(1) - shared
    return bool(np.any((union > 0) & (shared >= .3 * union)))


def play(obs, boxes, base, events, fixed, choices, types, ttl):
    frames = scene.by_frame(obs)
    chosen = {x['frame']: x for x in choices}
    masks = {m: base.copy() for m in ARMS}
    active = {m: {} for m in ARMS}
    count = {m: Counter() for m in ARMS}
    risk = np.zeros((2, 2))
    forecast = Counter()
    history, contiguous, trace = {}, {}, []
    for f, ix in frames.items():
        where = {int(obs[i, 1]): int(i) for i in ix}
        previous_start = {}
        for tr in where:
            start, last = contiguous.get(tr, (f, f))
            previous_start[tr] = start if last == f - 1 else f
        contiguous = {tr: (start, f) for tr, start in previous_start.items()}
        x = chosen.get(f)
        sample = list(events.get(f, []))
        if x:
            q, tr = x['action']['q'], x['action']['track']
            assert tr in where and not base[q, ix].any() and not x['action']['selected']
            sample.append((q, tr, x['answer']))
            if x['edit']:
                for pool in active.values():
                    pool[q, tr] = f
        # At a frame all decisions use weights that existed before any answer at that frame.
        if sample:
            trace.append([f, risk.tolist()])
        for m, pool in active.items():
            coexists = m in ('COEXIST', 'LONG_COEXIST', 'LANGUAGE', 'FEEDBACK')
            for (q, tr), start in list(pool.items()):
                long = (m in ('LONG', 'LONG_COEXIST') or
                        (m == 'LANGUAGE' and types[q]) or
                        (m == 'FEEDBACK' and risk[int(types[q]), 1] < risk[int(types[q]), 0]))
                i = where.get(tr)
                if i is None or previous_start[tr] > start:
                    reason = 'visibility'
                elif f >= fixed.get((q, tr), np.inf):
                    reason = 'superseded'
                elif not long and f - start >= ttl:
                    reason = 'horizon'
                elif base[q, i]:
                    reason = 'parent_same'
                else:
                    other = ix[base[q, ix]]
                    if not coexists and len(other):
                        reason = 'occupied'
                    elif coexists and len(other) and intersects(boxes[i], boxes[other]):
                        reason = 'overlap'
                    else:
                        masks[m][q, i] = True
                        count[m].update(emitted=1, occupied=int(bool(len(other))), late=int(f - start >= ttl))
                        continue
                count[m][reason] += 1
                del pool[q, tr]
        pending = {}
        for q, tr, p in sample:
            if tr not in where:
                continue
            # Multiple answers for the same key at one frame never predict each other.
            if (q, tr) in history:
                g, prior = history[q, tr]
                if g >= previous_start[tr] and f - g >= ttl:
                    group = int(types[q])
                    errors = np.square(np.array([.5, prior]) - p)
                    forecast.update(observations=1, static=group,
                                    short_brier=float(errors[0]), long_brier=float(errors[1]))
                    risk[group] += errors
            pending[q, tr] = (f, p)
        history.update(pending)
    return masks, count, forecast, trace


def contract():
    obs = np.array([(f, tr) for f in [1, 2, 3, 4, 5, 7, 8] for tr in (4, 5)])
    boxes = np.tile([[0., 0., 2., 2.], [8., 8., 2., 2.]], (len(obs)//2, 1))
    base = np.zeros((1, len(obs)), dtype=bool)
    base[0, 3::2] = True
    c = [dict(frame=1, action=dict(q=0, track=4, selected=False), edit=True, answer=.95, role='FIRST')]
    z, n, _, _ = play(obs, boxes, base, {1:[(0, 5, .9)], 4:[(0, 5, .9)]}, {}, c, (True,), 3)
    assert z['SHORT'][0, ::2].tolist() == [True, False, False, False, False, False, False]
    assert z['LONG_COEXIST'][0, ::2].tolist() == [True, True, True, True, True, False, False]
    assert n['LONG_COEXIST']['visibility'] == 1
    u, _, _, _ = play(obs, boxes, base, {1:[(0, 5, .9)], 4:[(0, 5, .9)]}, {(0, 4):3}, c, (True,), 3)
    assert u['LONG_COEXIST'][0, ::2].tolist() == [True, True, False, False, False, False, False]
    assert stable('person wearing a red shirt') and not stable('moving cars on the left')
    assert intersects(boxes[0], boxes[[0]]) and not intersects(boxes[0], boxes[[1]])
    print('PASS exact short stop, distinct coexistence, delayed scoring, original protection and physical gap')


def generation_unit(job):
    u, path, expected = job
    guard = bank.generation_guard()
    origin = Path(path)
    assert scene.live.sha(origin / 'sealed.json') == expected
    prior = bank.read(origin / 'sealed.json')
    assert not prior['GT_open_attempts'] and prior['choices'] == scene.live.sha(origin / 'choices.json')
    choices = bank.read(origin / 'choices.json')['FULL']
    old, md, obs, base, text, events, fixed = scene.parse_inputs(u)
    d, v = old['direction'], old['video']
    model, target = scene.PAIRS[d]
    boxes = np.array([line.split(',')[2:6] for line in md['videos'][v]['lines']], dtype=float)
    labels = tuple(map(stable, text))
    ttl = round(2.4 * scene.FPS[target])
    masks, stats, report, trace = play(obs, boxes, base, events, fixed, choices, labels, ttl)
    short, _, _ = apply(base, obs, scene.by_frame(obs), fixed, choices, ttl)
    np.testing.assert_array_equal(short, masks['SHORT'])
    oldfull, = [x for x in prior['tasks'] if x['method'] == 'FULL']
    scene.live.verify_predictions(Path(oldfull['folder']))
    np.testing.assert_array_equal(short, mask_from_seal(Path(oldfull['folder']), md))
    cut = (int(obs[:, 0].min()) + int(obs[:, 0].max())) // 2
    early = obs[:, 0] <= cut
    prior_events = {f:r for f,r in events.items() if f <= cut}
    prior_protection = {key:f for key,f in fixed.items() if f <= cut}
    prefix, _, _, t = play(obs[early], boxes[early], base[:, early],
                          prior_events, prior_protection,
                          [r for r in choices if r['frame'] <= cut], labels, ttl)
    for m in ARMS:
        np.testing.assert_array_equal(prefix[m], masks[m][:, early])
    assert t == [r for r in trace if r[0] <= cut]
    root = OUT / 'units' / d / v
    tasks = [prior['parent'], dict(oldfull, method='SHORT')]
    for m in ARMS[1:]:
        dest = root / m
        scene.live.seal_mask(dest, md, masks[m].ravel(), target=target, model=model, method=m, GT_open_attempts=len(guard))
        scene.live.verify_predictions(dest)
        tasks.append(dict(pair=d, video=v, method=m, folder=str(dest)))
    assert not guard
    bank.atomic_json(root/'sealed.json', dict(tasks=tasks, stats=stats, forecast=report, initial=trace[:1], final=trace[-1:],
                                  stable=sum(labels), queries=len(labels), slots=len(choices), calls=old['calls'], source=expected))
    return str(root), scene.live.sha(root/'sealed.json')


def generate():
    start = perf_counter()
    guard = bank.generation_guard()
    source = scene.OUT / 'before_GT.json'
    sealed = bank.read(source)
    replies = scene.OUT / 'replies_before_GT.json'
    plan = scene.OUT / 'plan.json'
    assert sealed['replies'] == scene.live.sha(replies) and bank.read(replies)['plan'] == scene.live.sha(plan)
    assert not sealed['GT_open_attempts']
    jobs = []
    for u in bank.read(plan)['units']:
        case = u['case']
        root = str(scene.OUT/'units'/case['pair']/case['evaluated_video'])
        jobs.append((u, root, sealed['units'][root]))
    with ProcessPoolExecutor(14) as pool:
        units = dict(pool.map(generation_unit, jobs))
    rows = [bank.read(Path(p)/'sealed.json') for p in units]
    assert len(rows) == 148 and not guard
    for k, v in dict(queries=3506, slots=1934, calls=14038).items():
        assert sum(r[k] for r in rows) == v
    bank.atomic_json(OUT/'before_GT.json', dict(units=units, tasks=[t for r in rows for t in r['tasks']],
              source=scene.live.sha(source), GT_open_attempts=0, generation_seconds=perf_counter()-start))
    print('sealed',len(rows)*len(ALL),'verified evaluations',flush=True)


def assess(job):
    from scripts.a800_face_proxy_risk import truth

    path, expected = job
    root = Path(path)
    assert scene.live.sha(root/'sealed.json') == expected
    row = bank.read(root/'sealed.json')
    d, v = root.parts[-2:]
    target = scene.PAIRS[d][1]
    meta = scene.live.subset_metadata(target, v)
    y = truth(meta, target, v)
    base = mask_from_seal(Path(row['tasks'][0]['folder']), meta)
    for task in row['tasks'][1:]:
        mask = mask_from_seal(Path(task['folder']), meta)
        name = task['method']
        assert np.all(mask | ~base)
        new = mask & ~base
        assert int(new.sum()) == row['stats'][name].get('emitted',0)
        row['stats'][name].update(true_rows=int((new & y).sum()), false_rows=int((new & ~y).sum()))
    return d, v, row


def evaluate():
    start = perf_counter()
    path = OUT/'before_GT.json'
    seal = bank.read(path)
    assert not seal['GT_open_attempts'] and scene.live.sha(scene.OUT/'before_GT.json') == seal['source']
    official = scene.official_part(path, OUT/'official.json')['official']
    rows = defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for d,v,one in pool.map(assess, seal['units'].items()):
            rows[d].append(one)
    output, samples = {}, defaultdict(list)
    for d, units in sorted(rows.items()):
        target = scene.PAIRS[d][1]
        groups = defaultdict(dict)
        metrics, errors = {}, []
        effects, counts = {}, defaultdict(Counter)
        for m in ALL:
            jobs = [t for u in units for t in u['tasks'] if t['method'] == m]
            metrics[m], per_video, error = result(jobs)
            errors.append(error)
            for v,a in per_video.items():
                g = scene.live.recording(v) if target == 'SportsMOT' else v
                groups[g][m] = groups[g].get(m,0) + a
            if m != 'PARENT':
                for u in units:
                    counts[m].update(u['stats'][m])
        a = np.stack([np.stack([r[m] for m in ALL]) for g,r in sorted(groups.items())])
        n = len(a)
        points = scene.hota(a.sum(0))
        np.testing.assert_allclose(points,[metrics[m]['HOTA'] for m in ALL],rtol=0,atol=1e-9)
        draws = (scene.hota(a[np.random.RandomState(0).randint(n,size=(2000,n))].sum(1))
                 if target != 'KITTI-V2' else np.repeat(points[None],2000,axis=0))
        for m,b in DECISIONS:
            i,j = map(ALL.index,(m,b))
            key = m+'-'+b
            q = draws[:,i]-draws[:,j]
            samples[key].append(q)
            effects[key] = dict(point=float(points[i]-points[j]),
                                interval=np.quantile(q,[.025,.975]).tolist() if target != 'KITTI-V2' else None)
        forecast = Counter()
        for u in units:
            forecast.update(u['forecast'])
        output[d] = dict(metrics=metrics, effects=effects, stats=counts, exact_error=max(errors), groups=n,
                         forecast=forecast, static=sum(v['stable'] for v in units), queries=sum(v['queries'] for v in units))
    macro = {m:float(np.mean([r['metrics'][m]['HOTA'] for r in output.values()])) for m in ALL}
    effects = {k:dict(point=float(np.mean([v['effects'][k]['point'] for v in output.values()])),
                interval=np.quantile(np.mean(z,axis=0),[.025,.975]).tolist()) for k,z in samples.items()}
    gate = (effects['FEEDBACK-PARENT']['point'] >= .3 and effects['FEEDBACK-PARENT']['interval'][0] > 0
            and effects['FEEDBACK-LANGUAGE']['interval'][0] > 0 and
            sum(r['effects']['FEEDBACK-PARENT']['point'] > 0 for r in output.values()) >= 4)
    bank.atomic_json(scene.PUBLIC/(NAME+'.json'),dict(macro=macro,effects=effects,directions=output,promote=bool(gate),
         official=official, prediction_sha=scene.live.sha(path),source=seal['source'],new_calls=0,new_gpu_seconds=0,
         generation_seconds=seal['generation_seconds'],evaluation_seconds=perf_counter()-start, GT_open_attempts=0))
    print(macro, 'scope candidate advances:', gate, flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
