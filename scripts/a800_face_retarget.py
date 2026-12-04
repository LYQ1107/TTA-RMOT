"""Reassign paid foveae to different physical candidates and causal times."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.stats import rankdata
import torch

import a800_face_direct_tree as s

OUT = Path('/dev/shm/face_retarget_20261204')
MODES = ('RANDOM', 'COVER', 'DEFER')


def common_queries(row):
    queries = set.intersection(*(set(qs) for qs in row['menu']))
    return sorted(queries)


def visibility(boxes, compatible):
    """A geometric overlap proxy computed from arrived tracker boxes."""
    areas = np.prod(boxes[:, 2:], axis=1)
    starts = boxes[compatible, :2]
    ends = starts + boxes[compatible, 2:]
    both = (np.minimum(ends[:, None], (boxes[:, :2] + boxes[:, 2:])[None, :])
            - np.maximum(starts[:, None], boxes[None, :, :2])).clip(0)
    overlap = np.prod(both, axis=2) / np.maximum(areas[compatible, None], 1)
    overlap[np.arange(len(compatible)), compatible] = 0
    area = np.maximum(1, areas[compatible])
    large = np.sqrt(area / np.median(area)).clip(.25, 1)
    return large * (1 - .75 * overlap.clip(0, 1).max(1))


def greedy(weights, states, ids):
    """Choose four cells by their marginal effect on the two-sided cover."""
    n, q = weights.shape
    assert n >= 4 and q
    selected, removed = [], np.zeros(n, dtype=bool)
    retain = weights * states
    recover = weights * ~states
    best_keep, best_add = np.zeros(q), np.zeros(q)
    for _ in range(4):
        keep = np.maximum(best_keep, retain)
        add = np.maximum(best_add, recover)
        value = (.5 * (keep + add) + np.sqrt(keep * add)).mean(1)
        value[removed] = -np.inf
        j = int(np.lexsort((ids, -value))[0])
        selected.append(j)
        removed[j] = True
        best_keep, best_add = keep[j], add[j]
    return selected, float(value[j])


def select(row, kind, t, cols, obs, raw, base, types, boxes, history, roots, fps, key, mode):
    compatible = np.flatnonzero(types[cols] == kind)
    if len(compatible) < 4:
        return None
    bank = cols[compatible]
    ids = obs[bank, 1]
    if mode == 'RANDOM':
        chosen = sorted(range(len(ids)),
                        key=lambda k: sha256(f'{key}/{row["slot"]}/{ids[k]}'.encode()).digest())[:4]
        return bank[chosen].tolist(), None
    find = common_queries(row)
    state = base[np.ix_(find, bank)].T
    order = (rankdata(raw[np.ix_(find, bank)], axis=1).T - .5) / len(ids)
    risk = .25 + .75 * np.where(state, 1 - order, order)
    since = np.array([[t - history.get((q, k), t - fps) for q in find] for k in ids])
    fresh = .25 + .75 * np.clip(since / fps, 0, 1)
    given = np.array([[(q, k) not in roots.get(t, ()) for q in find] for k in ids])
    weight = risk * fresh * given * visibility(boxes[cols], compatible)[:, None]
    chosen, score = greedy(weight, state, ids)
    return bank[chosen].tolist(), score


def schedule(key, plan, obs, raw, base, types, boxes, roots, fps, *, cut=None):
    arms = {a: [] for a in MODES}
    if not plan:
        return arms
    release = defaultdict(list)
    for row in plan:
        release[row['frame']].append(row)
    seen = {a: {} for a in MODES}
    previous = {}
    waiting = []

    def assign(row, kind, t, col, mode):
        return select(row, kind, t, col, obs, raw, base, types, boxes, seen[mode], roots, fps, key, mode)

    def purchase(row, t, outcome, mode, origin=None):
        chosen, score = outcome
        tracks = obs[chosen, 1].tolist()
        for qs, k in zip(row['menu'], tracks, strict=True):
            for q in qs:
                seen[mode][q, k] = t
        arms[mode].append(dict(slot=row['slot'], frame=int(t), release=row['frame'],
                               cols=chosen, tracks=tracks, menu=row['menu'], language=row['language'],
                               cap=row['cap'], value=score, release_value=origin))

    for t, cols in s.gaze.by_frame(obs).items():
        if cut is not None and t > cut:
            break
        if t not in release and not waiting:
            continue
        pending = []
        for row, kind, initial in waiting:
            deadline = row['frame'] + fps
            if t > deadline:
                continue
            choice = assign(row, kind, t, cols, 'DEFER')
            if choice is not None and (t == deadline or choice[1] >= 1.20 * initial):
                purchase(row, t, choice, 'DEFER', initial)
                previous[kind] = initial
            elif t < deadline:
                pending.append((row, kind, initial))
        waiting = pending
        for row in release.get(t, []):
            kind = types[row['cols'][0]]
            for mode in ('RANDOM', 'COVER'):
                choice = assign(row, kind, t, cols, mode)
                assert choice is not None
                purchase(row, t, choice, mode)
            choice = assign(row, kind, t, cols, 'DEFER')
            assert choice is not None
            value = choice[1]
            if value >= previous.get(kind, -np.inf):
                purchase(row, t, choice, 'DEFER', value)
                previous[kind] = value
            else:
                waiting.append((row, kind, value))
    return arms


def contract():
    obs = np.array([(t, k) for t in range(1, 5) for k in range(1, 7)])
    geometry = np.tile(np.array([[0., 0., 4., 4.], [6., 6., 4., 4.], [12., 12., 4., 4.],
                                 [18., 18., 4., 4.], [24., 24., 4., 4.], [30., 30., 4., 4.]]), (4, 1))
    raw = np.tile([[.9, .8, .7, .6, .5, .4], [.4, .5, .6, .7, .8, .9]], (1, 4))
    base = raw > .69
    types = np.ones(len(obs), int)
    rows = [dict(frame=t, cols=list(range(6 * (t - 1), 6 * (t - 1) + 4)), slot=t, menu=[[0, 1]] * 4,
                 language=400, cap=600) for t in (1, 2, 3)]
    whole = schedule('test', rows, obs, raw, base, types, geometry, {}, 1)
    prefix = schedule('test', rows, obs, raw, base, types, geometry, {}, 1, cut=2)
    for mode, results in whole.items():
        assert prefix[mode] == [r for r in results if r['frame'] <= 2]
        assert all(r['frame'] >= r['release'] and r['frame'] <= r['release'] + 1 for r in results)
        assert len({r['slot'] for r in results}) == len(results)
    v = visibility(np.array([[0, 0, 4, 4], [0, 0, 4, 4], [8, 8, 4, 4]]), np.array([0, 1, 2]))
    np.testing.assert_array_equal(v, [.25, .25, 1])
    a, _ = greedy(np.ones((5, 1)), np.array([[True], [False], [True], [True], [True]]), np.arange(5))
    assert a[:2] == [0, 1] and len(set(a)) == 4
    print('PASS visibility, balanced cover, paid prefix and expiration', flush=True)


def load(design, formal):
    plan = s.verify(design)
    source = s.verify(plan['source'])
    d, v, _, target, md, obs, _, raw = s.prior.metadata(source)
    orig = s.verify(formal)
    task = orig['tasks']['BASE']
    stamp = orig['pins']['BASE']
    base = s.official.fair.source_mask(task, stamp, md)
    roots = defaultdict(set)
    for t, q, k, *_ in s.verify(source['clock'])['paid']:
        roots[t].add((q, k))
    return plan, source, d, v, target, md, obs, raw, base, roots, task, stamp


def box_array(video):
    return np.array([line.split(',')[2:6] for line in video['lines']], dtype=float)


def prepare_unit(job):
    guard = s.gaze.generation_guard()
    key, design, baseline = job
    plan, source, d, v, target, md, obs, raw, base, roots, _, _ = load(design, baseline)
    bank = md['videos'][v]
    fps = s.archive.FPS[target]
    types = s.m.typed_candidates(bank)[0] if target == 'KITTI-V2' else np.ones(len(obs), int)
    boxes = box_array(bank)
    rows = schedule(key, plan['rows'], obs, raw, base, types, boxes, roots, fps)
    stop = source['prefix_cut']
    prefix = schedule(key, plan['rows'], obs, raw, base, types, boxes, roots, fps, cut=stop)
    source_rows = {r['slot']: r for r in plan['rows']}
    totals = {}
    for mode, events in rows.items():
        assert prefix[mode] == [row for row in events if row['frame'] <= stop]
        assert len(events) == len({r['slot'] for r in events}) <= len(source_rows)
        assert all(r['release'] <= r['frame'] <= r['release'] + fps for r in events)
        if mode != 'DEFER':
            assert len(events) == len(source_rows)
        c = Counter(slots=len(events), language=sum(r['language'] for r in events),
                    visual=s.VISION * len(events), answers=sum(sum(map(len, r['menu'])) for r in events),
                    original=len(source_rows))
        for r in events:
            prior = source_rows[r['slot']]
            identical = set(r['tracks']) & set(prior['tracks']) if r['frame'] == r['release'] else set()
            c.update(moved=int(r['frame'] != r['release']), delay=r['frame'] - r['release'],
                     new_crops=4 - len(identical), changed_roster=int(len(identical) < 4))
        totals[mode] = c
    assert not guard and key == f'{d}/{v}'
    dst = OUT / 'design' / key / 'sealed.json'
    s.write(dst, dict(key=key, design=design, formal=baseline, rows=rows, totals=totals,
                      expressions=len(md['episodes']), GT_open_attempts=0, prefix=True))
    return key, s.pin(dst), totals, len(md['episodes'])


def prepare():
    guard = s.gaze.generation_guard()
    old_plan = s.OUT / 'plan.json'
    formal = s.BASE / 'tracking' / 'before_GT.json'
    portrait = s.read(old_plan)
    official = s.read(formal)
    baseline = {f'{Path(p).parent.parent.name}/{Path(p).parent.name}': (p, sha)
                for p, sha in official['units'].items()}
    assert not portrait['GT_open_attempts'] and not official['GT_open_attempts']
    assert set(baseline) == set(portrait['units']) and len(baseline) == 148
    work = [(k, p, baseline[k]) for k, p in portrait['units'].items()]
    with ProcessPoolExecutor(16) as pool:
        completed = list(pool.map(prepare_unit, work))
    units, counts, sums = {}, {}, defaultdict(Counter)
    for key, pin, detail, n in completed:
        units[key] = pin
        counts[key] = detail
        for a, cost in detail.items():
            sums[a].update(cost)
    assert sum(n for _, _, _, n in completed) == 3506
    assert sums['COVER']['slots'] == sums['RANDOM']['slots'] == 1634 and not guard
    for a in ('COVER', 'RANDOM'):
        assert sums[a]['language'] == portrait['totals']['language']
    s.write(OUT / 'plan.json', dict(units=units, counts=counts, totals=sums, GT_open_attempts=0,
              sources=list(map(s.pin, (old_plan, formal, OUT / 'PROTOCOL.md')))))
    print('SEALED DESIGN', dict(sums), flush=True)


def measure(pointer, teacher, *, pilot):
    guard = s.gaze.generation_guard()
    design = s.verify(pointer)
    key = design['key']
    folder = OUT / ('pilot' if pilot else 'answers') / key
    stamp = folder / 'sealed.json'
    if stamp.exists():
        old = s.read(stamp)
        assert old['plan'] == pointer and not old['GT_open_attempts']
        s.verify(old['answers'])
        return s.pin(stamp)
    plan = s.verify(design['design'])
    _, v, _, target, md, obs, _, _ = s.prior.metadata(s.verify(plan['source']))
    video = md['videos'][v]
    bank = dict(zip(map(tuple, obs), box_array(video).tolist(), strict=True))
    root = Path(video['image_root'])
    ext = '.jpg' if target == 'SportsMOT' else '.png'
    words = [r['query_text'] for r in md['episodes']]
    backend = teacher.backend
    transcript, all_costs, errors = {}, {}, []

    @lru_cache(maxsize=4)
    def frame(t):
        path = root / f'{t:06d}{ext}'
        with Image.open(path) as im:
            return im.convert('RGB'), s.sha(path)

    for arm, original in design['rows'].items():
        rows = original[:2] if pilot else original
        costs, trace = Counter(), []
        for i, slot in enumerate(rows):
            t = slot['frame']
            start = perf_counter()
            im, imgsha = frame(t)
            views = s.prior.render(im, t, slot['tracks'], bank, backend)
            px = s.m.images_sha(views)
            keys = s.labels(slot['menu'])
            prompt = [s.prompt(j, words[q]) for j, q in keys]
            owners = [j for j, _ in keys]
            costs['image_seconds'] += perf_counter() - start
            scores, sec = s.timed(s.score, backend, views, prompt, owners)
            assert scores['visual'] == s.VISION and scores['language'] == slot['language'] <= slot['cap']
            costs.update(answers=len(keys), views=1, vision=scores['visual'], language=scores['language'],
                         seconds=sec, warm_seconds=sec if i else 0., warm_views=int(i > 0))
            if pilot:
                plain, spent = s.timed(s.m.score, backend, views, prompt, owners)
                errors.extend(np.abs(np.asarray(plain['p']) - scores['p']).tolist())
                costs.update(audit_seconds=spent, audit_views=1, audit_language=plain['language'])
            trace.append(dict(slot, pixel=px, image=imgsha,
                         answers=[[j, q, p] for (j, q), p in zip(keys, scores['p'], strict=True)]))
            backend.check_versions()
        transcript[arm] = trace
        all_costs[arm] = costs
    file = folder / 'rows.json'
    assert not guard
    s.write(file, transcript)
    s.write(stamp, dict(plan=pointer, costs=all_costs, errors=errors, peak=torch.cuda.max_memory_allocated(),
                        GT_open_attempts=0, answers=s.pin(file)))
    return s.pin(stamp)


def worker(gpu, phase):
    from scripts.a800_face_causal_pareto_kd import configure
    guard = s.gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22)
    path, admit = OUT / 'plan.json', s.read(OUT / f'{phase}_admission.json')
    assert admit['plan'] == s.sha(path)
    teacher = s.engine.raw.IncrementalTeacher(s.engine.cold.kd.ROOT, [], OUT / f'{phase}_{gpu}.sqlite',
                                               pf_mode='FACE_V6')
    s.panel.packed.FP32_HEAD = True
    roster = s.read(path)['units']
    units = {}
    for key in admit['jobs'][gpu]:
        units[key] = stamp = measure(roster[key], teacher, pilot=phase == 'pilot')
        print(key, s.verify(stamp)['costs'], flush=True)
    status = teacher.close()
    assert not guard and not status['cache_hits'] and status['backend_unmodified']
    assert status['teacher_weight_sha256'] == s.m.EXPECTED_WEIGHT_SHA
    s.write(OUT / f'{phase}_{gpu}.json', dict(units=units, teacher=status, GT_open_attempts=0))


def launch(phase):
    guard = s.gaze.generation_guard()
    plan = s.read(OUT / 'plan.json')
    counts = plan['counts']
    if phase == 'pilot':
        keys = [max((k for k in counts if k.startswith(d + '/')),
                    key=lambda k: counts[k]['COVER']['slots']) for d in s.gaze.PAIRS]
    else:
        assert s.read(OUT / 'pilot.json')['passed']
        keys = list(counts)
    inv = s.engine.cold.snapshot()
    cards = [g for g, r in sorted(inv.items(), key=lambda a: (len(a[1]['jobs']), -int(a[1]['memory.free'])))
             if 'A800' in r['name'] and int(r['memory.free']) >= 20 * 1024]
    groups = {g: [] for g in cards}
    sizes = Counter()
    for key in sorted(keys, key=lambda k: -counts[k]['COVER']['slots']):
        g = min(groups, key=lambda g: (sizes[g], len(groups[g])))
        groups[g].append(key)
        sizes[g] += min(2, counts[key]['COVER']['slots']) if phase == 'pilot' else counts[key]['COVER']['slots']
    groups = {g: k for g, k in groups.items() if k}
    s.write(OUT / f'{phase}_admission.json', dict(plan=s.sha(OUT / 'plan.json'), jobs=groups, inventory=inv))

    def run(g):
        with (OUT / f'{phase}_{g}.log').open('w') as stream:
            subprocess.run([sys.executable, __file__, 'worker', phase, g], check=True, stdout=stream,
                           stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=g))
        return s.pin(OUT / f'{phase}_{g}.json')

    start = perf_counter()
    with ThreadPoolExecutor(len(groups)) as pool:
        receipts = list(pool.map(run, groups))
    units, errors, all_costs, peak = {}, [], defaultdict(Counter), []
    for item in receipts:
        z = s.verify(item)
        assert not z['GT_open_attempts']
        for key, p in z['units'].items():
            out = s.verify(p)
            units[key] = p
            errors.extend(out['errors'])
            peak.append(out['peak'])
            for mode, cost in out['costs'].items():
                all_costs[mode].update(cost)
    assert set(units) == set(keys) and not guard
    parity = dict(n=len(errors), p99=float(np.quantile(errors, .99)), max=max(errors)) if errors else {}
    passed = not parity or (parity['p99'] <= .075 and parity['max'] <= .15)
    if phase == 'full':
        for a in MODES:
            for name, cost in (('slots', 'views'), ('answers', 'answers'), ('language', 'language'), ('visual', 'vision')):
                assert plan['totals'][a][name] == all_costs[a][cost]
    s.write(OUT / ('pilot.json' if phase == 'pilot' else 'evidence.json'),
            dict(units=units, workers=receipts, elapsed=perf_counter() - start, costs=all_costs,
                 peak=max(peak), parity=parity, passed=passed, plan=s.pin(OUT / 'plan.json'), GT_open_attempts=0))
    print(phase, parity, dict(all_costs), passed, flush=True)
    assert passed


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('op', choices=('contract', 'prepare', 'launch', 'worker'))
    cli.add_argument('phase', nargs='?', choices=('pilot', 'full'))
    cli.add_argument('gpu', nargs='?')
    a = cli.parse_args()
    {'contract': contract, 'prepare': prepare, 'launch': lambda: launch(a.phase),
     'worker': lambda: worker(a.gpu, a.phase)}[a.op]()
