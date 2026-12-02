"""Causal, count-preserving SportsMOT ranking with a fixed existing QA ledger."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.special import softmax

from scripts import a800_face_causal_pareto as primary
from scripts.a800_face_causal_association_bound import OUT as RANKS
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_frame_appearance import OUT as FEATURES
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_rank_graph import hota
from scripts.a800_face_paired_live import recording

NAME = 'face_sports_anchor_rank_20261202'
OUT = primary.OUT.parent / NAME
gaze, read, sha, write = primary.gaze, primary.read, primary.sha, primary.write
ARMS = ('GEOMETRY', 'APPEARANCE', 'SHUFFLED', 'FIXED', 'RECURSIVE')
SPORTS = ('C3', 'C4')


def pair_swap(parent, free, evidence, order):
    selected = np.flatnonzero(free & parent & (evidence <= -.2))
    omitted = np.flatnonzero(free & ~parent & (evidence >= .2))
    n = min(len(selected), len(omitted))
    if n:
        remove = selected[np.lexsort((order[selected], evidence[selected]))[:n]]
        add = omitted[np.lexsort((-order[omitted], -evidence[omitted]))[:n]]
        parent[remove] = False
        parent[add] = True
    return n


def motion_features(frame, tracks, boxes, previous):
    centers = boxes[:, :2] + boxes[:, 2:] * .5
    height = np.maximum(1., boxes[:, 3])
    displacement = np.array([
        center - previous[tr][1] if tr in previous and previous[tr][0] == frame-1
        else [np.nan, np.nan] for tr, center in zip(tracks, centers, strict=True)
    ])
    legal = np.isfinite(displacement[:, 0])
    drift = np.median(displacement[legal], axis=0) if legal.sum() >= 2 else np.zeros(2)
    v = np.where(legal[:, None], displacement - drift, 0) / height[:, None]
    xy = (centers - np.median(centers, axis=0)) / np.maximum(1., np.ptp(centers, axis=0))
    s = np.log(height / np.median(height))
    for tr, center in zip(tracks, centers, strict=True):
        previous[tr] = (frame, center)
    return np.column_stack((xy, s, v)) / [.35, .35, .5, .3, .3]


def signed(kernel, pos, neg):
    yp = kernel[:, pos].max(axis=1)
    yn = kernel[:, neg].max(axis=1)
    return (yp - yn) / (yp + yn + 1e-8)


def evidence(appearance, visual_ok, geo, anchors):
    keys = sorted(anchors)
    sign, data, valid, positions = zip(*(anchors[k] for k in keys), strict=True)
    sign = np.asarray(sign, dtype=bool)
    pos, neg = np.flatnonzero(sign), np.flatnonzero(~sign)
    if not len(pos) or not len(neg):
        return None
    delta = geo[:, None, :] - np.asarray(positions)
    kg = np.exp(-.5 * np.sum(delta**2, axis=-1))
    kv = np.exp(-np.maximum(0., 1. - appearance @ np.asarray(data).T) / .2)
    kv[~visual_ok, :] = 0.
    kv[:, ~np.asarray(valid, dtype=bool)] = 0.
    # The visual comparison always requires potential support from both classes.
    has_visual_pair = any(valid[i] for i in pos) and any(valid[i] for i in neg)
    vis = signed(kv, pos, neg) if has_visual_pair else np.zeros(len(appearance))
    mis = signed(np.roll(kv, 1, axis=1), pos, neg) if has_visual_pair else np.zeros(len(appearance))
    return signed(kg, pos, neg), vis, mis


def play(obs, order, parent, features, valid, boxes, actions):
    arms = {key: parent.copy() for key in ARMS}
    anchors = defaultdict(dict)
    paid = defaultdict(set)
    audited = set()
    previous = {}
    running_loss = np.zeros(2, dtype=float)
    stats = Counter()
    swaps = defaultdict(Counter)
    for frame, ix in gaze.by_frame(obs).items():
        tracks = obs[ix, 1]
        addr = dict(zip(tracks, range(len(tracks)), strict=True))
        a = features[ix].astype(np.float32)
        a /= np.maximum(1e-8, np.linalg.norm(a, axis=1, keepdims=True))
        ok = valid[ix]
        g = motion_features(frame, tracks, boxes[ix], previous)
        weights = softmax(-2 * running_loss)
        pending = actions.get(frame, ())
        for q, tr, _ in pending:
            paid[q].add(tr)
        profiles = {}
        for q, points in anchors.items():
            pair = evidence(a, ok, g, points)
            if pair is None:
                continue
            j = np.array([tr not in paid[q] for tr in tracks], dtype=bool)
            geo, app, shuffle = pair
            profiles[q] = pair
            stats['supported_frame_queries'] += 1
            stats['supported_free_rows'] += int(j.sum())
            old = parent[q, ix]
            strengths = (geo, app, shuffle, (geo + app) * .5, weights[0]*geo + weights[1]*app)
            for name, strength in zip(ARMS, strengths, strict=True):
                mask = old.copy()
                n = pair_swap(mask, j, strength, order[q, ix])
                np.testing.assert_array_equal(mask[~j], old[~j])
                assert mask.sum() == old.sum()
                arms[name][q, ix] = mask
                swaps[name][q] += n
        for q, tr, p in pending:
            k = addr[tr]
            if q in profiles and tr not in anchors[q] and (q, tr) not in audited:
                geo, app, _ = profiles[q]
                prediction = .5 + .5 * np.array([geo[k], app[k]])
                running_loss += (prediction - p)**2
                stats['prequential_answers'] += 1
                audited.add((q, tr))
            if (p >= .8 or p <= .2) and tr not in anchors[q]:
                anchors[q][tr] = (p >= .8, a[k].copy(), bool(ok[k]), g[k].copy())
                stats['accepted_anchors'] += 1
    return arms, dict(stats), swaps, softmax(-2 * running_loss).tolist()


def contract():
    obs = np.array([(f, k) for f in (1, 2, 3) for k in (1, 2, 3, 4)])
    base = np.tile([False, True, False, True], 3)[None, :]
    app = np.tile(np.repeat(np.eye(2), 2, axis=0)[[0, 2, 0, 2]], (3, 1))
    box = np.tile([[1., 1., 5., 5.], [10., 1., 5., 5.], [2., 1., 5., 5.], [9., 1., 5., 5.]], (3, 1))
    valid = np.ones(len(obs), bool)
    score = base.astype(float)
    actions = {1: [(0, 1, .9), (0, 2, .1)], 2: [(0, 3, .85)]}
    a, s, _, _ = play(obs, score, base, app, valid, box, actions)
    np.testing.assert_array_equal(a['APPEARANCE'][0, :4], base[0, :4])
    assert s['prequential_answers'] == 1
    free_actions = {1: actions[1]}
    b = play(obs, score, base, app, valid, box, free_actions)[0]
    assert b['APPEARANCE'][0, 6] and not b['APPEARANCE'][0, 7]
    assert not b['SHUFFLED'][0, 6] and b['SHUFFLED'][0, 7]
    assert not a['APPEARANCE'][0, 6] and a['APPEARANCE'][0, 7]
    print('PASS past anchors, fixed count, exact paid protection, and distinct controls', flush=True)


def unit(job):
    u, pin, rank_pin = job
    guard = gaze.generation_guard()
    c = u['case']
    d, v, target = c['pair'], c['evaluated_video'], c['target']
    rank = RANKS / 'rank' / d / v
    p = rank / 'sealed.json'
    rank_record = read(p)
    assert sha(p) == rank_pin and rank_record['input'] == pin and not rank_record['GT_open_attempts']
    raw = rank / 'order.npy'
    assert sha(raw) == rank_record['rank_sha']
    order = np.load(raw, mmap_mode='r')
    md = gaze.subset_metadata(target, v)
    profile = md['videos'][v]
    obs = np.asarray(profile['observations'])
    boxes = np.array([list(map(float, line.split(',')[2:6])) for line in profile['lines']])
    parent_task = rank_record['task']
    parent = gaze.mask_from_seal(Path(parent_task['folder']), md)
    book = Path(u['book'])
    assert sha(book) == u['book_sha']
    quotes = read(book)
    ids = {e['expression_id']: i for i, e in enumerate(md['episodes'])}
    actions = primary.events(quotes, ids)
    asset = FEATURES / target / v
    receipt = read(asset / 'receipt.json')
    f = asset / 'features.npy'
    assert not receipt['GT_open_attempts'] and sha(f) == receipt['fresh_sha']
    np.testing.assert_array_equal(np.load(asset / 'observations.npy'), obs)
    a = np.load(f, mmap_mode='r')
    ok = np.load(asset / 'valid.npy').astype(bool).reshape(-1)
    assert len(a) == len(ok) == len(obs)
    arms, stats, swaps, weights = play(obs, order, parent, a, ok, boxes, actions)
    middle = (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    keep = obs[:, 0] <= middle
    short = play(obs[keep], order[:, keep], parent[:, keep], a[keep], ok[keep], boxes[keep],
                 {k: v for k, v in actions.items() if k <= middle})[0]
    root = OUT / 'units' / d / v
    tasks = []
    for name in ARMS:
        np.testing.assert_array_equal(arms[name][:, keep], short[name])
        dst = root / name
        gaze.seal_mask(dst, md, arms[name].ravel(), target=target,
                       model=gaze.PAIRS[d][0], method=name, GT_open_attempts=len(guard))
        gaze.verify_predictions(dst)
        tasks.append(dict(pair=d, video=v, method=name, folder=str(dst)))
    assert not guard
    data = root / 'sealed.json'
    write(data, dict(tasks=tasks, parent=parent_task, stats=stats, swaps=swaps, weights=weights, queries=len(ids),
                     calls=len(quotes), GT_open_attempts=0, rank=rank_pin, features=receipt['fresh_sha']))
    return str(root), sha(data)


def generate():
    start = perf_counter()
    s = read(primary.OUT / 'before_GT.json')
    ranks_file = RANKS / 'before_GT.json'
    rs = read(ranks_file)
    assert not rs['GT_open_attempts'] and rs['source'] == sha(primary.OUT / 'before_GT.json')
    jobs = []
    for u in read(primary.OUT / 'plan.json')['units']:
        c = u['case']
        d, v = c['pair'], c['evaluated_video']
        if d in SPORTS:
            jobs.append((u, s['units'][str(primary.OUT / 'units' / 'F25' / d / v)],
                         rs['units'][str(RANKS / 'rank' / d / v / 'sealed.json')]))
    assert len(jobs) == 90
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(unit, jobs))
    records = [read(Path(f) / 'sealed.json') for f in units]
    assert sum(r['queries'] for r in records) == 932 and sum(r['calls'] for r in records) == 1816
    assert all(not r['GT_open_attempts'] for r in records)
    arms = [t for r in records for t in r['tasks']]
    assert len(arms) == 450
    write(OUT / 'before_GT.json', dict(units=units, tasks=arms, GT_open_attempts=0, ranks=sha(ranks_file),
                                      seconds=perf_counter()-start))
    print('SEALED', len(arms), 'SportsMOT predictions', flush=True)


def assess(item):
    from scripts.a800_face_proxy_risk import truth

    p, h = item
    source = Path(p) / 'sealed.json'
    assert sha(source) == h
    r = read(source)
    d, v = source.parts[-3:-1]
    md = gaze.subset_metadata('SportsMOT', v)
    y = truth(md, 'SportsMOT', v)
    b = gaze.mask_from_seal(Path(r['parent']['folder']), md)
    obs = np.asarray(md['videos'][v]['observations'])
    ids = {e['expression_id']: i for i, e in enumerate(md['episodes'])}
    old_book = primary.original_book(d, v, 'SportsMOT')
    actions = primary.events(read(old_book), ids)
    capacity = anchor_capacity(obs, y, b, actions)
    categories = defaultdict(Counter)
    labels = {}
    for i, ep in enumerate(md['episodes']):
        name = ep['expression_id'].lower()
        if 'team' in name:
            category = 'TEAM'
        elif re.search('libero|goalkeeper|goalie|referee', name):
            category = 'ROLE'
        elif re.search('red|white|blue|yellow|black|green|orange', name):
            category = 'COLOUR'
        else:
            category = 'OTHER'
        labels[i] = category
        categories[category].update(queries=1, parent_true=int((y[i] & b[i]).sum()))
    totals = {}
    for task in r['tasks']:
        name = task['method']
        a = gaze.mask_from_seal(Path(task['folder']), md)
        add, lose = a & ~b, b & ~a
        assert add.sum() == lose.sum() == sum(r['swaps'].get(name, {}).values())
        totals[name] = dict(swaps=int(add.sum()), recovered=int((y & add).sum()), lost=int((y & lose).sum()))
        for category in categories:
            ids = [i for i, label in labels.items() if label == category]
            categories[category].update({
                name + '_swaps': int(add[ids].sum()),
                name + '_recovered': int((y[ids] & add[ids]).sum()),
                name + '_lost': int((y[ids] & lose[ids]).sum()),
            })
    return d, v, totals, categories, capacity


def anchor_capacity(obs, y, parent, actions):
    """Offline upper counts at the same paid addresses and the same protected roster."""
    paid = defaultdict(set)
    actual = defaultdict(dict)
    ideal = defaultdict(dict)
    out = Counter()
    for frame, ix in gaze.by_frame(obs).items():
        tracks = obs[ix, 1]
        addr = dict(zip(tracks, ix, strict=True))
        pending = actions.get(frame, ())
        for q, track, _ in pending:
            paid[q].add(track)
        for q in range(len(parent)):
            free = np.array([x not in paid[q] for x in tracks])
            true = y[q, ix] & free
            selected = parent[q, ix] & free
            omitted = int((true & ~selected).sum())
            false = int((~true & selected).sum())
            recoverable = min(omitted, false)
            if not recoverable:
                continue
            out['total'] += recoverable
            if len(set(actual[q].values())) == 2:
                out['actual_anchors'] += recoverable
            if len(set(ideal[q].values())) == 2:
                out['ideal_anchors'] += recoverable
        for q, track, p in pending:
            if p <= .2 or p >= .8:
                actual[q].setdefault(track, p >= .8)
            ideal[q].setdefault(track, bool(y[q, addr[track]]))
    return out


def evaluate():
    start = perf_counter()
    path = OUT / 'before_GT.json'
    manifest = read(path)
    assert not manifest['GT_open_attempts'] and len(manifest['units']) == 90
    assert len(manifest['tasks']) == 450 and all(sha(Path(p) / 'sealed.json') == h
                                                for p, h in manifest['units'].items())
    official = gaze.official_part(path, OUT / 'official.json')['official']
    arms = defaultdict(lambda: defaultdict(list))
    usage = defaultdict(Counter)
    for p in manifest['units']:
        r = read(Path(p) / 'sealed.json')
        d = r['parent']['pair']
        usage[d].update(r['stats'])
        for t in [dict(r['parent'], method='PARENT'), *r['tasks']]:
            arms[d][t['method']].append(t)
    matches = defaultdict(lambda: defaultdict(Counter))
    slices = defaultdict(lambda: defaultdict(Counter))
    capacity = defaultdict(Counter)
    with ProcessPoolExecutor(10) as pool:
        for d, _, stats, categories, opportunities in pool.map(assess, manifest['units'].items()):
            for name, values in stats.items():
                matches[d][name].update(values)
            for category, values in categories.items():
                slices[d][category].update(values)
            capacity[d].update(opportunities)
    rows, shifts, stats = [], [], {}
    methods = ('PARENT', *ARMS)
    for d, plan in sorted(arms.items()):
        groups = defaultdict(dict)
        r = {}
        for name in methods:
            scores, videos, error = result(plan[name])
            assert error == 0.
            r[name] = scores
            rows.append([d, name, *(f"{scores[k]:.5f}" for k in ('HOTA', 'DetA', 'AssA', 'IDF1', 'IDSW'))])
            for key, count in videos.items():
                g = groups[recording(key)]
                g[name] = g.get(name, 0) + count
        x = np.stack([np.stack([g[k] for k in methods]) for _, g in sorted(groups.items())])
        n = len(x)
        draws = hota(x[np.random.RandomState(0).randint(n, size=(2000, n))].sum(1))
        effects = {}
        for name in ARMS:
            i = methods.index(name)
            value = r[name]['HOTA'] - r['PARENT']['HOTA']
            interval = np.quantile(draws[:, i]-draws[:, 0], [.025, .975]).tolist()
            effects[name] = dict(delta=value, ci=interval)
            c = matches[d][name]
            shifts.append([d, name, c['swaps'], c['recovered'], c['lost'], f'{value:+.6f}',
                           f'[{interval[0]:+.6f}, {interval[1]:+.6f}]'])
        stats[d] = dict(metrics=r, parent_effect=effects, edits=matches[d], clusters=n)
    passes = all(
        stats[d]['parent_effect']['RECURSIVE']['delta'] >= .3
        and stats[d]['parent_effect']['RECURSIVE']['ci'][0] > 0
        and all(stats[d]['metrics']['RECURSIVE']['HOTA'] > stats[d]['metrics'][m]['HOTA']
                for m in ('FIXED', 'SHUFFLED')) for d in SPORTS
    )
    elapsed = perf_counter() - start
    write(primary.PUBLIC / (NAME + '.json'), dict(results=stats, evidence=usage, slices=slices,
          capacity=capacity, promoted=passes,
          generation_seal=sha(path), official=official, GT_open_attempts=0, new_Qwen_calls=0, new_GPU_calls=0,
          generation_seconds=manifest['seconds'], evaluation_seconds=elapsed))
    (primary.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# SportsMOT 同句异号锚点的固定人数复核',
        f"晋级门槛{'通过' if passes else '未通过'}。两向各 45 个剪辑、466 个表达、908 个原付费问答。"
        '全部对照保持每帧每句人数和已问成员。生成 GT 打开 0，新增教师及 GPU 为零。',
        table(['方向', '读出', 'HOTA', 'DetA', 'AssA', 'IDF1', 'IDSW'], rows),
        table(['方向', '读出', '换位', '恢复真行', '损失真行', 'HOTA 差', '95% CI'], shifts),
        table(['方向', '有异号锚的帧–句', '未问候选行', '先预测后收答', '接受的锚'],
              [[d, *(usage[d][k] for k in ('supported_frame_queries', 'supported_free_rows',
                                          'prequential_answers', 'accepted_anchors'))] for d in SPORTS]),
        table(['方向', '表达组', '表达', '父方法真行', '递归换位', '恢复', '丢失'],
              [[d, group, *(value[k] for k in ('queries', 'parent_true', 'RECURSIVE_swaps',
                                             'RECURSIVE_recovered', 'RECURSIVE_lost'))]
               for d in SPORTS for group, value in sorted(slices[d].items())]),
        table(['方向', '固定人数可修错误', '实际锚可触', '同地址理想锚可触'],
              [[d, *(capacity[d][k] for k in ('total', 'actual_anchors', 'ideal_anchors'))] for d in SPORTS]),
        '同地址理想锚只在事后以固定 IoU 匹配真值替换原老师的首次答复，'
        '给出该类选题能触及的换位数。它没有生成跟踪预测。',
        '误差行数来自封存后固定 IoU≥0.5 一对一匹配。HOTA 用完整官方 19 阈值，复算误差为 0.0。'
        '各差值按原录像聚类，配对 bootstrap 2,000 次、seed 0。'
        f"CPU 生成 {manifest['seconds']:.3f} 秒，官评与离线归因 {elapsed:.3f} 秒。"
        '本轮固定实际观察地址，结果说明这个读出能覆盖的错误，无法估计让新策略改变选题后的收益。',
        '[步骤和判据](face_sports_anchor_rank_20261202_PROTOCOL.md) · '
        '[机器表](face_sports_anchor_rank_20261202.json) · '
        '[固定 MOT 上界](face_causal_association_bound_20261202.md)',
    )) + '\n')
    print(rows, shifts, {d: dict(c) for d, c in usage.items()}, flush=True)


def oracle_unit(item):
    from scripts.a800_face_proxy_risk import truth

    path, expected = item
    source = Path(path)
    assert sha(source / 'sealed.json') == expected
    r = read(source / 'sealed.json')
    assert not r['GT_open_attempts']
    d, v = source.parts[-2:]
    target = 'SportsMOT'
    md = gaze.subset_metadata(target, v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    boxes = np.array([list(map(float, line.split(',')[2:6])) for line in bank['lines']])
    ids = {e['expression_id']: i for i, e in enumerate(md['episodes'])}
    original = primary.events(read(primary.original_book(d, v, target)), ids)
    assert sum(map(len, original.values())) == r['calls']
    parent = gaze.mask_from_seal(Path(r['parent']['folder']), md)
    rank = RANKS / 'rank' / d / v
    assert sha(rank / 'sealed.json') == r['rank']
    rank_file = rank / 'order.npy'
    assert sha(rank_file) == read(rank / 'sealed.json')['rank_sha']
    appearance = FEATURES / target / v
    feature_file = appearance / 'features.npy'
    assert sha(feature_file) == r['features']
    np.testing.assert_array_equal(np.load(appearance / 'observations.npy'), obs)
    order = np.load(rank_file, mmap_mode='r')
    feats = np.load(feature_file, mmap_mode='r')
    valid = np.load(appearance / 'valid.npy').astype(bool).reshape(-1)
    labels = truth(md, target, v)
    address = {tuple(key): i for i, key in enumerate(obs)}
    tasks, counts = [], {}
    for mode in ('POLARITY', 'PERFECT'):
        replaced = {}
        changed = 0
        for frame, requests in original.items():
            replaced[frame] = []
            for q, track, p in requests:
                actual = bool(labels[q, address[frame, track]])
                if mode == 'POLARITY':
                    value = p if (p >= .5) == actual else 1-p
                else:
                    value = float(actual)
                replaced[frame].append((q, track, value))
                changed += int((p >= .5) != actual)
        predictions, stats, swaps, _ = play(obs, order, parent, feats, valid, boxes, replaced)
        counts[mode] = dict(stats, label_polarity_errors=changed)
        for name in ('APPEARANCE', 'RECURSIVE'):
            key = f'ORACLE_{mode}_{name}'
            dest = OUT / 'oracle' / d / v / key
            y = predictions[name]
            plus, minus = y & ~parent, parent & ~y
            assert plus.sum() == minus.sum() == sum(swaps[name].values())
            counts[key] = dict(swaps=int(plus.sum()), recovered=int((plus & labels).sum()),
                               lost=int((minus & labels).sum()))
            gaze.seal_mask(dest, md, y.ravel(), target=target, model=gaze.PAIRS[d][0], method=key,
                           GT_open_attempts=len(ids), status='SEALED_ORACLE_AFTER_GT',
                           extra=dict(offline_oracle_uses_GT=True, source_generation_GT_open_attempts=0,
                                      source_seal=expected))
            tasks.append(dict(pair=d, video=v, method=key, folder=str(dest)))
    return tasks, counts


def oracle():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start = perf_counter()
    f = OUT / 'before_GT.json'
    r = read(f)
    base_eval = read(primary.PUBLIC / (NAME + '.json'))
    assert base_eval['generation_seal'] == sha(f) and base_eval['official']['evaluated_tasks'] == 450
    assert all(sha(Path(p) / 'sealed.json') == h for p, h in r['units'].items())
    with ProcessPoolExecutor(10) as pool:
        units = list(pool.map(oracle_unit, r['units'].items()))
    tasks = [t for batch, _ in units for t in batch]
    assert len(tasks) == 360
    sealed = OUT / 'oracle_seal.json'
    write(sealed, dict(source=sha(f), tasks=tasks, offline_oracle_uses_GT=True))
    with ProcessPoolExecutor(12) as pool:
        official = list(pool.map(oracle_evaluate, tasks))
    by = defaultdict(lambda: defaultdict(list))
    data = defaultdict(lambda: defaultdict(Counter))
    for batch, counts in units:
        d = batch[0]['pair']
        for k, values in counts.items():
            data[d][k].update(values)
        for task in batch:
            by[d][task['method']].append(task)
    rows, metrics = [], defaultdict(dict)
    for d, arms in sorted(by.items()):
        for name, sets in sorted(arms.items()):
            vals, _, err = result(sets)
            assert err <= 1e-9
            normal = name.split('_', 2)[2]
            control = base_eval['results'][d]['metrics']
            delta = vals['HOTA'] - control['PARENT']['HOTA']
            step = vals['HOTA'] - control[normal]['HOTA']
            metrics[d][name] = dict(scores=vals, delta_parent=delta, delta_actual_answer=step, recalc_error=err)
            ct = data[d][name]
            rows.append([d, name, f"{vals['HOTA']:.5f}", f'{step:+.5f}', f'{delta:+.5f}',
                         ct['swaps'], ct['recovered'], ct['lost']])
    elapsed = perf_counter() - start
    write(primary.PUBLIC / (NAME + '_oracle.json'), dict(
        metrics=metrics, receipts=data, seal=sha(sealed), evaluated=len(official),
        offline_oracle_uses_GT=True, new_teacher_calls=0, new_GPU_calls=0, seconds=elapsed,
    ))
    (primary.PUBLIC / (NAME + '_oracle.md')).write_text('\n\n'.join((
        '# 同一批问答地址上的真值替换',
        '【ORACLE，仅诊断】地址、时序、框、ID、保护及逐帧逐句人数完全相同。'
        'POLARITY 修正符号并保持置信度，PERFECT 将原地址答复换成二元匹配真值。',
        table(['方向', '读出', 'HOTA', '减实答版', '减父方法', '换位', '恢复真行', '丢失真行'], rows),
        f'360 套反事实生成后封存再官评。新增 GPU 和教师均为零，CPU 墙钟 {elapsed:.3f} 秒。'
        '反事实允许 GT，用途是解释发布的负结果。',
        '[正式无 GT 生成结果](face_sports_anchor_rank_20261202.md) · '
        '[登记](face_sports_anchor_rank_20261202_PROTOCOL.md) · '
        '[机器表](face_sports_anchor_rank_20261202_oracle.json)',
    )) + '\n')
    print(rows, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('contract', 'generate', 'evaluate', 'oracle'))
    globals()[p.parse_args().phase]()
