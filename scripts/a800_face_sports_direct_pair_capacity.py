"""Direct same-frame comparison opportunity at the sealed SportsMOT F25 clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_causal_pareto as main
from scripts.a800_face_causal_association_bound import OUT as RANKS
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_rank_graph import hota
from scripts.a800_face_paired_live import recording

NAME = 'face_sports_direct_pair_capacity_20261202'
OUT = main.OUT.parent / NAME
gaze, read, sha, write = main.gaze, main.read, main.sha, main.write
POLICIES = ('NEAR', 'PERSIST')
MODES = ('NOW', 'HOLD1s', 'OPT1s')


def schedule(obs, order, parent, actions, policy):
    extensions, protected, asked = {}, defaultdict(set), set()
    use = Counter()
    credit = 0
    purchases = []
    for t, ix in gaze.by_frame(obs).items():
        tracks = obs[ix, 1]
        records = actions.get(t, ())
        credit += len(records)
        for q, tr, _ in records:
            protected[q].add(tr)
        roster = parent[:, ix]
        streak = np.ones(roster.shape, dtype=np.int32)
        for j, tr in enumerate(tracks):
            old = extensions.get(tr)
            if old is not None and old[0]+1 == t:
                streak[:, j] += old[2] * (roster[:, j] == old[1])
            extensions[tr] = t, roster[:, j], streak[:, j]
        if credit < 2:
            continue
        pairs = []
        for q, line in enumerate(roster):
            sorted_ix = np.argsort(-order[q, ix], kind='stable')
            rank = np.argsort(sorted_ix)
            free = np.asarray([tr not in protected[q] for tr in tracks])
            left = list(sorted_ix[(line & free)[sorted_ix]])[-3:]
            right = list(sorted_ix[(~line & free)[sorted_ix]])[:3]
            for a in left:
                for b in right:
                    key = q, int(tracks[a]), int(tracks[b])
                    if (q, *sorted(key[1:])) in asked:
                        continue
                    life = int(min(streak[q, a], streak[q, b])) if policy == 'PERSIST' else 0
                    pairs.append((-life, use[q], int(rank[b]-rank[a]), *key))
        selected_queries = set()
        for _, _, gap, q, a, b in sorted(pairs):
            if q in selected_queries:
                continue
            purchases.append(dict(frame=t, query=q, selected=a, omitted=b, rank_gap=gap))
            asked.add((q, *sorted((a, b))))
            use[q] += 1
            selected_queries.add(q)
            credit -= 2
            if credit < 2 or len(selected_queries) == 2:
                break
    spent = 2 * len(purchases)
    assert spent + credit == sum(map(len, actions.values()))
    return purchases, credit


def play(obs, parent, truth, asks, old_actions):
    out = {m: parent.copy() for m in MODES}
    queries = defaultdict(list)
    protected = defaultdict(set)
    for x in asks:
        queries[x['frame']].append(x)
    active = []
    counters = Counter()
    previous = None
    for t, cols in gaze.by_frame(obs).items():
        if previous is not None and t != previous + 1:
            active = []
        previous = t
        address = dict(zip(obs[cols, 1], cols, strict=True))
        for q, tr, _ in old_actions.get(t, ()):
            protected[q].add(tr)
        arrivals = queries.get(t, ())
        for row in arrivals:
            q, a, b = row['query'], row['selected'], row['omitted']
            j, k = address[a], address[b]
            assert parent[q, j] and not parent[q, k] and not ({a, b} & protected[q])
            if not truth[q, j] and truth[q, k]:
                out['NOW'][q, [j, k]] = [False, True]
                active.append((t, q, a, b))
                counters['correctable_purchases'] += 1
        survivors, used = [], set()
        for start, q, a, b in active:
            if t-start >= 25 or a not in address or b not in address:
                continue
            j, k = address[a], address[b]
            if not parent[q, j] or parent[q, k] or {a, b} & protected[q] or (q, a) in used or (q, b) in used:
                continue
            survivors.append((start, q, a, b))
            used.update(((q, a), (q, b)))
            out['HOLD1s'][q, [j, k]] = [False, True]
            counters['carried'] += 1
            if not truth[q, j] and truth[q, k]:
                out['OPT1s'][q, [j, k]] = [False, True]
                counters['carried_correct'] += 1
            elif truth[q, j] and not truth[q, k]:
                counters['carried_reversed'] += 1
        active = survivors
        for mask in out.values():
            np.testing.assert_array_equal(mask[:, cols].sum(1), parent[:, cols].sum(1))
    return out, counters


def contract():
    obs = np.array([(t, tr) for t in (1, 2, 3, 4) for tr in (1, 2, 3)])
    b = np.tile([True, False, False], 4)[None, :]
    order = np.tile([2., 1., 0.], 4)[None, :]
    actions = {1: [(0, 3, .8)], 2: [(0, 3, .8)]}
    ask, left = schedule(obs, order, b, actions, 'NEAR')
    assert left == 0 and len(ask) == 1 and ask[0]['frame'] == 2
    y = np.tile([False, True, False], 4)[None, :]
    y[:, -3:] = [[True, False, False]]
    edited, counts = play(obs, b, y, ask, actions)
    assert counts['correctable_purchases'] == 1 and counts['carried_correct'] == 2
    assert counts['carried_reversed'] == 1
    assert edited['HOLD1s'][0, -2] and not edited['OPT1s'][0, -2]
    print('PASS past credits, protected tracks, fixed counts, and causal expiry', flush=True)


def load(ranks_file, rank_pin):
    assert sha(ranks_file) == rank_pin
    record = read(ranks_file)
    task = record['task']
    d, v = task['pair'], task['video']
    md = gaze.subset_metadata('SportsMOT', v)
    obs = np.asarray(md['videos'][v]['observations'])
    parent = gaze.mask_from_seal(Path(task['folder']), md)
    path = ranks_file.with_name('order.npy')
    assert sha(path) == record['rank_sha'] and not record['GT_open_attempts']
    order = np.load(path, mmap_mode='r')
    ids = {e['expression_id']: i for i, e in enumerate(md['episodes'])}
    source = main.original_book(d, v, 'SportsMOT')
    action = main.events(read(source), ids)
    return task, md, obs, order, parent, action


def plan_unit(item):
    guard = gaze.generation_guard()
    f, pin = item
    task, _, obs, order, parent, actions = load(Path(f), pin)
    d, v = task['pair'], task['video']
    cutoff = (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    keep = obs[:, 0] <= cutoff
    prefix_actions = {f: a for f, a in actions.items() if f <= cutoff}
    policies = {}
    for kind in POLICIES:
        a, available = schedule(obs, order, parent, actions, kind)
        short, _ = schedule(obs[keep], order[:, keep], parent[:, keep], prefix_actions, kind)
        assert short == [row for row in a if row['frame'] <= cutoff]
        policies[kind] = dict(asks=a, unspent=available, calls=2 * len(a))
    assert not guard
    dest = OUT / 'design' / d / v / 'sealed.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    write(dest, dict(rank=f, rank_pin=pin, parent=task, policies=policies,
                     calls=sum(map(len, actions.values())), GT_open_attempts=0))
    return str(dest), sha(dest)


def generate():
    start = perf_counter()
    f = RANKS / 'before_GT.json'
    s = read(f)
    assert not s['GT_open_attempts']
    scope = [(p, h) for p, h in s['units'].items() if Path(p).parts[-3] in ('C3', 'C4')]
    assert len(scope) == 90
    with ProcessPoolExecutor(10) as pool:
        manifest = dict(pool.map(plan_unit, scope))
    assert sum(read(Path(p))['calls'] for p in manifest) == 1816
    write(OUT / 'before_GT.json', dict(units=manifest, rank=sha(f), GT_open_attempts=0,
                                      seconds=perf_counter()-start))
    print('SEALED 90 same-clock direct-pair plans', flush=True)


def counterfactual(item):
    from scripts.a800_face_proxy_risk import truth

    p, pin = item
    r = read(Path(p))
    assert sha(Path(p)) == pin and not r['GT_open_attempts']
    task, md, obs, _, parent, old = load(Path(r['rank']), r['rank_pin'])
    d, v = task['pair'], task['video']
    y = truth(md, 'SportsMOT', v)
    tasks, counts = [], {}
    for kind, scope in r['policies'].items():
        masks, tally = play(obs, parent, y, scope['asks'], old)
        counts[kind] = dict(tally, calls=scope['calls'], available=r['calls'], pairs=len(scope['asks']))
        for m, mask in masks.items():
            name = kind + '_' + m
            dest = OUT / 'oracle' / d / v / name
            gaze.seal_mask(dest, md, mask.ravel(), target='SportsMOT', model=gaze.PAIRS[d][0],
                           method='ORACLE_' + name, GT_open_attempts=len(md['episodes']),
                           status='SEALED_ORACLE_AFTER_GT', extra=dict(offline_oracle_uses_GT=True,
                               source_generation_GT_open_attempts=0, source_seal=pin))
            tasks.append(dict(pair=d, video=v, method=name, folder=str(dest)))
    return task, tasks, counts


def evaluate():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start = perf_counter()
    source = OUT / 'before_GT.json'
    s = read(source)
    assert not s['GT_open_attempts'] and len(s['units']) == 90
    assert all(sha(Path(p)) == h for p, h in s['units'].items())
    with ProcessPoolExecutor(10) as pool:
        units = list(pool.map(counterfactual, s['units'].items()))
    tasks = [x for _, batch, _ in units for x in batch]
    assert len(tasks) == 540
    f = OUT / 'oracle_seal.json'
    write(f, dict(design=sha(source), tasks=tasks, offline_oracle_uses_GT=True))
    with ProcessPoolExecutor(12) as pool:
        done = list(pool.map(oracle_evaluate, tasks))
    runs = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: defaultdict(Counter))
    for task, batch, rows in units:
        d = task['pair']
        runs[d]['PARENT'].append(task)
        for one in batch:
            runs[d][one['method']].append(one)
        for method, n in rows.items():
            counts[d][method].update(n)
    metrics, table_rows, cost_rows = {}, [], []
    for d, arms in sorted(runs.items()):
        data, grouped = {}, defaultdict(dict)
        methods = list(arms)
        for name, tasks in arms.items():
            summary, videos, error = result(tasks)
            assert error <= 1e-9
            data[name] = dict(metrics=summary, error=error)
            for v, seq in videos.items():
                block = grouped[recording(v)]
                block[name] = block.get(name, 0) + seq
        x = np.stack([np.stack([block[m] for m in methods]) for _, block in sorted(grouped.items())])
        n = len(x)
        draw = hota(x[np.random.RandomState(0).randint(n, size=(2000, n))].sum(1))
        baseline = methods.index('PARENT')
        for i, m in enumerate(methods):
            delta = data[m]['metrics']['HOTA'] - data['PARENT']['metrics']['HOTA']
            ci = np.quantile(draw[:, i] - draw[:, baseline], [.025, .975]).tolist()
            data[m].update(delta=delta, ci=ci)
            table_rows.append([d, m, f"{data[m]['metrics']['HOTA']:.6f}",
                               f'{delta:+.6f}', f'[{ci[0]:+.6f}, {ci[1]:+.6f}]'])
        metrics[d] = data
        for pol, x in sorted(counts[d].items()):
            cost_rows.append([d, pol, *(x[k] for k in ('available', 'calls', 'pairs',
                'correctable_purchases', 'carried', 'carried_correct', 'carried_reversed'))])
    passes = [p for p in POLICIES if all(metrics[d][p+'_OPT1s']['delta'] >= .30 for d in metrics)]
    write(main.PUBLIC / (NAME + '.json'), dict(metrics=metrics, capacity=counts, qualified=passes,
          seal=sha(f), evaluated=len(done), GT_generation_attempts=0, GPU_calls=0, teacher_calls=0,
          oracle=True, planning_seconds=s['seconds'], evaluation_seconds=perf_counter()-start))
    (main.PUBLIC / (NAME+'.md')).write_text('\n\n'.join((
        '# 原预算下同帧直问可触达的排序错误',
        '【ORACLE，仅诊断】90 个方向–剪辑、每方向 466 条表达和 908 个原预算名额。'
        '所有新动作先按严格因果顺序独立封存，CAP 诊断再读取独立 GT。'
        '仅在同一表达内保持人数并换入换出，已问候选保持原选择。',
        table(['方向', '方法', 'HOTA', '相对原方法', '配对 95% CI'], table_rows),
        table(['方向', '排程', '原名额', '使用', '直接对', '可纠正首问', '传播条数',
               '仍可纠正', '标签反转'], cost_rows),
        f"两方向容量均达到 +.30 HOTA 的排程数为 {len(passes)}。"
        '真实采购在同地址理想答复上进行的能力模拟之外还会遇到两份答案的相关误差，'
        '以及保留原问所忽略的机会成本。540 套离线预测先封存再官评，GPU 与新教师均为零。',
        '[事前约定](face_sports_direct_pair_capacity_20261202_PROTOCOL.md) · '
        '[机器表](face_sports_direct_pair_capacity_20261202.json) · '
        '[跨轨迹传播反事实](face_sports_anchor_rank_20261202_oracle.md)',
    ))+'\n')
    print(table_rows, cost_rows, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('contract', 'generate', 'evaluate'))
    globals()[p.parse_args().phase]()
