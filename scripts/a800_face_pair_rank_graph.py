"""Replay the sealed teacher ledger with indirect, causal rank corrections."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from flex_uda.active.pair_rank_graph import ARMS, play
from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_measurement_tables import PUBLIC
from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, file_sha, generation_guard, read, seal_mask, subset_metadata, verify_predictions,
)

NAME = 'face_pair_rank_graph_20261202'
OUT = CLOCK.parent / NAME
MODES = ('PARENT', *ARMS)
CONTRASTS = tuple((m, 'PARENT') for m in ARMS) + (
    ('GRAPH', 'POINT'), ('GRAPH', 'REVERSE'), ('FEEDBACK', 'HALF'), ('FEEDBACK', 'POINT'),
    ('FEEDBACK', 'REVERSE'),
)


def check_prefix(obs, source, base, events, window, frames, full):
    cut = (min(frames) + max(frames)) // 2
    select = obs[:, 0] <= cut
    kept = np.flatnonzero(select)
    prefix = play(obs[select], source[:, select], base[:, select],
                  {f: e for f, e in events.items() if f <= cut}, window, by_frame(obs[select]))
    for m in ARMS:
        np.testing.assert_array_equal(prefix[0][m], full[0][m][:, select])
        assert [[q, int(kept[a]), int(kept[b])] for q, a, b in prefix[1].get(m, [])] == [
            row for row in full[1].get(m, []) if obs[row[1], 0] <= cut
        ]
    assert prefix[3] == [row for row in full[3] if row[0] <= cut]


def contract():
    obs = np.array([(f, i) for f in (1, 2, 3, 4, 6) for i in (1, 2, 3)])
    base = (obs[:, 1] == 3)[None, :]
    score = np.zeros(base.shape)
    events = {1: [(0, 1, .95), (0, 2, .05)], 2: [(0, 2, .95), (0, 3, .05)],
              4: [(0, 1, .9), (0, 3, .1)]}
    frames = by_frame(obs)
    z = play(obs, score, base, events, 24, frames)
    assert z[1]['GRAPH'] == [[0, 6, 8]]
    assert not z[1].get('REVERSE')
    assert len(z[3]) == 1 and z[3][0][:4] == [4, 0, 1, 3]
    assert z[3][0][4] < z[3][0][5] and z[4]['observed_edges'] == 3
    for m in ARMS:
        for cols in frames.values():
            np.testing.assert_array_equal(z[0][m][:, cols].sum(1), base[:, cols].sum(1))
    check_prefix(obs, score, base, events, 24, frames, z)
    print('PASS comparisons, strictly prior forecast, paid action protection, fixed counts, gaps and prefix')


def generate_unit(item):
    guard = generation_guard()
    path, pin = Path(item[0]), item[1]
    assert file_sha(path) == pin
    row = read(path)
    d, v = row['direction'], row['video']
    parent = Path(row['parent']['folder'])
    journal = Path(row['journal'])
    assert not row['GT_open_attempts'] and not guard
    assert file_sha(journal) == row['journal_sha']
    assert file_sha(parent / 'predictions_seal.json') == row['parent_sha']
    assert not verify_predictions(parent)['GT_open_attempts']
    root = OUT / 'units' / d / v
    permit = root / 'sealed.json'
    if permit.exists():
        receipt = read(permit)
        assert receipt['clock'] == pin and receipt['actions'] == file_sha(root / 'actions.json')
        assert not receipt['GT_open_attempts']
        for task in receipt['tasks']:
            verify_predictions(Path(task['folder']))
        return str(root), file_sha(permit)

    model, target, meta, ids, obs, base, _, _ = load_unit(d, v, row['parent'])
    source = native_scores(d, v, meta)
    frames = by_frame(obs)
    answers = read(journal)
    assert len(answers) == row['calls']
    events, seen = defaultdict(list), set()
    for a in answers:
        f, tr, q, p = a['frame_id'], a['track_id'], ids[a['query_id']], a['probability']
        assert f >= max(a['causal_frames']) and 0 <= p <= 1
        assert tr in obs[frames[f], 1] and (f, tr, q) not in seen
        events[f].append((q, tr, p))
        seen.add((f, tr, q))
    lag = round(2.4 * FPS[target])
    z = play(obs, source, base, events, lag, frames)
    arms, moves, eligible, held, counts, weight = z
    check_prefix(obs, source, base, events, lag, frames, z)
    for m, mask in arms.items():
        assert int((mask != base).sum()) == 2 * len(moves.get(m, []))
        for q, a, b in moves.get(m, []):
            f = obs[a, 0]
            assert f == obs[b, 0] and not base[q, a] and base[q, b]
            assert all((f, obs[k, 1], q) not in seen for k in (a, b))
    tasks = []
    for m in ARMS:
        dest = root / m
        seal_mask(dest, meta, arms[m].ravel(), target=target, model=model, method=m, GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=d, video=v, method=m, folder=str(dest)))
    atomic_json(root / 'actions.json', dict(moves=moves, eligible=eligible, held=held))
    assert not guard
    atomic_json(permit, dict(clock=pin, actions=file_sha(root / 'actions.json'), tasks=tasks,
                     parent=dict(row['parent'], method='PARENT'), calls=row['calls'],
                     episodes=len(ids), stats=dict(counts), final_graph_weight=weight, GT_open_attempts=0))
    return str(root), file_sha(permit)


def generate():
    start = perf_counter()
    guard = generation_guard()
    path = CLOCK / 'before_GT.json'
    clock = read(path)
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_unit, sorted(clock['units'].items())))
    rows = [read(Path(p) / 'sealed.json') for p in units]
    assert not clock['GT_open_attempts'] and not guard and len(rows) == 148
    assert sum(x['calls'] for x in rows) == 14038 and sum(x['episodes'] for x in rows) == 3506
    tasks = [t for r in rows for t in r['tasks']]
    assert len(tasks) == len(ARMS) * 148
    atomic_json(OUT / 'before_GT.json', dict(clock=file_sha(path), units=units, tasks=tasks,
                 calls=14038, episodes=3506, GT_open_attempts=0, generation_seconds=perf_counter()-start))
    print('SEALED', len(tasks), 'official jobs and', len(rows), 'unit receipts', flush=True)


def attribution(item):
    from scripts.a800_face_proxy_risk import truth

    folder, expected = Path(item[0]), item[1]
    assert file_sha(folder / 'sealed.json') == expected
    row = read(folder / 'sealed.json')
    assert row['actions'] == file_sha(folder / 'actions.json')
    d, v = folder.parts[-2:]
    target = PAIRS[d][1]
    actions = read(folder / 'actions.json')
    n = Counter(row['stats'])
    metrics = defaultdict(Counter)
    if actions['eligible']:
        gold = truth(subset_metadata(target, v), target, v)
        for q, add, drop in actions['eligible']:
            gain = gold[q, add].astype(int) - gold[q, drop].astype(int)
            n.update(correctable_lists=int((gain > 0).any()), harmful_lists=int((gain < 0).any()))
        for m, values in actions['moves'].items():
            for q, a, b in values:
                metrics[m].update(swaps=1, correct_added=int(gold[q, a]), correct_removed=int(gold[q, b]),
                                  improved=int(gold[q, a] and not gold[q, b]),
                                  harmed=int(gold[q, b] and not gold[q, a]))
    for _, _, _, _, p, r, w, y in actions['held']:
        for name, forecast in [('POINT',p), ('GRAPH',r), ('HALF',(p+r)*.5), ('FEEDBACK',w)]:
            metrics[name]['held_brier_sum'] += (forecast-y)**2
    return d, v, [row['parent'], *row['tasks']], n, dict(metrics), row['final_graph_weight']


def summarize(d, group):
    from scripts.a800_face_deferred_gaze import result

    tasks, stats, counts, weights = defaultdict(list), defaultdict(Counter), Counter(), []
    for _, _, t, n, a, weight in group:
        for job in t:
            tasks[job['method']].append(job)
        counts.update(n)
        weights.append(weight)
        for m, values in a.items():
            stats[m].update(values)
    summary, by_cluster, errors = {}, defaultdict(dict), {}
    for m in MODES:
        summary[m], frames, errors[m] = result(tasks[m])
        for v, x in frames.items():
            cluster = v.rsplit('_c', 1)[0] if PAIRS[d][1] == 'SportsMOT' else v
            by_cluster[cluster][m] = by_cluster[cluster].get(m, 0) + x
    stat = np.stack([np.stack([v[m] for m in MODES]) for _, v in sorted(by_cluster.items())])
    points = hota(stat.sum(0))
    np.testing.assert_allclose(points, [summary[m]['HOTA'] for m in MODES], rtol=0, atol=1e-9)
    assert all(x['rows'] == summary['PARENT']['rows'] for x in summary.values())
    k = len(stat)
    boot = hota(stat[np.random.RandomState(0).randint(k, size=(2000, k))].sum(1))
    effects, replicates = {}, {}
    for a, b in CONTRASTS:
        i, j = MODES.index(a), MODES.index(b)
        tag = a + '-' + b
        delta = boot[:, i] - boot[:, j]
        effects[tag] = dict(point=float(points[i]-points[j]),
                            interval=np.quantile(delta, [.025, .975]).tolist() if k > 4 else None)
        replicates[tag] = delta
    return dict(metrics=summary, effects=effects, errors=errors, clusters=k, counts=counts,
                mechanism=stats, mean_graph_weight=float(np.mean(weights))), replicates


def evaluate():
    start = perf_counter()
    src = OUT / 'before_GT.json'
    seal = read(src)
    assert not seal['GT_open_attempts']
    official = official_part(src, OUT / 'official.json')
    groups, draws, output = defaultdict(list), defaultdict(list), {}
    with ProcessPoolExecutor(10) as pool:
        for row in pool.map(attribution, seal['units'].items()):
            groups[row[0]].append(row)
    for d, group in sorted(groups.items()):
        output[d], replicates = summarize(d, group)
        for c, values in replicates.items():
            draws[c].append(values)
    macro = {m: float(np.mean([r['metrics'][m]['HOTA'] for r in output.values()])) for m in MODES}
    effects = {c: dict(point=float(np.mean([r['effects'][c]['point'] for r in output.values()])),
                       interval=np.quantile(np.mean(x, axis=0), [.025, .975]).tolist()) for c, x in draws.items()}
    signs = sum(r['effects']['FEEDBACK-PARENT']['point'] > 0 for r in output.values())
    promote = (signs >= 4 and effects['FEEDBACK-PARENT']['point'] >= .3 and
               all(effects['FEEDBACK-'+m]['interval'][0] > 0 for m in ('PARENT','POINT','REVERSE')))
    atomic_json(PUBLIC / (NAME + '.json'), dict(macro=macro, effects=effects, directions=output,
                 positive=signs, promote=bool(promote), teacher_new=0, gpu_new=0, paid=seal['calls'],
                 generation=seal['generation_seconds'], evaluation=perf_counter()-start, gt=0,
                 seal=file_sha(src), official_sha=file_sha(OUT / 'official.json'), official=official['official']))
    print('FULL OFFICIAL', macro, 'promote=', promote, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['contract', 'generate', 'evaluate'])
    globals()[parser.parse_args().step]()
