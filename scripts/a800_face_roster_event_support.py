"""Measure whether causally observable evidence can distinguish helpful roster edits."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_causal_roster_tv as tv

OUT = tv.OUT.with_name('face_roster_event_support_20261204')
SOURCE = tv.OUT / 'tracking' / 'before_GT.json'
SIGNALS = ('source', 'prior_paid', 'source_change', 'kinematic_change')
EDGES = ('NO_EDGE', '0', '1_TO_3', '4_TO_10', '11_PLUS')


def addresses(obs):
    by_frame = tv.gaze.by_frame(obs)
    previous = np.full(len(obs), -1, dtype=np.int32)
    index = {}
    for frame, rows in by_frame.items():
        for column in rows:
            track = int(obs[column, 1])
            last = index.get(track, -1)
            if last != -1 and obs[last, 0] == frame - 1:
                previous[column] = last
            index[track] = column
    return by_frame, previous


def features(obs, boxes, base, coupled, margin, paid, fps):
    by_frame, previous = addresses(obs)
    query, column = np.nonzero(base != coupled)
    last = previous[column]
    assert np.all(last >= 0)
    add = coupled[query, column]
    direction = np.where(add, 1., -1.)
    center = boxes[:, :2] + boxes[:, 2:] / 2.
    scale = np.sqrt(np.prod(boxes[:, 2:], axis=1))
    assert np.isfinite(scale).all() and (scale > 0).all()
    velocity = center - center[np.maximum(0, previous)]
    motion = (np.linalg.norm(velocity[column] - velocity[last], axis=1) / scale[column])
    motion[previous[last] < 0] = np.nan
    change = (margin[query, column] - margin[query, last]) * direction
    source = margin[query, column] * direction
    last_paid = {}
    prior = np.full(len(query), np.nan)
    events = defaultdict(list)
    for j, frame in enumerate(obs[column, 0]):
        events[int(frame)].append(j)
    for frame in by_frame:
        for j in events[frame]:
            key = int(query[j]), int(obs[column[j], 1])
            old = last_paid.get(key)
            if old is not None and frame - old[0] <= fps:
                prior[j] = (2 * old[1] - 1) * direction[j]
        for key, probability in paid.get(frame, {}).items():
            last_paid[key] = (frame, probability)
    return dict(query=query, column=column, previous=last, add=add,
                base_flip=base[query, column] != base[query, last],
                evidence=np.stack((source, prior, change, motion), axis=1))


def generate_unit(stamp):
    guard = tv.gaze.generation_guard()
    unit = tv.f25.verified(stamp)
    direction, video = unit['key'].split('/')
    source, target = tv.gaze.PAIRS[direction]
    name = OUT / 'features' / direction / video
    name.mkdir(parents=True, exist_ok=True)
    metadata = tv.gaze.subset_metadata(target, video)
    query_text = [x['query_text'] for x in metadata['episodes']]
    attrs = tv.parse_v4_query_semantics(query_text)
    temporal = np.array([bool(a['mot'] or a['side'] or a['hdir'] or tv.VOLATILE.search(q))
                         for a, q in zip(attrs, query_text, strict=True)])
    video_data = metadata['videos'][video]
    obs = np.array(video_data['observations'])
    bbox = np.array([line.split(',')[2:6] for line in video_data['lines']], dtype=float)
    base, coupled = [tv.official.fair.source_mask(unit['tasks'][a], unit['pins'][a], metadata)
                     for a in ('BASE', 'COUPLED')]
    parent = tv.f25.verified(unit['audit']['source'])
    paid, _, _ = tv.paid_book(parent['audit']['root'], metadata['episodes'])
    score = tv.predicates.margin_cube(target, source, metadata, video)
    data = features(obs, bbox, base, coupled, score, paid, tv.FPS[target])
    cut = int((obs[0, 0] + obs[-1, 0]) // 2)
    keep = obs[:, 0] <= cut
    short = features(obs[keep], bbox[keep], base[:, keep], coupled[:, keep],
                     score[:, keep], paid, tv.FPS[target])
    edits = keep[data['column']]
    columns = np.flatnonzero(keep)
    for field in ('column', 'previous'):
        short[field] = columns[short[field]]
    for field in data:
        np.testing.assert_array_equal(data[field][edits], short[field])
    assert not guard
    assert len(data['column']) == unit['audit']['counts']['edits']
    np.savez_compressed(name / 'events.npz', **data, temporal=temporal[data['query']])
    tv.write(name / 'sealed.json', dict(key=unit['key'], source=stamp,
             data_sha=tv.sha(name / 'events.npz'), GT_open_attempts=0, prefix=True,
             edits=int(edits.size), queries=len(query_text)))
    return str(name / 'sealed.json'), tv.sha(name / 'sealed.json')


def generate():
    guard = tv.gaze.generation_guard()
    start = perf_counter()
    source = tv.read(SOURCE)
    assert source['GT_open_attempts'] == 0
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_unit, source['units'].items()))
    receipts = [tv.f25.verified(x) for x in units.items()]
    assert len(units) == 148 and sum(x['queries'] for x in receipts) == 3506 and not guard
    assert sum(x['edits'] for x in receipts) == 245317
    tv.write(OUT / 'before_GT.json', dict(units=units, source=tv.sha(SOURCE),
             protocol=tv.sha(OUT / 'PROTOCOL.md'), GT_open_attempts=0, seconds=perf_counter() - start))


def assess_unit(stamp):
    from scripts.a800_face_proxy_risk import truth

    unit = tv.f25.verified(stamp)
    event_file = Path(stamp[0]).with_name('events.npz')
    assert not unit['GT_open_attempts'] and tv.sha(event_file) == unit['data_sha']
    direction, video = unit['key'].split('/')
    target = tv.gaze.PAIRS[direction][1]
    md = tv.gaze.subset_metadata(target, video)
    matches = truth(md, target, video)
    obs = np.array(md['videos'][video]['observations'])
    by_frame, prev = addresses(obs)
    with np.load(event_file) as inp:
        data = dict(inp)
    q, c = data['query'], data['column']
    assert np.array_equal(prev[c], data['previous'])
    now = matches[q, c]
    before = matches[q, prev[c]]
    correct = now == data['add']

    # Age since the last observed truth-state transition within each continuous span.
    last_edge = np.full(matches.shape, -1, dtype=np.int32)
    for frame, columns in by_frame.items():
        current = columns[prev[columns] >= 0]
        previous = prev[current]
        last_edge[:, current] = np.where(matches[:, current] != matches[:, previous],
                                         frame, last_edge[:, previous])
    edge_frame = last_edge[q, c]
    age = obs[c, 0] - edge_frame
    age = np.select([edge_frame < 0, age == 0, age <= 3, age <= 10], [0, 1, 2, 3], default=4)
    state = 2 * before.astype(int) + now.astype(int)
    return direction, video, data, correct, state, age


def auc_components(groups):
    # Every off-diagonal cell counts cross-video wins for an ordered positive/negative pair.
    positive = [score[y] for score, y in groups]
    negative = [np.sort(score[~y]) for score, y in groups]
    n_positive = np.array([p.size for p in positive], dtype=float)
    n_negative = np.array([n.size for n in negative], dtype=float)
    wins = np.array([[.5 * (np.searchsorted(n, p, 'left').sum() +
                           np.searchsorted(n, p, 'right').sum())
                      for n in negative] for p in positive])
    return wins, n_positive, n_negative


def accuracy(scores, all_count, draws):
    wins, p, n = auc_components(scores)
    denominator = p.sum() * n.sum()
    auc = float(wins.sum() / denominator) if denominator else None
    interval = None
    if draws is not None and auc is not None:
        w = np.einsum('bi,ij,bj->b', draws, wins, draws)
        count = (draws @ p) * (draws @ n)
        if (count > 0).any():
            interval = np.quantile(w[count > 0] / count[count > 0], [.025, .975]).tolist()
    return dict(auroc=auc, interval=interval, total=all_count,
                observed=int((p+n).sum()), helpful=int(p.sum()), harmful=int(n.sum()))


def summarize_direction(direction, units):
    strata = defaultdict(list)
    for video, data, score, state, age in units:
        recording = video.rsplit('_c', 1)[0] if direction in ('C3', 'C4') else video
        strata[recording].append((data, score))
    draw = None
    if direction not in ('C2', 'C5'):
        rng = np.random.RandomState(0)
        n = len(strata)
        draw = np.array([np.bincount(x, minlength=n) for x in rng.randint(n, size=(2000, n))])
    tables = {}
    for add, label in ((True, 'ADD'), (False, 'DROP')):
        for temporal_only in (False, True):
            result = {}
            for f, name in enumerate(SIGNALS):
                groups = []
                all_count = 0
                for samples in strata.values():
                    values, labels = [], []
                    for data, correct in samples:
                        include = data['add'] == add
                        if temporal_only:
                            include &= data['temporal']
                        all_count += int(include.sum())
                        include &= np.isfinite(data['evidence'][:, f])
                        values.append(data['evidence'][include, f])
                        labels.append(correct[include])
                    groups.append((np.concatenate(values), np.concatenate(labels)))
                result[name] = accuracy(groups, all_count, draw)
            tables[label + ('_TEMPORAL' if temporal_only else '')] = result
    # Axes are edit type (drop, add), parent flip, truth status (00, 01, 10, 11), edge age.
    edits = np.zeros((2, 2, 4, len(EDGES)), dtype=np.int64)
    for _, data, _, state, age in units:
        np.add.at(edits, (data['add'].astype(int), data['base_flip'].astype(int), state, age), 1)
    return dict(evidence=tables, edits=edits.tolist(), videos=len(units), clusters=len(strata))


def evaluate():
    start = perf_counter()
    from scripts.a800_face_single_ledger import canonical_oracle

    receipt = OUT / 'before_GT.json'
    sealed = tv.read(receipt)
    assert sealed['source'] == tv.sha(SOURCE) and not sealed['GT_open_attempts']
    assert sealed['protocol'] == tv.sha(OUT / 'PROTOCOL.md')
    canonical_oracle()
    with ProcessPoolExecutor(12) as pool:
        results = defaultdict(list)
        for direction, *unit in pool.map(assess_unit, sealed['units'].items()):
            results[direction].append(unit)
    table = {d: summarize_direction(d, results[d])
             for d in sorted(results)}
    gate = {}
    for label in ('ADD', 'DROP'):
        for name in SIGNALS:
            dx = {d: t['evidence'][label][name] for d, t in table.items()}
            gate[f'{label}/{name}'] = [d for d, r in dx.items()
                 if r['total'] and r['observed'] / r['total'] >= .20
                 and r['auroc'] is not None and r['auroc'] >= .65]
    tv.write(OUT / 'RESULT.json', dict(results=table, gate=gate,
             qualified=any(len(hit) >= 4 for hit in gate.values()), edge_bins=EDGES,
             predictions_seal=[str(receipt), tv.sha(receipt)], evaluation_seconds=perf_counter()-start))


def contract():
    obs = np.array([(1, 4), (2, 4), (3, 4), (5, 4), (6, 4)])
    box = np.array([[0, 0, 2, 2], [1, 0, 2, 2], [3, 0, 2, 2], [3, 0, 2, 2], [3, 0, 2, 2]])
    base = np.array([[False, False, True, False, True]])
    coupled = np.array([[False, True, False, False, False]])
    margin = np.array([[.2, .3, .4, .1, .2]])
    paid = {2: {(0, 4): .75}}
    data = features(obs, box, base, coupled, margin, paid, fps=2)
    np.testing.assert_array_equal(data['previous'], [0, 1, 3])
    np.testing.assert_allclose(data['evidence'][:, 1], [np.nan, -.5, np.nan])
    np.testing.assert_allclose(data['evidence'][:, 3], [np.nan, .5, np.nan])
    s = [(np.array([0., 1., 1.]), np.array([False, True, False])),
         (np.array([0., 1.]), np.array([False, True]))]
    assert accuracy(s, 5, np.array([[1, 1]]))['auroc'] == 5 / 6
    print('PASS strictly previous teacher feedback, motion continuity and tied cross-video AUROC')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().stage]()
