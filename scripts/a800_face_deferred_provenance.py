"""Attribute changes in the sealed native masks to their last paid observation."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import a800_face_deferred_high_resolution as model

lifetime = model.pair.parent.focus.lifetime
review = model.pair.parent.review


def unpack_stream(obs, base, roots, attrs, fps, tape, new_keys):
    tracks = lifetime.tracks(obs)
    sensors = tuple(np.zeros(len(obs), dtype=np.int8) for _ in range(3))
    signs = np.zeros(base.shape, dtype=np.int8)
    new_at = np.full(base.shape, -1, dtype=np.int32)
    for t, q, k, probability, lo, hi, *_ in lifetime.scopes(obs, tape, roots, sensors, attrs, fps):
        idx = tracks[k][lo:hi]
        signs[q, idx] = review.label(probability)
        if (t, q, k) in new_keys:
            new_at[q, idx] = t
    return np.where(signs != 0, signs > 0, base), new_at


def derive(case):
    folder, task = case
    guard = model.gaze.generation_guard()
    entry = model.verify(task)
    evidence = model.verify(entry['audit']['source'])
    plan = model.verify(evidence['plan'])
    key = plan['key']
    _, _, (_, md, obs, base, _, attrs, _, fps, _, roots, _), tape, bought, _ = model.setup(key, plan['source'])
    withhold = model.official.fair.source_mask(entry['tasks']['WITHHOLD'], entry['pins']['WITHHOLD'], md)
    actual, _ = unpack_stream(obs, base, roots, attrs, fps, tape, set())
    np.testing.assert_array_equal(actual, withhold)
    cells = {}
    for arm in model.ARMS:
        extra = [(r['t'], q, r['targets'][arm], float(p)) for r in evidence['rows']
                 for q, p in zip(r['queries'], r['probability'][arm], strict=True)]
        new = {event[:3] for event in extra}
        assert not any((q, k) in roots.get(t, {}) or (q, k) in bought.get(t, {}) for t, q, k in new)
        assert all(p == .5 for t, q, k, p in tape if (t, q, k) in new)
        fresh, new_at = unpack_stream(obs, base, roots, attrs, fps,
                                      [x for x in tape if x[:3] not in new] + extra, new)
        reference = model.official.fair.source_mask(entry['tasks'][arm], entry['pins'][arm], md)
        np.testing.assert_array_equal(fresh, reference)
        q, j = np.nonzero(fresh != withhold)
        times = new_at[q, j]
        assert np.all(times >= 0), (key, arm)
        assert np.all(times <= obs[j, 0]), (key, arm)
        lookup = {tuple(row): i for i, row in enumerate(obs)}
        start_idx = [lookup[t, obs[col, 1]] for t, col in zip(times, j, strict=True)]
        rows = [(int(query), int(col), start, bool(active)) for query, col, start, active
                in zip(q, j, start_idx, fresh[q, j], strict=True)]
        cells[arm] = rows
    assert not guard
    out = folder / 'provenance' / key / 'sealed.json'
    model.write(out, dict(key=key, predictions=list(task), rows=cells, fps=fps, GT_open_attempts=0))
    return key, model.pin(out)


def generate(folder):
    before = folder / 'tracking' / 'before_GT.json'
    with ProcessPoolExecutor(8) as pool:
        result = dict(pool.map(derive, [(folder, x) for x in model.read(before)['units'].items()]))
    assert len(result) == 8
    model.write(folder / 'provenance_seal.json', dict(source=model.pin(before), units=result,
                                                    GT_open_attempts=0))


def postseal(task):
    from scripts.a800_face_proxy_risk import truth
    item = model.verify(task)
    assert not item['GT_open_attempts']
    direction, video = item['key'].split('/')
    target = model.gaze.PAIRS[direction][1]
    md = model.gaze.subset_metadata(target, video)
    labels = truth(md, target, video)
    obs = md['videos'][video]['observations']
    output = {}
    for arm, rows in item['rows'].items():
        bins = defaultdict(Counter)
        for q, at, start, is_add in rows:
            initial = bool(labels[q, start])
            y = bool(labels[q, at])
            lag = obs[at][0] - obs[start][0]
            bucket = '00' if lag == 0 else '01_1SEC' if lag <= item['fps'] else '02_1_TO_3SEC' if lag <= 3 * item['fps'] else '03_OVER_3SEC'
            counts = bins[bucket]
            outcome = ('ADD_TP' if y else 'ADD_FP') if is_add else ('DROP_TP' if y else 'DROP_FP')
            counts[outcome] += 1
            counts[outcome + ('_LABEL_FLIPPED' if initial != y else '_LABEL_SAME')] += 1
        output[arm] = {age: dict(counts) for age, counts in sorted(bins.items())}
    return item['key'], output


def evaluate(folder):
    source = folder / 'provenance_seal.json'
    seal = model.read(source)
    assert not seal['GT_open_attempts']
    model.verify(seal['source'])
    model.ledger.canonical_oracle()
    with ProcessPoolExecutor(8) as pool:
        by_video = dict(pool.map(postseal, seal['units'].values()))
    sums = {d: {a: defaultdict(Counter) for a in model.ARMS} for d in ('C2', 'C5')}
    for key, arms in by_video.items():
        direction = key.split('/')[0]
        for arm, bins in arms.items():
            for age, counts in bins.items():
                sums[direction][arm][age].update(counts)
    model.write(folder / 'provenance_summary.json',
                dict(by_video=by_video, totals=sums, source=model.pin(source)))


if __name__ == '__main__':
    import sys
    globals()[sys.argv[1]](Path(sys.argv[2]))
