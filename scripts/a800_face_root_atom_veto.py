"""Check contradictions in the original paid observations using causal prefix replay."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_causal_occlusion_repair as replay

OUT = Path('/dev/shm/face_root_atom_veto_20261204')
ARMS = ('SAME_SITE', 'REPEATED')
gaze, official, parent = replay.gaze, replay.official, replay.current.parent
read, write, pin, verify, sha = replay.read, replay.write, replay.pin, replay.verify, replay.sha


def necessary(atom):
    category, separator, _ = atom.partition(':')
    return bool(separator and category in {'body', 'worn', 'all'} | parent.PRED.TOP | parent.PRED.BOTTOM)


def decode(obs, kind, base, query_types, clauses, roots, extra, packets, fps):
    outputs = {m: base.copy() for m in ARMS}
    subscriptions = defaultdict(list)
    for q, requirements in enumerate(clauses):
        for atom in filter(necessary, requirements):
            subscriptions[(query_types[q], atom)].append(q)

    root_by_track = defaultdict(dict)
    no_by_track = defaultdict(dict)
    previous = {}
    previous_frame = None
    counts = Counter()
    for t, cols in gaze.by_frame(obs).items():
        here = {int(obs[j, 1]): j for j in cols}
        for k in set(root_by_track) | set(no_by_track):
            continuous = previous_frame == t - 1 and k in here and k in previous
            if not continuous or kind[here[k]] != kind[previous[k]]:
                root_by_track.pop(k, None)
                no_by_track.pop(k, None)
        original = dict(roots.get(t, {}))
        original.update({(q, k): score for q, k, score in extra.get(t, ())})
        for (q, k), score in original.items():
            if score >= .9:
                root_by_track[k][q] = t
            elif k in root_by_track:
                root_by_track[k].pop(q, None)

        if t in packets:
            row = packets[t]
            k = row['k']
            if k in here:
                for atom, score in zip(row['atom'], row['atom_scores'], strict=True):
                    if not necessary(atom):
                        continue
                    if score <= .1:
                        history = no_by_track[k].setdefault(atom, deque())
                        if not history or history[-1] != t:
                            history.append(t)
                        counts['negative_atom_answers'] += 1
                    else:
                        no_by_track[k].pop(atom, None)

        for k, negatives in no_by_track.items():
            if k not in root_by_track:
                continue
            j = here[k]
            for atom, at in negatives.items():
                cutoff = t - 2 * fps
                while at and at[0] <= cutoff:
                    at.popleft()
                if not at:
                    continue
                for q in subscriptions[(kind[j], atom)]:
                    root = root_by_track[k].get(q)
                    if root is None or t - root >= 10 * fps or not base[q, j]:
                        continue
                    if root in at and root > cutoff:
                        outputs['SAME_SITE'][q, j] = False
                    if len(at) >= 2 and at[-2] >= root:
                        outputs['REPEATED'][q, j] = False

        previous, previous_frame = here, t
    counts.update({m: int((base & ~p).sum()) for m, p in outputs.items()})
    return outputs, counts


def contract():
    obs = np.array([[f, 12] for f in (0, 1, 2, 3, 5, 6, 7)])
    kind = np.array([1, 1, 1, 1, 1, 2, 2])
    base = np.ones((2, len(obs)), dtype=bool)
    roots = {0: {(0, 12): .92}, 2: {(1, 12): .92}, 5: {(0, 12): .92}}
    atoms = {t: dict(k=12, atom=['shirt:red'], atom_scores=[p])
             for t, p in ((0, .05), (1, .07), (2, .2), (3, .06), (6, .01))}
    result, _ = decode(obs, kind, base, [1, 1], [('shirt:red',), ('shirt:red',)],
                       roots, {}, atoms, 2)
    assert result['SAME_SITE'].tolist() == [[False, False, True, True, True, True, True], [True]*7]
    assert result['REPEATED'].tolist() == [[True, False, True, True, True, True, True], [True]*7]
    roots = {0: {(0, 12): .92}}
    atoms = {t: dict(k=12, atom=['shirt:red'], atom_scores=[.01]) for t in (0, 1, 2)}
    result, _ = decode(obs, kind, base, [1, 1], [('shirt:red',), ('shirt:red',)],
                       roots, {}, atoms, 2)
    assert not result['SAME_SITE'][0, :4].any()
    assert result['REPEATED'][0, 0] and not result['REPEATED'][0, 1:4].any()
    print('PASS same-site, repeated evidence, reset, gap, incompatible type and evidence window', flush=True)


def unit(stamp):
    guard = gaze.generation_guard()
    source, model, _, target, v, md, obs, _, kind, roots, extra, fps, packets = replay.inputs(stamp)
    key = source['key']
    d = key.split('/')[0]
    task = model['tasks']['MIXED_RSI']
    base = official.fair.source_mask(task, model['pins']['MIXED_RSI'], md)
    _, _, clauses, types = parent.text_bank(md, target)
    common = (types, clauses, roots, extra, packets, fps)
    variants, counts = decode(obs, kind, base, *common)
    keep = obs[:, 0] <= (obs[:, 0].min() + obs[:, 0].max()) // 2
    earlier, _ = decode(obs[keep], kind[keep], base[:, keep], *common)
    tasks = {'BASE': task}
    location = OUT/'tracking'/'masks'/key
    context = dict(unit=dict(case=dict(pair=d, evaluated_video=v)), baseline_sha=model['pins']['MIXED_RSI'])
    for name, mask in variants.items():
        np.testing.assert_array_equal(earlier[name], mask[:, keep])
        assert not (mask & ~base).any()
        tasks[name] = task if np.array_equal(mask, base) else official.compact.save_mask(
            location/name, md, mask.ravel(), context, name, task)
    assert not guard
    return official.seal(location, dict(key=key, tasks=tasks, audit=dict(source=stamp, prefix=True,
                                                                        counts=counts, costs={})))


def generate():
    start = perf_counter()
    contract()
    source = replay.gap.OUT/'before_GT.json'
    p = read(source)
    assert not p['GT_open_attempts'] and len(p['units']) == 148
    with ProcessPoolExecutor(18) as pool:
        receipts = dict(pool.map(unit, p['units'].values()))
    assert len(receipts) == 148
    write(OUT/'tracking'/'before_GT.json', dict(units=receipts, GT_open_attempts=0,
          totals=dict(videos=148, queries=3506), seconds=perf_counter()-start,
          sources=dict(map(pin, (source, OUT/'PROTOCOL.md', Path(__file__))))))
    print('SEALED', len(receipts), flush=True)


def diagnose(stamp):
    from scripts.a800_face_proxy_risk import truth

    receipt = verify(stamp)
    key = receipt['key']
    _, _, _, target, v, md, *_ = replay.inputs(receipt['audit']['source'])
    tasks = receipt['tasks']
    base = official.fair.source_mask(tasks['BASE'], receipt['pins']['BASE'], md)
    other = receipt['audit']['counts']
    row = {'negative_atom_answers': other.get('negative_atom_answers', 0)}
    gt = truth(md, target, v) if any(other.get(m, 0) for m in ARMS) else None
    for arm in ARMS:
        if gt is None:
            row[arm] = dict(match=0, nonmatch=0)
            continue
        candidate = official.fair.source_mask(tasks[arm], receipt['pins'][arm], md)
        removed = base & ~candidate
        assert removed.sum() == other[arm]
        row[arm] = dict(match=int((removed & gt).sum()), nonmatch=int((removed & ~gt).sum()))
    return key, row


def evaluate():
    start = perf_counter()
    dst = OUT/'tracking'
    source = dst/'before_GT.json'
    p = read(source)
    assert not p['GT_open_attempts'] and all(sha(Path(f))==h for f, h in p['sources'].items())
    receipts = p['units']
    report = official.evaluate(dst, methods=('BASE', *ARMS), expected_units=148,
                               comparisons=[(m, 'BASE') for m in ARMS],
                               aggregate_existing=(dst/'official_receipts.json').exists())
    with ProcessPoolExecutor(18) as pool:
        counts = dict(pool.map(diagnose, receipts.items()))
    metrics = report['metrics']['native']
    means = {m: float(np.mean([row[m]['HOTA'] for row in metrics.values()])) for m in ('BASE', *ARMS)}
    assert abs(means['BASE']-48.173563) < 1e-6
    passed = [m for m in ARMS if means[m]-means['BASE'] >= .1 and
              all(metrics[d][m]['HOTA'] > metrics[d]['BASE']['HOTA'] for d in ('C2', 'C5'))]
    write(OUT/'RESULT.json', dict(official=report, means=means, counts=counts, passed=passed,
          teacher_calls=0, gpu_calls=0, seconds=perf_counter()-start,
          sources=dict(map(pin, (source, dst/'official_receipts.json')))))
    print('OFFICIAL', means, 'PASS', passed, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('contract', 'generate', 'evaluate'))
    globals()[cli.parse_args().stage]()
