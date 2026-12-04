"""Estimate matched candidate cardinality using the sealed random quartets."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

import a800_face_retarget as r

s = r.s
OUT = Path(__file__).resolve().parent
EST = ('BASE', 'DIRECT', 'EXPAND', 'SHRINK')


def estimates(expected, population, unlocked, residual):
    n = len(residual)
    assert 4 <= n <= population and 0 <= expected <= unlocked <= population
    delta = population * np.mean(residual)
    se = population * np.sqrt((1 - n / population) * np.var(residual, ddof=1) / n)
    shrink = np.sign(delta) * max(0., abs(delta) - se)
    values = np.array([expected, expected + np.sum(residual), expected + delta, expected + shrink])
    return values.tolist(), np.floor(values + .5).clip(0, unlocked).astype(int).tolist()


def contract():
    pop = np.array([-.9, -.1, .3, .8, -.4, .6, -.4])
    values = [estimates(3, len(pop), len(pop), pop[list(x)])[0] for x in combinations(range(len(pop)), 4)]
    assert abs(np.mean(np.asarray(values)[:, 2]) - (3 + pop.sum())) < 1e-12
    direct, rounded = estimates(3, len(pop), len(pop), pop)
    assert abs(direct[1] - direct[2]) < 1e-12 and abs(direct[2] - direct[3]) < 1e-12
    assert len(set(rounded[1:])) == 1
    print('PASS finite population expectation and zero sampling variance at census', flush=True)


def forecast(key, layout, measured):
    guard = s.gaze.generation_guard()
    spec, witness = s.verify(layout), s.verify(measured)
    assert witness['plan'] == layout and not witness['GT_open_attempts']
    _, _, d, v, target, md, obs, _, base, roots, _, _ = r.load(spec['design'], spec['formal'])
    examples = s.verify(witness['answers'])['RANDOM']
    assert len(examples) == len(spec['rows']['RANDOM']) and key == f'{d}/{v}'
    types = s.m.typed_candidates(md['videos'][v])[0] if target == 'KITTI-V2' else np.ones(len(obs), int)
    grouped = defaultdict(lambda: defaultdict(list))
    for item, row in zip(examples, spec['rows']['RANDOM'], strict=True):
        assert all(item[k] == row[k] for k in ('frame', 'cols', 'tracks', 'slot'))
        complete = defaultdict(dict)
        for j, q, p in item['answers']:
            complete[q][j] = p
        for q, prob in complete.items():
            if len(prob) != 4:
                continue
            for j, x in enumerate(row['cols']):
                grouped[row['frame'], q][x].append(prob[j])
    calculated, repeat_diff = [], []
    frames = s.gaze.by_frame(obs)
    for (t, q), evidence in sorted(grouped.items()):
        cls = {int(types[i]) for i in evidence}
        assert len(cls) == 1
        population = frames[t][types[frames[t]] == next(iter(cls))]
        assert set(evidence) <= set(population.tolist())
        unlocked = [int(x) for x in population if (q, int(obs[x, 1])) not in roots.get(t, ())]
        open_set = set(unlocked)
        n = len(population)
        acquired = list(evidence)
        accepted = [x in open_set for x in acquired]
        b = int(base[q, unlocked].sum())
        for p in evidence.values():
            repeat_diff.extend(abs(a - b) for a, b in combinations(p, 2))
        soft = np.array([np.mean(value) for value in evidence.values()])
        binary = base[q, acquired]
        raw, rounded = estimates(b, n, len(unlocked), (soft - binary) * accepted)
        calculated.append(dict(t=t, q=q, sample=acquired, N=n, unlocked=unlocked, expected=b,
                               actual=binary.tolist(), accepted=accepted, raw=raw, rounded=rounded))
    dest = OUT / 'forecast' / key / 'sealed.json'
    assert not guard
    s.write(dest, dict(key=key, rows=calculated, sources=[layout, measured], repeats=repeat_diff, GT_open_attempts=0))
    return key, s.pin(dest), len(calculated)


def seal():
    guide = r.OUT / 'plan.json'
    recorded = r.OUT / 'evidence.json'
    register = s.read(guide)['units']
    run = s.read(recorded)
    assert run['passed'] and not run['GT_open_attempts']
    candidates = [(key, origin, run['units'][key]) for key, origin in register.items()]
    with ProcessPoolExecutor(16) as pool:
        done = list(pool.map(call_forecast, candidates))
    assert len(done) == 148
    s.write(OUT / 'before_GT.json', dict(units={k: p for k, p, _ in done}, lists=sum(n for _, _, n in done),
                             sources=list(map(s.pin, (guide, recorded, OUT / 'PROTOCOL.md'))), GT_open_attempts=0))
    print('SEALED BEFORE GT', len(done), sum(n for _, _, n in done), flush=True)


def call_forecast(task):
    return forecast(*task)


def numeric(rows, gt):
    final = defaultdict(list)
    for x in rows:
        scope = 'census' if len(x['sample']) == x['N'] else 'expansion'
        q = x['q']
        true = int(gt[q, x['unlocked']].sum())
        y = gt[q, x['sample']].astype(float)
        o = estimates(x['expected'], x['N'], len(x['unlocked']),
                      (y - np.asarray(x['actual'])) * x['accepted'])
        for kind, raw, rd in (('teacher', x['raw'], x['rounded']), ('oracle', *o)):
            a, b = np.asarray(raw) - true, np.asarray(rd) - true
            final[scope + '_' + kind].append(np.stack((abs(b), b ** 2, b, b == 0, abs(a), a ** 2, a)).T)
    totals = {}
    for label, zs in final.items():
        totals[label] = np.sum(np.stack(zs), axis=0).tolist(), len(zs)
    return totals


def diagnostic(item):
    from scripts.a800_face_proxy_risk import truth
    key, pointer = item
    f = s.verify(pointer)
    assert not f['GT_open_attempts']
    plan = s.verify(f['sources'][0])
    _, _, _, v, target, md, *_ = r.load(plan['design'], plan['formal'])
    g = truth(md, target, v)
    stats = numeric(f['rows'], g)
    return key, stats, f['repeats']


def evaluate():
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    src = OUT / 'before_GT.json'
    verified = s.read(src)
    assert not verified['GT_open_attempts']
    with ProcessPoolExecutor(16) as pool:
        stats = list(pool.map(diagnostic, verified['units'].items()))
    by_dir = defaultdict(dict)
    repeats = []
    for key, totals, drift in stats:
        repeats.extend(drift)
        d = key.split('/')[0]
        for group, (values, n) in totals.items():
            x, count = by_dir[d].get(group, (np.zeros((4, 7)), 0))
            by_dir[d][group] = x + np.asarray(values), count + n
    assert sum(n for r in by_dir.values() for g, (_x, n) in r.items() if g.endswith('_teacher')) == verified['lists']
    wins, mean_table = {}, {}
    for d, blocks in by_dir.items():
        mean_table[d] = {k: dict(n=n, estimates=dict(zip(EST, (x / n).tolist(), strict=True)))
                         for k, (x, n) in blocks.items()}
    for i, method in enumerate(EST[2:], start=2):
        wins[method] = []
        for d, z in by_dir.items():
            if 'expansion_teacher' in z:
                data, n = z['expansion_teacher']
                if (min(data[0, 0], data[1, 0]) - data[i, 0]) / n >= .05:
                    wins[method].append(d)
    passed = {m: len(x) >= 4 and bool({'C2', 'C5'} & set(x)) for m, x in wins.items()}
    stability = dict(n=len(repeats), p50=float(np.median(repeats)), p90=float(np.quantile(repeats, .9)),
                     max=float(max(repeats))) if repeats else dict(n=0)
    s.write(OUT / 'RESULT.json', dict(selection=s.pin(src), table=mean_table, wins=wins, passes=passed,
                     trials=verified['lists'], repeats=stability, videos={k: z for k, z, _ in stats}))
    print('COUNT DIAGNOSTIC', wins, passed, stability, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('contract', 'seal', 'evaluate'))
    globals()[cli.parse_args().stage]()
