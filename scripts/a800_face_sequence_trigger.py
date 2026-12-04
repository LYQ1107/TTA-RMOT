"""Prequential test of the location of the next verified four-candidate list."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

import a800_face_direct_tree as s

OUT = Path(__file__).resolve().parent
MODES = ('ACCUMULATED', 'INSTANT', 'RANGE', 'RANDOM')


def choices(key, obs, raw, base, rows, paid, fps, *, stop=None):
    by_frame = defaultdict(list)
    for row in rows:
        old = set(q for qs in row['queries'] for q in qs)
        common = set.intersection(*(set(x) for x in row['menu']))
        t = row['frame']
        locked = {q for q, k in paid.get(t, ()) if k in row['tracks']}
        eligible = sorted(common - old - locked)
        if eligible:
            by_frame[t].append((row, eligible))
    ids, index = np.unique(obs[:, 1], return_inverse=True)
    state = np.zeros((len(raw), len(ids)), dtype=np.float32)
    latest = np.full(len(ids), -2, dtype=int)
    saved = []
    decay = np.exp(-1 / fps)
    for t, cols in s.gaze.by_frame(obs).items():
        if stop is not None and t > stop:
            break
        tracks = index[cols]
        instant = (1 - 2 * base[:, cols].astype(np.int8)) * np.tanh(raw[:, cols] / 2)
        prev = state[:, tracks] * (latest[tracks] == t - 1)
        state[:, tracks] = np.clip(decay * prev + instant - .1, 0, 4)
        latest[tracks] = t
        if t not in by_frame:
            continue
        lookup = dict(zip(cols, range(len(cols)), strict=True))
        for row, eligible in by_frame[t]:
            ix = row['cols']
            query = np.array(eligible)
            current = instant[np.ix_(query, [lookup[i] for i in ix])]
            now = state[np.ix_(query, index[ix])]
            m = raw[np.ix_(query, ix)]
            choice = [int(query[np.argmax(z)]) for z in (now.max(1), current.max(1), np.ptp(m, axis=1))]
            choice.append(min(eligible, key=lambda q: sha256(f'{key}/{row["slot"]}/{q}'.encode()).digest()))
            saved.append(dict(frame=t, slot=row['slot'], cols=ix, tracks=row['tracks'],
                         eligible=len(eligible), chosen=dict(zip(MODES, choice, strict=True))))
    return saved


def inputs(design, formal):
    plan = s.verify(design)
    root = s.verify(plan['source'])
    d, v, _, target, md, obs, _, raw = s.prior.metadata(root)
    formal = s.verify(formal)
    parent, pin = formal['tasks']['BASE'], formal['pins']['BASE']
    base = s.official.fair.source_mask(parent, pin, md)
    p = defaultdict(set)
    for t, q, k, *_ in s.verify(root['clock'])['paid']:
        p[t].add((q, k))
    return d, v, target, md, obs, raw, base, p, root['prefix_cut'], plan


def match_price(plan, episodes, results):
    if not results:
        return
    base, tails = s.tokenize(episodes)
    slot = {row['slot']: row for row in plan}
    for decision in results:
        row = slot[decision['slot']]
        tries = [s.Trie() for _ in range(4)]
        for j in range(4):
            for q in row['queries'][j]:
                tries[j].insert(tails[j][q])
        originals = base + sum(map(len, tries))
        assert originals == row['original_language']
        delta = {arm: sum(tries[j].additional(tails[j][q]) for j in range(4))
                 for arm, q in decision['chosen'].items()}
        assert all(originals + cost <= row['cap'] for cost in delta.values())
        decision['extra_tokens'] = delta


def generate_unit(item):
    guard = s.gaze.generation_guard()
    key, design, formal = item
    d, v, target, md, obs, raw, base, p, cut, plan = inputs(design, formal)
    fps = s.archive.FPS[target]
    selected = choices(key, obs, raw, base, plan['rows'], p, fps)
    last = obs[:, 0] <= cut
    check = choices(key, obs[last], raw[:, last], base[:, last], plan['rows'], p, fps, stop=cut)
    assert check == [r for r in selected if r['frame'] <= cut]
    match_price(plan['rows'], md['episodes'], selected)
    output = OUT / 'choices' / key / 'sealed.json'
    assert not guard
    s.write(output, dict(design=design, formal=formal, key=key, selections=selected, prefix=True,
                         queries=len(md['episodes']), GT_open_attempts=0, target=target))
    return key, s.pin(output), len(selected)


def generate():
    guard = s.gaze.generation_guard()
    prior, formal = s.OUT / 'plan.json', s.BASE / 'tracking' / 'before_GT.json'
    design = s.read(prior)
    base = {f'{Path(p).parent.parent.name}/{Path(p).parent.name}': (p, h)
            for p, h in s.read(formal)['units'].items()}
    assert set(design['units']) == set(base)
    with ProcessPoolExecutor(18) as pool:
        done = list(pool.map(generate_unit, ((k, p, base[k]) for k, p in design['units'].items())))
    path = OUT / 'before_answers.json'
    assert len(done) == 148 and not guard
    s.write(path, dict(units={k: p for k, p, _ in done}, slots=sum(n for _, _, n in done),
                        sources=list(map(s.pin, (prior, formal, OUT / 'PROTOCOL.md'))), GT_open_attempts=0))
    print('SEALED BEFORE OPENING TEACHER OR GT', len(done), sum(n for _, _, n in done), flush=True)


def score(item):
    from scripts.a800_face_proxy_risk import truth
    key, src, witness = item
    planned, teacher = s.verify(src), s.verify(witness)
    assert not planned['GT_open_attempts'] and not teacher['GT_open_attempts']
    d, v, target, md, _, _, base, _, _, plan = inputs(planned['design'], planned['formal'])
    tape = {}
    for row, old in zip(s.verify(teacher['rows']), plan['rows'], strict=True):
        assert row['frame'] == old['frame'] and row['cols'] == old['cols']
        tape[old['slot']] = {(j, q): p for j, q, p in row['answers']}
    report = {k: Counter() for k in MODES}
    gt = truth(md, target, v)
    for row in planned['selections']:
        c = row['cols']
        bank = tape[row['slot']]
        for arm, q in row['chosen'].items():
            probabilities = np.array([bank[j, q] for j in range(4)])
            a, y = base[q, c], gt[q, c]
            selected = np.where(probabilities >= .9, True, np.where(probabilities <= .1, False, a))
            fixed_error = (selected == y) & (a != y)
            introduced = (selected != y) & (a == y)
            report[arm].update(lists=1, answers=4, tokens=row['extra_tokens'][arm],
                  corrected=int(fixed_error.sum()), harmed=int(introduced.sum()),
                  missed_reachable=int((y & ~a).sum()), bad_reachable=int((~y & a).sum()),
                  missed_corrected=int((fixed_error & y).sum()), bad_corrected=int((fixed_error & ~y).sum()))
    return key, report


def bootstrap(rows):
    seed = np.random.RandomState(0)
    unit = np.array([[sum(z['corrected'] - z['harmed'] for z in group[m])
                      for m in MODES] for group in rows.values()])
    sample = seed.randint(len(unit), size=(2000, len(unit)))
    total = unit[sample].sum(1)
    return {m: np.quantile(total[:, 0] - total[:, i], [.025, .975]).tolist()
            for i, m in enumerate(MODES) if i > 0}


def evaluate():
    path = OUT / 'before_answers.json'
    sealed = s.read(path)
    assert sealed['GT_open_attempts'] == 0
    answer = s.read(s.OUT / 'evidence.json')
    assert answer['passed'] and answer['GT_open_attempts'] == 0
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    jobs = [(k, p, answer['units'][k]) for k, p in sealed['units'].items()]
    with ProcessPoolExecutor(18) as pool:
        result = dict(pool.map(score, jobs))
    by_direction = defaultdict(lambda: defaultdict(Counter))
    clusters = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, z in result.items():
        direction, video = key.split('/')
        target = s.gaze.PAIRS[direction][1]
        cluster = s.archive.recording(video) if target == 'SportsMOT' else video
        for m, row in z.items():
            by_direction[direction][m].update(row)
            clusters[direction][cluster][m].append(row)
    assert sum(x['ACCUMULATED']['lists'] for x in by_direction.values()) == sealed['slots']
    intervals = {d: bootstrap(clusters[d]) for d in by_direction if d not in ('C2', 'C5')}
    net = {d: {m: z['corrected'] - z['harmed'] for m, z in a.items()} for d, a in by_direction.items()}
    rates = {m: mean(1000 * net[d][m] / max(1, v[m]['tokens']) for d, v in by_direction.items()) for m in MODES}
    wins = [d for d, s in net.items() if s['ACCUMULATED'] > max(s['INSTANT'], s['RANGE'])]
    passed = len(wins) >= 4 and bool({'C2', 'C5'} & set(wins)) and rates['ACCUMULATED'] >= max(rates['INSTANT'], rates['RANGE'])
    s.write(OUT / 'RESULT.json', dict(selection=s.pin(path), stats=by_direction, intervals=intervals, net=net,
                     token_rates=rates, wins=wins, passed=passed, slots=sealed['slots'], videos=result))
    print('TRIGGER', net, rates, 'passes', passed, flush=True)


def contract():
    obs = np.array([[t, k] for t in (1, 2, 4) for k in (1, 2, 3, 4)])
    raw = np.array([[3.0] * 8 + [4.] * 4, [1.0] * 4 + [4.] * 4 + [1.] * 4, [0.] * 12])
    base = np.zeros_like(raw, bool)
    def slot(t, cols):
        return dict(frame=t, slot=t, menu=[[2, 0, 1]] * 4, queries=[[2]] * 4,
                    tracks=[1, 2, 3, 4], cols=cols)
    rows = [slot(2, list(range(4, 8))), slot(4, list(range(8, 12)))]
    result = choices('TEST', obs, raw, base, rows, {}, 10)
    assert result[0]['chosen']['ACCUMULATED'] == 0 and result[0]['chosen']['INSTANT'] == 1
    assert result[1]['chosen']['ACCUMULATED'] == 0
    assert choices('TEST', obs[:8], raw[:, :8], base[:, :8], rows, {}, 10, stop=2) == result[:1]
    lock = choices('TEST', obs, raw, base, rows, {2: {(0, 1)}}, 10)
    assert lock[0]['chosen']['ACCUMULATED'] == 1
    print('PASS distinct accumulation, prefix and formal root protection', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage', choices=('contract', 'generate', 'evaluate'))
    globals()[cli.parse_args().stage]()
