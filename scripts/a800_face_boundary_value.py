"""Spend a common causal budget on the evidence most useful at the selection boundary."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import exp
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_single_ledger as ledger

OUT = ledger.OUT.with_name('face_boundary_value_20261204')
PRICES = {'focus': 256, 'crop': 100}
ARMS = ('CAPPED_SPLIT', 'BOUNDARY', 'FEEDBACK')
METHODS = ('FOCUS_ONLY', 'CROP_ONLY', *ARMS, *(a+'_FIXED' for a in ARMS))
gaze, review, official = ledger.gaze, ledger.review, ledger.official
read, write, pin, verify = ledger.read, ledger.write, ledger.pin, ledger.verify


class Reliability:
    """Proper-score records keyed by past stream, with two-way exclusion."""

    def __init__(self):
        self.total, self.track, self.query, self.both = (defaultdict(lambda: np.zeros(2)) for _ in range(4))

    def record(self, view, group, k, q, gain):
        x = np.array([1., gain])
        scope = view, group
        self.total[scope] += x
        self.track[scope, k] += x
        self.query[scope, q] += x
        self.both[scope, k, q] += x

    def value(self, view, group, k, q):
        s = view, group
        n, gain = self.total[s] - self.track[s, k] - self.query[s, q] + self.both[s, k, q]
        return 1 + np.clip(4*gain/(n+8), -.5, .5), int(n)


def common_credit(focus, crop):
    """Release only what both legal endpoint policies have actually spent so far."""
    f = Counter()
    c = Counter()
    for t, _ in focus:
        f[t] += PRICES['focus']
    for t, _ in crop:
        c[t] += PRICES['crop']
    ready, f_sum, c_sum = 0, 0, 0
    released = {}
    for t in sorted(f.keys() | c.keys()):
        f_sum += f[t]
        c_sum += c[t]
        if amount := min(f_sum, c_sum) - ready:
            released[t] = amount
            ready += amount
    return released


def edge_value(raw, selected):
    k = selected.sum(axis=1)
    useful = np.flatnonzero((0 < k) & (k < raw.shape[1]))
    threshold = np.zeros(len(raw))
    ordered = np.sort(raw[useful])[:, ::-1]
    threshold[useful] = .5*(ordered[np.arange(len(useful)), k[useful]-1]
                            + ordered[np.arange(len(useful)), k[useful]])
    return np.exp(-np.abs(raw-threshold[:, None]))


def records(focus, crop):
    jobs = defaultdict(list)
    for port, entries in (('focus', focus), ('crop', crop)):
        for (t, k), row in entries.items():
            jobs[t].append((k, port, tuple(row['queries'])))
    return jobs


def answers(view, stamp, books):
    row = books[view][stamp]
    return focus_scores(row) if view == 'focus' else row['prob']


def focus_scores(row):
    return ledger.focus.scores(row)['FOCUS_VCD']


def decide(obs, raw, base, roots, groups, fps, books, credit, feedback):
    jobs = records(books['focus'], books['crop'])
    bank = Reliability()
    previous, now, last = None, set(), {}
    pending = {}
    paid, charges, stats = set(), Counter(), Counter()
    counts = defaultdict(Counter)
    balance = 0
    for t, cols in gaze.by_frame(obs).items():
        ids = {int(obs[j, 1]): i for i, j in enumerate(cols)}
        prev_live = now & ids.keys() if previous == t-1 else set()
        pending = {cell: z for cell, z in pending.items() if cell[0] in prev_live and t-z[0] <= fps}
        last = {cell: at for cell, at in last.items() if cell[0] in prev_live and t-at <= 10*fps}
        options = jobs.get(t, [])
        balance += credit.get(t, 0)
        score = raw[:, cols]
        edge = edge_value(score, base[:, cols]) if options else None
        bought = []
        shared = set()
        while options:
            rank = []
            for k, view, queries in options:
                if PRICES[view] > balance:
                    continue
                values = []
                observed = 0
                for q in queries:
                    cell = k, q
                    if cell in shared or (q, k) in roots.get(t, {}):
                        continue
                    factor, seen = bank.value(view, groups[q], k, q) if feedback else (1., 0)
                    novelty = 1-exp(-(t-last[cell])/fps) if cell in last else 1.
                    values.append(float(edge[q, ids[k]]) * novelty * factor)
                    observed += int(seen > 0)
                value = sum(values)
                if value > 0:
                    rank.append((-value/PRICES[view], k, view, queries, observed))
            if not rank:
                break
            _, k, view, queries, observed = min(rank)
            options = [opt for opt in options if opt[:2] != (k, view)]
            paid.add((view, t, k))
            bought.append((view, k, queries))
            balance -= PRICES[view]
            charges[t] += PRICES[view]
            shared.update((k, q) for q in queries)
            stats.update(bought=1, queries=len(queries), queries_with_peer_feedback=observed)
            counts[view].update(events=1, questions=len(queries), tokens=PRICES[view])
        # Newly arrived roots check older, already-paid replies. No same-frame self scoring.
        if feedback:
            for (q, k), target in roots.get(t, {}).items():
                cell = k, q
                if cell not in pending or not review.label(target):
                    continue
                at, view, p, source = pending.pop(cell)
                assert t > at
                gain = (source-target)**2 - (p-target)**2
                bank.record(view, groups[q], k, q, gain)
                stats.update(feedback_answers=1)
                counts[view].update(feedback_answers=1, feedback_brier_gain=gain)
        for view, k, queries in bought:
            probs = answers(view, (t, k), books) if feedback else [None]*len(queries)
            for q, p in zip(queries, probs, strict=True):
                cell = k, q
                if (q, k) not in roots.get(t, {}):
                    last[cell] = t
                    if feedback:
                        pending[cell] = t, view, float(p), float(expit(score[q, ids[k]]))
        previous, now = t, set(ids)
    assert ledger.balances(credit, charges)['minimum'] >= 0
    return paid, dict(total=dict(stats), by_view={k: dict(s) for k, s in counts.items()})


def prepare_stream(line, f_stamp, c_stamp):
    d, v = line['key'].split('/')
    f = verify(f_stamp)
    c = verify(c_stamp)
    source = verify(line['focus_paid'])
    z = verify(source['plan'])
    assert source['plan'] == line['focus'] and f['audit']['evidence'] == line['focus_paid']
    assert f['pins']['FOCUS_VCD'] == c['pins']['BASE']
    _, target, md, obs, base, _, book = ledger.focus.lifetime.shared.model_inputs(line['key'], verify(z['parent']))
    _, _, cobs, _, text, _, funding = ledger.crop.prior.inputs(
        verify(verify(line['root_replay'])['plan'])['card'])
    _, _, _, roots = ledger.crop.prior.addresses({'key': line['key']}, target, md, text, funding)
    assert roots == review.original_replies(book, md)
    np.testing.assert_array_equal(obs, cobs)
    np.testing.assert_array_equal(base, official.fair.source_mask(f['tasks']['BASE'], f['pins']['BASE'], md))
    raw = review.atoms.margin_cube(target, gaze.PAIRS[d][0], md, v)
    attrs = ledger.focus.parse_v4_query_semantics(text)
    groups = np.array(['motion' if a['mot'] else 'heading' if a['hdir'] else
                       'side' if a['side'] else 'other' for a in attrs])
    books = {
        'focus': {(a['t'], a['k']): a for a in verify(source['data'])},
        'crop': {(a['t'], a['k']): a for a in verify(verify(line['root_replay'])['data'])}}
    fps = review.archive.FPS[target]
    return f, md, obs, base, raw, attrs, groups, fps, books, roots, z['mid']


def run_unit(job):
    guard = gaze.generation_guard()
    key, line, f_stamp, c_stamp, previous = job
    f, md, obs, base, raw, attrs, groups, fps, books, roots, mid = prepare_stream(
        dict(line, key=key), f_stamp, c_stamp)
    prior = verify(previous)
    assert not prior['GT_open_attempts'] and f['pins']['BASE'] == prior['pins']['BASE']
    credit = common_credit(books['focus'], books['crop'])
    prefix = obs[:, 0] <= mid
    d, v = key.split('/')
    baseline = f['tasks']['BASE']
    names = ('BASE','FOCUS_ONLY','CROP_ONLY')
    tasks = {name: prior['tasks'][name] for name in names}

    def project(arm, head):
        ix = prefix if head else slice(None)
        stream = {view: {key: v for key, v in x.items() if not head or key[0] <= mid} for view, x in books.items()}
        release = {t: n for t, n in credit.items() if not head or t <= mid}
        if arm == 'CAPPED_SPLIT':
            paid, details = ledger.choose(release, stream['focus'], stream['crop'], 'SPLIT')
        else:
            paid, details = decide(obs[ix], raw[:, ix], base[:, ix], roots, groups, fps,
                                   stream, release, feedback=arm == 'FEEDBACK')
        selected = sorted(paid)
        ff = [stream[view][t, k] for view, t, k in selected if view == 'focus']
        cc = {t: stream[view][t, k] for view, t, k in selected if view == 'crop'}
        native, fixed = ledger.latest(obs[ix], base[:, ix], raw[:, ix], roots, attrs, fps, ff, cc)
        return native, fixed, paid, details

    schedule = {}
    folder = OUT/'tracking'/'masks'/key
    card = dict(unit=dict(case=dict(pair=d, evaluated_video=v)), baseline_sha=f['pins']['BASE'])
    for arm in ARMS:
        native, fixed, paid, details = project(arm, False)
        short, short_fixed, short_paid, _ = project(arm, True)
        assert {x for x in paid if x[1] <= mid} == short_paid
        np.testing.assert_array_equal(native[:, prefix], short)
        np.testing.assert_array_equal(fixed[:, prefix], short_fixed)
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(fixed[:, cols].sum(1), base[:, cols].sum(1))
        bill = Counter()
        for view, t, _ in paid:
            bill[t] += PRICES[view]
        assert ledger.balances(credit, bill)['minimum'] >= 0
        assert ledger.balances({t:256*n for t,n in Counter(t for t,_ in books['focus']).items()}, bill)['minimum'] >= 0
        assert ledger.balances({t:100*n for t,n in Counter(t for t,_ in books['crop']).items()}, bill)['minimum'] >= 0
        tokens = Counter()
        for view, _, _ in paid:
            tokens[view] += PRICES[view]
        schedule[arm] = dict(paid=sorted(paid), available=sum(credit.values()), spent=dict(tokens), details=details)
        for name, mat in ((arm, native), (arm+'_FIXED', fixed)):
            tasks[name] = official.compact.save_mask(folder/name, md, mat.ravel(), card, name, baseline)
    assert not guard
    print('SEALED', key, {a:(x['spent'], x['details'].get('total',{})) for a,x in schedule.items()}, flush=True)
    return official.seal(folder, dict(key=key, tasks=tasks, audit=dict(prefix=True, schedules=schedule,
                         counts={}, costs={}, from_ledger=previous)))


def contract():
    f = [(1, 1), (4, 2)]
    c = [(2, 2), (3, 1), (4, 2), (5, 3)]
    assert common_credit(f, c) == {2:100, 3:100, 4:100, 5:100}
    np.testing.assert_allclose(edge_value(np.array([[3,1,0.]]), np.array([[True,False,False]])),
                               [[exp(-1),exp(-1),exp(-2)]])
    pool = Reliability()
    for k,q,g in ((1,1,1),(2,1,1),(1,2,1),(2,2,-.25)):
        pool.record('crop','side',k,q,g)
    assert pool.value('crop','side',1,1) == (1-1/9, 1)
    assert pool.value('focus','side',1,1) == (1,0)
    print('PASS common causal release, K boundary and two-way feedback exclusion', flush=True)


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    a = ledger.AUDIT/'RESULT.json'
    f = ledger.focus.OUT/'confirm'/'tracking'/'before_GT.json'
    c = ledger.crop.OUT/'tracking'/'before_GT.json'
    p = ledger.OUT/'tracking'/'before_GT.json'
    fs, cs, previous = map(ledger.sources, (f, c, p))
    lines = read(a)['units']
    jobs = [(k, lines[k], fs[k], cs[k], x) for k,x in sorted(previous.items())]
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(run_unit, jobs))
    assert len(units) == 8 and not guard
    write(OUT/'tracking'/'before_GT.json', dict(units=units, totals=dict(videos=8, queries=1724),
        GT_open_attempts=0, sources=dict(map(pin, (a, f, c, p, OUT/'PROTOCOL.md'))),
        seconds=perf_counter()-start))


def evaluate():
    ledger.canonical_oracle()
    folder = OUT/'tracking'
    result = official.evaluate(folder, methods=METHODS, expected_units=8,
        comparisons=[('FEEDBACK', arm) for arm in ('CAPPED_SPLIT','BOUNDARY','FOCUS_ONLY','CROP_ONLY')],
        aggregate_existing=(folder/'official_receipts.json').exists())
    metrics = result['metrics']['native']
    gate = all(m['FEEDBACK']['HOTA'] > max(m[a]['HOTA'] for a in ('CAPPED_SPLIT','BOUNDARY','FOCUS_ONLY','CROP_ONLY'))
               and m['FEEDBACK_FIXED']['HOTA'] > m['CAPPED_SPLIT_FIXED']['HOTA'] for m in metrics.values())
    print('OFFICIAL', {d: {a: x['HOTA'] for a,x in m.items()} for d,m in metrics.items()}, 'gate',gate, flush=True)
    write(OUT/'RESULT.json', dict(result=result, gate=gate, predictions=pin(folder/'before_GT.json')))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().stage]()
