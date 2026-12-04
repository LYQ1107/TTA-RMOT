"""Replay KITTI's paid focus and coverage events against a single causal budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from scripts import a800_face_visual_dependence as focus
from scripts import a800_face_original_purchase as crop
from scripts.a800_face_joint_credit import OUT as AUDIT, balances

OUT = AUDIT.with_name('face_single_ledger_20261204')
ARMS = ('FOCUS_ONLY', 'CROP_ONLY', 'SPLIT')
METHODS = (*ARMS, 'SPLIT_FIXED')
gaze, review, official = focus.gaze, focus.review, focus.run.official
read, write, pin, verify = focus.read, focus.write, focus.pin, focus.verify


def choose(release, focus_addresses, crop_addresses, arm):
    split = {'FOCUS_ONLY': 2, 'CROP_ONLY': 0, 'SPLIT': 1}[arm]
    avail = {k: 0 for k in ('focus', 'crop')}
    prev = 0
    funds = 0
    paid = set()
    bills = {k: Counter() for k in avail}
    events = defaultdict(list)
    for port, addresses, price in (('focus', focus_addresses, 256), ('crop', crop_addresses, 100)):
        for t, track in addresses:
            events[t].append((track, port, price))
    for t in sorted(set(release) | set(events)):
        credit = release.get(t, 0)
        funds += credit
        curr = (funds * split) // 2
        avail['focus'] += curr - prev
        avail['crop'] += credit - (curr - prev)
        prev = curr
        for track, port, price in sorted(events[t]):
            if avail[port] >= price:
                avail[port] -= price
                bills[port][t] += price
                paid.add((port, t, track))
    proof = balances(release, *bills.values())
    assert proof['minimum'] >= 0
    return paid, dict(unspent=proof['final'], spent={k: sum(x.values()) for k, x in bills.items()})


def contract():
    f = [(1, 2), (2, 1), (3, 1)]
    c = [(1, 1), (2, 1), (3, 2)]
    release = {1: 600, 3: 500}
    out, proof = choose(release, f, c, 'SPLIT')
    assert out == {('focus', 1, 2), ('focus', 3, 1), ('crop', 1, 1), ('crop', 2, 1), ('crop', 3, 2)}
    assert proof['spent'] == {'focus': 512, 'crop': 300}
    assert choose({1: 600}, f[:2], c[:2], 'SPLIT')[0] == {x for x in out if x[1] <= 2}
    print('PASS one-ledger pricing, chronological release and prefix selection', flush=True)


def latest(obs, base, raw, roots, attrs, fps, focussed, covered):
    def read_focus():
        tape = []
        for row in focussed:
            for q, p in zip(row['queries'], focus.scores(row)['FOCUS_VCD'], strict=True):
                tape.append((row['t'], q, row['k'], p))
        sensors = tuple(np.zeros(len(obs), np.int8) for _ in range(3))
        locs = focus.lifetime.tracks(obs)
        for t, q, k, p, lo, hi, *_ in focus.lifetime.scopes(obs, tape, roots, sensors, attrs, fps):
            sign = review.label(p)
            if sign:
                yield q, locs[k][lo:hi], t, sign

    def read_crop():
        ongoing = {}
        previous = None
        before = set()
        for t, cols in gaze.by_frame(obs).items():
            ids = {int(obs[j, 1]): j for j in cols}
            direct = roots.get(t, {})
            live = set(ids) & before if previous == t - 1 else set()
            ongoing = {cell: data for cell, data in ongoing.items()
                       if cell[1] in live and t - data[0] < 10 * fps and cell not in direct}
            row = covered.get(t)
            if row is not None:
                for q, p in zip(row['queries'], row['prob'], strict=True):
                    cell = q, row['k']
                    assert cell not in direct
                    sign = review.label(p)
                    ongoing.pop(cell, None)
                    if sign:
                        ongoing[cell] = (t, sign)
            for (q, k), (at, sign) in ongoing.items():
                yield q, ids[k], at, sign
            previous, before = t, set(ids)

    timer = np.full(base.shape, -1, np.int32)
    signs = np.zeros(base.shape, np.int8)
    for source in (read_focus(), read_crop()):
        for q, ix, t, sign in source:
            # The most recent observation wins, except contradictory simultaneous evidence.
            signs[q, ix] = np.where(timer[q, ix] < t, sign,
                                    np.where((timer[q, ix] == t) & (signs[q, ix] != sign), 0, signs[q, ix]))
            timer[q, ix] = np.maximum(timer[q, ix], t)
    native = np.where(signs != 0, signs > 0, base)
    fixed = base.copy()
    for t, cols in gaze.by_frame(obs).items():
        directed = defaultdict(set)
        for q, k in roots.get(t, {}):
            directed[q].add(k)
        for q in np.flatnonzero(signs[:, cols].any(axis=1)):
            locked = np.isin(obs[cols, 1], list(directed[q]))
            fixed[q, cols] = review.atoms.transfer_count(
                base[q, cols], locked, signs[q, cols], base[q, cols], raw[q, cols], obs[cols, 1])
    return native, fixed


def sources(path):
    z = read(path)
    assert z['GT_open_attempts'] == 0
    return {verify(x)['key']: x for x in z['units'].items()}


def run_unit(job):
    key, line, crop_stamp, focus_stamp = job
    guard = gaze.generation_guard()
    d, v = key.split('/')
    old_focus = verify(focus_stamp)
    old_crop = verify(crop_stamp)
    assert old_focus['pins']['FOCUS_VCD'] == old_crop['pins']['BASE']
    f = verify(line['focus_paid'])
    z = verify(f['plan'])
    assert f['plan'] == line['focus'] and old_focus['audit']['evidence'] == line['focus_paid']
    _, target, md, obs, base, _, book = focus.lifetime.shared.model_inputs(key, verify(z['parent']))
    _, _, cobs, crop_base, text, _, funding = crop.prior.inputs(verify(verify(line['root_replay'])['plan'])['card'])
    _, _, _, roots = crop.prior.addresses({'key': key}, target, md, text, funding)
    assert roots == review.original_replies(book, md)
    np.testing.assert_array_equal(obs, cobs)
    baseline = old_focus['tasks']['BASE']
    np.testing.assert_array_equal(base, official.fair.source_mask(baseline, old_focus['pins']['BASE'], md))
    raw = review.atoms.margin_cube(target, gaze.PAIRS[d][0], md, v)
    attrs = focus.parse_v4_query_semantics(text)
    fps = review.archive.FPS[target]
    focus_book = {(a['t'], a['k']): a for a in verify(f['data'])}
    crop_book = {(a['t'], a['k']): a for a in verify(verify(line['root_replay'])['data'])}
    release = {int(t): x for t, x in funding['release'].items()}
    mid = z['mid']
    head = obs[:, 0] <= mid
    tasks = {'BASE': baseline}
    card = dict(unit=dict(case=dict(pair=d, evaluated_video=v)), baseline_sha=old_focus['pins']['BASE'])
    folder = OUT / 'tracking' / 'masks' / key
    # The historical CROP arm includes the full FOCUS mask as its base.
    c_repro = crop.replay(obs, crop_base, raw, {t: a for (t, _), a in crop_book.items()}, roots, fps)['CROP_10']
    np.testing.assert_array_equal(c_repro, official.fair.source_mask(
        old_crop['tasks']['CROP_10'], old_crop['pins']['CROP_10'], md))

    def project(arm, prefix=False):
        valid = (lambda t: t <= mid) if prefix else (lambda t: True)
        paid, receipts = choose({t: n for t, n in release.items() if valid(t)},
                                [x for x in focus_book if valid(x[0])],
                                [x for x in crop_book if valid(x[0])], arm)
        selection = sorted(paid)
        ff = [focus_book[t, k] for typ, t, k in selection if typ == 'focus']
        cc = {t: crop_book[t, k] for typ, t, k in selection if typ == 'crop'}
        ix = head if prefix else slice(None)
        return latest(obs[ix], base[:, ix], raw[:, ix], roots, attrs, fps, ff, cc), paid, receipts

    schedules = {}
    for arm in ARMS:
        (mask, fixed), paid, fees = project(arm)
        (cut, f_cut), paid_cut, _ = project(arm, prefix=True)
        assert paid_cut == {x for x in paid if x[1] <= mid}
        np.testing.assert_array_equal(mask[:, head], cut)
        np.testing.assert_array_equal(fixed[:, head], f_cut)
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(fixed[:, cols].sum(1), base[:, cols].sum(1))
        if arm == 'FOCUS_ONLY':
            assert len(paid) == len(focus_book)
            np.testing.assert_array_equal(mask, crop_base)
        if arm == 'CROP_ONLY':
            assert len(paid) == len(crop_book)
            np.testing.assert_array_equal(mask, crop.replay(
                obs, base, raw, {t: a for (t, _), a in crop_book.items()}, roots, fps)['CROP_10'])
        output = {arm: mask}
        if arm == 'SPLIT':
            output['SPLIT_FIXED'] = fixed
        for name, mat in output.items():
            tasks[name] = official.compact.save_mask(folder/name, md, mat.ravel(), card, name, baseline)
        schedules[arm] = dict(cost=fees, paid=sorted(paid))
    assert not guard
    print('SEALED', key, {k: x['cost'] for k, x in schedules.items()}, flush=True)
    return official.seal(folder, dict(key=key, tasks=tasks, audit=dict(prefix=True, schedules=schedules,
                             source=focus_stamp, crop=crop_stamp, counts={}, costs={})))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    a = AUDIT/'RESULT.json'
    inp = read(a)
    f = focus.OUT/'confirm'/'tracking'/'before_GT.json'
    c = crop.OUT/'tracking'/'before_GT.json'
    fs, cs = map(sources, (f, c))
    jobs = [(k, v, cs[k], fs[k]) for k, v in inp['units'].items() if k[:2] in ('C2', 'C5')]
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(run_unit, jobs))
    assert len(units) == 8 and not guard
    write(OUT/'tracking'/'before_GT.json', dict(units=units, totals=dict(videos=8, queries=1724),
        GT_open_attempts=0, sources=dict(map(pin, (a, f, c, OUT/'PROTOCOL.md'))),
        seconds=perf_counter()-start))


def canonical_oracle():
    from scripts import a800_face_proxy_risk as proxy

    # Matching receipts store canonical absolute paths. The scratch script mirror
    # may reach those same files through the a100_runs workspace symlink.
    proxy.DONOR = proxy.DONOR.resolve()


def evaluate():
    canonical_oracle()
    start = perf_counter()
    folder = OUT/'tracking'
    report = official.evaluate(folder, methods=METHODS, expected_units=8,
                               comparisons=[('SPLIT', 'FOCUS_ONLY'), ('SPLIT', 'CROP_ONLY')])
    metrics = report['metrics']['native']
    print({d: {m: x['HOTA'] for m, x in scores.items()} for d, scores in metrics.items()}, flush=True)
    assert set(metrics) == {'C2', 'C5'}
    write(OUT/'RESULT.json', dict(result=report, seconds=perf_counter()-start,
                                  predictions=pin(folder/'before_GT.json')))


def errors(stamp):
    from scripts.a800_face_proxy_risk import truth

    unit = verify(stamp)
    d, v = unit['key'].split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target, v)
    positive = truth(md, target, v)
    tasks, pins = unit['tasks'], unit['pins']
    base = official.fair.source_mask(tasks['BASE'], pins['BASE'], md)
    counts = {}
    for method in ('BASE', *METHODS):
        mask = official.fair.source_mask(tasks[method], pins[method], md)
        added = mask & ~base
        removed = ~mask & base
        counts[method] = Counter(rows=int(mask.sum()), recovered=int((added & positive).sum()),
            lost=int((removed & positive).sum()), new_false=int((added & ~positive).sum()),
            removed_false=int((removed & ~positive).sum()))
    return d, counts


def edits():
    canonical_oracle()
    folder = OUT/'tracking'
    path = folder/'before_GT.json'
    report = read(OUT/'RESULT.json')
    assert report['predictions'] == list(pin(path))
    result = defaultdict(lambda: defaultdict(Counter))
    with ProcessPoolExecutor(8) as pool:
        for d, row in pool.map(errors, read(path)['units'].items()):
            for method, values in row.items():
                result[d][method].update(values)
    write(OUT/'EDITS.json', dict(directions=result, input=pin(path)))
    print(dict(result), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('contract', 'generate', 'evaluate', 'edits'))
    globals()[parser.parse_args().stage]()
