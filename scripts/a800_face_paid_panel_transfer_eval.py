"""Replay debited and moved observations, then evaluate sealed predictions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_paid_panel_transfer as scan

OUT = scan.OUT
read, write, pin, verify, sha = scan.read, scan.write, scan.pin, scan.verify, scan.sha
official, gaze, crop, decoder = scan.official, scan.gaze, scan.crop, scan.current
ARMS, METHODS = scan.ARMS, scan.METHODS


def original_ledger(before, md):
    prior = verify(before['before'])
    evidence = verify(before['evidence'])
    assert not prior['GT_open_attempts'] and not evidence['GT_open_attempts']
    low = official.fair.source_mask(prior['tasks']['BASE'], prior['pins']['BASE'], md)
    roots = {r['t']: r for r in verify(evidence['data'])}
    initial = official.fair.source_mask(prior['tasks']['CROP_10'], prior['pins']['CROP_10'], md)
    return low, roots, initial


def run_arm(key, arm, obs, raw, kind, query_type, clauses, text, low,
            roots, purchases, packets, moves, fps, state):
    if arm == 'BASE':
        bank, supplements = purchases, packets
    else:
        bank = {t: r for t, r in purchases.items() if t not in moves}
        supplements = {t: r for t, r in packets.items() if t not in moves}
        if arm != 'DEBIT':
            for frame, move in moves.items():
                taken = move[arm]
                bank[frame] = dict(t=frame, k=taken['k'], queries=taken['root'], prob=taken['root_scores'])
                supplements[frame] = taken
    # The low-budget parent is upstream of all debited answers. Rebuild the
    # root strip, relative order, and direct locks with only surviving purchases.
    restricted = crop.replay(obs, low, raw, bank, roots, fps)['CROP_10']
    paid = {t: [(q, row['k'], p) for q, p in zip(row['queries'], row['prob'], strict=True)]
            for t, row in bank.items()}
    masks, stats = decoder.readout(key, obs, restricted, raw, kind, query_type, clauses,
                                  text, roots, paid, supplements, fps, state)
    return masks['MIXED_RSI'], restricted, stats


def fixed_count(obs, raw, base, rank):
    changed = rank.astype(np.int8) - base.astype(np.int8)
    at_base, base_at = base.copy(), base.copy()
    for cols in gaze.by_frame(obs).values():
        left, right = base[:, cols], rank[:, cols]
        if np.array_equal(left, right):
            continue
        ids = np.broadcast_to(obs[cols, 1], left.shape)
        at_base[:, cols] = scan.follow.prev.reorder(left, right, raw[:, cols], changed[:, cols], ids, False)
        base_at[:, cols] = scan.follow.prev.reorder(left, right, raw[:, cols], changed[:, cols], ids, True)
        np.testing.assert_array_equal(at_base[:, cols].sum(1), left.sum(1))
        np.testing.assert_array_equal(base_at[:, cols].sum(1), right.sum(1))
    return at_base, base_at


def unit(item, states):
    key, src, receipt = item
    guard = gaze.generation_guard()
    _, main, old, target, v, md, obs, raw, kind, roots, paid, fps, packets = scan.follow.prev.audit.inputs(src)
    parent = main['tasks']['MIXED_RSI']
    tasks = dict(BASE=parent)
    changed = {}
    if target == 'KITTI-V2':
        low, bank, prior_initial = original_ledger(old, md)
        prior_base = official.fair.source_mask(parent, main['pins']['MIXED_RSI'], md)
        text, needs, _, types = decoder.parent.text_bank(md, target)
        offers = {}
        if receipt:
            verified = verify(receipt)
            assert not verified['GT_open_attempts'] and verify(verified['plan'])['source'] == src
            offers = {p['frame']: p for p in verify(verified['data'])}
        for t in offers:
            assert packets[t]['root'] == bank[t]['queries'] and bank[t]['k'] == packets[t]['k']
            assert all(q not in roots.get(t, {}) for a in ARMS for q in
                       [(q, offers[t][a]['k']) for q in offers[t][a]['root']])
        half = obs[:, 0] <= (obs[:, 0].max() + obs[:, 0].min()) // 2
        outputs = {}
        source_args = (types, needs, text)
        for arm, calibration in states.items():
            before = deepcopy(calibration)
            whole, restricted, stats = run_arm(key, arm, obs, raw, kind, *source_args, low, roots,
                                              bank, packets, offers, fps, calibration)
            short, cut_root, _ = run_arm(key, arm, obs[half], raw[:, half], kind[half], *source_args,
                                         low[:, half], roots, bank, packets, offers, fps, before)
            np.testing.assert_array_equal(short, whole[:, half])
            np.testing.assert_array_equal(cut_root, restricted[:, half])
            if arm == 'BASE':
                np.testing.assert_array_equal(restricted, prior_initial)
                np.testing.assert_array_equal(whole, prior_base)
            outputs[arm] = whole
            changed[arm] = dict(stats, edits=int((whole != prior_base).sum()), assigned=len(offers))
        outputs['RANK_AT_BASE'], outputs['BASE_AT_RANK'] = fixed_count(obs, raw, prior_base, outputs['RANK'])
        doc = dict(unit=dict(case=dict(pair=key[:2], evaluated_video=v)), baseline_sha=main['pins']['MIXED_RSI'])
        for arm, mask in outputs.items():
            tasks[arm] = parent if np.array_equal(mask, prior_base) else official.compact.save_mask(
                OUT / 'tracking' / 'masks' / key / arm, md, mask.ravel(), doc, arm, parent)
    else:
        tasks.update(dict.fromkeys(METHODS, parent))
    assert not guard
    return official.seal(OUT / 'tracking' / 'masks' / key,
                         dict(key=key, tasks=tasks, audit=dict(counts=changed, costs={}, source=src,
                                                             answers=receipt, prefix=True)))


def direction(records):
    states = {a: decoder.parent.Calibration() for a in ('BASE', 'DEBIT', *ARMS)}
    return [unit(item, states) for item in sorted(records)]


def generate():
    start = perf_counter()
    registry = OUT / 'answers.json'
    original = scan.old.baseline
    answers = read(registry)
    assert not answers['GT_open_attempts'] and not verify(answers['plan'])['GT_open_attempts']
    baseline = read(original)
    assert not baseline['GT_open_attempts']
    groups = defaultdict(list)
    for key, ref in baseline['units'].items():
        groups[key[:2]].append((key, ref, answers['units'].get(key)))
    with ProcessPoolExecutor(6) as pool:
        units = dict(item for group in pool.map(direction, groups.values()) for item in group)
    assert len(units) == 148
    write(OUT / 'tracking' / 'before_GT.json', dict(units=units, GT_open_attempts=0,
          totals=dict(videos=148, queries=3506), seconds=perf_counter()-start,
          sources=dict(map(pin, (registry, original, OUT / 'PROTOCOL.md')))))
    print('PAID PANEL TRACKING SEALED', len(units), flush=True)


def diagnose(stamp):
    from scripts.a800_face_proxy_risk import truth

    sealed = verify(stamp)
    key = sealed['key']
    d, v = key.split('/')
    md = gaze.subset_metadata('KITTI-V2', v)
    y = truth(md, 'KITTI-V2', v)
    base = official.fair.source_mask(sealed['tasks']['BASE'], sealed['pins']['BASE'], md)
    deltas = {}
    examples = defaultdict(Counter)
    for name in METHODS:
        mask = official.fair.source_mask(sealed['tasks'][name], sealed['pins'][name], md)
        added, removed = mask & ~base, base & ~mask
        deltas[name] = dict(added_match=int((added & y).sum()), removed_match=int((removed & y).sum()),
                           added_unmatched=int((added & ~y).sum()), removed_unmatched=int((removed & ~y).sum()))
    marker = sealed['audit']['answers']
    if marker is not None:
        observed = verify(marker)
        plan = verify(observed['plan'])
        p = verify(plan['source'])
        before = verify(p['parent'])
        old_rows = {r['t']: r for r in verify(verify(before['evidence'])['data'])}
        for event, record in zip(plan['events'], verify(observed['data']), strict=True):
            t = event['frame']
            past = old_rows[t]
            truth_old = y[past['queries'], event['original_index']]
            examples['ORIGINAL'].update(n=len(truth_old), positives=int(truth_old.sum()),
                 squared_error=float(np.square(np.asarray(past['prob']) - truth_old).sum()))
            for arm in ARMS:
                new = record[arm]
                yy = y[new['root'], new['index']]
                pred = np.asarray(new['root_scores'])
                examples[arm].update(n=len(yy), positives=int(yy.sum()), high_yes=int((pred >= .9).sum()),
                       false_yes=int(((pred >= .9) & ~yy).sum()), squared_error=float(np.square(pred-yy).sum()))
    return key, deltas, examples


def evaluate():
    start = perf_counter()
    dst = OUT / 'tracking'
    source = dst / 'before_GT.json'
    p = read(source)
    assert not p['GT_open_attempts'] and all(sha(Path(f)) == h for f, h in p['sources'].items())
    report = official.evaluate(dst, methods=METHODS, expected_units=148, comparisons=[
         *((m, 'BASE') for m in METHODS), ('RANK','DEBIT'), ('RANK','RANDOM'), ('RANDOM','DEBIT')],
         aggregate_existing=(dst/'official_receipts.json').exists())
    scores = report['metrics']['native']
    means = {m: float(np.mean([scores[d][m]['HOTA'] for d in scores])) for m in scores['C2']}
    assert abs(means['BASE'] - 48.173563384988476) < 1e-10
    receipts = list(p['units'].items())
    cards = [stamp for stamp in receipts if verify(stamp)['key'][:2] in ('C2', 'C5')]
    assert len(cards) == 8
    with ProcessPoolExecutor(8) as pool:
        detail = dict((k, dict(shifts=shift, answers=example)) for k, shift, example in pool.map(diagnose, cards))
    passed = (means['RANK'] - means['BASE'] >= .10 and means['RANK'] > means['RANDOM'] and
              means['RANK_AT_BASE'] > means['BASE'] and
              all(scores[d]['RANK']['HOTA'] > scores[d]['BASE']['HOTA'] for d in ('C2','C5')))
    data = read(OUT / 'answers.json')
    write(OUT / 'RESULT.json', dict(official=report, means=means, passed=passed, diagnostics=detail,
                teacher=dict(costs=data['costs'], seconds=data['seconds'], p99=data['parity_p99']),
                eval_seconds=perf_counter()-start,
                receipts=dict(map(pin, (source, dst / 'official_receipts.json', OUT/'answers.json', OUT/'plan.json')))))
    print('PAID PANEL OFFICIAL', means, 'PASS', passed, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('generate', 'evaluate'))
    a = p.parse_args()
    globals()[a.stage]()
