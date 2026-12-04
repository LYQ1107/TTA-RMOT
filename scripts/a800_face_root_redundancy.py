"""Audit same-track reuse of earlier real root answers before moving a paid glance."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_causal_occlusion_repair as previous
import a800_face_latest_count_gap as gap

OUT = Path('/dev/shm/face_root_redundancy_20261204')
gaze = previous.gaze
read, write, pin, verify, sha = previous.read, previous.write, previous.pin, previous.verify, previous.sha


def signed_probability(p):
    if p >= .90:
        return 1
    if p <= .10:
        return -1
    return 0


def direct_at(roots, paid, frame):
    return {**roots.get(frame, {}), **{(q, k): p for q, k, p in paid.get(frame, ())}}


def select(obs, raw, roots, paid, packets, fps):
    last_frame = None
    streaks = {}
    evidence = {}
    selected = []
    stats = Counter()
    for t, cols in gaze.by_frame(obs).items():
        present = {int(obs[j, 1]): int(j) for j in cols}
        if last_frame != t - 1:
            streaks.clear()
            evidence.clear()
        evidence = {k: evidence[k] for k in present if k in evidence}
        signs = {}
        updated = {}
        for k, j in present.items():
            scores = raw[:, j]
            sign = np.sign(np.where(np.isfinite(scores), scores, 0)).astype(np.int8)
            signs[k] = sign
            if k in streaks:
                before, starts = streaks[k]
                updated[k] = sign, np.where(before == sign, starts, t)
            else:
                updated[k] = sign, np.full(len(sign), t)
        streaks = updated

        if t in packets:
            packet = packets[t]
            k, queries = packet['k'], packet['root']
            assert present[k] == packet['index']
            ready = []
            stats.update(panels=1, roots=len(queries))
            for q in queries:
                past = evidence.get(k, {}).get(q)
                if past is None or not 0 < t - past[0] <= 2 * fps:
                    stats['no_recent_root'] += 1
                    continue
                old_t, p = past
                if signed_probability(p) == 0:
                    stats['prior_uncertain'] += 1
                elif signed_probability(p) != signs[k][q] or streaks[k][1][q] > old_t:
                    stats['source_mismatch_or_change'] += 1
                else:
                    ready.append(dict(query=q, past_frame=old_t, probability=p))
            stats['ready_roots'] += len(ready)
            if queries and len(ready) == len(queries):
                selected.append(dict(frame=int(t), track=k, index=present[k], earlier=ready))
                stats['ready_panels'] += 1

        # Certify the current glimpse before adding scores from this frame.
        for (q, k), p in direct_at(roots, paid, t).items():
            if k in present:
                evidence.setdefault(k, {})[q] = (int(t), float(p))
        last_frame = t
    return selected, stats


def test():
    obs = np.array([[t, 1] for t in (0, 1, 2, 3, 5)])
    raw = np.array([[1., 1., 1., -1., 1.], [-1., -1., -1., -1., -1.]])
    roots = {0: {(0, 1): .95, (1, 1): .05}, 2: {(0, 1): .99}, 5: {(0, 1): .95, (1, 1): .05}}
    packets = {t: dict(k=1, index=j, root=[0, 1]) for j, (t, _) in enumerate(obs)}
    rows, counts = select(obs, raw, roots, {}, packets, 1)
    assert [x['frame'] for x in rows] == [1, 2]
    assert counts['ready_panels'] == 2 and counts['source_mismatch_or_change'] == 1
    assert counts['no_recent_root'] == 5
    assert rows[-1]['earlier'][0]['probability'] == .95
    print('PASS continuity, strict prior, sign and expiry', flush=True)


def build(job):
    key, source = job
    guard = gaze.generation_guard()
    s, _, _, target, _, _, obs, raw, _, roots, paid, fps, packets = previous.inputs(source)
    assert target == 'KITTI-V2' and s['key'] == key
    offers, counts = select(obs, raw, roots, paid, packets, fps)
    half = (obs[:, 0].min() + obs[:, 0].max()) // 2
    keep = obs[:, 0] <= half
    prefix, _ = select(obs[keep], raw[:, keep], roots, paid, packets, fps)
    assert prefix == [x for x in offers if x['frame'] <= half] and not guard
    p = OUT / 'plans' / key / 'seal.json'
    write(p, dict(source=source, selections=offers, counts=counts, GT_open_attempts=0))
    return key, pin(p)


def generate():
    start = perf_counter()
    test()
    guard = gaze.generation_guard()
    registry = gap.OUT / 'before_GT.json'
    source = read(registry)
    assert not source['GT_open_attempts']
    jobs = [(k, p) for k, p in source['units'].items() if k[:2] in ('C2', 'C5')]
    assert len(jobs) == 8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(build, jobs))
    assert not guard
    write(OUT / 'before_GT.json', dict(units=units, GT_open_attempts=0, seconds=perf_counter()-start,
                               sources=dict(map(pin, (registry, OUT / 'PROTOCOL.md')))))
    print('SEALED EIGHT GT-FREE ROOT AUDITS', flush=True)


def assess(job):
    from scripts.a800_face_proxy_risk import truth

    key, ref = job
    plan = verify(ref)
    assert not plan['GT_open_attempts']
    _, _, _, target, video, md, _, _, _, roots, paid, _, _ = previous.inputs(plan['source'])
    y = truth(md, target, video)
    results = Counter(plan['counts'])
    for offer in plan['selections']:
        frame = offer['frame']
        current = direct_at(roots, paid, frame)
        for record in offer['earlier']:
            q, k = record['query'], offer['track']
            original = current[q, k]
            historical = record['probability']
            expected = bool(y[q, offer['index']])
            recent_sign = signed_probability(original)
            old_sign = signed_probability(historical)
            results.update(checked=1, true_matches=int(expected),
                           actual_high=int(recent_sign != 0),
                           opposite=int(recent_sign == -old_sign),
                           unknown=int(recent_sign == 0),
                           paid_brier=(original-expected)**2,
                           earlier_brier=(historical-expected)**2)
    return key, results


def evaluate():
    start = perf_counter()
    src = OUT / 'before_GT.json'
    p = read(src)
    assert not p['GT_open_attempts'] and all(sha(Path(f)) == h for f, h in p['sources'].items())
    with ProcessPoolExecutor(8) as pool:
        videos = dict(pool.map(assess, p['units'].items()))
    summary, passed = {}, {}
    for d, expected in (('C2', 928), ('C5', 968)):
        scores = [r for k, r in videos.items() if k[:2] == d]
        totals = sum((Counter(s) for s in scores), Counter())
        assert totals['panels'] == expected
        count = sum(bool(v['ready_panels']) for v in scores)
        opposite = totals['opposite'] / totals['actual_high'] if totals['actual_high'] else None
        brier = (totals['earlier_brier'] - totals['paid_brier']) / totals['checked'] if totals['checked'] else None
        summary[d] = dict(totals=totals, videos=count, opposite=opposite, brier_delta=brier)
        passed[d] = (totals['ready_panels'] >= 20 and count >= 2 and opposite is not None and
                     brier is not None and opposite <= .05 and brier <= .02)
    write(OUT / 'RESULT.json', dict(summary=summary, videos=videos, passed=passed, sealed=pin(src),
                                   new_teacher_calls=0, seconds=perf_counter()-start))
    print('EARLIER ROOT AUDIT', summary, 'PASS', passed, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('generate', 'evaluate'))
    args = parser.parse_args()
    globals()[args.stage]()
