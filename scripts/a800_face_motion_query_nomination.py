"""Measure how many true queries can be reached on the same paid vehicle crops."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_vehicle_motion_factor as factor

OUT = Path('/dev/shm/face_vehicle_motion_nomination_20261204')
METHODS = ('ABS', 'TOP', 'FRAME', 'PAST')
CATEGORY = {'car', 'vehicle', 'person', 'male', 'female'}
follow, gaze, official = factor.follow, factor.gaze, factor.official
read, write, pin, verify, sha = factor.read, factor.write, factor.pin, factor.verify, factor.sha
parent = factor.current.parent


def attribute_counts(requirements, memory):
    relevant = (a for a in requirements if a not in CATEGORY and
                (parent.static(a) or a.startswith('position:')))
    signs = [parent.review.label(memory[a][1]) for a in relevant if a in memory]
    return signs.count(-1), signs.count(1)


def nomination(obs, raw, kind, requirements, candidates, roots, paid, answers, events, fps):
    touched = defaultdict(dict)
    attributes = defaultdict(dict)
    previous = None
    earlier = set()
    result = []
    for frame, columns in gaze.by_frame(obs).items():
        here = {int(obs[j, 1]): int(j) for j in columns}
        live = set(here) & earlier if previous == frame - 1 else set()
        for bank in (touched, attributes):
            factor.current.expire(bank, live, frame, 10 * fps)
        for q, track in factor.direct_at(frame, roots, paid):
            touched[track][q] = (frame,)
        if frame in events:
            event = events[frame]
            track = event['track']
            j = here[track]
            assert j == event['index'] and kind[j] == 1
            eligible = [q for q in candidates if q not in touched[track] and np.isfinite(raw[q, j])]
            scores = raw[:, j]
            others = columns[kind[columns] == 1]
            ranks = {q: float(np.mean(raw[q, others] < scores[q])
                                + .5 * np.mean(raw[q, others] == scores[q])) for q in eligible}
            evidence = {q: attribute_counts(requirements[q], attributes[track]) for q in eligible}
            order = {
                'ABS': sorted(eligible, key=lambda q: (abs(scores[q]), q)),
                'TOP': sorted(eligible, key=lambda q: (-scores[q], q)),
                'FRAME': sorted(eligible, key=lambda q: (-ranks[q], -scores[q], q)),
                'PAST': sorted(eligible, key=lambda q: (evidence[q][0], -evidence[q][1], abs(scores[q]), q)),
            }
            chosen = {method: order[method][:event['replace_slots']] for method in METHODS}
            assert chosen['ABS'] == event['queries']
            assert all(len(pick) == event['replace_slots'] for pick in chosen.values())
            result.append(dict(frame=int(frame), track=track, index=j, eligible=eligible,
                               chosen=chosen, supported=[q for q in eligible if sum(evidence[q])]))
        # Evidence from this paid tile arrives after nominating its questions.
        if frame in answers:
            packet = answers[frame]
            attributes[packet['k']].update({word: (frame, answer) for word, answer in
                                           zip(packet['atom'], packet['atom_scores'], strict=True)})
        previous, earlier = frame, set(here)
    return result


def build(job):
    key, ref = job
    guard = gaze.generation_guard()
    plan = verify(ref)
    assert not plan['GT_open_attempts'] and plan['key'] == key
    _, _, _, target, _, md, obs, raw, kind, roots, paid, fps, answers = follow.prev.audit.inputs(plan['source'])
    assert target == 'KITTI-V2'
    _, requirements, _, _ = parent.text_bank(md, target)
    events = {r['frame']: r for r in plan['events']}
    candidates = sorted(map(int, plan['phrases']))
    events_out = nomination(obs, raw, kind, requirements, candidates, roots, paid, answers, events, fps)
    assert len(events_out) == len(events)
    halfway = (obs[:, 0].max() + obs[:, 0].min()) // 2
    keep = obs[:, 0] <= halfway
    prefix = nomination(obs[keep], raw[:, keep], kind[keep], requirements, candidates, roots, paid, answers, events, fps)
    assert prefix == [r for r in events_out if r['frame'] <= halfway] and not guard
    p = OUT / 'plans' / key / 'seal.json'
    write(p, dict(source=ref, history_source=plan['source'], events=events_out, GT_open_attempts=0))
    return key, pin(p)


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    fixed = factor.OUT / 'plan.json'
    previous = read(fixed)
    assert previous['history'] == 5 and previous['passed'] and not previous['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        cases = dict(pool.map(build, previous['tasks'].items()))
    assert not guard and len(cases) == 8
    write(OUT / 'before_GT.json', dict(cases=cases, GT_open_attempts=0, teacher_calls=0,
          sources=dict(map(pin, (fixed, OUT / 'PROTOCOL.md'))), seconds=perf_counter()-start))
    print('SEALED', len(cases), 'vehicle sites across directions and videos', flush=True)


def assess(job):
    from scripts.a800_face_proxy_risk import truth

    key, ref = job
    plan = verify(ref)
    assert not plan['GT_open_attempts']
    sealed = verify(plan['history_source'])
    primary = verify(sealed['source'])
    _, video = key.split('/')
    md = gaze.subset_metadata('KITTI-V2', video)
    match = truth(md, 'KITTI-V2', video)
    base = official.fair.source_mask(primary['tasks']['MIXED_RSI'], primary['pins']['MIXED_RSI'], md)
    sums = {m: Counter() for m in ('SCOPE', *METHODS)}
    for record in plan['events']:
        j = record['index']
        eligible = record['eligible']
        positives = {q for q in eligible if match[q, j]}
        missed = {q for q in positives if not base[q, j]}
        supported = set(record['supported'])
        sums['SCOPE'].update(tiles=1, tile_with_positive=bool(positives), tile_with_missed=bool(missed),
                             candidates=len(eligible), positives=len(positives), missed=len(missed),
                             supported=len(supported))
        original = set(record['chosen']['ABS'])
        slots = len(original)
        sums['SCOPE'].update(oracle_max_positives=min(slots, len(positives)),
                             oracle_max_missed=min(slots, len(missed)))
        for method in METHODS:
            picks = set(record['chosen'][method])
            sums[method].update(slots=slots, changed=len(picks - original), positives=len(picks & positives),
                                missed=len(picks & missed), added_missed=len((picks-original) & missed),
                                removed_missed=len((original-picks) & missed), supported=len(picks & supported))
    return key, sums


def evaluate():
    start = perf_counter()
    source = OUT / 'before_GT.json'
    p = read(source)
    assert not p['GT_open_attempts'] and not p['teacher_calls']
    assert all(sha(Path(path)) == h for path, h in p['sources'].items())
    with ProcessPoolExecutor(8) as pool:
        scores = dict(pool.map(assess, p['cases'].items()))
    totals, support = {}, {}
    for d, expected in (('C2', 48), ('C5', 61)):
        entries = [v for k, v in scores.items() if k.startswith(d + '/')]
        totals[d] = {m: sum((Counter(e[m]) for e in entries), Counter()) for m in ('SCOPE', *METHODS)}
        support[d] = {m: sum(s[m]['added_missed'] > 0 for s in entries) for m in METHODS}
        assert all(totals[d][m]['slots'] == expected for m in METHODS)
        assert totals[d]['ABS']['positives'] == (2 if d == 'C2' else 1)
    passed = {m: all(totals[d][m]['missed'] - totals[d]['ABS']['missed'] >= 5 and
                    support[d][m] >= 2 for d in totals) for m in METHODS if m != 'ABS'}
    write(OUT / 'RESULT.json', dict(totals=totals, video=scores, video_support=support, passed=passed,
          oracle_only=True, teacher_calls=0, scope=pin(source), evaluation_seconds=perf_counter()-start))
    print('OFFLINE OPPORTUNITY', totals, 'PASS', passed, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('generate', 'evaluate'))
    args = parser.parse_args()
    globals()[args.stage]()
