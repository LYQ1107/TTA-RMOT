"""Evaluate presealed query redirection against existing fixed-candidate matches."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_same_pixel_pair_query as run


def paired(t0, t1, p0, p1):
    if t0 == t1:
        return 'same_label'
    sign = (int(t0) - int(t1)) * (p0 - p1)
    return 'correct' if sign > 0 else ('wrong' if sign < 0 else 'tie')


def audit_unit(item):
    from scripts.a800_face_proxy_risk import truth

    record = run.verify(item)
    key = record['key']
    case = run.jobs()[0][key][0]['case']
    video, target = case['evaluated_video'], case['target']
    md = run.gaze.subset_metadata(target, video)
    obs = np.asarray(md['videos'][video]['observations'])
    by_frame = run.gaze.by_frame(obs)
    truth_mask = truth(md, target, video)
    query_rows = run.verify((case['temporal_queries'], case['temporal_queries_sha256']))['queries']
    q_idx = {q['query_id']: i for i, q in enumerate(query_rows)}
    assert len(q_idx) == len(md['episodes'])

    def mask(name):
        return run.official.fair.source_mask(record['tasks'][name], record['pins'][name], md)

    base, base_fixed, active = mask('BASE'), mask('BASE_FIXED'), mask('TARGET')
    refs = {
        'TARGET': base, 'RANDOM': base, 'TARGET_FIXED': base_fixed,
        'RANDOM_FIXED': base_fixed, 'TARGET_OWN_FIXED': mask('BASE_AT_TARGET'),
    }
    edits = {}
    for label, ref in refs.items():
        after = active if label == 'TARGET' else mask(label)
        if label.endswith('_FIXED'):
            for cols in by_frame.values():
                np.testing.assert_array_equal(after[:, cols].sum(1), ref[:, cols].sum(1))
        add, drop = after & ~ref, ref & ~after
        edits[label] = dict(add_match=int((add & truth_mask).sum()), drop_match=int((drop & truth_mask).sum()),
                            add_unmatched=int((add & ~truth_mask).sum()), drop_unmatched=int((drop & ~truth_mask).sum()))

    audit = record['audit']
    tape = run.verify(audit['tape'])
    book = run.verify((tape['book'], tape['answers_sha']))
    clock = run.live.tape_runner.batches(book)
    counts = {name: Counter() for name in run.live.STATES}
    events = run.verify(audit['events'])
    for stamp, event in events.items():
        frame = int(stamp)
        cols = {int(obs[i, 1]): i for i in by_frame[frame]}
        slot = event['slot']
        donor = cols[event['old']]
        previous_question = q_idx[clock[frame][slot]['query_id']]
        orig = counts['CONTROL']
        truth_orig = bool(truth_mask[previous_question, donor])
        orig['matched'] += truth_orig
        orig['binary_correct'] += (clock[frame][slot]['probability'] >= .5) == truth_orig
        orig['slots'] += 1
        for arm, branch, anchor_key in (('TARGET', 'target', 'anchor'), ('RANDOM', 'random', 'random_anchor')):
            anchor_row = clock[frame][event[anchor_key]]
            question = q_idx[event[branch]['query_id']]
            assert anchor_row['query_id'] == event[branch]['query_id']
            anchor = cols[anchor_row['track_id']]
            p0 = anchor_row['probability']
            p1 = event['measured'][arm][slot]['probability']
            t0, t1 = truth_mask[question, [anchor, donor]]
            c = counts[arm]
            c['slots'] += 1
            c['matched'] += int(t1)
            c['binary_correct'] += int((p1 >= .5) == t1)
            c[paired(t0, t1, p0, p1)] += 1
            chosen = base[question, [anchor, donor]]
            c['base_cross'] += int(chosen[0] != chosen[1])
            c['base_has_repair'] += int(chosen[0] != chosen[1] and t0 != t1 and chosen[0] != t0)
    assert len(events) == audit['positions']
    return key, dict(edits=edits, pairs=counts, source=item)


def main():
    start = perf_counter()
    marker = run.OUT / 'tracking' / 'before_GT.json'
    source = run.read(marker)
    assert not source['GT_open_attempts']
    assert len(source['units']) == 148
    assert all(run.sha(Path(p)) == h for p, h in source['sources'].items())
    selected = [row for row in source['units'].items() if run.verify(row)['audit']['positions']]
    with ProcessPoolExecutor(8) as pool:
        per_unit = dict(pool.map(audit_unit, selected))
    totals = defaultdict(lambda: dict(pairs=defaultdict(Counter), edits=defaultdict(Counter)))
    for key, data in per_unit.items():
        for group in ('edits', 'pairs'):
            for name, counters in data[group].items():
                totals[key[:2]][group][name].update(counters)
    run.write(run.OUT / 'AUDIT.json', dict(per_unit=per_unit, directions=totals,
               seconds=perf_counter()-start, sealed_predictions=run.pin(marker),
               scope='post-seal fixed-candidate matching; one matched label per observation'))
    print('COMPLETE OFFLINE AUDIT', len(per_unit), flush=True)


if __name__ == '__main__':
    main()
