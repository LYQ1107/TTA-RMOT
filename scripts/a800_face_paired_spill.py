"""Attribute sealed paired-review differences to causal exposure to fresh evidence."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_paired_live as live
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal


NAME = 'face_paired_live_spill_20261202'
bank = live.bank


def bought(path):
    renders = bank.read(path)
    return sorted((int(frame), a['request']['query_id'], a['request']['track_id'])
                  for frame, receipt in renders.items() for a in receipt['answers'])


def changes(parent, child, labels, candidates, query_ids, purchases):
    touched_pairs, touched_queries, touched_tracks = set(), set(), set()
    exact = set()
    cursor = 0
    first = purchases[0][0]
    out = defaultdict(Counter)
    query, column = np.nonzero(parent != child)
    order = np.argsort(candidates[column,0], kind='stable')
    for q,i in zip(query[order],column[order],strict=True):
        frame,track = candidates[i]
        expression = query_ids[q]
        while cursor < len(purchases) and purchases[cursor][0] <= frame:
            t, expr, identifier = purchases[cursor]
            touched_pairs.add((expr,identifier))
            touched_queries.add(expr)
            touched_tracks.add(identifier)
            exact.add((t,expr,identifier))
            cursor += 1
        if frame < first:
            kind = 'before_any_fresh_answer'
        elif (frame,expression,track) in exact:
            kind = 'freshly_queried_cell'
        elif (expression,track) in touched_pairs:
            kind = 'same_query_track_after_answer'
        elif expression in touched_queries and track in touched_tracks:
            kind = 'query_and_track_touched_separately'
        elif expression in touched_queries:
            kind = 'same_query_other_track'
        elif track in touched_tracks:
            kind = 'same_track_other_query'
        else:
            kind = 'other_query_and_track'
        event = 'add' if child[q,i] else 'remove'
        event += '_matched' if labels[q,i] else '_unmatched'
        out[kind][event] += 1
    assert sum(sum(v.values()) for v in out.values()) == len(query)
    return dict(out)


def main():
    pin = live.OUT / 'before_GT.json'
    seal = bank.read(pin)
    assert not seal['gt'] and (live.OUT / 'official.json').is_file()
    assert bank.read(live.OUT / 'official.json')['seal'] == live.sha(pin)
    plan = live.OUT / 'plan.json'
    assert live.sha(plan) == seal['plan']
    stored_labels = {}
    entries = {}
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for item in bank.read(plan)['units']:
        case = item['case']
        direction, target, video = (case[k] for k in ('pair','target','evaluated_video'))
        md = live.subset_metadata(target,video)
        data = md['videos'][video]
        candidates = np.asarray(data['observations'])
        query_ids = [u['expression_id'] for u in md['episodes']]
        key = (target,video)
        if key not in stored_labels:
            stored_labels[key] = truth(md,target,video)
        labels = stored_labels[key]
        predictions, actions = {}, {}
        for mode in live.ARMS:
            path = live.OUT / mode / direction / video
            assert live.sha(path / 'sealed.json') == seal['units'][str(path)]
            receipt = bank.read(path / 'sealed.json')
            assert live.sha(path / 'renders.json') == receipt['files']['renders.json']
            assert live.sha(path / 'predictions' / 'predictions_seal.json') == receipt['prediction_sha']
            actions[mode] = bought(path / 'renders.json')
            predictions[mode] = mask_from_seal(path / 'predictions',md)
        by_mode = {}
        for mode in live.ARMS[1:]:
            exposure = sorted(set(actions['DONOR'] + actions[mode]))
            counts = changes(predictions['DONOR'],predictions[mode],labels,candidates,query_ids,exposure)
            by_mode[mode] = counts
            for group, counts in counts.items():
                totals[direction][mode][group].update(counts)
        entries[f'{direction}/{video}'] = by_mode
    bank.atomic_json(bank.PUBLIC / f'{NAME}.json',dict(seal=live.sha(pin), results=totals, units=entries,
        definitions='Relative to DONOR, using the union of both arms’ fresh addresses at or before each frame. '
                    'Fixed-candidate diagnostic matching, independent of the set used by official TrackEval.'))
    print('Sealed paired-review attribution completed for',len(entries),'direction-video units',flush=True)


if __name__ == '__main__':
    main()
