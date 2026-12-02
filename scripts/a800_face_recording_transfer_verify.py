"""Verify full saved outputs with MOT and metadata only, without evaluation labels."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_recording_transfer import CLOCK, OUT, PAIRS, by_frame, live, bank, recording
from scripts.a800_face_roster_choice import mask_from_seal


def check(item):
    guard = bank.generation_guard()
    path, unit_digest, pinned = item
    root = Path(path)
    d, v = root.parts[-2:]
    target = PAIRS[d][1]
    receipt_path = root / 'sealed.json'
    assert live.sha(receipt_path) == unit_digest
    receipt = bank.read(receipt_path)
    assert not receipt['GT_open_attempts'] and receipt['original'] == pinned[1]
    prior = bank.read(Path(pinned[0]))
    journal = Path(prior['journal'])
    assert live.sha(journal) == prior['journal_sha']
    meta = live.subset_metadata(target, v)
    factory = {r['expression_id']: j for j, r in enumerate(meta['episodes'])}
    obs = np.asarray(meta['videos'][v]['observations'])
    frames = by_frame(obs)
    source = Path(receipt['parent']['folder'])
    assert live.sha(source/'predictions_seal.json') == prior['parent_sha']
    parent = mask_from_seal(source, meta)
    first = {}
    for row in bank.read(journal):
        q = factory[row['query_id']]
        t = row['track_id']
        f = row['frame_id']
        first[q,t] = min(f, first.get((q,t), f))
    checked, edits = 0, Counter()
    for x in receipt['tasks']:
        mask = mask_from_seal(Path(x['folder']), meta)
        change = mask != parent
        rows, cols = np.nonzero(change)
        assert all(int(obs[i, 0]) < first.get((q, int(obs[i, 1])), np.inf)
                   for q, i in zip(rows, cols, strict=True))
        for ix in frames.values():
            np.testing.assert_array_equal(mask[:,ix].sum(1), parent[:,ix].sum(1))
            assert np.max(change[:,ix].sum(1)) <= 2
        checked += len(frames) * len(factory)
        edits[x['method']] += int(change.sum())
    assert not guard
    return d, recording(target, v), receipt['past_recordings'], checked, edits


def main():
    guard = bank.generation_guard()
    seal = OUT / 'before_GT.json'
    clock = CLOCK / 'before_GT.json'
    inp = bank.read(seal)
    assert inp['input_clock'] == live.sha(clock) and not inp['GT_open_attempts']
    refs = {}
    for path, h in bank.read(clock)['units'].items():
        assert live.sha(path) == h
        data = bank.read(Path(path))
        refs[data['direction'], data['video']] = (path, h)
    args = [(root, stamp, refs[Path(root).parts[-2:]]) for root, stamp in inp['units'].items()]
    by = defaultdict(list)
    with ProcessPoolExecutor(8) as pool:
        for d, rec, past, lists, edits in pool.map(check,args):
            by[d].append((rec,past,lists,edits))
    out = {}
    for d, rows in sorted(by.items()):
        recs = sorted({r[0] for r in rows})
        totals = Counter()
        for rec, past, _, edits in rows:
            assert past == [x for x in recs if x < rec]
            totals.update(edits)
        out[d] = dict(verified_lists=sum(r[2] for r in rows), methods=totals, recordings=len(recs))
    assert not guard
    bank.atomic_json(OUT/'causal_validation.json', dict(units=len(inp['units']), GT_open_attempts=0,
                     output_sha=live.sha(seal), details=out))
    print('verified fixed counts and paid protection on',sum(x['verified_lists'] for x in out.values()),'lists',flush=True)


if __name__ == '__main__':
    main()
