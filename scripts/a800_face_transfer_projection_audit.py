"""Attribute changed memberships caused by fixed-count projection."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import a800_face_transfer_propagation as study


def unit(receipt):
    from scripts.a800_face_proxy_risk import truth

    z = study.verify(receipt)
    key = z['key']
    d, v = key.split('/')
    md = study.gaze.subset_metadata('KITTI-V2', v)
    y = truth(md, 'KITTI-V2', v)
    methods = ('BASE', 'RANK', 'RANK_AT_BASE', 'RANK_BALANCED_AT_BASE')
    masks = {m:study.official.fair.source_mask(z['tasks'][m], z['pins'][m], md) for m in methods}
    original, edited = masks['BASE'], masks['RANK']
    agree = edited == original
    counts = {}
    for m in methods[-2:]:
        final = masks[m]
        introduced = agree & ~original & final
        displaced = agree & original & ~final
        counts[m] = dict(introduced=int(introduced.sum()), introduced_correct=int((introduced & y).sum()),
                         displaced=int(displaced.sum()), displaced_correct=int((displaced & ~y).sum()))
    assert not counts['RANK_BALANCED_AT_BASE']['introduced']
    assert not counts['RANK_BALANCED_AT_BASE']['displaced']
    return key, counts


def main():
    src = study.OUT/'tracking'/'before_GT.json'
    p = study.read(src)
    assert not p['GT_open_attempts'] and all(study.sha(Path(f)) == h for f, h in p['sources'].items())
    subset = [r for r in p['units'].items() if study.verify(r)['key'][:2] in ('C2','C5')]
    assert len(subset) == 8
    with ProcessPoolExecutor(8) as pool:
        data = dict(pool.map(unit, subset))
    totals = defaultdict(lambda:defaultdict(Counter))
    for key, counts in data.items():
        for name, stats in counts.items():
            totals[key[:2]][name].update(stats)
    study.write(study.OUT/'PROJECTION.json', dict(seal=study.pin(src), offline=True, cases=data, totals=totals))
    print('FIXED COUNT PROJECTION', totals, flush=True)


if __name__ == '__main__':
    main()
