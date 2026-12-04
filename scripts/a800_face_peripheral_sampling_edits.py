"""Audit fixed-match row edits against each corresponding control prediction."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import a800_face_peripheral_sampling as trial

ARMS, OUT = trial.ARMS, trial.OUT
gaze, official = trial.gaze, trial.official


def compare(stamp):
    from scripts.a800_face_proxy_risk import truth

    row = trial.verify(stamp)
    direction, video = row['key'].split('/')
    target = gaze.PAIRS[direction][1]
    metadata = gaze.subset_metadata(target,video)
    match = truth(metadata,target,video)
    obs = np.array(metadata['videos'][video]['observations'])
    arrays = {a:official.fair.source_mask(task,row['pins'][a],metadata)
              for a,task in row['tasks'].items() if a!='OLD'}
    exact = defaultdict(list)
    for method in ARMS:
        for suffix, control in (('','BASE'),('_FIXED','UNIFORM_FIXED'),('_RANK','UNIFORM_RANK')):
            a, b = arrays[method+suffix], arrays[control]
            if suffix:
                for col in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(a[:,col].sum(1),b[:,col].sum(1))
            added, removed = a & ~b, b & ~a
            exact[method+suffix] = [int(v.sum()) for v in
                                    (added&match,removed&match,added&~match,removed&~match)]
    return row['key'],dict(exact)


def main():
    trial.ledger.canonical_oracle()
    source = OUT/'tracking'/'before_GT.json'
    sealed = trial.read(source)
    assert not sealed['GT_open_attempts'] and len(sealed['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(compare,sealed['units'].items()))
    trial.write(OUT/'PAIRED_EDITS.json',dict(units=units,source=trial.pin(source),
           fields=['recovered','lost','new_false_positive','removed_false_positive']))


if __name__=='__main__':
    main()
