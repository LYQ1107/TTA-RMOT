"""Compare identical ordered real observations and all six causal readouts on one CPU thread."""
import argparse
from functools import partial
import hashlib
import time

import numpy as np

from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from scripts.a800_face_balanced_gaze import (
    BalancedGaze, FEATURES, OUT, PUBLIC, VIDEO, atomic_json, cohort, generation_guard, read, stream, subset_metadata, validate
)
from scripts.a800_face_gaze_replay import journal


def anchor_contract():
    from flex_uda.active.causal_appearance import PrefixAppearance
    from types import SimpleNamespace
    rng = np.random.RandomState(5)
    base = PrefixAppearance()
    fast = SimpleNamespace(appearance=PrefixAppearance())
    for frame in range(1, 75):
        ids = rng.permutation(11)[:rng.randint(1, 12)]
        values = rng.normal(size=(len(ids), 768)).astype('f')
        valid = rng.rand(len(ids)) > .45
        a = base.update(frame, ids, values, valid)[:, 3076:]
        b = FastBalancedGaze.appearance_for_frame(fast, frame, ids, values, valid)
        assert np.array_equal(a, b), frame


def bench(case):
    import torch
    torch.set_num_threads(1)
    guard = generation_guard()
    tag = 'FOCUS'
    video = case['evaluated_video']
    path = OUT / tag / case['pair'] / video
    receipt = validate(path)
    answers = journal(path)
    output = []
    by_method = {}
    lines = subset_metadata(case["target"], video)["videos"][video]["lines"]
    for cls in (BalancedGaze, FastBalancedGaze, FastBalancedGaze, BalancedGaze):
        vals = {}
        start = time.perf_counter()
        main, _, stats = stream(case, None, path, journal=answers, external_budget=False,
            feature_root=FEATURES, extra_readouts=vals, ranker_class=partial(cls, video=video, policy=tag, device='cpu'))
        wall = time.perf_counter() - start
        vals.pop('diagnostic')
        vals['MIXED'] = main
        hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in vals.items()}
        if by_method:
            assert hashes == by_method
        by_method = hashes
        assert stats['actual_calls'] == len(answers)
        for t in receipt['tasks']:
            folder = path / t['method']
            seal = read(folder / 'predictions_seal.json')
            for episode, scores in zip(seal['episodes'], vals[t['method']], strict=True):
                text = ''.join(lines[i]+'\n' for i in np.flatnonzero(scores>0))
                assert hashlib.sha256(text.encode()).hexdigest() == episode['prediction_sha256']
        output.append(dict(implementation=cls.__name__, wall_sec=wall, **stats))
    assert not guard
    atomic_json(PUBLIC / f"face_balanced_timing_{case['pair']}_20261201.json",
        dict(video=video, pair=case['pair'], policy=tag, replay_cpu_threads=1,
             GT_open_attempts=0, output_float32_sha256=by_method, trials=output))


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('phase', choices=['contract','C1','C2','C3'])
    p = arg.parse_args().phase
    anchor_contract()
    if p != 'contract':
        bench(next(c for c in cohort() if c['pair']==p and c['evaluated_video']==VIDEO[c['target']]))

