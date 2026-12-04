"""Measure active-ranker host time with the exact, already paid question sequence."""

import cProfile
from io import StringIO
import json
from pathlib import Path
import pstats
from time import perf_counter
from unittest.mock import patch

import numpy as np

import a800_face_age10_pareto as age
from flex_uda.active.deterministic_observation_runtime import configure_before_cuda

OUT = Path('/dev/shm/face_ranker_exact_profile_20261204')
PARENT = Path('/dev/shm/face_exact_region_reuse_20261204/cold')
cold, gaze = age.cold, age.gaze
age.COLD = PARENT


def measure(direction, mode, *, owner=None, readout=None):
    guard = gaze.generation_guard()
    origin = PARENT / 'units' / direction / mode
    seal = age.read(origin / 'sealed.json')
    trace = origin / 'answers.json'
    assert age.sha(trace) == seal['answers_sha'] and not seal['GT_open_attempts']
    unit = cold.benchmark_input(direction, Path('/dev/shm/face_cold_overlap_20261204/cold'))
    md = gaze.subset_metadata('KITTI-V2', '0005')
    prior = gaze.mask_from_seal(origin / 'predictions', md)
    journal = age.read(trace)
    assert all(max(x['causal_frames']) <= x['frame_id'] for x in journal)
    assert readout is not None
    report = []
    for name in ('FRESH_A', 'PROFILE', 'FRESH_B'):
        dest = OUT / mode / name
        dest.mkdir(parents=True, exist_ok=False)
        trace_timer = cProfile.Profile() if name == 'PROFILE' else None
        start = perf_counter()
        if trace_timer:
            trace_timer.enable()
        mask, paid, stats, skip = age.primary.replay_case(unit, mode, dest, journal=journal)
        timer = perf_counter() - start
        if trace_timer:
            trace_timer.disable()
            profile = StringIO()
            pstats.Stats(trace_timer, stream=profile).strip_dirs().sort_stats('cumulative').print_stats(45)
            (OUT / mode / 'profile.txt').write_text(profile.getvalue())
            trace_timer.dump_stats(OUT / mode / 'raw.pstats')
        assert not paid and stats['actual_calls'] == len(journal) and skip == seal['skip']
        mask, summary = readout(md, '0005', mode, dest, mask, journal)
        np.testing.assert_array_equal(mask, prior)
        report.append(dict(name=name, elapsed=timer, observed=stats, readout=summary['hold_seconds']))
    assert not guard
    age.write(OUT / mode / 'PROFILE.json', dict(trace=age.pinned(trace), times=report, GT_open_attempts=0))
    print(mode, report, flush=True)


def main():
    configure_before_cuda()
    import torch
    torch.set_num_threads(1)
    for mode in ('F25', 'EARLY'):
        with patch.object(cold, 'arm', measure):
            age.run_cold_arm('C2', mode, False)


if __name__ == '__main__':
    main()
