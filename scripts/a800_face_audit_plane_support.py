"""Trace rejection branches of the previously sealed estimator without opening GT."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import inspect
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import a800_face_ground_motion_bounds as ground

tri = ground.tri
reference = ground.OUT
out = reference / 'rejection_diagnostic'
plane = ground.ground_plane
source, start = inspect.getsourcelines(plane)
reasons = [
    'FEWER_THAN_28_POINTS',
    'FEWER_THAN_8_HELD_POINTS',
    'NO_NONDEGENERATE_NORMAL',
    'NO_COMPATIBLE_PLANE',
    'FEWER_THAN_16_INLIERS',
    'REFIT_PLANE_INCOMPATIBLE',
    'HELD_MEDIAN_ERROR_ABOVE_0_08',
]
returns = [start + i for i, line in enumerate(source) if line.strip() == 'return None']
labels = dict(zip(returns, reasons, strict=True))


def audit(case):
    counts = Counter()
    prefix_started = False

    def record(frame, event, value):
        if event == 'return':
            counts[labels[frame.f_lineno] if value is None else 'PASS'] += 1
        return record

    def enter(frame, event, arg):
        if event == 'call' and frame.f_code is plane.__code__:
            return record
        return None

    def measure(*args):
        nonlocal prefix_started
        if prefix_started:
            return ground.measure(*args)
        sys.settrace(enter)
        try:
            return ground.measure(*args)
        finally:
            sys.settrace(None)
            prefix_started = True

    with patch.object(tri, 'measure', measure), patch.object(tri, 'OUT', out):
        file, _ = tri.work(case)
    v = case['evaluated_video']
    datum = Path(file).with_name('signals.npz')
    sealed = reference / v / 'signals.npz'
    receipt = ground.read(reference / v / 'sealed.json')
    assert ground.sha(sealed) == receipt['signals'][1]
    assert sum(counts.values()) == receipt['counters']['homography']
    assert counts['PASS'] == receipt['counters'].get('plane', 0)
    with np.load(datum) as a, np.load(sealed) as b:
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k])
    return v, dict(reasons=dict(counts), replay_values_equal=True,
                   sealed_signal=[str(sealed), ground.sha(sealed)])


if __name__ == '__main__':
    cases = [c for c in ground.prior.cohort('full') if c['pair'] == 'C2']
    with ProcessPoolExecutor(4) as pool:
        records = dict(pool.map(audit, cases))
    result = dict(units=dict(sorted(records.items())), GT_open_attempts=0, new_teacher_calls=0)
    ground.write(reference / 'REJECTIONS.json', result)
    print(result, flush=True)
