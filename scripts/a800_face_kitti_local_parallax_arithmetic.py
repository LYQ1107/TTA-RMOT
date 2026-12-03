"""Verify that the uncalibrated blend has the same ordering as its fixed control."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import a800_face_kitti_local_parallax as local
from scripts.a800_face_measurement_tables import PUBLIC

gaze, read, sha, write = local.gaze, local.read, local.sha, local.write


def check():
    guard = gaze.generation_guard()
    source = local.OUT / 'before_GT.json'
    before = read(source)
    plan = local.parent.source.official_parent.OUT / 'comparison_plan.json'
    assert not before['GT_open_attempts'] and before['source'] == sha(plan)
    by = {(z['case']['pair'], z['case']['evaluated_video']): z for z in read(plan)['rows']}
    rows = {}

    for path, pin in before['units'].items():
        path = Path(path)
        assert sha(path) == pin
        row = read(path)
        assert not row['calibrations'] and not row['GT_open_attempts']
        pair, video = (row['tasks']['BASE'][p] for p in ('pair', 'video'))
        for arm, task in row['tasks'].items():
            assert sha(Path(task['folder']) / 'predictions_seal.json') == row['receipts'][arm]
        delta = {}

        def compare(dest, meta, mask, *, method, **kwargs):
            expected = 'FIXED_BLEND' if method == 'ONLINE_BLEND' else method
            old = gaze.mask_from_seal(Path(row['tasks'][expected]['folder']), meta)
            np.testing.assert_array_equal(old.ravel(), mask)
            if method == 'ONLINE_BLEND':
                uncorrected = gaze.mask_from_seal(Path(row['tasks'][method]['folder']), meta)
                delta['changed_rows'] = int(np.count_nonzero(uncorrected.ravel() != mask))

        def receipt(dest, new):
            assert dest == path and not new['calibrations'] and not new['GT_open_attempts']

        with patch.object(gaze, 'seal_mask', compare), patch.object(local, 'write', receipt):
            local.generate_one((by[pair, video], next(iter(row['sensor'].items()))))
        assert sha(path) == pin
        rows[f'{pair}/{video}'] = delta
    values = read(PUBLIC / (local.NAME + '.json'))['scores']
    points = {d: a['FIXED_BLEND']['HOTA'] - a['BASE']['HOTA'] for d, a in values.items()}
    assert not guard
    write(PUBLIC / (local.NAME + '_ARITHMETIC.json'), dict(units=rows, exact_fixed_parity=True,
          changes=points, original_seal=sha(source), generation_GT_open_attempts=0))
    print('PASS', rows, points, flush=True)


if __name__ == '__main__':
    check()
