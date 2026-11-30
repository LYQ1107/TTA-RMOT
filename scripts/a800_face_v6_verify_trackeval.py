"""Independently pool sealed TrackEval episode CSVs for the FACE-v6 Pareto run."""
import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json
from scripts.a800_foveated_route1_v6_primary import OUT, PUBLIC, STEM
from scripts.a800_face_v6_single_view_es import DEST, FACE, CONTROL, POOLED


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pool(tasks):
    # Carry the 19 sums across episodes in plan order, including across video boundaries.
    # Rows named COMBINED already contain their video's episodes and would double count.
    by_method = defaultdict(lambda: np.zeros((3, 19), dtype=np.float64))
    coverage = defaultdict(set)
    episodes = defaultdict(int)
    for task in tasks:
        folder = Path(task['folder'])
        done = read(folder / 'official_completion.json')
        seal_bytes = (folder / 'predictions_seal.json').read_bytes()
        detail = (folder / 'results/pedestrian_detailed.csv').read_bytes()
        assert done['status'] == 'PASS'
        assert sha(detail) == done['detailed_sha256'] and sha(seal_bytes) == done['prediction_seal_sha256']
        seal = json.loads(seal_bytes)
        assert seal['GT_open_attempts'] == 0 and seal['immutable_MOT']
        pair, method, vid = task['pair'], task['method'], task['video']
        expected = {f"{r['video']}+{r['expression']}" for r in seal['episodes']}
        assert len(expected) == seal['episode_count'] and {r['video'] for r in seal['episodes']} == {vid}
        key = f'{pair}/{method}'
        assert vid not in coverage[key]
        coverage[key].add(vid)
        parsed = csv.reader(io.StringIO(detail.decode()))
        columns = next(parsed)
        indices = [[columns.index(f'{metric}___{a}') for a in range(5, 100, 5)]
                   for metric in ('AssA', 'HOTA_TP', 'HOTA_FP', 'HOTA_FN')]
        totals = by_method[key]
        for row in parsed:
            if row[0] == 'COMBINED':
                continue
            expected.remove(row[0])
            association, tp, fp, fn = (np.array([row[i] for i in idx], dtype=float) for idx in indices)
            totals[0] += association * tp
            totals[1] += tp + fp + fn
            totals[2] += tp
            episodes[key] += 1
        assert not expected
    result = {}
    for key, (weighted_association, union, true_positive) in by_method.items():
        hota = 100 * np.mean(np.sqrt(weighted_association / np.maximum(union, 1)))
        result[key] = dict(HOTA=float(hota), videos=len(coverage[key]), episodes=episodes[key],
                           numerator=weighted_association.tolist(), denominator=union.tolist())
    return result


def main(supplement):
    main_seal = read(OUT / 'all_sealed_before_GT.json')
    cases = read(OUT / 'registration.json')['cases']
    expected = defaultdict(dict)
    for case in cases:
        expected[case['pair']][case['evaluated_video']] = len(read(Path(case['temporal_queries']))['queries'])
    assert sum(map(len, expected.values())) == 148
    assert sum(sum(v.values()) for v in expected.values()) == 3506
    tasks = read(DEST / 'all_sealed.json')['tasks'] if supplement else main_seal['tasks']
    assert len(tasks) == (592 if supplement else 5772)
    metrics = pool(tasks)
    for name, row in metrics.items():
        pair = name.split('/')[0]
        assert row['episodes'] == sum(expected[pair].values()) and row['videos'] == len(expected[pair])
    if supplement:
        primary = read(PUBLIC / f'{STEM}_independent_audit.json')['metrics']
        deltas = {}
        for pair in sorted(expected):
            h = lambda name: metrics[f'{pair}/{name}']['HOTA']
            face = primary[f'{pair}/{FACE}']['HOTA']
            deltas[pair] = dict(FACE_minus_single_KD=face-h(CONTROL), FACE_minus_single_pooled=face-h(POOLED),
                                P_at_O=h(f'{FACE}__AT_{CONTROL}_COUNT')-h(CONTROL),
                                O_at_P=face-h(f'{CONTROL}__AT_{FACE}_COUNT'))
        report = dict(tasks=len(tasks), metrics=metrics, deltas=deltas)
        path = PUBLIC / f'{STEM}_single_view_es_matched.json'
    else:
        original = read(OUT / 'statistics.json')['records']
        error = max(abs(row['HOTA'] - original[name]['HOTA']) for name, row in metrics.items())
        assert all(row['numerator'] == original[name]['numerator'] and row['denominator'] == original[name]['denominator']
                   for name, row in metrics.items())
        report = dict(tasks=len(tasks), units=148, queries=3506, direction_methods=len(metrics),
                      max_abs_HOTA_error=error, GT_open_attempts_generation=main_seal['GT_open_attempts'],
                      source='official episode CSVs, receipt SHA checked, TP-weighted across videos', metrics=metrics)
        path = PUBLIC / f'{STEM}_independent_audit.json'
    atomic_json(path, report)
    print(path, 'metrics', len(metrics), 'max_error', report.get('max_abs_HOTA_error'))
    if not supplement:
        assert error == 0.0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--single-view-es', action='store_true')
    main(parser.parse_args().single_view_es)
