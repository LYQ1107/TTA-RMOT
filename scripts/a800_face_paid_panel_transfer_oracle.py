"""Offline-only diagnosis of perfect whole-phrase answers at the real new sites."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import a800_face_paid_panel_transfer as scan
import a800_face_paid_panel_transfer_eval as native

ROOT, gaze, official = scan.OUT, scan.gaze, scan.official
OUT = ROOT / 'oracle'
ARMS = ('ORACLE_RANK', 'ORACLE_RANDOM', 'ORACLE_RANK_AT_BASE', 'ORACLE_RANDOM_AT_BASE')
REFERENCES = ('BASE', 'DEBIT', *scan.ARMS)
read, write, pin, verify, sha = scan.read, scan.write, scan.pin, scan.verify, scan.sha


def perfect(moves, actual):
    offers = deepcopy(moves)
    for move in offers.values():
        for name in scan.ARMS:
            r = move[name]
            j = r['index']
            for group in ('root', 'whole'):
                r[group + '_scores'] = actual[r[group], j].astype(float).tolist()
    return offers


def unit(original, calibration):
    from scripts.a800_face_proxy_risk import truth

    native_unit = verify(original)
    assert not native_unit['GT_open_attempts']
    key = native_unit['key']
    d, v = key.split('/')
    model, target = gaze.PAIRS[d]
    tasks = {m: native_unit['tasks'][m] for m in REFERENCES}
    stats = {}
    pins = {m: native_unit['pins'][m] for m in REFERENCES}
    folder = OUT / key
    if target == 'KITTI-V2':
        src = native_unit['audit']['source']
        _, _, before, _, _, md, obs, raw, kind, roots, _, fps, packets = scan.follow.prev.audit.inputs(src)
        low, bank, _ = native.original_ledger(before, md)
        old_mask = official.fair.source_mask(tasks['BASE'], pins['BASE'], md)
        texts, clauses, _, types = scan.current.parent.text_bank(md, target)
        marker = native_unit['audit']['answers']
        actual = truth(md, target, v)
        if marker:
            new = verify(marker)
            assert not new['GT_open_attempts'] and verify(new['plan'])['source'] == src
            moves = {r['frame']: r for r in verify(new['data'])}
        else:
            moves = {}
        adjusted = perfect(moves, actual)
        keep = obs[:, 0] <= (obs[:, 0].min() + obs[:, 0].max()) // 2
        for name in scan.ARMS:
            learner = calibration[name]
            prefix = deepcopy(learner)
            options = (types, clauses, texts)
            mask, _, count = native.run_arm(key, name, obs, raw, kind, *options, low, roots,
                                               bank, packets, adjusted, fps, learner)
            short, _, _ = native.run_arm(key, name, obs[keep], raw[:, keep], kind[keep], *options,
                                       low[:, keep], roots, bank, packets, adjusted, fps, prefix)
            np.testing.assert_array_equal(mask[:, keep], short)
            fixed, _ = native.fixed_count(obs, raw, old_mask, mask)
            for stage, z in (('ORACLE_' + name, mask), ('ORACLE_' + name + '_AT_BASE', fixed)):
                if np.array_equal(z, old_mask):
                    tasks[stage] = tasks['BASE']
                    pins[stage] = pins['BASE']
                else:
                    path = folder / stage
                    gaze.seal_mask(path, md, z.ravel(), target=target, model=model, method=stage,
                        GT_open_attempts=len(md['episodes']), status='SEALED_ORACLE_AFTER_GT',
                        extra=dict(offline_oracle_uses_GT=True, paid_source=original))
                    tasks[stage] = dict(folder=str(path), method=stage, pair=d, video=v)
                    pins[stage] = sha(path / 'predictions_seal.json')
                stats[stage] = dict(moved=len(moves), original_same=int((z == old_mask).sum()),
                       gained_true=int((z & ~old_mask & actual).sum()),
                       lost_true=int((~z & old_mask & actual).sum()),
                       gained_false=int((z & ~old_mask & ~actual).sum()),
                       lost_false=int((~z & old_mask & ~actual).sum()), readout=count)
    else:
        tasks.update(dict.fromkeys(ARMS, tasks['BASE']))
        pins.update(dict.fromkeys(ARMS, pins['BASE']))
    dest = folder / 'seal.json'
    write(dest, dict(key=key, tasks=tasks, pins=pins, changes=stats, oracle_after_real_predictions=True,
                     input=original))
    return key, pin(dest)


def sequence(group):
    states = {m: scan.current.parent.Calibration() for m in scan.ARMS}
    return [unit(stamp, states) for _, stamp in sorted(group)]


def generate():
    start = perf_counter()
    src = ROOT / 'tracking' / 'before_GT.json'
    prior = read(src)
    assert not prior['GT_open_attempts'] and len(prior['units']) == 148
    assert all(sha(Path(path)) == value for path, value in prior['sources'].items())
    grouped = defaultdict(list)
    for stamp in prior['units'].items():
        key = verify(stamp)['key']
        grouped[key[:2]].append((key, stamp))
    original_result = ROOT / 'RESULT.json'
    assert len(read(original_result)['diagnostics']) == 8
    with ProcessPoolExecutor(6) as pool:
        all_units = dict(x for seq in pool.map(sequence, grouped.values()) for x in seq)
    assert len(all_units) == 148
    write(OUT / 'before_oracle_TrackEval.json', dict(units=all_units, mode='ORACLE_AFTER_REAL_PREDICTIONS',
          receipts=dict(map(pin, (src, original_result, ROOT/'ORACLE_PROTOCOL.md'))), seconds=perf_counter()-start,
          scope=dict(videos=148, queries=3506), new_gpu=0, new_teacher=0))
    print('SEALED ORACLE ANSWER TRANSFER 148', flush=True)


def evaluate():
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    start = perf_counter()
    src = OUT / 'before_oracle_TrackEval.json'
    original = read(src)
    assert original['mode'] == 'ORACLE_AFTER_REAL_PREDICTIONS'
    assert all(sha(Path(p)) == h for p, h in original['receipts'].items())
    units = [verify(ref) for ref in original['units'].values()]
    new, previous = {}, {}
    by_dir = defaultdict(list)
    for u in units:
        by_dir[u['key'][:2]].append(u)
        for arm, task in u['tasks'].items():
            f = official.stamp_for(task)
            assert sha(f) == u['pins'][arm]
            (new if f.is_relative_to(OUT) else previous)[f.parent] = task
    with ProcessPoolExecutor(20) as pool:
        receipts = {r: sha(Path(r) / 'official_completion.json') for r in pool.map(uncached_oracle, new.values())}
    scores, changes = {}, {}
    with TemporaryDirectory(prefix='panel_transfer_oracle_', dir='/dev/shm') as tmp:
        resolved = dict(new)
        for k, s in previous.items():
            f = official.stamp_for(s)
            expanded = official.compact.rehydrate(s, Path(tmp) / sha(f)[:16])
            if f.name == 'packed.json':
                assert official.context.balance.restore_official(s, expanded)
            resolved[k] = expanded
        for d, group in by_dir.items():
            scores[d], changes[d] = {}, {}
            for arm in (*REFERENCES, *ARMS):
                rows = [resolved[Path(u['tasks'][arm]['folder'])] for u in group]
                scores[d][arm], _, error = official.fair.result(rows)
                assert error == 0.
            for arm in ARMS:
                changes[d][arm] = sum((Counter({key: value for key, value in x['changes'].get(arm, {}).items()
                                                 if key != 'readout'}) for x in group), Counter())
    means = {m: float(np.mean([x[m]['HOTA'] for x in scores.values()])) for m in (*REFERENCES, *ARMS)}
    real = read(ROOT / 'RESULT.json')
    assert all(abs(means[m] - real['means'][m]) < 1e-10 for m in REFERENCES)
    write(OUT / 'RESULT.json', dict(oracle=True, scores=scores, means=means, receipts=receipts,
           changes=changes, source=pin(src), exact_recompute_error=0., eval_seconds=perf_counter()-start))
    print('OFFICIAL ORACLE ANSWER TRANSPORT', means, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('generate', 'evaluate'))
    args = parser.parse_args()
    globals()[args.stage]()
