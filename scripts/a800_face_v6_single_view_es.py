"""Match single-view ordinary controls to the actual FACE-v6 early-stop budget.

Generation reads the original seed-0 uniform answers and sealed scores only.
Evaluation is a separate invocation. All new outputs live beside the primary run.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.a100.mechanism import PAIRS, generation_guard
from flex_uda.presence.predictions import seal_mask
from scripts.a100_factor_rsi_primary_quality import projection, subset_metadata
from scripts.a800_foveated_route1_v6_primary import (
    OUT, V3_DIR, V4_DIR, _subsample_uniform, _fit_ordinary_from_subset, probability_scores,
)

DEST = OUT / 'single_view_es_budget_match'
CONTROL = 'UNIFORM_SOFT_KD_ES'
POOLED = 'UNIFORM_POOLED_ES'
FACE = 'V6_FACE_EARLY_STOP'


def read(path):
    return json.loads(path.read_text())


def refit(case, source, folder, budget, plan):
    import torch
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.fullscope_visual_runtime import Context
    from flex_uda.active.unified_rsi_runtime import broker_rows_to_events

    shutil.copyfile(source / 'unlabeled_normalizer.npz', folder / 'unlabeled_normalizer.npz')
    context = Context(case, folder, None, torch.cuda.current_device())
    answers = source / 'uniform_nested_answers.jsonl'
    with answers.open() as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == len({r['uid'] for r in rows}) == sum(context.quotas.values())
    events = _subsample_uniform(context, broker_rows_to_events(context, rows), budget, seed=0)
    p, pooled, fit = _fit_ordinary_from_subset(
        context, FastVideoFeatureAccessor(context), events, plan['hyperparams'], 'cuda:0',
    )
    fit['answers_file'] = str(answers)
    fit['features'] = len(context.mean)
    return {CONTROL: probability_scores(p), POOLED: probability_scores(pooled)}, fit


def generate(plan):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.2, 0)
    attempts = generation_guard()
    all_tasks = []
    for case in plan['cases']:
        pair, vid = case['pair'], case['evaluated_video']
        cell = Path('units') / pair / vid
        unit, old, folder = OUT / cell, V4_DIR / cell, DEST / cell
        record = folder / 'receipt.json'
        if record.is_file():
            all_tasks.extend(read(record)['tasks'])
            continue
        folder.mkdir(parents=True, exist_ok=True)
        current = read(unit / 'generation_complete.json')
        previous = read(old / 'generation_complete.json')
        assert not current['GT_open_attempts'] and not previous['GT_open_attempts']
        calls, old_calls = current['early_stop_calls'], previous['early_stop_calls']
        md = subset_metadata(case['target'], vid)
        task_paths = {}
        fit = None
        if calls != old_calls:
            corrected, fit = refit(case, old, folder, calls, plan)
            for method, scores in corrected.items():
                path = folder / method
                path.mkdir(exist_ok=True)
                np.save(path / 'scores.npy', scores)
                seal_mask(path, md, scores.ravel() > 0, target=case['target'], model=PAIRS[pair][0],
                          method=method, GT_open_attempts=len(attempts), extra={'logical_calls': calls})
                task_paths[method] = path
        else:
            historical = old if previous['need_fresh_es'] else V3_DIR / cell
            for method in (CONTROL, POOLED):
                task_paths[method] = historical / 'predictions' / method
        face = np.load(unit / 'predictions' / FACE / 'scores.npy')
        control = np.load(task_paths[CONTROL] / 'scores.npy')
        obs = np.asarray(md['videos'][vid]['observations'])
        for rank, count, scores, donor in ((FACE, CONTROL, face, control), (CONTROL, FACE, control, face)):
            method = f'{rank}__AT_{count}_COUNT'
            mask = projection(scores, donor > 0, obs)
            path = folder / method
            seal_mask(path, md, mask.ravel(), target=case['target'], model=PAIRS[pair][0],
                      method=method, GT_open_attempts=len(attempts),
                      extra={'rank_method': rank, 'count_method': count, 'logical_calls': calls})
            task_paths[method] = path
        tasks = [dict(pair=pair, video=vid, method=m, folder=str(path)) for m, path in task_paths.items()]
        assert not attempts
        atomic_json(record, dict(calls=calls, historical_calls=old_calls, fit=fit,
                                GT_open_attempts=len(attempts), new_teacher_calls=0, tasks=tasks))
        all_tasks.extend(tasks)
        print(pair, vid, calls, 'refit' if fit else 'reuse', flush=True)
    assert len(all_tasks) == 4 * len(plan['cases']) == 592
    atomic_json(DEST / 'all_sealed.json', {'tasks': all_tasks, 'GT_open_attempts': len(attempts)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('generate', 'evaluate'))
    args = parser.parse_args()
    if args.phase == 'generate':
        generate(read(OUT / 'registration.json'))
    else:
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        tasks = read(DEST / 'all_sealed.json')['tasks']
        # Historical folders were already evaluated. Never ask the evaluator to modify them.
        new = [t for t in tasks if Path(t['folder']).is_relative_to(DEST)]
        print(evaluate_many(new, max_workers=8))
