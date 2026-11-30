"""Fit the 9352D uniform KD control for exactly 4800 steps on sealed answers."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard
from flex_uda.presence.predictions import seal_mask
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_foveated_route1_v6_primary import OUT, V4_DIR, _fit_ordinary_from_subset, _subsample_uniform, probability_scores

DEST = OUT / 'fixed4800'
PILOT = {('C1', 'dancetrack0004'), ('C2', '0005'), ('C3', 'v_00HRwkvvjtQ_c001')}


def fit_case(case, hp, tags, guard, *, destination=DEST, extra_budgets=None):
    from flex_uda.active.fullscope_visual_runtime import Context
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.unified_rsi_runtime import broker_rows_to_events

    pair, vid = case['pair'], case['evaluated_video']
    key = Path('units') / pair / vid
    folder = destination / key
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / key / 'unlabeled_normalizer.npz', folder / 'unlabeled_normalizer.npz')
    context = Context(case, folder, None, 0)
    accessor = FastVideoFeatureAccessor(context)
    assert len(context.mean) == 9352 and hp['ordinary_max_steps'] == 4800
    md = subset_metadata(case['target'], vid)
    completed = json.loads((OUT / key / 'generation_complete.json').read_text())
    assert completed['GT_open_attempts'] == 0
    budget = {b: completed[f'frugal{b}_calls'] for b in ('10', '15', '20', '25')}
    budget.update(ES=completed['early_stop_calls'], FULL=completed['full_logical_budget'])
    budget.update(extra_budgets or {})
    tasks = []
    same_uids = None
    for view, root in [('SINGLE', V4_DIR), ('FACE', OUT)]:
        answers = root / key / 'uniform_nested_answers.jsonl'
        with answers.open() as stream:
            rows = [json.loads(s) for s in stream]
        uids = [r['uid'] for r in rows]
        assert len(set(uids)) == len(rows) == sum(context.quotas.values())
        if same_uids is None:
            same_uids = uids
        else:
            assert same_uids == uids, 'Single- and dual-view uniform sampling differ'
        events = broker_rows_to_events(context, rows)
        for tag in tags:
            fit_folder = folder / view / tag
            receipt = fit_folder / 'receipt.json'
            if receipt.is_file():
                tasks.extend(json.loads(receipt.read_text())['tasks'])
                continue
            selected = _subsample_uniform(context, events, budget[tag], seed=0)
            soft, pooled, fit = _fit_ordinary_from_subset(context, accessor, selected, hp, 'cuda:0', min_steps=4800)
            assert fit['fit']['steps'] == 4800
            new = []
            for kind, prob in [('SOFT_KD', soft), ('POOLED', pooled)]:
                name = f'FIXED4800_{kind}_{view}_{tag}'
                p = fit_folder / name
                p.mkdir(parents=True, exist_ok=True)
                scores = probability_scores(prob)
                np.save(p / 'scores.npy', scores)
                seal_mask(p, md, scores.ravel() > 0, target=case['target'], model=PAIRS[pair][0], method=name,
                          GT_open_attempts=len(guard), extra={'steps':4800,'logical_budget':budget[tag]})
                new.append(dict(folder=str(p), pair=pair, video=vid, method=name))
            assert not guard
            atomic_json(receipt, dict(fit=fit, input_dims=len(context.mean), teacher_log_sha256=file_sha(answers),
                                      steps=4800, logical_budget=budget[tag], new_teacher_calls=0,
                                      GT_open_attempts=len(guard), tasks=new))
            tasks.extend(new)
            print(pair, vid, view, tag, fit['fit']['steps'], fit['fit']['proper_excess_ce'], flush=True)
    return tasks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', choices=['C1','C2','C3','C4','C5','C6'])
    args = parser.parse_args()
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.20, 0)
    guard = generation_guard()
    plan = json.loads((OUT / 'registration.json').read_text())
    result = []
    for case in plan['cases']:
        if args.pair and case['pair'] != args.pair:
            continue
        if not args.pair and (case['pair'], case['evaluated_video']) not in PILOT:
            continue
        result.extend(fit_case(case, plan['hyperparams'], ('10','15','20','25','ES','FULL') if args.pair else ('25','FULL'), guard))
    atomic_json(DEST / f'{args.pair or "pilot"}_sealed.json', dict(GT_open_attempts=len(guard), tasks=result))
