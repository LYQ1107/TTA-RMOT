"""Full 148-video (6 cross-domain settings) 3-Innovation Ablation Matrix for Route 1 v3 (0 new Qwen calls, 0 GT).

Replays the exact sealed v3 teacher answers from foveated_route1_v3_a800_20261130 (strictly 0 new Qwen calls)
at BOTH 25% and 15% VLM budgets across ALL 148 videos / 6 cross-domain settings (C1..C6) to rigorously isolate
the independent positive contribution of all three innovations with 0.0-error official TrackEval:

  1. V3_FULL_{25,15}                 : Complete Route 1 v3 (Innov 1 + Innov 2 + Innov 3)
  2. ABL_NO_INNOV1_UNIFORM_{25,15}   : Drops Innov 1 (replaces 2D Schur Foveated Vision with same-budget UNIFORM)
  3. ABL_NO_INNOV2_NO_KRON_{25,15}   : Drops Innov 2 (disables 2D Kronecker K_Q x K_T & M-matrix graph transduction)
  4. ABL_NO_INNOV3_NO_RSI_{25,15}    : Drops Innov 3 (disables Dual-Stream Ventral/Dorsal & Co-Evolution RSI)
  5. ABL_BASE_SINGLE_CF_{25,15}      : Drops Innov 1+2+3 (pure single-stream closed-form on UNIFORM evidence)
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_k] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from flex_tta.runtime.pf_receipts import atomic_json

V3_DIR = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v3_a800_20261130'
OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v3_ablation_a800_20261130'
PUBLIC = ROOT / 'docs/a100_six_direction_20261122'
STEM = 'foveated_route1_v3_ablation_a800_20261130'

VARIANTS = (
    # (name, budget_tag, evidence_src, allow_kron_graph, allow_dual_rsi)
    ('V3_FULL_25', '25', 'foveated', True, True),
    ('ABL_NO_INNOV1_UNIFORM_25', '25', 'uniform', True, True),
    ('ABL_NO_INNOV2_NO_KRON_25', '25', 'foveated', False, True),
    ('ABL_NO_INNOV3_NO_RSI_25', '25', 'foveated', True, False),
    ('ABL_BASE_SINGLE_CF_25', '25', 'uniform', False, False),
    ('V3_FULL_15', '15', 'foveated', True, True),
    ('ABL_NO_INNOV1_UNIFORM_15', '15', 'uniform', True, True),
    ('ABL_NO_INNOV2_NO_KRON_15', '15', 'foveated', False, True),
    ('ABL_NO_INNOV3_NO_RSI_15', '15', 'foveated', True, False),
    ('ABL_BASE_SINGLE_CF_15', '15', 'uniform', False, False),
)


def probability_scores(probs):
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _subsample_uniform(context, uniform_events_all, target_budget, seed=0):
    from flex_uda.active.foveated_closed_form_core import proportional_budget_scale

    nq = context.nq
    scaled = proportional_budget_scale(context.quotas, target_budget)
    by_q = {q: [] for q in range(nq)}
    for ev in uniform_events_all:
        by_q[ev['q']].append(ev)
    rng = np.random.default_rng(seed)
    sub = []
    for q in range(nq):
        need = int(scaled[q])
        if need <= 0:
            continue
        pool = by_q[q]
        assert len(pool) >= need, (q, len(pool), need)
        if need == len(pool):
            sub.extend(pool)
        else:
            idx = np.sort(rng.choice(len(pool), size=need, replace=False))
            sub.extend(pool[int(i)] for i in idx)
    assert len(sub) == int(target_budget)
    return sub


def run_worker(role, plan_path):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    from flex_uda.a100.mechanism import PAIRS, generation_guard
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.fullscope_visual_runtime import Context
    from flex_uda.active.foveated_closed_form_runtime import learn_foveated_closed_form_rsi
    from flex_uda.active.unified_rsi_runtime import broker_rows_to_events
    from flex_uda.presence.predictions import seal_mask
    from scripts.a100_factor_rsi_primary_quality import subset_metadata

    guard = generation_guard()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    plan = json.loads(Path(plan_path).read_text())
    hp_base = plan['hyperparams']
    my_cases = [c for c in plan['cases'] if str(c['role']) == str(role)]
    done = 0

    for case in my_cases:
        pair, vid = case['pair'], case['evaluated_video']
        ufolder = OUT / 'units' / pair / vid
        rec_path = ufolder / 'generation_complete.json'
        if rec_path.is_file():
            done += 1
            continue
        ufolder.mkdir(parents=True, exist_ok=True)
        v3_unit = V3_DIR / 'units' / pair / vid
        norm_dst = ufolder / 'unlabeled_normalizer.npz'
        if not norm_dst.is_file():
            shutil.copyfile(v3_unit / 'unlabeled_normalizer.npz', norm_dst)

        t0 = time.perf_counter()
        # dispatcher=None guarantees strictly 0 Qwen forwards can ever occur!
        context = Context(case, ufolder, None, int(role))
        accessor = FastVideoFeatureAccessor(context)

        # Load exact sealed v3 foveated & uniform teacher answers (0 new Qwen calls)
        fov25_events = broker_rows_to_events(context, _read_jsonl(v3_unit / 'foveated_frugal25_answers.jsonl'))
        fov15_events = broker_rows_to_events(context, _read_jsonl(v3_unit / 'foveated_frugal15_answers.jsonl'))
        uni_all_events = broker_rows_to_events(context, _read_jsonl(v3_unit / 'uniform_nested_answers.jsonl'))

        full_b = sum(context.quotas.values())
        b25 = max(1, int(round(0.25 * full_b)))
        b15 = max(1, int(round(0.15 * full_b)))
        uni25_events = _subsample_uniform(context, uni_all_events, b25, seed=0)
        uni15_events = _subsample_uniform(context, uni_all_events, b15, seed=0)

        ev_lookup = {
            ('25', 'foveated'): fov25_events,
            ('25', 'uniform'): uni25_events,
            ('15', 'foveated'): fov15_events,
            ('15', 'uniform'): uni15_events,
        }

        md = subset_metadata(case['target'], vid)
        model_name = PAIRS[pair][0]
        tasks = []
        adapt_secs = {}

        for vname, btag, src_kind, allow_kg, allow_rsi in VARIANTS:
            hp = dict(hp_base)
            hp['allow_kronecker_and_graph'] = bool(allow_kg)
            hp['allow_dual_coevol_rsi'] = bool(allow_rsi)
            res = learn_foveated_closed_form_rsi(
                context, case, hp, ufolder / f'{vname.lower()}_out',
                mode='REPLAY_EVENTS', replay_events=ev_lookup[(btag, src_kind)],
                device='cuda:0', accessor=accessor,
            )
            adapt_secs[vname] = round(float(res['receipt']['adapt_wall_seconds']), 3)
            sc = probability_scores(res['trans']['frame_prob'])
            mk = sc > 0.0
            pdir = ufolder / 'predictions' / vname
            pdir.mkdir(parents=True, exist_ok=True)
            np.save(pdir / 'scores.npy', sc)
            np.save(pdir / 'mask.npy', mk)
            seal_mask(
                pdir, md, mk.flatten(),
                target=case['target'], model=model_name, method=vname,
                GT_open_attempts=len(guard),
                extra=dict(
                    seed=0, budget_tag=btag, evidence_src=src_kind,
                    allow_kronecker_and_graph=allow_kg, allow_dual_coevol_rsi=allow_rsi,
                ),
            )
            tasks.append(dict(pair=pair, video=vid, method=vname, folder=str(pdir)))

        assert not guard
        rec = dict(
            status='SEALED_ROUTE1_V3_ABLATION_UNIT_NO_GT',
            pair=pair, target=case['target'], video=vid,
            full_logical_budget=full_b,
            fov25_calls=len(fov25_events), uni25_calls=len(uni25_events),
            fov15_calls=len(fov15_events), uni15_calls=len(uni15_events),
            adapt_secs=adapt_secs,
            unit_wall_seconds=round(time.perf_counter() - t0, 2),
            tasks=tasks,
            GT_open_attempts=0,
        )
        atomic_json(rec_path, rec)
        done += 1
        print(json.dumps(dict(
            event='ROUTE1_V3_ABL_UNIT_DONE', gpu=role, pair=pair, video=vid,
            progress=f'{done}/{len(my_cases)}', sec=rec['unit_wall_seconds'],
        )), flush=True)
        torch.cuda.empty_cache()


def _hota_from_arrays(num, den):
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    return float(100.0 * np.sqrt(a / np.maximum(b, 1.0)).mean())


def evaluate_and_summarize(plan, eval_workers=24):
    tasks = []
    unit_receipts = []
    for c in plan['cases']:
        rec = json.loads((OUT / 'units' / c['pair'] / c['evaluated_video'] / 'generation_complete.json').read_text())
        assert rec['GT_open_attempts'] == 0
        unit_receipts.append(rec)
        tasks.extend(rec['tasks'])
    atomic_json(OUT / 'all_sealed_before_GT.json', dict(
        status='ALL_ROUTE1_V3_ABLATIONS_SEALED_BEFORE_GT',
        units=len(unit_receipts), total_tasks=len(tasks), GT_open_attempts=0, tasks=tasks,
    ))

    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    t_eval = time.perf_counter()
    eval_summary = evaluate_many(tasks, max_workers=eval_workers)
    eval_sec = round(time.perf_counter() - t_eval, 2)
    print(json.dumps(dict(eval_summary, eval_seconds=eval_sec)), flush=True)

    records = {}
    for task in tasks:
        folder = Path(task['folder'])
        detail = folder / 'results/pedestrian_detailed.csv'
        comp = json.loads((folder / 'official_completion.json').read_text())
        assert comp['status'] == 'PASS' and detail.is_file()
        key = f"{task['pair']}/{task['method']}"
        row = records.setdefault(key, dict(
            numerator=np.zeros(19, dtype=np.float64),
            denominator=np.zeros(19, dtype=np.float64),
            videos=0, episodes=0,
        ))
        with detail.open() as stream:
            eps = [r for r in csv.DictReader(stream) if r['seq'] != 'COMBINED']
        for ep in eps:
            for i, thr in enumerate(range(5, 100, 5)):
                tp = float(ep[f'HOTA_TP___{thr}'])
                row['numerator'][i] += float(ep[f'AssA___{thr}']) * tp
                row['denominator'][i] += tp + float(ep[f'HOTA_FP___{thr}']) + float(ep[f'HOTA_FN___{thr}'])
        row['videos'] += 1
        row['episodes'] += len(eps)

    for row in records.values():
        row['numerator'] = row['numerator'].tolist()
        row['denominator'] = row['denominator'].tolist()
        row['HOTA'] = _hota_from_arrays(row['numerator'], row['denominator'])

    pairs = sorted({c['pair'] for c in plan['cases']})
    method_names = [v[0] for v in VARIANTS]
    table = {}
    for m in method_names:
        vals = {p: round(records[f'{p}/{m}']['HOTA'], 3) for p in pairs}
        vals['MEAN'] = round(float(np.mean(list(vals.values()))), 3)
        table[m] = vals

    # Compute exact independent positive contributions of Innov 1, Innov 2, Innov 3, and Total Synergy
    contributions = {}
    for btag in ('25', '15'):
        full_m = f'V3_FULL_{btag}'
        contrib_b = {}
        for label, abl_m in (
            ('INNOV1_FOVEATED_2D_SCHUR_ACTIVE_VISION', f'ABL_NO_INNOV1_UNIFORM_{btag}'),
            ('INNOV2_2D_KRONECKER_RKHS_AND_HARMONIC_GRAPH', f'ABL_NO_INNOV2_NO_KRON_{btag}'),
            ('INNOV3_DUAL_STREAM_AND_GODEL_COEVOL_RSI', f'ABL_NO_INNOV3_NO_RSI_{btag}'),
            ('TOTAL_OVER_BASE_SINGLE_CLOSED_FORM', f'ABL_BASE_SINGLE_CF_{btag}'),
        ):
            per_p = {p: round(records[f'{p}/{full_m}']['HOTA'] - records[f'{p}/{abl_m}']['HOTA'], 3) for p in pairs}
            per_p['MEAN'] = round(float(np.mean([per_p[p] for p in pairs])), 3)
            contrib_b[label] = per_p
        contributions[f'budget_{btag}pct'] = contrib_b

    max_err = max(abs(_hota_from_arrays(r['numerator'], r['denominator']) - r['HOTA']) for r in records.values())
    assert max_err == 0.0, max_err

    summary = dict(
        status='COMPLETE_ALL148_ROUTE1_V3_3INNOVATION_ABLATION_MATRIX',
        eval_seconds=eval_sec,
        reproduction_max_abs_error=max_err,
        table_raw_hota=table,
        independent_contributions=contributions,
        GT_open_attempts=0,
    )
    atomic_json(OUT / 'statistics.json', dict(records=records))
    atomic_json(OUT / 'summary.json', summary)
    atomic_json(PUBLIC / f'{STEM}_statistics.json', dict(records=records))
    atomic_json(PUBLIC / f'{STEM}_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus', type=str, default='1,2,3,4,5,6,7')
    p.add_argument('--worker', type=str, default=None)
    p.add_argument('--eval-workers', type=int, default=24)
    p.add_argument('--eval-only', action='store_true')
    args = p.parse_args()

    plan_path = OUT / 'registration.json'
    if args.worker is not None:
        run_worker(args.worker, plan_path)
        return

    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    if not plan_path.is_file():
        v3_reg = json.loads((V3_DIR / 'registration.json').read_text())
        cases = [dict(c) for c in v3_reg['cases']]
        loads = {g: 0 for g in gpus}
        for c in sorted(cases, key=lambda x: (-int(x['logical_budget']), x['pair'], x['evaluated_video'])):
            g = min(loads, key=lambda k: (loads[k], int(k)))
            c['role'] = g
            loads[g] += int(c['logical_budget'])
        plan = dict(
            status='PREREGISTERED_A800_ROUTE1_V3_ABLATION_ALL148',
            gpus=gpus, gpu_budget_loads=loads,
            hyperparams=v3_reg['hyperparams'], cases=cases,
        )
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(plan_path, plan)
        print(json.dumps(dict(status='REGISTERED_ROUTE1_V3_ABLATION_PLAN', units=len(cases), gpu_loads=loads)), flush=True)
    else:
        plan = json.loads(plan_path.read_text())

    if not args.eval_only:
        pending_gpus = []
        for g in plan['gpus']:
            g_cases = [c for c in plan['cases'] if str(c['role']) == str(g)]
            if any(not (OUT / 'units' / c['pair'] / c['evaluated_video'] / 'generation_complete.json').is_file()
                   for c in g_cases):
                pending_gpus.append(str(g))
        if pending_gpus:
            t0 = time.perf_counter()
            procs = []
            for g in pending_gpus:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
                proc = subprocess.Popen(
                    [sys.executable, '-u', str(Path(__file__)), '--worker', g],
                    cwd=ROOT, env=env,
                )
                procs.append((g, proc))
            failed = []
            for g, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    failed.append((g, rc))
            if failed:
                raise RuntimeError(f'Route1 v3 ablation GPU workers failed: {failed}')
            print(json.dumps(dict(status='ALL_V3_ABLATION_GPU_WORKERS_FINISHED', wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)

    evaluate_and_summarize(plan, eval_workers=args.eval_workers)


if __name__ == '__main__':
    main()
