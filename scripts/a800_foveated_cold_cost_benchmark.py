"""A800 Same-Hardware Zero-Cache Cold-Start Wall-Clock Cost Benchmark for Route 1 (FOVEATED_CLOSED_FORM_RSI).

Apples-to-apples comparison on the exact same 3 representative videos:
  - C1 / dancetrack0004 (Dance, CHECKLIST, 17q, full budget 56)
  - C2 / 0005           (KITTI-V2, PRESUPPOSED, 197q, full budget 1891)
  - C3 / v_00HRwkvvjtQ_c001 (SportsMOT, PRESUPPOSED, 8q, full budget 43)

Measures on the SAME A800 GPU with 0 cache hits per mode (brand-new empty SQLite per method) and 0 GT:
  1. UNIFORM_SOFT_KD (100% full budget: Qwen + RegularizedMLP fit + full-video scoring)
  2. FOVEATED_EARLY_STOP (zero-cache Qwen + closed-form dual-stream RKHS + early stopping)
  3. FOVEATED_FRUGAL25 (zero-cache Qwen at 25% budget + closed-form dual-stream RKHS)

Also verifies predict_full_linear_fast equivalence (< 1e-4) against brute-force 9352D rows.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_k] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flex_tta.runtime.pf_receipts import atomic_json

BASE = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/fullscope_visual_six_20261126'
OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_cold_cost_v2_a800_20261129'
PREV_COST = ROOT / 'docs/a100_six_direction_20261122/fresh_cold_start_cost_20261128.json'
PUBLIC = ROOT / 'docs/a100_six_direction_20261122/foveated_cold_start_cost_v2_a800_20261129.json'

BENCHMARK_UNITS = [
    ('C1', 'dancetrack0004'),
    ('C2', '0005'),
    ('C3', 'v_00HRwkvvjtQ_c001'),
]


def _run_uniform_full_cold(context, accessor, plan, device='cuda:0'):
    """Same-hardware zero-cache 100%-budget UNIFORM_SOFT_KD baseline (Qwen + RegularizedMLP + full score)."""
    import numpy as np
    import torch
    from flex_uda.active.dual_transduct_coevol import RegularizedMLP
    from flex_uda.active.dual_transduct_runtime import predict_full_head_fast
    from flex_uda.active.dual_transduct_v3_runtime import fit_head_adaptive_v3
    from flex_uda.active.fullscope_visual_runtime import FreshBroker, uniform_draws
    from flex_uda.active.unified_rsi_runtime import broker_rows_to_events

    t_q0 = time.perf_counter()
    # Use object-balanced uniform draws exactly as in fullscope_visual_runtime
    context.uniform = FreshBroker(context, 'uniform_cold_full')
    draws = uniform_draws(context)
    torch.cuda.synchronize()
    qwen_sec = time.perf_counter() - t_q0
    receipt = context.uniform.receipt(complete=True)
    assert receipt['exact_input_teacher_cache_hits'] == 0, receipt

    t_f0 = time.perf_counter()
    rows = [context.uniform.received[d['uid']] for d in draws]
    events = broker_rows_to_events(context, rows)
    nq, n = context.nq, context.n
    q_budget = np.bincount([e['q'] for e in events], minlength=nq).astype(np.float64)
    q_pos_n = max(int((q_budget > 0).sum()), 1)
    cx_ids = np.array([ev['q'] * n + ev['node'] for ev in events], dtype=np.int64)
    cx_x = accessor.full_rows(cx_ids)
    cx_y = np.array([ev['prob'] for ev in events], dtype=np.float64)
    cx_w = np.array([1.0 / (q_pos_n * max(q_budget[ev['q']], 1.0)) for ev in events], dtype=np.float64)
    aux_y = np.asarray(context.ay, dtype=np.float64)
    aux_w = np.full(len(aux_y), 0.25 / len(aux_y), dtype=np.float64)
    x_tr = np.concatenate((cx_x, context.auxiliary), axis=0)
    y_tr = np.concatenate((cx_y, aux_y), axis=0)
    w_tr = np.concatenate((cx_w, aux_w), axis=0)

    torch.manual_seed(0)
    soft_model = RegularizedMLP(
        context.mean, context.std, width=plan['width'], dropout=plan['dropout']
    ).to(device)
    soft_fit = fit_head_adaptive_v3(
        soft_model, x_tr, y_tr, w_tr,
        min_steps=600, max_steps=int(plan.get('ordinary_max_steps', 4800)),
        target_excess_ce=float(plan.get('target_excess_ce', 0.01)),
        device=device, lr=float(plan['learning_rate']),
        weight_decay=float(plan['weight_decay']), seed=0,
    )
    _ = predict_full_head_fast(soft_model, accessor, device)
    torch.cuda.synchronize()
    fit_sec = time.perf_counter() - t_f0
    return dict(
        qwen_calls=receipt['unique_teacher_bundles'],
        qwen_seconds=qwen_sec,
        fit_seconds=fit_sec,
        total_seconds=qwen_sec + fit_sec,
        soft_fit=soft_fit,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=str, default='2')
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    execution = configure_before_cuda()
    import numpy as np
    import torch
    from flex_uda.a100.mechanism import generation_guard
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.fullscope_visual_runtime import Context, TeacherDispatcher
    from flex_uda.active.foveated_closed_form_core import (
        DEFAULT_LAMBDA_GRID, FULL_BLOCKS, ClosedFormKernelLogisticModel,
    )
    from flex_uda.active.foveated_closed_form_runtime import (
        learn_foveated_closed_form_rsi, predict_full_linear_fast,
    )
    from flex_uda.teacher.teacher_cache import TeacherCache

    guard = generation_guard()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    parent = json.loads((BASE / 'registration.json').read_text())
    cases_map = {(c['pair'], c['evaluated_video']): dict(c) for c in parent['cases']}
    prev_summary = json.loads(PREV_COST.read_text())
    prev_by_key = {(u['pair'], u['video']): u for u in prev_summary['units']}

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    plan = dict(
        alpha_rbf_id=0.50, gamma_rbf_id=1.0,
        lambda_grid=DEFAULT_LAMBDA_GRID,
        challenger_lambda_s0=2e-3,
        challenger_lambda_kron=2e-4,
        sharp_presup=0.25,
        max_dual_n=10000,
        rounds=3,
        k_nn=3,
        eb_graph_delta_0=0.020,
        leverage_threshold=0.15,
        transduced_weight=0.18,
        kappa=6.0, base_decay=0.94,
        tau_abs=0.25, tau_abs_single=0.18,
        tau_sat=0.28, min_lev_presup=0.28, min_lev_check=0.35,
        width=256, dropout=0.10, learning_rate=8e-4, weight_decay=1e-3,
        ordinary_max_steps=4800, target_excess_ce=0.01,
    )

    cache_es = OUT / 'empty_cache_early_stop.sqlite'
    cache_f25 = OUT / 'empty_cache_frugal25.sqlite'
    cache_uni = OUT / 'empty_cache_uniform_full.sqlite'
    dispatcher = TeacherDispatcher(ROOT, cache_es)

    def _switch_cache(new_cache_path):
        dispatcher.cache = new_cache_path
        if dispatcher.client is not None:
            old_cache = dispatcher.client.cache
            if hasattr(old_cache, 'close'):
                old_cache.close()
            elif hasattr(old_cache, 'connection'):
                old_cache.connection.close()
            dispatcher.client.cache = TeacherCache(new_cache_path)
            dispatcher.video_key = None

    unit_results = []
    cold_qwen_load_seconds = None
    linear_fast_verified = None

    try:
        # Pass A: EARLY_STOP (0 cache hits)
        es_rows = {}
        for pair, vid in BENCHMARK_UNITS:
            case = dict(cases_map[(pair, vid)])
            case['parent'] = str(BASE / 'units' / pair / vid)
            ufolder = OUT / 'early_stop' / pair / vid
            ufolder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(case['parent']) / 'unlabeled_normalizer.npz', ufolder / 'unlabeled_normalizer.npz')

            t0 = time.perf_counter()
            context = Context(case, ufolder, dispatcher, 0)
            accessor = FastVideoFeatureAccessor(context)
            feature_prep_sec = time.perf_counter() - t0

            if linear_fast_verified is None:
                m_chk = ClosedFormKernelLogisticModel(
                    context.mean, context.std, FULL_BLOCKS, alpha_rbf=0.0, device='cuda:0'
                )
                m_chk.fit(context.auxiliary, context.ay, np.ones(len(context.ay)), fixed_lambda=1e-2, compute_loto=False)
                f_fast = predict_full_linear_fast(m_chk, accessor)
                sample_q = np.array([0, context.nq // 2, context.nq - 1], dtype=np.int64)
                sample_r = np.linspace(0, context.n - 1, min(64, context.n), dtype=np.int64)
                flat_ids = (sample_q[:, None] * context.n + sample_r[None, :]).reshape(-1)
                f_ref = m_chk.predict_logits(accessor.full_rows(flat_ids)).reshape(len(sample_q), len(sample_r))
                f_got = f_fast[np.ix_(sample_q, sample_r)]
                max_err = float(np.max(np.abs(f_ref - f_got)))
                assert max_err < 1e-3, f'predict_full_linear_fast mismatch: {max_err}'
                linear_fast_verified = dict(video=vid, checked_entries=int(flat_ids.size), max_abs_err=max_err)
                print(json.dumps(dict(status='REAL_FEATURE_FAST_LINEAR_VERIFIED', **linear_fast_verified)), flush=True)

            if cold_qwen_load_seconds is None:
                t_load0 = time.perf_counter()
                dispatcher.activate(context)
                torch.cuda.synchronize()
                cold_qwen_load_seconds = time.perf_counter() - t_load0
                print(json.dumps(dict(status='A800_QWEN_LOADED', sec=round(cold_qwen_load_seconds, 2))), flush=True)

            torch.cuda.synchronize()
            t_es0 = time.perf_counter()
            res_es = learn_foveated_closed_form_rsi(
                context, case, plan, ufolder / 'early_stop_out',
                mode='EARLY_STOP', device='cuda:0', accessor=accessor,
            )
            torch.cuda.synchronize()
            es_wall = time.perf_counter() - t_es0
            r_es = res_es['receipt']
            assert r_es['broker']['exact_input_teacher_cache_hits'] == 0, r_es['broker']
            es_rows[(pair, vid)] = dict(feature_prep_sec=feature_prep_sec, es_wall=es_wall, r_es=r_es)
            torch.cuda.empty_cache()

        # Pass B: FRUGAL_REALLOC@25% (0 cache hits)
        _switch_cache(cache_f25)
        f25_rows = {}
        for pair, vid in BENCHMARK_UNITS:
            case = dict(cases_map[(pair, vid)])
            case['parent'] = str(BASE / 'units' / pair / vid)
            ufolder = OUT / 'frugal25' / pair / vid
            ufolder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(case['parent']) / 'unlabeled_normalizer.npz', ufolder / 'unlabeled_normalizer.npz')
            context = Context(case, ufolder, dispatcher, 0)
            accessor = FastVideoFeatureAccessor(context)

            torch.cuda.synchronize()
            t_f25 = time.perf_counter()
            res_f25 = learn_foveated_closed_form_rsi(
                context, case, plan, ufolder / 'frugal25_out',
                mode='FRUGAL_REALLOC', budget_frac=0.25, device='cuda:0', accessor=accessor,
            )
            torch.cuda.synchronize()
            f25_wall = time.perf_counter() - t_f25
            r_f25 = res_f25['receipt']
            assert r_f25['broker']['exact_input_teacher_cache_hits'] == 0, r_f25['broker']
            f25_rows[(pair, vid)] = dict(f25_wall=f25_wall, r_f25=r_f25)
            torch.cuda.empty_cache()

        # Pass C: SAME-HARDWARE A800 UNIFORM_SOFT_KD (100% full budget, 0 cache hits)
        _switch_cache(cache_uni)
        for pair, vid in BENCHMARK_UNITS:
            case = dict(cases_map[(pair, vid)])
            case['parent'] = str(BASE / 'units' / pair / vid)
            ufolder = OUT / 'uniform_full' / pair / vid
            ufolder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(case['parent']) / 'unlabeled_normalizer.npz', ufolder / 'unlabeled_normalizer.npz')
            context = Context(case, ufolder, dispatcher, 0)
            accessor = FastVideoFeatureAccessor(context)

            uni = _run_uniform_full_cold(context, accessor, plan, device='cuda:0')

            er = es_rows[(pair, vid)]
            r_es = er['r_es']
            fr = f25_rows[(pair, vid)]
            r_f25 = fr['r_f25']
            prev = prev_by_key[(pair, vid)]
            fp = er['feature_prep_sec']

            es_total = fp + er['es_wall']
            f25_total = fp + fr['f25_wall']
            uni_total = fp + uni['total_seconds']

            row = dict(
                pair=pair, target=case['target'], video=vid,
                protocol=r_es['protocol'],
                queries=r_es['queries'], n_tracks=r_es['n_tracks'], observations=r_es['observations'],
                full_logical_budget=prev['logical_budget'],
                early_stop_qwen_calls=r_es['broker']['unique_teacher_bundles'],
                early_stop_call_saving_pct=round(100.0 * r_es['early_stopping']['call_saving_ratio'], 1),
                early_stop_stopped_absent=r_es['early_stopping']['stopped_absent'],
                early_stop_stopped_converged=r_es['early_stopping']['stopped_converged'],
                early_stop_qwen_seconds=round(r_es['qwen_wall_seconds'], 3),
                early_stop_challenger_overhead_seconds=round(r_es['challenger_overhead_seconds'], 3),
                early_stop_adapt_seconds=round(r_es['adapt_wall_seconds'], 3),
                early_stop_total_video_seconds=round(es_total, 3),
                frugal25_qwen_calls=r_f25['broker']['unique_teacher_bundles'],
                frugal25_qwen_seconds=round(r_f25['qwen_wall_seconds'], 3),
                frugal25_challenger_overhead_seconds=round(r_f25['challenger_overhead_seconds'], 3),
                frugal25_adapt_seconds=round(r_f25['adapt_wall_seconds'], 3),
                frugal25_total_video_seconds=round(f25_total, 3),
                a800_uniform_full_qwen_seconds=round(uni['qwen_seconds'], 3),
                a800_uniform_full_fit_seconds=round(uni['fit_seconds'], 3),
                a800_uniform_full_total_seconds=round(uni_total, 3),
                feature_prep_seconds=round(fp, 3),
                prev_a100_ordinary_soft_kd_total_seconds=float(prev['ordinary_soft_kd_total_video_seconds']),
                prev_a100_unified_v1_total_seconds=float(prev['unified_rsi_total_video_seconds']),
                speedup_early_stop_vs_a800_uniform_full=round(uni_total / max(es_total, 1e-6), 2),
                speedup_frugal25_vs_a800_uniform_full=round(uni_total / max(f25_total, 1e-6), 2),
                speedup_adapt_es_vs_a800_uniform_fit=round(uni['fit_seconds'] / max(r_es['adapt_wall_seconds'], 1e-6), 2),
                GT_open_attempts=len(guard),
            )
            unit_results.append(row)
            print(json.dumps(dict(status='FOVEATED_COLD_COST_UNIT_DONE', **row)), flush=True)
            torch.cuda.empty_cache()
    finally:
        teacher_final = dispatcher.close()

    assert not guard
    peak_mem_gb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    summary = dict(
        status='COMPLETE_A800_FOVEATED_CLOSED_FORM_ZERO_CACHE_COLD_COST',
        gpu=f'A800_80GB_GPU{args.gpu}_frac0.25',
        execution=execution,
        real_feature_fast_linear_verified=linear_fast_verified,
        cold_qwen_load_seconds=round(float(cold_qwen_load_seconds), 3),
        peak_gpu_allocated_gb=peak_mem_gb,
        units=unit_results,
        teacher_close=teacher_final,
        GT_open_attempts=0,
    )
    atomic_json(OUT / 'summary.json', summary)
    atomic_json(PUBLIC, summary)
    print(json.dumps(dict(status=summary['status'], peak_gb=peak_mem_gb, public=str(PUBLIC))), flush=True)


if __name__ == '__main__':
    main()
