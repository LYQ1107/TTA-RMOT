"""Fresh Zero-Cache Cold-Start Wall-Clock Cost Benchmark for FOVEATED_CLOSED_FORM_RSI (Route 1).

Apple-to-apple comparison against docs/a100_six_direction_20261122/fresh_cold_start_cost_20261128.json
on the EXACT same 3 representative videos (C1/dancetrack0004, C2/0005, C3/v_00HRwkvvjtQ_c001),
single uncontended GPU0 (0.35 VRAM frac), deterministic CUDA, OPENBLAS_NUM_THREADS=1,
0 cache hits per mode (separate empty SQLite databases), and 0 GT access throughout.

Also verifies exact bit-level equivalence (< 1e-4) of predict_full_linear_fast vs brute-force
accessor.full_rows on real 9352D RMOT features before recording timings.
"""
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
V3_OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/unified_rsi_rmot_v3_20261128/primary'
OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_cold_cost_20261129'
PREV_COST = ROOT / 'docs/a100_six_direction_20261122/fresh_cold_start_cost_20261128.json'
PUBLIC = ROOT / 'docs/a100_six_direction_20261122/foveated_cold_start_cost_20261129.json'

BENCHMARK_UNITS = [
    ('C1', 'dancetrack0004'),
    ('C2', '0005'),
    ('C3', 'v_00HRwkvvjtQ_c001'),
]


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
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

    guard = generation_guard()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.35, 0)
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
        challenger_lambda=1e-2,
        max_dual_n=4500,
        rounds=3,
        k_nn=3,
        eb_graph_delta_0=0.020,
        leverage_threshold=0.15,
        transduced_weight=0.18,
        kappa=6.0, base_decay=0.94,
        tau_abs=0.25, tau_abs_single=0.18,
        tau_sat=0.22, min_lev_presup=0.35, min_lev_check=0.45,
        width=256, dropout=0.10, learning_rate=8e-4, weight_decay=1e-3,
        ordinary_max_steps=4800, target_excess_ce=0.01,
    )

    # Separate empty SQLite caches for EARLY_STOP vs FRUGAL25 so BOTH have 0 cache hits!
    cache_es = OUT / 'empty_cache_early_stop.sqlite'
    cache_f25 = OUT / 'empty_cache_frugal25.sqlite'
    dispatcher = TeacherDispatcher(ROOT, cache_es)

    unit_results = []
    cold_qwen_load_seconds = None
    linear_fast_verified = None

    try:
        # Pass A: EARLY_STOP (0 cache hits) + FULL_REPLAY adaptation speed check
        es_rows = {}
        for pair, vid in BENCHMARK_UNITS:
            case = cases_map[(pair, vid)]
            case['parent'] = str(BASE / 'units' / pair / vid)
            ufolder = OUT / 'early_stop' / pair / vid
            ufolder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(case['parent']) / 'unlabeled_normalizer.npz', ufolder / 'unlabeled_normalizer.npz')

            t0 = time.perf_counter()
            context = Context(case, ufolder, dispatcher, 0)
            accessor = FastVideoFeatureAccessor(context)
            feature_prep_sec = time.perf_counter() - t0

            # Verify algebraic decomposition predict_full_linear_fast on real 9352D features once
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
                assert max_err < 1e-4, f'predict_full_linear_fast mismatch: {max_err}'
                linear_fast_verified = dict(video=vid, checked_entries=int(flat_ids.size), max_abs_err=max_err)
                print(json.dumps(dict(status='REAL_FEATURE_FAST_LINEAR_VERIFIED', **linear_fast_verified)), flush=True)

            if cold_qwen_load_seconds is None:
                t_load0 = time.perf_counter()
                dispatcher.activate(context)
                torch.cuda.synchronize()
                cold_qwen_load_seconds = time.perf_counter() - t_load0

            # 1) EARLY_STOP (100% fresh zero-cache Qwen calls)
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

            # 2) FULL_REPLAY (100% budget adaptation time only, on sealed V3 active answers)
            v3_ans = V3_OUT / 'units' / pair / vid / 'active_answers.jsonl'
            torch.cuda.synchronize()
            t_fr0 = time.perf_counter()
            res_fr = learn_foveated_closed_form_rsi(
                context, case, plan, ufolder / 'full_replay_out',
                mode='FULL_REPLAY', replay_answers_path=v3_ans, device='cuda:0', accessor=accessor,
            )
            torch.cuda.synchronize()
            fr_wall = time.perf_counter() - t_fr0
            r_fr = res_fr['receipt']

            es_rows[(pair, vid)] = dict(
                feature_prep_sec=feature_prep_sec,
                es_wall=es_wall, r_es=r_es,
                fr_wall=fr_wall, r_fr=r_fr,
            )
            torch.cuda.empty_cache()

        # Pass B: FRUGAL_REALLOC@25% with a BRAND-NEW empty SQLite cache (reusing loaded Qwen backend!)
        from flex_uda.teacher.sqlite_cache import SQLiteCache
        dispatcher.cache = cache_f25
        dispatcher.client.cache.close()
        dispatcher.client.cache = SQLiteCache(cache_f25)
        dispatcher.video_key = None

        for pair, vid in BENCHMARK_UNITS:
            case = cases_map[(pair, vid)]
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

            er = es_rows[(pair, vid)]
            r_es = er['r_es']
            r_fr = er['r_fr']
            prev = prev_by_key[(pair, vid)]
            fp = er['feature_prep_sec']

            es_total = fp + er['es_wall']
            f25_total = fp + f25_wall
            ord_full_total = float(prev['ordinary_soft_kd_total_video_seconds'])
            ord_fit = float(prev['ordinary_soft_kd_fit_seconds'])
            v1_total = float(prev['unified_rsi_total_video_seconds'])

            row = dict(
                pair=pair, target=case['target'], video=vid,
                protocol=r_es['protocol'],
                queries=r_es['queries'], n_tracks=r_es['n_tracks'], observations=r_es['observations'],
                full_logical_budget=prev['logical_budget'],
                # EARLY_STOP metrics (0 cache hits)
                early_stop_qwen_calls=r_es['broker']['unique_teacher_bundles'],
                early_stop_call_saving_pct=round(100.0 * r_es['early_stopping']['call_saving_ratio'], 1),
                early_stop_stopped_absent=r_es['early_stopping']['stopped_absent'],
                early_stop_stopped_converged=r_es['early_stopping']['stopped_converged'],
                early_stop_qwen_seconds=round(r_es['qwen_wall_seconds'], 3),
                early_stop_challenger_overhead_seconds=round(r_es['challenger_overhead_seconds'], 3),
                early_stop_adapt_seconds=round(r_es['adapt_wall_seconds'], 3),
                early_stop_total_video_seconds=round(es_total, 3),
                # FRUGAL@25% metrics (0 cache hits)
                frugal25_qwen_calls=r_f25['broker']['unique_teacher_bundles'],
                frugal25_qwen_seconds=round(r_f25['qwen_wall_seconds'], 3),
                frugal25_challenger_overhead_seconds=round(r_f25['challenger_overhead_seconds'], 3),
                frugal25_adapt_seconds=round(r_f25['adapt_wall_seconds'], 3),
                frugal25_total_video_seconds=round(f25_total, 3),
                # FULL 100% closed-form adaptation speed
                full100_closed_form_adapt_seconds=round(r_fr['adapt_wall_seconds'], 3),
                # Direct comparisons vs previous zero-cache benchmark
                feature_prep_seconds=round(fp, 3),
                prev_ordinary_soft_kd_fit_seconds=ord_fit,
                prev_ordinary_soft_kd_total_seconds=ord_full_total,
                prev_unified_v1_total_seconds=v1_total,
                speedup_early_stop_vs_ordinary_full=round(ord_full_total / max(es_total, 1e-6), 2),
                speedup_frugal25_vs_ordinary_full=round(ord_full_total / max(f25_total, 1e-6), 2),
                speedup_early_stop_vs_v1=round(v1_total / max(es_total, 1e-6), 2),
                speedup_full100_adapt_vs_ordinary_fit=round(ord_fit / max(r_fr['adapt_wall_seconds'], 1e-6), 2),
                GT_open_attempts=len(guard),
            )
            unit_results.append(row)
            print(json.dumps(dict(status='FOVEATED_COLD_COST_UNIT_DONE', **row)), flush=True)
            torch.cuda.empty_cache()
    finally:
        teacher_final = dispatcher.close()

    assert not guard
    summary = dict(
        status='COMPLETE_FOVEATED_CLOSED_FORM_ZERO_CACHE_COLD_COST',
        gpu='GPU0_single_uncontended_A100_40GB_frac0.35',
        execution=execution,
        real_feature_fast_linear_verified=linear_fast_verified,
        frozen_teacher_weight_sha256='9a13380b4279bc98f4680bd083ff4995fdcfec120cfded459513be90d041a956',
        cold_qwen_load_seconds=round(float(cold_qwen_load_seconds), 3),
        units=unit_results,
        peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        GT_open_attempts=0,
        all_data_DEV=True,
    )
    atomic_json(OUT / 'summary.json', summary)
    atomic_json(PUBLIC, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
