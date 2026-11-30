"""A800 Same-Hardware Zero-Cache Cold-Start Wall-Clock Cost Benchmark for Unified FACE-v6.

Measures on the SAME A800 GPU with 0 cache hits per mode (brand-new empty SQLite per method),
identical batch_size=4 frozen Qwen3-VL-2B-Instruct (SHA256 verified), and 0 GT across 3 domains:
  - C1 / dancetrack0004     (Dance, CHECKLIST)
  - C2 / 0005               (KITTI-V2, PRESUPPOSED)
  - C3 / v_00HRwkvvjtQ_c001 (SportsMOT, PRESUPPOSED)
Compares FACE-v6 EARLY_STOP / FRUGAL25 / FRUGAL15 against BOTH full-budget FACE-v6-view
UNIFORM_SOFT_KD_V6 and full-budget single-view UNIFORM_SOFT_KD, plus strict equal-wall-clock UNIFORM_V6.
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
from scripts.a800_foveated_cold_cost_v3_benchmark import BENCHMARK_UNITS, _run_uniform_cold_budget
from scripts.a800_foveated_route1_v4_primary import default_plan

BASE = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/fullscope_visual_six_20261126'
OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_cold_cost_v6_a800_20261130'
V4_COST = ROOT / 'docs/a100_six_direction_20261122/foveated_cold_start_cost_v4_a800_20261130.json'
PUBLIC = ROOT / 'docs/a100_six_direction_20261122/foveated_cold_start_cost_v6_a800_20261130.json'


def face_v6_plan():
    hp = default_plan()
    hp['sharp_presup'] = 0.50
    hp['use_v6_spectral_kernel'] = True
    return hp


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=str, default='7')
    p.add_argument('--mem-frac', type=float, default=0.22)
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    execution = configure_before_cuda()
    import torch
    from flex_uda.a100.mechanism import generation_guard
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.fullscope_visual_runtime import Context
    from flex_uda.active.foveated_closed_form_runtime import learn_foveated_closed_form_rsi
    from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealDispatcher
    from flex_uda.teacher.teacher_cache import TeacherCache

    guard = generation_guard()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(float(args.mem_frac), 0)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    parent = json.loads((BASE / 'registration.json').read_text())
    cases_map = {(c['pair'], c['evaluated_video']): dict(c) for c in parent['cases']}
    v4_by_key = {(u['pair'], u['video']): u for u in json.loads(V4_COST.read_text())['units']}

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    plan = face_v6_plan()
    cache_es = OUT / 'empty_cache_early_stop.sqlite'
    cache_f25 = OUT / 'empty_cache_frugal25.sqlite'
    cache_f15 = OUT / 'empty_cache_frugal15.sqlite'
    cache_uni = OUT / 'empty_cache_uniform_v6_full.sqlite'
    cache_eqt = OUT / 'empty_cache_uniform_v6_eqt.sqlite'
    dispatcher = PeripheralFovealDispatcher(ROOT, cache_es, pf_mode='FACE_V6', periph_max_side=704)

    def _switch_cache(new_cache_path):
        dispatcher.cache_path = new_cache_path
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
    try:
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
            fp = time.perf_counter() - t0
            if cold_qwen_load_seconds is None:
                tl = time.perf_counter()
                dispatcher.activate(context)
                torch.cuda.synchronize()
                cold_qwen_load_seconds = time.perf_counter() - tl
                print(json.dumps(dict(status='A800_FACE_V6_QWEN_LOADED', sec=round(cold_qwen_load_seconds, 2))), flush=True)
            torch.cuda.synchronize()
            te = time.perf_counter()
            res_es = learn_foveated_closed_form_rsi(context, case, plan, ufolder / 'es_out', mode='EARLY_STOP', device='cuda:0', accessor=accessor)
            torch.cuda.synchronize()
            es_wall = time.perf_counter() - te
            assert res_es['receipt']['broker']['exact_input_teacher_cache_hits'] == 0
            es_rows[(pair, vid)] = dict(fp=fp, es_wall=es_wall, r_es=res_es['receipt'])
            torch.cuda.empty_cache()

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
            tf = time.perf_counter()
            res_f25 = learn_foveated_closed_form_rsi(context, case, plan, ufolder / 'f25_out', mode='FRUGAL_REALLOC', budget_frac=0.25, device='cuda:0', accessor=accessor)
            torch.cuda.synchronize()
            f25_wall = time.perf_counter() - tf
            assert res_f25['receipt']['broker']['exact_input_teacher_cache_hits'] == 0
            f25_rows[(pair, vid)] = dict(f25_wall=f25_wall, r_f25=res_f25['receipt'])
            torch.cuda.empty_cache()

        _switch_cache(cache_f15)
        f15_rows = {}
        for pair, vid in BENCHMARK_UNITS:
            case = dict(cases_map[(pair, vid)])
            case['parent'] = str(BASE / 'units' / pair / vid)
            ufolder = OUT / 'frugal15' / pair / vid
            ufolder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(case['parent']) / 'unlabeled_normalizer.npz', ufolder / 'unlabeled_normalizer.npz')
            context = Context(case, ufolder, dispatcher, 0)
            accessor = FastVideoFeatureAccessor(context)
            torch.cuda.synchronize()
            tf = time.perf_counter()
            res_f15 = learn_foveated_closed_form_rsi(context, case, plan, ufolder / 'f15_out', mode='FRUGAL_REALLOC', budget_frac=0.15, device='cuda:0', accessor=accessor)
            torch.cuda.synchronize()
            f15_wall = time.perf_counter() - tf
            assert res_f15['receipt']['broker']['exact_input_teacher_cache_hits'] == 0
            f15_rows[(pair, vid)] = dict(f15_wall=f15_wall, r_f15=res_f15['receipt'])
            torch.cuda.empty_cache()

        _switch_cache(cache_uni)
        uni_full_rows = {}
        for pair, vid in BENCHMARK_UNITS:
            case = dict(cases_map[(pair, vid)])
            case['parent'] = str(BASE / 'units' / pair / vid)
            ufolder = OUT / 'uniform_v6_full' / pair / vid
            ufolder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(case['parent']) / 'unlabeled_normalizer.npz', ufolder / 'unlabeled_normalizer.npz')
            context = Context(case, ufolder, dispatcher, 0)
            accessor = FastVideoFeatureAccessor(context)
            uni_full_rows[(pair, vid)] = _run_uniform_cold_budget(context, accessor, plan, target_budget=None, policy='uniform_v6_cold_full', device='cuda:0')
            torch.cuda.empty_cache()

        _switch_cache(cache_eqt)
        for pair, vid in BENCHMARK_UNITS:
            case = dict(cases_map[(pair, vid)])
            case['parent'] = str(BASE / 'units' / pair / vid)
            ufolder = OUT / 'uniform_v6_eqt' / pair / vid
            ufolder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(case['parent']) / 'unlabeled_normalizer.npz', ufolder / 'unlabeled_normalizer.npz')
            context = Context(case, ufolder, dispatcher, 0)
            accessor = FastVideoFeatureAccessor(context)

            er, fr25, fr15 = es_rows[(pair, vid)], f25_rows[(pair, vid)], f15_rows[(pair, vid)]
            r_es, r_f25, r_f15 = er['r_es'], fr25['r_f25'], fr15['r_f15']
            uni = uni_full_rows[(pair, vid)]
            v4_u = v4_by_key[(pair, vid)]
            fp = er['fp']
            es_total, f25_total, f15_total, uni_v6_total = fp + er['es_wall'], fp + fr25['f25_wall'], fp + fr15['f15_wall'], fp + uni['total_seconds']
            uni_sv_total = float(v4_u['a800_uniform_full_total_seconds'])

            sec_per_call = uni['qwen_seconds'] / max(uni['qwen_calls'], 1)
            est_mlp_fit = min(uni['fit_seconds'], 4.0)
            rem_q = max(f25_total - fp - est_mlp_fit, sec_per_call)
            b_eqt = int(max(1, min(uni['qwen_calls'], round(rem_q / max(sec_per_call, 1e-4)))))
            uni_eqt = _run_uniform_cold_budget(context, accessor, plan, target_budget=b_eqt, policy='uniform_v6_cold_eqt', device='cuda:0')
            uni_eqt_total = fp + uni_eqt['total_seconds']

            row = dict(
                pair=pair, target=case['target'], video=vid, protocol=r_es['protocol'],
                queries=r_es['queries'], n_tracks=r_es['n_tracks'], observations=r_es['observations'],
                full_logical_budget=v4_u['full_logical_budget'],
                early_stop_qwen_calls=r_es['broker']['unique_teacher_bundles'],
                early_stop_call_saving_pct=round(100.0 * r_es['early_stopping']['call_saving_ratio'], 1),
                early_stop_adapt_seconds=round(r_es['adapt_wall_seconds'], 3),
                early_stop_total_video_seconds=round(es_total, 3),
                frugal25_qwen_calls=r_f25['broker']['unique_teacher_bundles'],
                frugal25_adapt_seconds=round(r_f25['adapt_wall_seconds'], 3),
                frugal25_total_video_seconds=round(f25_total, 3),
                frugal15_qwen_calls=r_f15['broker']['unique_teacher_bundles'],
                frugal15_adapt_seconds=round(r_f15['adapt_wall_seconds'], 3),
                frugal15_total_video_seconds=round(f15_total, 3),
                a800_uniform_v6_full_fit_seconds=round(uni['fit_seconds'], 3),
                a800_uniform_v6_full_total_seconds=round(uni_v6_total, 3),
                a800_uniform_single_full_total_seconds=round(uni_sv_total, 3),
                equal_time_uniform_v6_calls=uni_eqt['qwen_calls'],
                equal_time_uniform_v6_total_seconds=round(uni_eqt_total, 3),
                speedup_early_stop_vs_uni_v6_full=round(uni_v6_total / max(es_total, 1e-6), 2),
                speedup_frugal25_vs_uni_v6_full=round(uni_v6_total / max(f25_total, 1e-6), 2),
                speedup_frugal15_vs_uni_v6_full=round(uni_v6_total / max(f15_total, 1e-6), 2),
                speedup_early_stop_vs_uni_single_full=round(uni_sv_total / max(es_total, 1e-6), 2),
                speedup_frugal25_vs_uni_single_full=round(uni_sv_total / max(f25_total, 1e-6), 2),
                speedup_frugal15_vs_uni_single_full=round(uni_sv_total / max(f15_total, 1e-6), 2),
                speedup_adapt_f25_vs_uni_fit=round(uni['fit_seconds'] / max(r_f25['adapt_wall_seconds'], 1e-6), 2),
                GT_open_attempts=len(guard),
            )
            unit_results.append(row)
            print(json.dumps(dict(status='FACE_V6_COLD_COST_UNIT_DONE', **row)), flush=True)
            torch.cuda.empty_cache()
    finally:
        teacher_final = dispatcher.close()

    assert not guard
    peak_mem_gb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    summary = dict(
        status='COMPLETE_A800_FACE_V6_ZERO_CACHE_COLD_COST',
        gpu=f'A800_80GB_GPU{args.gpu}_frac{args.mem_frac}',
        pf_mode='FACE_V6',
        execution=execution,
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
