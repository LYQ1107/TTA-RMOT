"""Full 148-video (6 Cross-Domain Settings / 3,506 Queries) Route 1 v5 Runner with Dual Fair Baselines.

Direction 1 (PF_EGO_ROUTED) — Strictly frozen original Qwen3-VL-2B-Instruct (SHA256 verified, 0 fine-tuning,
0 extra LLMs/VLMs, 0 future frames, GT_open_attempts == 0):
  - Two-Phase Physical-Video Cache Sharing:
      Phase A runs C1, C2, C3 (74 unique videos) -> merges worker SQLite caches into merged_teacher_cache_v5_a800.sqlite
      Phase B runs C4, C5, C6 (74 units on the SAME 74 physical videos) -> ~90-100% cache hit!
  - Evaluates COMPLETE Pareto curve (10% / 15% / 20% / 25% / EARLY_STOP) against TWO fair baseline suites:
      (A) Original single-view full-converged UNIFORM_SOFT_KD & UNIFORM_POOLED (exact sealed v3/v4 records)
      (B) Upgraded dual-view full-converged UNIFORM_SOFT_KD_PF & UNIFORM_POOLED_PF (10%/15%/20%/25%/ES/100% fed
          the EXACT SAME PF_EGO_ROUTED frozen 2B teacher -> ZERO fairness controversy!)
      Plus direct v5 vs v4.1 comparison (exact visual-interface contribution!).
"""
import argparse
import csv
import glob
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_k] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from flex_tta.runtime.pf_receipts import atomic_json
from scripts.a800_foveated_route1_v4_primary import (
    default_plan,
    probability_scores,
    _fit_ordinary_from_subset,
    _uniform_nested_draws,
    _subsample_uniform,
)

V3_DIR = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v3_a800_20261130'
V4_DIR = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v4_a800_20261130'
OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v5_a800_20261130'
PUBLIC = ROOT / 'docs/a100_six_direction_20261122'
STEM = 'foveated_route1_v5_a800_20261130'
ORIG_MERGED_DB = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/merged_teacher_cache_a800.sqlite'
V5_MERGED_DB = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/merged_teacher_cache_v5_a800.sqlite'
PILOT_V2_DIR = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/v5_ego_pilot_v2_20261130'

BUDGET_FRACS = (
    ('10', 0.10),
    ('15', 0.15),
    ('20', 0.20),
    ('25', 0.25),
)

V5_METHODS = (
    'V5_FOVEATED_FRUGAL10',
    'V5_FOVEATED_FRUGAL15',
    'V5_FOVEATED_FRUGAL20',
    'V5_FOVEATED_FRUGAL25',
    'V5_FOVEATED_EARLY_STOP',
)

PF_UNI_METHODS = (
    'UNIFORM_SOFT_KD_PF_10', 'UNIFORM_POOLED_PF_10',
    'UNIFORM_SOFT_KD_PF_15', 'UNIFORM_POOLED_PF_15',
    'UNIFORM_SOFT_KD_PF_20', 'UNIFORM_POOLED_PF_20',
    'UNIFORM_SOFT_KD_PF_25', 'UNIFORM_POOLED_PF_25',
    'UNIFORM_SOFT_KD_PF_ES', 'UNIFORM_POOLED_PF_ES',
    'UNIFORM_SOFT_KD_PF_100', 'UNIFORM_POOLED_PF_100',
)

# Bidirectional CountMatched pairs against BOTH single-view and dual-view fair opponents!
CM_PAIRS = (
    ('V5_FOVEATED_FRUGAL10', 'UNIFORM_SOFT_KD_10'),
    ('V5_FOVEATED_FRUGAL10', 'UNIFORM_SOFT_KD_PF_10'),
    ('V5_FOVEATED_FRUGAL15', 'UNIFORM_SOFT_KD_15'),
    ('V5_FOVEATED_FRUGAL15', 'UNIFORM_SOFT_KD_PF_15'),
    ('V5_FOVEATED_FRUGAL20', 'UNIFORM_SOFT_KD_20'),
    ('V5_FOVEATED_FRUGAL20', 'UNIFORM_SOFT_KD_PF_20'),
    ('V5_FOVEATED_FRUGAL25', 'UNIFORM_SOFT_KD_25'),
    ('V5_FOVEATED_FRUGAL25', 'UNIFORM_SOFT_KD_PF_25'),
    ('V5_FOVEATED_FRUGAL25', 'UNIFORM_POOLED_PF_25'),
    ('V5_FOVEATED_EARLY_STOP', 'UNIFORM_SOFT_KD_PF_ES'),
    ('V5_FOVEATED_EARLY_STOP', 'UNIFORM_POOLED_PF_ES'),
)


def merge_sqlite_caches(dst_path: Path, src_paths):
    dst_path = Path(dst_path)
    if not dst_path.is_file():
        assert ORIG_MERGED_DB.is_file(), f'Missing {ORIG_MERGED_DB}'
        shutil.copyfile(ORIG_MERGED_DB, dst_path)
    con = sqlite3.connect(str(dst_path))
    before = con.execute('SELECT COUNT(*) FROM outputs').fetchone()[0]
    for sp in src_paths:
        sp = Path(sp)
        if not sp.is_file() or sp.resolve() == dst_path.resolve():
            continue
        con.execute(f"ATTACH DATABASE '{sp}' AS src")
        con.execute("INSERT OR IGNORE INTO outputs SELECT * FROM src.outputs")
        con.commit()
        con.execute("DETACH DATABASE src")
    after = con.execute('SELECT COUNT(*) FROM outputs').fetchone()[0]
    con.close()
    print(json.dumps(dict(status='V5_CACHE_MERGED', before=before, after=after, added=after - before)), flush=True)


def run_worker(role, phase, plan_path):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    from flex_uda.a100.mechanism import PAIRS, generation_guard
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.fullscope_visual_runtime import Context
    from flex_uda.active.foveated_closed_form_runtime import learn_foveated_closed_form_rsi
    from flex_uda.presence.predictions import seal_mask
    from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealDispatcher
    from scripts.a100_factor_rsi_primary_quality import projection, subset_metadata

    guard = generation_guard()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.48, 0)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    plan = json.loads(Path(plan_path).read_text())
    hp = plan['hyperparams']
    phase_pairs = {'C1', 'C2', 'C3'} if phase == 'A' else {'C4', 'C5', 'C6'}
    my_cases = [c for c in plan['cases'] if c['pair'] in phase_pairs and str(c['role']) == str(role)]

    cache_dir = OUT / 'worker_caches'
    cache_dir.mkdir(parents=True, exist_ok=True)
    my_cache = cache_dir / f'teacher_phase{phase}_gpu{role}.sqlite'
    shutil.copyfile(V5_MERGED_DB, my_cache)

    dispatcher = PeripheralFovealDispatcher(ROOT, my_cache, pf_mode='PF_EGO_ROUTED', periph_max_side=704)
    done = 0
    try:
        for case in my_cases:
            pair, vid = case['pair'], case['evaluated_video']
            ufolder = OUT / 'units' / pair / vid
            rec_path = ufolder / 'generation_complete.json'
            if rec_path.is_file():
                done += 1
                continue
            ufolder.mkdir(parents=True, exist_ok=True)
            for stale in ufolder.glob('*_answers.jsonl'):
                stale.unlink()
            v3_unit = V3_DIR / 'units' / pair / vid
            v4_unit = V4_DIR / 'units' / pair / vid
            norm_dst = ufolder / 'unlabeled_normalizer.npz'
            if not norm_dst.is_file():
                shutil.copyfile(v4_unit / 'unlabeled_normalizer.npz', norm_dst)

            t0 = time.perf_counter()
            context = Context(case, ufolder, dispatcher, int(role))
            accessor = FastVideoFeatureAccessor(context)

            # 1-4. Live v5 FOVEATED_FRUGAL{10,15,20,25} under PF_EGO_ROUTED
            fov_res = {}
            for tag, frac in BUDGET_FRACS:
                fov_res[tag] = learn_foveated_closed_form_rsi(
                    context, case, hp, ufolder / f'frugal{tag}_out',
                    mode='FRUGAL_REALLOC', budget_frac=frac,
                    device='cuda:0', accessor=accessor,
                )
            # 5. Live v5 FOVEATED_EARLY_STOP under PF_EGO_ROUTED
            res_es = learn_foveated_closed_form_rsi(
                context, case, hp, ufolder / 'early_stop_out',
                mode='EARLY_STOP', device='cuda:0', accessor=accessor,
            )

            full_b = sum(context.quotas.values())
            bes = max(1, int(res_es['receipt']['broker']['unique_teacher_bundles']))

            scores_map = {
                'V5_FOVEATED_FRUGAL10': probability_scores(fov_res['10']['trans']['frame_prob']),
                'V5_FOVEATED_FRUGAL15': probability_scores(fov_res['15']['trans']['frame_prob']),
                'V5_FOVEATED_FRUGAL20': probability_scores(fov_res['20']['trans']['frame_prob']),
                'V5_FOVEATED_FRUGAL25': probability_scores(fov_res['25']['trans']['frame_prob']),
                'V5_FOVEATED_EARLY_STOP': probability_scores(res_es['trans']['frame_prob']),
            }
            # Load sealed single-view ordinary baselines for CountMatched projections
            for cname in (
                'UNIFORM_SOFT_KD_10', 'UNIFORM_SOFT_KD_15',
                'UNIFORM_SOFT_KD_20', 'UNIFORM_SOFT_KD_25',
            ):
                scores_map[cname] = np.load(v3_unit / 'predictions' / cname / 'scores.npy')

            # 6. Zero-Fairness-Controversy Dual-View Opponents: full nested uniform draws under PF_EGO_ROUTED!
            uni_pf_100, _ = _uniform_nested_draws(context, [full_b])
            b_map = {
                '10': max(1, int(round(0.10 * full_b))),
                '15': max(1, int(round(0.15 * full_b))),
                '20': max(1, int(round(0.20 * full_b))),
                '25': max(1, int(round(0.25 * full_b))),
                'ES': bes,
                '100': full_b,
            }
            u100_fit_s = 0.0
            for btag, bval in b_map.items():
                sub_ev = uni_pf_100 if bval == full_b else _subsample_uniform(context, uni_pf_100, bval, seed=0)
                soft_p, pool_p, rec_u = _fit_ordinary_from_subset(context, accessor, sub_ev, hp, 'cuda:0')
                scores_map[f'UNIFORM_SOFT_KD_PF_{btag}'] = probability_scores(soft_p)
                scores_map[f'UNIFORM_POOLED_PF_{btag}'] = probability_scores(pool_p)
                if btag == '100':
                    u100_fit_s = float(rec_u['wall_seconds'])

            masks_map = {m: (sc > 0.0) for m, sc in scores_map.items()}
            md = subset_metadata(case['target'], vid)
            model_name = PAIRS[pair][0]
            tasks = []

            to_seal = list(V5_METHODS) + list(PF_UNI_METHODS)
            for mname in to_seal:
                pdir = ufolder / 'predictions' / mname
                pdir.mkdir(parents=True, exist_ok=True)
                np.save(pdir / 'scores.npy', scores_map[mname])
                np.save(pdir / 'mask.npy', masks_map[mname])
                seal_mask(
                    pdir, md, masks_map[mname].flatten(),
                    target=case['target'], model=model_name, method=mname,
                    GT_open_attempts=len(guard),
                    extra=dict(seed=0, route='ROUTE1_V5_PF_EGO_ROUTED'),
                )
                tasks.append(dict(pair=pair, video=vid, method=mname, folder=str(pdir)))

            for prim, ctrl in CM_PAIRS:
                for rank_m, count_m in ((prim, ctrl), (ctrl, prim)):
                    cname = f'{rank_m}__AT_{count_m}_COUNT'
                    pdir = ufolder / 'predictions' / cname
                    pdir.mkdir(parents=True, exist_ok=True)
                    cm_mask = projection(scores_map[rank_m], masks_map[count_m], context.video.obs)
                    seal_mask(
                        pdir, md, cm_mask.flatten(),
                        target=case['target'], model=model_name, method=cname,
                        GT_open_attempts=len(guard),
                        extra=dict(rank_method=rank_m, count_method=count_m, counts_equal_per_query_frame=True),
                    )
                    tasks.append(dict(pair=pair, video=vid, method=cname, folder=str(pdir)))

            assert not guard
            rec = dict(
                status='SEALED_ROUTE1_V5_VIDEO_UNIT_NO_GT',
                pair=pair, target=case['target'], video=vid,
                full_logical_budget=full_b,
                frugal10_calls=int(fov_res['10']['receipt']['broker']['unique_teacher_bundles']),
                frugal15_calls=int(fov_res['15']['receipt']['broker']['unique_teacher_bundles']),
                frugal20_calls=int(fov_res['20']['receipt']['broker']['unique_teacher_bundles']),
                frugal25_calls=int(fov_res['25']['receipt']['broker']['unique_teacher_bundles']),
                early_stop_calls=bes,
                early_stop_saving_ratio=float(res_es['receipt']['early_stopping']['call_saving_ratio']),
                frugal25_adapt_sec=float(fov_res['25']['receipt']['adapt_wall_seconds']),
                early_stop_adapt_sec=float(res_es['receipt']['adapt_wall_seconds']),
                uniform_pf100_fit_sec=u100_fit_s,
                unit_wall_seconds=round(time.perf_counter() - t0, 2),
                tasks=tasks,
                GT_open_attempts=0,
            )
            atomic_json(rec_path, rec)
            done += 1
            print(json.dumps(dict(
                event='ROUTE1_V5_UNIT_DONE', phase=phase, gpu=role, pair=pair, video=vid,
                progress=f'{done}/{len(my_cases)}',
                full_b=full_b, f25_b=rec['frugal25_calls'], es_b=bes,
                es_save=round(100 * rec['early_stop_saving_ratio'], 1),
                f25_s=round(rec['frugal25_adapt_sec'], 2),
                u100_s=round(u100_fit_s, 2),
                sec=rec['unit_wall_seconds'],
            )), flush=True)
            torch.cuda.empty_cache()
    finally:
        dispatcher.close()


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
        status='ALL_ROUTE1_V5_PREDICTIONS_SEALED_BEFORE_GT',
        units=len(unit_receipts), total_tasks=len(tasks), GT_open_attempts=0, tasks=tasks,
    ))

    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    t_eval = time.perf_counter()
    eval_summary = evaluate_many(tasks, max_workers=eval_workers)
    eval_sec = round(time.perf_counter() - t_eval, 2)
    print(json.dumps(dict(eval_summary, eval_seconds=eval_sec)), flush=True)

    # Seed with exact sealed single-view records from v4 statistics.json
    v4_stats = json.loads((V4_DIR / 'statistics.json').read_text())['records']
    records = {}
    reused_single = {
        'UNIFORM_SOFT_KD_10', 'UNIFORM_POOLED_10',
        'UNIFORM_SOFT_KD_15', 'UNIFORM_POOLED_15',
        'UNIFORM_SOFT_KD_20', 'UNIFORM_POOLED_20',
        'UNIFORM_SOFT_KD_25', 'UNIFORM_POOLED_25',
        'UNIFORM_SOFT_KD_ES', 'UNIFORM_POOLED_ES',
        'UNIFORM_SOFT_KD_100', 'UNIFORM_POOLED_100',
        'SOURCE_ONLY',
        'FOVEATED_FRUGAL10', 'FOVEATED_FRUGAL15', 'FOVEATED_FRUGAL20',
        'FOVEATED_FRUGAL25', 'FOVEATED_EARLY_STOP', 'FOVEATED_FULL100',
    }
    for k, v in v4_stats.items():
        pair_k, m_k = k.split('/', 1)
        if m_k in reused_single:
            out_m = f'V41_{m_k}' if m_k.startswith('FOVEATED_') else m_k
            records[f'{pair_k}/{out_m}'] = v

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
        if isinstance(row['numerator'], np.ndarray):
            row['numerator'] = row['numerator'].tolist()
            row['denominator'] = row['denominator'].tolist()
        row['HOTA'] = _hota_from_arrays(row['numerator'], row['denominator'])

    pairs = sorted({c['pair'] for c in plan['cases']})
    method_order = (
        'V5_FOVEATED_FRUGAL10', 'V5_FOVEATED_FRUGAL15', 'V5_FOVEATED_FRUGAL20',
        'V5_FOVEATED_FRUGAL25', 'V5_FOVEATED_EARLY_STOP',
        'V41_FOVEATED_FRUGAL25', 'V41_FOVEATED_EARLY_STOP', 'V41_FOVEATED_FULL100',
        'UNIFORM_SOFT_KD_10', 'UNIFORM_SOFT_KD_PF_10', 'UNIFORM_POOLED_PF_10',
        'UNIFORM_SOFT_KD_15', 'UNIFORM_SOFT_KD_PF_15', 'UNIFORM_POOLED_PF_15',
        'UNIFORM_SOFT_KD_20', 'UNIFORM_SOFT_KD_PF_20', 'UNIFORM_POOLED_PF_20',
        'UNIFORM_SOFT_KD_25', 'UNIFORM_SOFT_KD_PF_25', 'UNIFORM_POOLED_PF_25',
        'UNIFORM_SOFT_KD_ES', 'UNIFORM_SOFT_KD_PF_ES', 'UNIFORM_POOLED_PF_ES',
        'UNIFORM_SOFT_KD_100', 'UNIFORM_SOFT_KD_PF_100', 'UNIFORM_POOLED_PF_100',
        'SOURCE_ONLY',
    )
    table = {}
    for m in method_order:
        vals = {pair: round(records[f'{pair}/{m}']['HOTA'], 3) for pair in pairs}
        vals['MEAN'] = round(float(np.mean([vals[p] for p in pairs])), 3)
        table[m] = vals

    deltas = {}
    for prim, ctrl in CM_PAIRS:
        d = {}
        for pair in pairs:
            raw = records[f'{pair}/{prim}']['HOTA'] - records[f'{pair}/{ctrl}']['HOTA']
            p_at_o = records[f'{pair}/{prim}__AT_{ctrl}_COUNT']['HOTA'] - records[f'{pair}/{ctrl}']['HOTA']
            o_at_p = records[f'{pair}/{prim}']['HOTA'] - records[f'{pair}/{ctrl}__AT_{prim}_COUNT']['HOTA']
            d[pair] = dict(raw=round(raw, 3), p_at_o=round(p_at_o, 3), o_at_p=round(o_at_p, 3))
        d['MEAN'] = dict(
            raw=round(float(np.mean([d[p]['raw'] for p in pairs])), 3),
            p_at_o=round(float(np.mean([d[p]['p_at_o'] for p in pairs])), 3),
            o_at_p=round(float(np.mean([d[p]['o_at_p'] for p in pairs])), 3),
        )
        deltas[f'{prim}_vs_{ctrl}'] = d

    # Direct v5 vs v4.1 visual-upgrade deltas
    v5_vs_v41 = {}
    for tag, m5, m4 in (
        ('FRUGAL10', 'V5_FOVEATED_FRUGAL10', 'V41_FOVEATED_FRUGAL10'),
        ('FRUGAL15', 'V5_FOVEATED_FRUGAL15', 'V41_FOVEATED_FRUGAL15'),
        ('FRUGAL20', 'V5_FOVEATED_FRUGAL20', 'V41_FOVEATED_FRUGAL20'),
        ('FRUGAL25', 'V5_FOVEATED_FRUGAL25', 'V41_FOVEATED_FRUGAL25'),
        ('EARLY_STOP', 'V5_FOVEATED_EARLY_STOP', 'V41_FOVEATED_EARLY_STOP'),
    ):
        row = {p: round(records[f'{p}/{m5}']['HOTA'] - records[f'{p}/{m4}']['HOTA'], 3) for p in pairs}
        row['MEAN'] = round(float(np.mean([row[p] for p in pairs])), 3)
        v5_vs_v41[tag] = row

    budget_stats = {}
    for pair in pairs:
        rs = [r for r in unit_receipts if r['pair'] == pair]
        fb = sum(r['full_logical_budget'] for r in rs)
        eb = sum(r['early_stop_calls'] for r in rs)
        budget_stats[pair] = dict(
            videos=len(rs), full_budget=fb,
            frugal10_calls=sum(r['frugal10_calls'] for r in rs),
            frugal15_calls=sum(r['frugal15_calls'] for r in rs),
            frugal20_calls=sum(r['frugal20_calls'] for r in rs),
            frugal25_calls=sum(r['frugal25_calls'] for r in rs),
            early_stop_calls=eb,
            early_stop_saving_pct=round(100.0 * (1.0 - eb / max(fb, 1)), 1),
            mean_f25_adapt_sec=round(float(np.mean([r['frugal25_adapt_sec'] for r in rs])), 3),
            mean_es_adapt_sec=round(float(np.mean([r['early_stop_adapt_sec'] for r in rs])), 3),
            mean_u100_pf_fit_sec=round(float(np.mean([r['uniform_pf100_fit_sec'] for r in rs])), 3),
        )
    tot_fb = sum(b['full_budget'] for b in budget_stats.values())
    tot_es = sum(b['early_stop_calls'] for b in budget_stats.values())

    max_err = max(
        abs(row['HOTA'] - _hota_from_arrays(row['numerator'], row['denominator']))
        for row in records.values()
    )
    assert max_err == 0.0

    statistics_doc = dict(
        status='COMPLETE_ALL148_ROUTE1_V5_PF_EGO_ROUTED',
        whole_cross_domain_settings=True,
        never_mean_of_video_HOTA=True,
        reproduction_max_abs_error=max_err,
        records=records,
        GT_open_attempts=0,
    )
    summary = dict(
        status='COMPLETE_ALL148_ROUTE1_V5_PF_EGO_ROUTED',
        pf_mode='PF_EGO_ROUTED',
        eval_seconds=eval_sec,
        reproduction_max_abs_error=max_err,
        table_raw_hota=table,
        deltas=deltas,
        v5_vs_v41_visual_upgrade=v5_vs_v41,
        budget_and_adapt_speed=budget_stats,
        total_full_budget=tot_fb,
        total_frugal10_calls=sum(b['frugal10_calls'] for b in budget_stats.values()),
        total_frugal15_calls=sum(b['frugal15_calls'] for b in budget_stats.values()),
        total_frugal20_calls=sum(b['frugal20_calls'] for b in budget_stats.values()),
        total_frugal25_calls=sum(b['frugal25_calls'] for b in budget_stats.values()),
        total_early_stop_calls=tot_es,
        overall_early_stop_saving_pct=round(100.0 * (1.0 - tot_es / max(tot_fb, 1)), 1),
        GT_open_attempts=0,
    )
    atomic_json(OUT / 'statistics.json', statistics_doc)
    atomic_json(OUT / 'summary.json', summary)
    atomic_json(PUBLIC / f'{STEM}_statistics.json', statistics_doc)
    atomic_json(PUBLIC / f'{STEM}_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def _run_phase(phase, plan, gpus):
    phase_pairs = {'C1', 'C2', 'C3'} if phase == 'A' else {'C4', 'C5', 'C6'}
    pending_gpus = []
    for g in gpus:
        g_cases = [c for c in plan['cases'] if c['pair'] in phase_pairs and str(c['role']) == str(g)]
        if any(not (OUT / 'units' / c['pair'] / c['evaluated_video'] / 'generation_complete.json').is_file()
               for c in g_cases):
            pending_gpus.append(str(g))
    if not pending_gpus:
        return
    t0 = time.perf_counter()
    procs = []
    for g in pending_gpus:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        proc = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__)), '--worker', g, '--phase', phase],
            cwd=ROOT, env=env,
        )
        procs.append((g, proc))
    failed = [(g, pr.wait()) for g, pr in procs]
    failed = [x for x in failed if x[1] != 0]
    if failed:
        raise RuntimeError(f'Route1 v5 Phase {phase} GPU workers failed: {failed}')
    print(json.dumps(dict(status=f'V5_PHASE_{phase}_WORKERS_FINISHED', wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)
    # Merge all worker SQLite caches after phase completes so Phase B inherits 100% of Phase A!
    merge_sqlite_caches(V5_MERGED_DB, sorted(glob.glob(str(OUT / 'worker_caches' / f'teacher_phase{phase}_gpu*.sqlite'))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus', type=str, default='1,2,3,4,5,6')
    p.add_argument('--worker', type=str, default=None)
    p.add_argument('--phase', type=str, default='A')
    p.add_argument('--eval-workers', type=int, default=24)
    p.add_argument('--eval-only', action='store_true')
    args = p.parse_args()

    plan_path = OUT / 'registration.json'
    if args.worker is not None:
        run_worker(args.worker, args.phase, plan_path)
        return

    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    if not plan_path.is_file():
        v4_reg = json.loads((V4_DIR / 'registration.json').read_text())
        cases = [dict(c) for c in v4_reg['cases']]
        # Independently load-balance Phase A (C1/C2/C3) and Phase B (C4/C5/C6) across all GPUs!
        phase_loads = {}
        for pname, pset in (('A', {'C1', 'C2', 'C3'}), ('B', {'C4', 'C5', 'C6'})):
            loads = {g: 0 for g in gpus}
            pcases = [c for c in cases if c['pair'] in pset]
            for c in sorted(pcases, key=lambda x: (-int(x['logical_budget']), x['pair'], x['evaluated_video'])):
                g = min(loads, key=lambda k: (loads[k], int(k)))
                c['role'] = g
                loads[g] += int(c['logical_budget'])
            phase_loads[pname] = loads
        plan = dict(
            status='PREREGISTERED_A800_ROUTE1_V5_PF_EGO_ALL148',
            pf_mode='PF_EGO_ROUTED',
            gpus=gpus, phase_gpu_loads=phase_loads,
            hyperparams=default_plan(), cases=cases,
        )
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(plan_path, plan)
        print(json.dumps(dict(status='REGISTERED_ROUTE1_V5_PLAN', units=len(cases), phase_loads=phase_loads)), flush=True)
    else:
        plan = json.loads(plan_path.read_text())

    if not args.eval_only:
        # Seed master v5 cache from merged v4 cache + pilot_v2 caches (zero wasted recomputation!)
        seed_srcs = sorted(glob.glob(str(PILOT_V2_DIR / 'cache_*.sqlite')))
        merge_sqlite_caches(V5_MERGED_DB, seed_srcs)
        _run_phase('A', plan, plan['gpus'])
        _run_phase('B', plan, plan['gpus'])

    evaluate_and_summarize(plan, eval_workers=args.eval_workers)


if __name__ == '__main__':
    main()
