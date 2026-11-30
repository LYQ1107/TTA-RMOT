"""Full 148-video (6 Cross-Domain Settings) Route 1 v4 Pareto Runner on A800 (10% -> 100%, 6-GPU parallel, 0 GT).

Evaluates FOVEATED_CLOSED_FORM_RSI v4 strictly under the frozen single-box Qwen3-VL-2B-Instruct fair red line:
  - Innovation 1 (Human Foveated Active Vision v4):
      Signed-Schur 2D GP Variance IOR + CHECKLIST Falsification-Balanced & Single-Positive Foveal Double-Check +
      PRESUPPOSED Small-nq Spectral-Medoid Stage-0 Glance + Motion-Peak Keyframe Saccades + Global 2D Early Stop.
  - Innovation 2 (Classical Algorithm v4):
      Zero-extra-model Strictly-PD Signed Semantic-Contrastive Query Kernel K_Q_signed + Color-Invariant Physical
      Kinematic Track Kernel K_T_kin + Multiscale K_Q_wide x K_T_clique + Exact Triangular Cell-LOO +
      GPU Float64 Bounded M-Matrix Harmonic Graph + Factor-Graph Mutual Exclusion + Singular Cardinality Competition.
  - Innovation 3 (RSI / Dual-Model Co-Evolution v4):
      Ventral/Dorsal Strictly-Proper Convex Gating + LOTO-Calibrated Cross-Query Signed Bayesian Observer Propagation +
      Unbiased Video-Level EM-RSI Existence Recursion (CHECKLIST) + Gödel-Gated Co-Evolution (PRESUPPOSED).

Complete 6-Point Pareto Curve (all sealed strictly BEFORE GT, GT_open_attempts == 0):
  10%, 15%, 20%, 25%, EARLY_STOP (~40%), and 100% FULL budget vs exact matched-budget fair UNIFORM_SOFT_KD,
  UNIFORM_POOLED, and SOURCE_ONLY + Bidirectional CountMatched (P@O, O@P).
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

BASE = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/fullscope_visual_six_20261126'
V3_DIR = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v3_a800_20261130'
OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v4_a800_20261130'
PUBLIC = ROOT / 'docs/a100_six_direction_20261122'
STEM = 'foveated_route1_v4_a800_20261130'
SEED_TEACHER_DB = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/merged_teacher_cache_a800.sqlite'

BUDGET_FRACS = (
    ('10', 0.10),
    ('15', 0.15),
    ('20', 0.20),
    ('25', 0.25),
    ('100', 1.00),
)

FOV_METHODS = (
    'FOVEATED_FRUGAL10',
    'FOVEATED_FRUGAL15',
    'FOVEATED_FRUGAL20',
    'FOVEATED_FRUGAL25',
    'FOVEATED_EARLY_STOP',
    'FOVEATED_FULL100',
)

ALL_RAW_METHODS = (
    'FOVEATED_FRUGAL10',
    'FOVEATED_FRUGAL15',
    'FOVEATED_FRUGAL20',
    'FOVEATED_FRUGAL25',
    'FOVEATED_EARLY_STOP',
    'FOVEATED_FULL100',
    'UNIFORM_SOFT_KD_10',
    'UNIFORM_POOLED_10',
    'UNIFORM_SOFT_KD_15',
    'UNIFORM_POOLED_15',
    'UNIFORM_SOFT_KD_20',
    'UNIFORM_POOLED_20',
    'UNIFORM_SOFT_KD_25',
    'UNIFORM_POOLED_25',
    'UNIFORM_SOFT_KD_ES',
    'UNIFORM_POOLED_ES',
    'UNIFORM_SOFT_KD_100',
    'UNIFORM_POOLED_100',
    'SOURCE_ONLY',
)

CM_PAIRS = (
    ('FOVEATED_FRUGAL10', 'UNIFORM_SOFT_KD_10'),
    ('FOVEATED_FRUGAL10', 'UNIFORM_POOLED_10'),
    ('FOVEATED_FRUGAL15', 'UNIFORM_SOFT_KD_15'),
    ('FOVEATED_FRUGAL15', 'UNIFORM_POOLED_15'),
    ('FOVEATED_FRUGAL20', 'UNIFORM_SOFT_KD_20'),
    ('FOVEATED_FRUGAL20', 'UNIFORM_POOLED_20'),
    ('FOVEATED_FRUGAL25', 'UNIFORM_SOFT_KD_25'),
    ('FOVEATED_FRUGAL25', 'UNIFORM_POOLED_25'),
    ('FOVEATED_EARLY_STOP', 'UNIFORM_SOFT_KD_ES'),
    ('FOVEATED_EARLY_STOP', 'UNIFORM_POOLED_ES'),
    ('FOVEATED_FULL100', 'UNIFORM_SOFT_KD_100'),
    ('FOVEATED_FULL100', 'UNIFORM_POOLED_100'),
)


def default_plan():
    from flex_uda.active.foveated_closed_form_core import DEFAULT_LAMBDA_GRID
    return dict(
        alpha_rbf_id=0.50, gamma_rbf_id=1.0,
        lambda_grid=list(DEFAULT_LAMBDA_GRID),
        challenger_lambda_s0=2e-3,
        challenger_lambda_kron=2e-4,
        sharp_presup=0.25,
        schur_noise_var=0.15,
        es_stage_frac=0.10,
        es_stages=4,
        godel_loo_tol=0.015,
        use_em_rsi_checklist=True,
        em_rsi_steps=3,
        use_v4_signed_kernels=True,
        use_v4_cross_observer=True,
        use_v4_factor_exclusion=True,
        use_v4_cardinality=True,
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


def probability_scores(probs):
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _uniform_nested_draws(context, target_budgets):
    from flex_uda.active.foveated_closed_form_core import proportional_budget_scale
    from flex_uda.active.fullscope_visual_runtime import FreshBroker
    from flex_uda.active.unified_rsi_runtime import broker_rows_to_events

    max_b = max(target_budgets)
    scaled_max = proportional_budget_scale(context.quotas, max_b)
    rng = np.random.default_rng(0)
    all_uids = []
    video = context.video
    nq, n = context.nq, context.n
    n_tracks = len(video.tracks)
    track_rows = [np.flatnonzero(video.columns == k) for k in range(n_tracks)]

    for q in range(nq):
        need = int(scaled_max[q])
        if need <= 0:
            continue
        t_order = rng.permutation(n_tracks)
        per_t_pools = [rng.permutation(track_rows[k]).tolist() for k in t_order]
        picked = []
        idx = 0
        while len(picked) < need:
            progressed = False
            for pool in per_t_pools:
                if idx < len(pool):
                    picked.append(str(q * n + int(pool[idx])))
                    progressed = True
                    if len(picked) >= need:
                        break
            if not progressed:
                break
            idx += 1
        all_uids.extend(picked)

    broker = FreshBroker(context, 'uniform_nested')
    rows = broker.request(all_uids, 'train', 'UNIFORM_NESTED') if all_uids else []
    events = broker_rows_to_events(context, rows)
    return events, broker.receipt(complete=False)


def _fit_ordinary_from_subset(context, accessor, sub_events, plan, device, *, min_steps=600):
    import torch
    from scipy.special import expit
    from flex_uda.active.dual_transduct_coevol import RegularizedMLP
    from flex_uda.active.dual_transduct_runtime import predict_full_head_fast
    from flex_uda.active.dual_transduct_v2 import prob_pooled_track_and_residual
    from flex_uda.active.dual_transduct_v3_runtime import fit_head_adaptive_v3

    nq, n = context.nq, context.n
    n_tracks = len(context.video.tracks)
    q_budget = np.bincount([e['q'] for e in sub_events], minlength=nq).astype(np.float64)
    q_pos_n = max(int((q_budget > 0).sum()), 1)
    cx_ids = np.array([ev['q'] * n + ev['node'] for ev in sub_events], dtype=np.int64)
    cx_x = accessor.full_rows(cx_ids)
    cx_y = np.array([ev['prob'] for ev in sub_events], dtype=np.float64)
    cx_w = np.array([1.0 / (q_pos_n * max(q_budget[ev['q']], 1.0)) for ev in sub_events], dtype=np.float64)

    aux_y = np.asarray(context.ay, dtype=np.float64)
    aux_w = np.full(len(aux_y), 0.25 / len(aux_y), dtype=np.float64)
    x_tr = np.concatenate((cx_x, context.auxiliary), axis=0)
    y_tr = np.concatenate((cx_y, aux_y), axis=0)
    w_tr = np.concatenate((cx_w, aux_w), axis=0)

    t0 = time.perf_counter()
    torch.manual_seed(0)
    soft_model = RegularizedMLP(
        context.mean, context.std, width=plan['width'], dropout=plan['dropout']
    ).to(device)
    soft_fit = fit_head_adaptive_v3(
        soft_model, x_tr, y_tr, w_tr,
        min_steps=min_steps, max_steps=int(plan['ordinary_max_steps']),
        target_excess_ce=float(plan['target_excess_ce']),
        device=device, lr=float(plan['learning_rate']),
        weight_decay=float(plan['weight_decay']), seed=0,
    )
    soft_logits = predict_full_head_fast(soft_model, accessor, device)
    soft_probs = expit(soft_logits).astype(np.float32)
    tm_logits, _ = prob_pooled_track_and_residual(
        soft_logits, context.video.obs, context.video.columns, context.images, n_tracks,
        kappa=plan['kappa'], base_decay=plan['base_decay'],
    )
    pooled_probs = expit(tm_logits[:, context.video.columns]).astype(np.float32)
    wall = time.perf_counter() - t0
    del soft_model
    return soft_probs, pooled_probs, dict(events=len(sub_events), wall_seconds=round(wall, 3), fit=soft_fit)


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
    from flex_uda.active.fullscope_visual_runtime import Context, TeacherDispatcher
    from flex_uda.active.foveated_closed_form_runtime import learn_foveated_closed_form_rsi
    from flex_uda.presence.predictions import seal_mask
    from scripts.a100_factor_rsi_primary_quality import projection, subset_metadata

    guard = generation_guard()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.50, 0)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    plan = json.loads(Path(plan_path).read_text())
    hp = plan['hyperparams']
    my_cases = [c for c in plan['cases'] if str(c['role']) == str(role)]
    cache_dir = OUT / 'worker_caches'
    cache_dir.mkdir(parents=True, exist_ok=True)
    my_cache = cache_dir / f'teacher_gpu{role}.sqlite'
    if not my_cache.is_file():
        shutil.copyfile(SEED_TEACHER_DB, my_cache)

    dispatcher = TeacherDispatcher(ROOT, my_cache)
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
            norm_dst = ufolder / 'unlabeled_normalizer.npz'
            if not norm_dst.is_file():
                shutil.copyfile(v3_unit / 'unlabeled_normalizer.npz', norm_dst)

            t0 = time.perf_counter()
            context = Context(case, ufolder, dispatcher, int(role))
            accessor = FastVideoFeatureAccessor(context)

            # 1-5. Live v4 FOVEATED_FRUGAL{10,15,20,25,100}
            fov_res = {}
            for tag, frac in BUDGET_FRACS:
                fov_res[tag] = learn_foveated_closed_form_rsi(
                    context, case, hp, ufolder / f'frugal{tag}_out',
                    mode='FRUGAL_REALLOC', budget_frac=frac,
                    device='cuda:0', accessor=accessor,
                )
            # 6. Live v4 FOVEATED_EARLY_STOP
            res_es = learn_foveated_closed_form_rsi(
                context, case, hp, ufolder / 'early_stop_out',
                mode='EARLY_STOP', device='cuda:0', accessor=accessor,
            )

            full_b = sum(context.quotas.values())
            bes = max(1, int(res_es['receipt']['broker']['unique_teacher_bundles']))
            v3_rec = json.loads((v3_unit / 'generation_complete.json').read_text())

            # Reuse identical seed=0 sealed UNIFORM_{10,15,20,25} & SOURCE_ONLY from v3_unit;
            # compute fresh UNIFORM_100 (and fresh UNIFORM_ES if bes != v3 early_stop_calls)
            scores_map = {
                'FOVEATED_FRUGAL10': probability_scores(fov_res['10']['trans']['frame_prob']),
                'FOVEATED_FRUGAL15': probability_scores(fov_res['15']['trans']['frame_prob']),
                'FOVEATED_FRUGAL20': probability_scores(fov_res['20']['trans']['frame_prob']),
                'FOVEATED_FRUGAL25': probability_scores(fov_res['25']['trans']['frame_prob']),
                'FOVEATED_EARLY_STOP': probability_scores(res_es['trans']['frame_prob']),
                'FOVEATED_FULL100': probability_scores(fov_res['100']['trans']['frame_prob']),
            }
            for cname in (
                'UNIFORM_SOFT_KD_10', 'UNIFORM_POOLED_10',
                'UNIFORM_SOFT_KD_15', 'UNIFORM_POOLED_15',
                'UNIFORM_SOFT_KD_20', 'UNIFORM_POOLED_20',
                'UNIFORM_SOFT_KD_25', 'UNIFORM_POOLED_25',
                'SOURCE_ONLY',
            ):
                scores_map[cname] = np.load(v3_unit / 'predictions' / cname / 'scores.npy')

            # Generate full 100% uniform draws (seed=0, mostly cached!) for UNIFORM_100 (and ES if needed)
            uni_events_100, _ = _uniform_nested_draws(context, [full_b])
            soft100_p, pool100_p, rec_u100 = _fit_ordinary_from_subset(context, accessor, uni_events_100, hp, 'cuda:0')
            scores_map['UNIFORM_SOFT_KD_100'] = probability_scores(soft100_p)
            scores_map['UNIFORM_POOLED_100'] = probability_scores(pool100_p)

            need_fresh_es = (bes != int(v3_rec['early_stop_calls']))
            if not need_fresh_es:
                scores_map['UNIFORM_SOFT_KD_ES'] = np.load(v3_unit / 'predictions/UNIFORM_SOFT_KD_ES/scores.npy')
                scores_map['UNIFORM_POOLED_ES'] = np.load(v3_unit / 'predictions/UNIFORM_POOLED_ES/scores.npy')
            else:
                uni_es_sub = _subsample_uniform(context, uni_events_100, bes, seed=0)
                softes_p, pooles_p, _ = _fit_ordinary_from_subset(context, accessor, uni_es_sub, hp, 'cuda:0')
                scores_map['UNIFORM_SOFT_KD_ES'] = probability_scores(softes_p)
                scores_map['UNIFORM_POOLED_ES'] = probability_scores(pooles_p)

            masks_map = {m: (sc > 0.0) for m, sc in scores_map.items()}
            md = subset_metadata(case['target'], vid)
            model_name = PAIRS[pair][0]
            tasks = []

            # Seal all newly generated methods (6 FOVEATED + UNIFORM_100 + UNIFORM_ES if fresh)
            to_seal = list(FOV_METHODS) + ['UNIFORM_SOFT_KD_100', 'UNIFORM_POOLED_100']
            if need_fresh_es:
                to_seal += ['UNIFORM_SOFT_KD_ES', 'UNIFORM_POOLED_ES']

            for mname in to_seal:
                pdir = ufolder / 'predictions' / mname
                pdir.mkdir(parents=True, exist_ok=True)
                np.save(pdir / 'scores.npy', scores_map[mname])
                np.save(pdir / 'mask.npy', masks_map[mname])
                seal_mask(
                    pdir, md, masks_map[mname].flatten(),
                    target=case['target'], model=model_name, method=mname,
                    GT_open_attempts=len(guard),
                    extra=dict(seed=0, route='ROUTE1_V4_SIGNED_KINEMATIC_FOVEATED_RSI'),
                )
                tasks.append(dict(pair=pair, video=vid, method=mname, folder=str(pdir)))

            # Bidirectional CountMatched for all 12 pairs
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
                status='SEALED_ROUTE1_V4_VIDEO_UNIT_NO_GT',
                pair=pair, target=case['target'], video=vid,
                full_logical_budget=full_b,
                frugal10_calls=int(fov_res['10']['receipt']['broker']['unique_teacher_bundles']),
                frugal15_calls=int(fov_res['15']['receipt']['broker']['unique_teacher_bundles']),
                frugal20_calls=int(fov_res['20']['receipt']['broker']['unique_teacher_bundles']),
                frugal25_calls=int(fov_res['25']['receipt']['broker']['unique_teacher_bundles']),
                full100_calls=int(fov_res['100']['receipt']['broker']['unique_teacher_bundles']),
                early_stop_calls=bes,
                early_stop_saving_ratio=float(res_es['receipt']['early_stopping']['call_saving_ratio']),
                frugal25_adapt_sec=float(fov_res['25']['receipt']['adapt_wall_seconds']),
                early_stop_adapt_sec=float(res_es['receipt']['adapt_wall_seconds']),
                full100_adapt_sec=float(fov_res['100']['receipt']['adapt_wall_seconds']),
                uniform100_fit_sec=float(rec_u100['wall_seconds']),
                need_fresh_es=bool(need_fresh_es),
                unit_wall_seconds=round(time.perf_counter() - t0, 2),
                tasks=tasks,
                GT_open_attempts=0,
            )
            atomic_json(rec_path, rec)
            done += 1
            print(json.dumps(dict(
                event='ROUTE1_V4_UNIT_DONE', gpu=role, pair=pair, video=vid,
                progress=f'{done}/{len(my_cases)}',
                full_b=full_b, f25_b=rec['frugal25_calls'], es_b=bes,
                es_save=round(100 * rec['early_stop_saving_ratio'], 1),
                f25_s=round(rec['frugal25_adapt_sec'], 2),
                f100_s=round(rec['full100_adapt_sec'], 2),
                u100_s=rec['uniform100_fit_sec'],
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
        status='ALL_ROUTE1_V4_PREDICTIONS_SEALED_BEFORE_GT',
        units=len(unit_receipts), total_tasks=len(tasks), GT_open_attempts=0, tasks=tasks,
    ))

    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    t_eval = time.perf_counter()
    eval_summary = evaluate_many(tasks, max_workers=eval_workers)
    eval_sec = round(time.perf_counter() - t_eval, 2)
    print(json.dumps(dict(eval_summary, eval_seconds=eval_sec)), flush=True)

    # Seed with exact sealed UNIFORM_{10,15,20,25} and SOURCE_ONLY records from v3 statistics.json
    v3_stats = json.loads((V3_DIR / 'statistics.json').read_text())['records']
    records = {}
    reused_ctrls = {
        'UNIFORM_SOFT_KD_10', 'UNIFORM_POOLED_10',
        'UNIFORM_SOFT_KD_15', 'UNIFORM_POOLED_15',
        'UNIFORM_SOFT_KD_20', 'UNIFORM_POOLED_20',
        'UNIFORM_SOFT_KD_25', 'UNIFORM_POOLED_25',
        'SOURCE_ONLY',
    }
    for k, v in v3_stats.items():
        if k.split('/', 1)[1] in reused_ctrls:
            records[k] = v

    # For UNIFORM_ES, aggregate across v4 fresh units + v3 reused units cleanly per video!
    for c in plan['cases']:
        pair, vid = c['pair'], c['evaluated_video']
        rec = json.loads((OUT / 'units' / pair / vid / 'generation_complete.json').read_text())
        if not rec['need_fresh_es']:
            for mname in ('UNIFORM_SOFT_KD_ES', 'UNIFORM_POOLED_ES'):
                tasks.append(dict(pair=pair, video=vid, method=mname,
                                  folder=str(V3_DIR / 'units' / pair / vid / 'predictions' / mname)))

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
    budget_stats = {}
    for pair in pairs:
        pr = [r for r in unit_receipts if r['pair'] == pair]
        full_b = sum(r['full_logical_budget'] for r in pr)
        f10_b = sum(r['frugal10_calls'] for r in pr)
        f15_b = sum(r['frugal15_calls'] for r in pr)
        f20_b = sum(r['frugal20_calls'] for r in pr)
        f25_b = sum(r['frugal25_calls'] for r in pr)
        f100_b = sum(r['full100_calls'] for r in pr)
        es_b = sum(r['early_stop_calls'] for r in pr)
        budget_stats[pair] = dict(
            videos=len(pr), full_budget=full_b,
            frugal10_calls=f10_b, frugal15_calls=f15_b,
            frugal20_calls=f20_b, frugal25_calls=f25_b,
            early_stop_calls=es_b, full100_calls=f100_b,
            early_stop_saving_pct=round(100.0 * (1.0 - es_b / max(full_b, 1)), 1),
            mean_f25_adapt_sec=round(float(np.mean([r['frugal25_adapt_sec'] for r in pr])), 3),
            mean_es_adapt_sec=round(float(np.mean([r['early_stop_adapt_sec'] for r in pr])), 3),
            mean_f100_adapt_sec=round(float(np.mean([r['full100_adapt_sec'] for r in pr])), 3),
            mean_u100_fit_sec=round(float(np.mean([r['uniform100_fit_sec'] for r in pr])), 3),
        )

    table = {}
    for m in ALL_RAW_METHODS:
        vals = {p: round(records[f'{p}/{m}']['HOTA'], 3) for p in pairs}
        vals['MEAN'] = round(float(np.mean(list(vals.values()))), 3)
        table[m] = vals

    deltas = {}
    for prim, ctrl in CM_PAIRS:
        dkey = f'{prim}_vs_{ctrl}'
        per_p = {}
        for p in pairs:
            hp_v = records[f'{p}/{prim}']['HOTA']
            hc_v = records[f'{p}/{ctrl}']['HOTA']
            hpo = records[f'{p}/{prim}__AT_{ctrl}_COUNT']['HOTA']
            hop = records[f'{p}/{ctrl}__AT_{prim}_COUNT']['HOTA']
            per_p[p] = dict(
                raw=round(hp_v - hc_v, 3),
                p_at_o=round(hpo - hc_v, 3),
                o_at_p=round(hp_v - hop, 3),
            )
        per_p['MEAN'] = dict(
            raw=round(float(np.mean([per_p[p]['raw'] for p in pairs])), 3),
            p_at_o=round(float(np.mean([per_p[p]['p_at_o'] for p in pairs])), 3),
            o_at_p=round(float(np.mean([per_p[p]['o_at_p'] for p in pairs])), 3),
        )
        deltas[dkey] = per_p

    max_err = max(abs(_hota_from_arrays(r['numerator'], r['denominator']) - r['HOTA']) for r in records.values())
    assert max_err == 0.0, max_err

    summary = dict(
        status='COMPLETE_ALL148_ROUTE1_V4_SIGNED_KINEMATIC_FOVEATED_RSI',
        eval_seconds=eval_sec,
        reproduction_max_abs_error=max_err,
        table_raw_hota=table,
        deltas=deltas,
        budget_and_adapt_speed=budget_stats,
        total_full_budget=sum(b['full_budget'] for b in budget_stats.values()),
        total_frugal10_calls=sum(b['frugal10_calls'] for b in budget_stats.values()),
        total_frugal15_calls=sum(b['frugal15_calls'] for b in budget_stats.values()),
        total_frugal20_calls=sum(b['frugal20_calls'] for b in budget_stats.values()),
        total_frugal25_calls=sum(b['frugal25_calls'] for b in budget_stats.values()),
        total_early_stop_calls=sum(b['early_stop_calls'] for b in budget_stats.values()),
        total_full100_calls=sum(b['full100_calls'] for b in budget_stats.values()),
        overall_early_stop_saving_pct=round(
            100.0 * (1.0 - sum(b['early_stop_calls'] for b in budget_stats.values())
                     / max(sum(b['full_budget'] for b in budget_stats.values()), 1)), 1
        ),
        GT_open_attempts=0,
    )
    atomic_json(OUT / 'statistics.json', dict(records=records))
    atomic_json(OUT / 'summary.json', summary)
    atomic_json(PUBLIC / f'{STEM}_statistics.json', dict(records=records))
    atomic_json(PUBLIC / f'{STEM}_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus', type=str, default='2,3,4,5,6,7')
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
            status='PREREGISTERED_A800_ROUTE1_V4_ALL148',
            gpus=gpus, gpu_budget_loads=loads,
            hyperparams=default_plan(), cases=cases,
        )
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(plan_path, plan)
        print(json.dumps(dict(status='REGISTERED_ROUTE1_V4_PLAN', units=len(cases), gpu_loads=loads)), flush=True)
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
                raise RuntimeError(f'Route1 v4 GPU workers failed: {failed}')
            print(json.dumps(dict(status='ALL_V4_GPU_WORKERS_FINISHED', wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)

    evaluate_and_summarize(plan, eval_workers=args.eval_workers)


if __name__ == '__main__':
    main()
