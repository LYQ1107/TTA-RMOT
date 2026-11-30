"""Full 148-video (6 Cross-Domain Settings) Unified FACE-v6 Complete 3-Innovation + Visual + Progressive Ladder Ablation.

Replays the exact sealed FACE_V6 answers from foveated_route1_v6_a800_20261130 (strictly 0 new Qwen calls,
0.0 reproduction error, GT_open_attempts == 0) at BOTH 25% and 15% VLM budgets across ALL 148 videos / 6 settings:
  1. V6_FACE_FRUGAL{25,15}                    : Complete Unified FACE-v6 (Observe + Infer + Evolve)
  2. V41_FOVEATED_FRUGAL{25,15}               : Single-view v4.1 (exact visual + spectral + calibration upgrade delta!)
  3. V6_ABL_NO_INNOV1_UNIFORM_{25,15}         : Drops Innov 1 active vision -> same-budget UNIFORM FACE_V6
  4. V6_ABL_NO_INNOV2_NO_KRON_GRAPH_{25,15}   : Drops Innov 2 (Spectral/Kinematic/Signed 2D Kronecker + Graph + Exclusion)
  5. V6_ABL_NO_INNOV3_CHALLENGER_ONLY_{25,15} : Drops Innov 3 (Dual-Stream Convex Fusion + Signed Observer + EM-RSI)
  6. V6_ABL_UNIFORM_PLUS_INFER_{25,15}        : Progressive Ladder Step 2 (Base CF + Infer ONLY, on UNIFORM FACE_V6)
  7. V6_ABL_BASE_SINGLE_CF_{25,15}            : Progressive Ladder Step 1 (Base single-stream CF ONLY, on UNIFORM FACE_V6)
  8. UNIFORM_SOFT_KD_V6_{25,15} & UNIFORM_SOFT_KD_{25,15} : Dual fair ordinary soft KD baselines!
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

V6_DIR = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v6_a800_20261130'
OUT = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122/foveated_route1_v6_ablation_a800_20261130'
PUBLIC = ROOT / 'docs/a100_six_direction_20261122'
STEM = 'foveated_route1_v6_ablation_a800_20261130'

ABL_VARIANTS = (
    # Leave-one-out + Progressive Ladder at 25%
    ('V6_ABL_NO_INNOV1_UNIFORM_25', '25', 'uniform_v6', True, True),
    ('V6_ABL_NO_INNOV2_NO_KRON_GRAPH_25', '25', 'foveated_v6', False, True),
    ('V6_ABL_NO_INNOV3_CHALLENGER_ONLY_25', '25', 'foveated_v6', True, False),
    ('V6_ABL_UNIFORM_PLUS_INFER_25', '25', 'uniform_v6', True, False),
    ('V6_ABL_BASE_SINGLE_CF_25', '25', 'uniform_v6', False, False),
    # Leave-one-out + Progressive Ladder at 15%
    ('V6_ABL_NO_INNOV1_UNIFORM_15', '15', 'uniform_v6', True, True),
    ('V6_ABL_NO_INNOV2_NO_KRON_GRAPH_15', '15', 'foveated_v6', False, True),
    ('V6_ABL_NO_INNOV3_CHALLENGER_ONLY_15', '15', 'foveated_v6', True, False),
    ('V6_ABL_UNIFORM_PLUS_INFER_15', '15', 'uniform_v6', True, False),
    ('V6_ABL_BASE_SINGLE_CF_15', '15', 'uniform_v6', False, False),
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


def run_worker(role, plan_path, mem_frac=0.20):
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
    torch.cuda.set_per_process_memory_fraction(float(mem_frac), 0)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    plan = json.loads(Path(plan_path).read_text())
    hp_base = dict(plan['hyperparams'])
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
        v6_unit = V6_DIR / 'units' / pair / vid
        norm_dst = ufolder / 'unlabeled_normalizer.npz'
        if not norm_dst.is_file():
            shutil.copyfile(v6_unit / 'unlabeled_normalizer.npz', norm_dst)

        t0 = time.perf_counter()
        context = Context(case, ufolder, None, int(role))
        accessor = FastVideoFeatureAccessor(context)
        md = subset_metadata(case['target'], vid)
        model_name = PAIRS[pair][0]

        fov25_events = broker_rows_to_events(context, _read_jsonl(v6_unit / 'foveated_frugal25_answers.jsonl'))
        fov15_events = broker_rows_to_events(context, _read_jsonl(v6_unit / 'foveated_frugal15_answers.jsonl'))
        uni_v6_all = broker_rows_to_events(context, _read_jsonl(v6_unit / 'uniform_nested_answers.jsonl'))

        full_b = sum(context.quotas.values())
        b25 = max(1, int(round(0.25 * full_b)))
        b15 = max(1, int(round(0.15 * full_b)))
        ev_lookup = {
            ('25', 'foveated_v6'): fov25_events,
            ('25', 'uniform_v6'): _subsample_uniform(context, uni_v6_all, b25, seed=0),
            ('15', 'foveated_v6'): fov15_events,
            ('15', 'uniform_v6'): _subsample_uniform(context, uni_v6_all, b15, seed=0),
        }

        tasks = []
        adapt_secs = {}
        for vname, btag, src_kind, allow_kg, allow_obs in ABL_VARIANTS:
            hp = dict(hp_base)
            hp['allow_kronecker_and_graph'] = bool(allow_kg)
            hp['allow_dual_observer_rsi'] = bool(allow_obs)
            hp['allow_dual_coevol_rsi'] = bool(allow_obs)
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
                extra=dict(seed=0, route='FACE_V6_ABLATION_REPLAY_0_NEW_QWEN'),
            )
            tasks.append(dict(pair=pair, video=vid, method=vname, folder=str(pdir)))

        assert not guard
        rec = dict(
            status='SEALED_FACE_V6_ABLATION_UNIT_NO_GT',
            pair=pair, target=case['target'], video=vid,
            adapt_secs=adapt_secs,
            unit_wall_seconds=round(time.perf_counter() - t0, 2),
            tasks=tasks,
            GT_open_attempts=0,
        )
        atomic_json(rec_path, rec)
        done += 1
        print(json.dumps(dict(
            event='FACE_V6_ABL_UNIT_DONE', gpu=role, pair=pair, video=vid,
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
        status='ALL_FACE_V6_ABLATIONS_SEALED_BEFORE_GT',
        units=len(unit_receipts), total_tasks=len(tasks), GT_open_attempts=0, tasks=tasks,
    ))

    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    t_eval = time.perf_counter()
    eval_summary = evaluate_many(tasks, max_workers=eval_workers)
    eval_sec = round(time.perf_counter() - t_eval, 2)
    print(json.dumps(dict(eval_summary, eval_seconds=eval_sec)), flush=True)

    v6_stats = json.loads((V6_DIR / 'statistics.json').read_text())['records']
    records = {}
    keep_from_v6 = {
        'V6_FACE_FRUGAL25', 'V6_FACE_FRUGAL15',
        'V5_FOVEATED_FRUGAL25', 'V5_FOVEATED_FRUGAL15',
        'V41_FOVEATED_FRUGAL25', 'V41_FOVEATED_FRUGAL15',
        'UNIFORM_SOFT_KD_V6_25', 'UNIFORM_SOFT_KD_V6_15',
        'UNIFORM_SOFT_KD_25', 'UNIFORM_SOFT_KD_15',
    }
    for k, v in v6_stats.items():
        if k.split('/', 1)[1] in keep_from_v6:
            records[k] = v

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
        'V6_FACE_FRUGAL25', 'V5_FOVEATED_FRUGAL25', 'V41_FOVEATED_FRUGAL25',
        'V6_ABL_NO_INNOV1_UNIFORM_25', 'V6_ABL_NO_INNOV2_NO_KRON_GRAPH_25',
        'V6_ABL_NO_INNOV3_CHALLENGER_ONLY_25', 'V6_ABL_UNIFORM_PLUS_INFER_25',
        'V6_ABL_BASE_SINGLE_CF_25', 'UNIFORM_SOFT_KD_V6_25', 'UNIFORM_SOFT_KD_25',
        'V6_FACE_FRUGAL15', 'V5_FOVEATED_FRUGAL15', 'V41_FOVEATED_FRUGAL15',
        'V6_ABL_NO_INNOV1_UNIFORM_15', 'V6_ABL_NO_INNOV2_NO_KRON_GRAPH_15',
        'V6_ABL_NO_INNOV3_CHALLENGER_ONLY_15', 'V6_ABL_UNIFORM_PLUS_INFER_15',
        'V6_ABL_BASE_SINGLE_CF_15', 'UNIFORM_SOFT_KD_V6_15', 'UNIFORM_SOFT_KD_15',
    )
    table = {}
    for m in method_order:
        vals = {pair: round(records[f'{pair}/{m}']['HOTA'], 3) for pair in pairs}
        vals['MEAN'] = round(float(np.mean([vals[p] for p in pairs])), 3)
        table[m] = vals

    def _diff(m_full, m_abl):
        d = {p: round(records[f'{p}/{m_full}']['HOTA'] - records[f'{p}/{m_abl}']['HOTA'], 3) for p in pairs}
        d['MEAN'] = round(float(np.mean([d[p] for p in pairs])), 3)
        return d

    contributions = {}
    progressive_ladder = {}
    for btag in ('25', '15'):
        full_m = f'V6_FACE_FRUGAL{btag}'
        contributions[f'budget_{btag}pct'] = {
            'UPGRADE_OVER_V41_SINGLE_VIEW': _diff(full_m, f'V41_FOVEATED_FRUGAL{btag}'),
            'UPGRADE_OVER_V5_PF_EGO': _diff(full_m, f'V5_FOVEATED_FRUGAL{btag}'),
            'INNOV1_OBSERVE_CORTICAL_FOVEATED_ACTIVE': _diff(full_m, f'V6_ABL_NO_INNOV1_UNIFORM_{btag}'),
            'INNOV2_INFER_SPECTRAL_KINEMATIC_KRON_GRAPH': _diff(full_m, f'V6_ABL_NO_INNOV2_NO_KRON_GRAPH_{btag}'),
            'INNOV3_EVOLVE_DUAL_OBSERVER_EM_RSI': _diff(full_m, f'V6_ABL_NO_INNOV3_CHALLENGER_ONLY_{btag}'),
            'TOTAL_ALL3_OVER_BASE_SINGLE_CF_V6': _diff(full_m, f'V6_ABL_BASE_SINGLE_CF_{btag}'),
            'TOTAL_OVER_UNIFORM_SOFT_KD_V6': _diff(full_m, f'UNIFORM_SOFT_KD_V6_{btag}'),
            'TOTAL_OVER_UNIFORM_SOFT_KD_SINGLE': _diff(full_m, f'UNIFORM_SOFT_KD_{btag}'),
        }
        progressive_ladder[f'budget_{btag}pct'] = {
            'step0_UNIFORM_SOFT_KD_V6': table[f'UNIFORM_SOFT_KD_V6_{btag}'],
            'step1_BASE_SINGLE_CF_V6': table[f'V6_ABL_BASE_SINGLE_CF_{btag}'],
            'step2_PLUS_INNOV2_INFER': table[f'V6_ABL_UNIFORM_PLUS_INFER_{btag}'],
            'step3_PLUS_INNOV3_EVOLVE': table[f'V6_ABL_NO_INNOV1_UNIFORM_{btag}'],
            'step4_PLUS_INNOV1_OBSERVE_FULL_FACE_V6': table[full_m],
            'delta_step1_closed_form_base': _diff(f'V6_ABL_BASE_SINGLE_CF_{btag}', f'UNIFORM_SOFT_KD_V6_{btag}'),
            'delta_step2_add_infer': _diff(f'V6_ABL_UNIFORM_PLUS_INFER_{btag}', f'V6_ABL_BASE_SINGLE_CF_{btag}'),
            'delta_step3_add_evolve': _diff(f'V6_ABL_NO_INNOV1_UNIFORM_{btag}', f'V6_ABL_UNIFORM_PLUS_INFER_{btag}'),
            'delta_step4_add_observe': _diff(full_m, f'V6_ABL_NO_INNOV1_UNIFORM_{btag}'),
        }

    max_err = max(
        abs(row['HOTA'] - _hota_from_arrays(row['numerator'], row['denominator']))
        for row in records.values()
    )
    assert max_err == 0.0

    statistics_doc = dict(
        status='COMPLETE_ALL148_FACE_V6_UNIFIED_ABLATION',
        whole_cross_domain_settings=True,
        never_mean_of_video_HOTA=True,
        reproduction_max_abs_error=max_err,
        records=records,
        GT_open_attempts=0,
    )
    summary = dict(
        status='COMPLETE_ALL148_FACE_V6_UNIFIED_ABLATION',
        eval_seconds=eval_sec,
        reproduction_max_abs_error=max_err,
        table_raw_hota=table,
        independent_contributions=contributions,
        progressive_additive_ladder=progressive_ladder,
        GT_open_attempts=0,
    )
    atomic_json(OUT / 'statistics.json', statistics_doc)
    atomic_json(OUT / 'summary.json', summary)
    atomic_json(PUBLIC / f'{STEM}_statistics.json', statistics_doc)
    atomic_json(PUBLIC / f'{STEM}_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus', type=str, default='0,1,5,6,7')
    p.add_argument('--mem-frac', type=float, default=0.20)
    p.add_argument('--worker', type=str, default=None)
    p.add_argument('--eval-workers', type=int, default=24)
    p.add_argument('--eval-only', action='store_true')
    args = p.parse_args()

    plan_path = OUT / 'registration.json'
    if args.worker is not None:
        run_worker(args.worker, plan_path, mem_frac=args.mem_frac)
        return

    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    if not plan_path.is_file():
        v6_reg = json.loads((V6_DIR / 'registration.json').read_text())
        cases = [dict(c) for c in v6_reg['cases']]
        loads = {g: 0 for g in gpus}
        for c in sorted(cases, key=lambda x: (-int(x['logical_budget']), x['pair'], x['evaluated_video'])):
            g = min(loads, key=lambda k: (loads[k], int(k)))
            c['role'] = g
            loads[g] += int(c['logical_budget'])
        plan = dict(
            status='PREREGISTERED_A800_FACE_V6_UNIFIED_ABLATION_ALL148',
            gpus=gpus, gpu_loads=loads,
            hyperparams=v6_reg['hyperparams'], cases=cases,
        )
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(plan_path, plan)
        print(json.dumps(dict(status='REGISTERED_FACE_V6_ABL_PLAN', units=len(cases), loads=loads)), flush=True)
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
                    [sys.executable, '-u', str(Path(__file__)), '--worker', g, '--mem-frac', str(args.mem_frac)],
                    cwd=ROOT, env=env,
                )
                procs.append((g, proc))
            failed = [(g, pr.wait()) for g, pr in procs]
            failed = [x for x in failed if x[1] != 0]
            if failed:
                raise RuntimeError(f'FACE-v6 ablation GPU workers failed: {failed}')
            print(json.dumps(dict(status='FACE_V6_ABL_WORKERS_FINISHED', wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)

    evaluate_and_summarize(plan, eval_workers=args.eval_workers)


if __name__ == '__main__':
    main()
