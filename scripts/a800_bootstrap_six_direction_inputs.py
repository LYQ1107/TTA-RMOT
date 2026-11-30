"""Fast, zero-GT A800 local NVMe bootstrapper for the 6-setting (148-video) foundation inputs.

Rebuilds exact byte-compatible foundation artifacts directly on A800 local NVMe
under a100_runs/visual_classical_20261121/six_direction_20261122:
  1. anchor_observability_20261123/{target}/{video}/anchor_histograms.npz (CPU parallel)
  2. query_independent_DINO_fullsix_20261125/{target}/{video}/* (8-GPU parallel DINOv2 ViT-B/14)
  3. full_temporal_action_support_20261126/{pair}/{video}/{queries.json,observations.npy} (exact 55,019 quotas)
  4. fullsix_learning_common_20261125/{pair}/AUX/teacher_inputs.npz (from sealed A100 mechanism responses.jsonl)
  5. fullscope_visual_six_20261126/registration.json + units/{pair}/{video}/unlabeled_normalizer.npz
"""
import argparse
from collections import defaultdict
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_k] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard, history, metadata, OUT as BANK

SIX = ROOT / 'a100_runs/visual_classical_20261121/six_direction_20261122'
ANCHORS = SIX / 'anchor_observability_20261123'
DINO_OUT = SIX / 'query_independent_DINO_fullsix_20261125'
DINO_PLAN = DINO_OUT / 'input_plan.json'
SUPPORT = SIX / 'full_temporal_action_support_20261126'
AUX_OUT = SIX / 'fullsix_learning_common_20261125'
FULLSCOPE = SIX / 'fullscope_visual_six_20261126'


def _quota_seed(video, query):
    return int(hashlib.sha256((video + ':' + query + ':observation-design').encode()).hexdigest()[:8], 16)


def _samples_for(observations):
    tracks = np.asarray(sorted(set(observations[:, 1])), dtype=int)
    rows = []
    for track in tracks:
        ids = np.flatnonzero(observations[:, 1] == track)
        selected = np.unique(np.linspace(0, len(ids) - 1, min(3, len(ids))).round().astype(int))
        rows.append(ids[selected])
    return tracks, rows


# ---- Stage 1: Anchor histograms ----
def _anchor_worker(args):
    target, video = args
    folder = ANCHORS / target / video
    if (folder / 'anchor_histograms.npz').is_file() and (folder / 'receipt.json').is_file():
        return dict(target=target, video=video, skipped=True)
    from PIL import Image
    from flex_uda.active.color_cohort import part_histograms
    guard = generation_guard()
    t0 = time.perf_counter()
    bank = metadata(target)['videos'][video]
    obs = np.asarray(bank['observations'], dtype=int)
    boxes = np.asarray([list(map(float, line.split(',')[2:6])) for line in bank['lines']])
    tracks, rows = _samples_for(obs)
    n = len(tracks)
    hist = np.zeros((n, 3, 3, 104), dtype=float)
    frames = np.full((n, 3), -1, dtype=int)
    row_ids = frames.copy()
    present = np.zeros((n, 3), dtype=bool)
    sample_boxes = np.zeros((n, 3, 4))
    jobs = defaultdict(list)
    for ti, chosen in enumerate(rows):
        for si, row in enumerate(chosen):
            frame = int(obs[row, 0])
            frames[ti, si] = frame
            row_ids[ti, si] = row
            sample_boxes[ti, si] = boxes[row]
            present[ti, si] = True
            jobs[frame].append((ti, si, row))
    ext = '.jpg' if target == 'SportsMOT' else '.png'
    for frame, entries in sorted(jobs.items()):
        with Image.open(Path(bank['image_root']) / f'{frame:06d}{ext}') as im:
            rgb = im.convert('RGB')
            rgb.load()
        for ti, si, row in entries:
            hist[ti, si] = part_histograms(rgb, boxes[row])
        rgb.close()
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / 'anchor_histograms.npz',
        tracks=tracks, observations=row_ids, frames=frames,
        boxes=sample_boxes, present=present, histograms=hist.astype('float32'),
    )
    assert not guard
    rec = dict(target=target, video=video, tracks=n, samples=int(present.sum()),
               wall_seconds=round(time.perf_counter() - t0, 3), GT_open_attempts=0)
    atomic_json(folder / 'receipt.json', rec)
    return rec


def stage1_anchors(cpu_workers=16):
    t0 = time.perf_counter()
    tasks = [(target, video) for target in ('Dance', 'KITTI-V2', 'SportsMOT')
             for video in sorted(metadata(target)['videos'])]
    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        res = list(pool.map(_anchor_worker, tasks))
    skipped = sum(1 for r in res if r.get('skipped'))
    print(json.dumps(dict(stage='1_anchors', videos=len(res), skipped=skipped,
                          wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)


# ---- Stage 2: DINOv2 ViT-B/14 768D appearance features (multi-GPU) ----
def _prepare_dino_plan(gpus):
    guard = generation_guard()
    if DINO_PLAN.is_file():
        return json.loads(DINO_PLAN.read_text())
    units = []
    for target in ('Dance', 'KITTI-V2', 'SportsMOT'):
        for video in sorted(metadata(target)['videos']):
            bank = metadata(target)['videos'][video]
            obs = np.asarray(bank['observations'], dtype='int64')
            boxes = np.asarray([list(map(float, line.split(',')[2:6])) for line in bank['lines']], dtype='float64')
            folder = DINO_OUT / target / video
            folder.mkdir(parents=True, exist_ok=True)
            n = len(obs)
            rows = np.arange(n, dtype='int64')
            np.save(folder / 'selected_rows.npy', rows)
            units.append(dict(
                target=target, video=video, rows=n,
                selected_rows_sha256=file_sha(folder / 'selected_rows.npy'),
                crop_inputs_sha256=hashlib.sha256(obs.tobytes() + boxes.tobytes()).hexdigest(),
            ))
    loads = {str(g): 0 for g in gpus}
    for u in sorted(units, key=lambda x: (-x['rows'], x['target'], x['video'])):
        role = min(loads, key=lambda g: (loads[g], int(g)))
        u['role'] = role
        loads[role] += u['rows']
    plan = dict(
        status='A800_REGISTERED_DINO_FULLSIX_74VIDEOS',
        units=units, physical_videos=len(units), rows=sum(u['rows'] for u in units),
        roles=[str(g) for g in gpus], role_rows=loads, batch_size=256, GT_open_attempts=0,
    )
    assert len(units) == 74 and not guard
    atomic_json(DINO_PLAN, plan)
    return plan


def _dino_gpu_worker(role):
    from PIL import Image
    import torch
    from flex_uda.active.frozen_appearance import crop_tensor, load_model
    guard = generation_guard()
    plan = json.loads(DINO_PLAN.read_text())
    plan_sha = file_sha(DINO_PLAN)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.20, 0)
    model = load_model('cuda:0')
    torch.cuda.synchronize()
    bs = int(plan['batch_size'])
    my_units = [u for u in plan['units'] if u['role'] == str(role)]
    done_count = 0
    for u in my_units:
        target, video = u['target'], u['video']
        folder = DINO_OUT / target / video
        rec_path = folder / 'receipt.json'
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text())
            if rec.get('input_plan_sha256') == plan_sha:
                done_count += 1
                continue
        t0 = time.perf_counter()
        bank = metadata(target)['videos'][video]
        obs = np.asarray(bank['observations'], dtype='int64')
        boxes = np.asarray([list(map(float, line.split(',')[2:6])) for line in bank['lines']], dtype='float64')
        n = len(obs)
        features = np.zeros((n, 768), dtype='float32')
        valid = np.zeros(n, dtype=bool)
        processed = np.ones(n, dtype=bool)
        by_frame = defaultdict(list)
        for i in range(n):
            by_frame[int(obs[i, 0])].append(i)
        ext = '.jpg' if target == 'SportsMOT' else '.png'
        buf_t = []
        buf_i = []

        def flush():
            if not buf_t:
                return
            x = torch.stack(buf_t, 0).to('cuda:0', non_blocking=True)
            with torch.inference_mode():
                y = model(x).float().cpu().numpy()
            for idx, vec in zip(buf_i, y):
                features[idx] = vec
                valid[idx] = True
            buf_t.clear()
            buf_i.clear()

        for frame, idxs in sorted(by_frame.items()):
            with Image.open(Path(bank['image_root']) / f'{frame:06d}{ext}') as im:
                rgb = im.convert('RGB')
                rgb.load()
            for idx in idxs:
                ten = crop_tensor(rgb, boxes[idx])
                if ten is not None:
                    buf_t.append(ten)
                    buf_i.append(idx)
                    if len(buf_t) >= bs:
                        flush()
            rgb.close()
        flush()
        np.save(folder / 'observations.npy', obs)
        np.save(folder / 'features.npy', features)
        np.save(folder / 'valid.npy', valid)
        np.save(folder / 'processed.npy', processed)
        output_names = ('selected_rows.npy', 'observations.npy', 'features.npy', 'valid.npy', 'processed.npy')
        rec = dict(
            target=target, video=video, rows=n, valid_rows=int(valid.sum()),
            input_plan_sha256=plan_sha,
            output_sha256={nm: file_sha(folder / nm) for nm in output_names},
            wall_seconds=round(time.perf_counter() - t0, 2),
            GT_open_attempts=0,
        )
        atomic_json(rec_path, rec)
        done_count += 1
        print(json.dumps(dict(event='DINO_VIDEO_DONE', gpu=role, target=target, video=video,
                              rows=n, valid=int(valid.sum()), sec=rec['wall_seconds'],
                              progress=f'{done_count}/{len(my_units)}')), flush=True)
    assert not guard


def stage2_dino(gpus):
    t0 = time.perf_counter()
    plan = _prepare_dino_plan(gpus)
    plan_sha = file_sha(DINO_PLAN)
    pending_roles = []
    for g in gpus:
        g_units = [u for u in plan['units'] if u['role'] == str(g)]
        if any(not (DINO_OUT / u['target'] / u['video'] / 'receipt.json').is_file()
               or json.loads((DINO_OUT / u['target'] / u['video'] / 'receipt.json').read_text()).get('input_plan_sha256') != plan_sha
               for u in g_units):
            pending_roles.append(str(g))
    if pending_roles:
        procs = []
        for g in pending_roles:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            p = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), '--dino-worker', g], cwd=ROOT, env=env)
            procs.append((g, p))
        failed = []
        for g, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((g, rc))
        if failed:
            raise RuntimeError(f'DINO workers failed: {failed}')
    total_valid = sum(json.loads((DINO_OUT / u['target'] / u['video'] / 'receipt.json').read_text())['valid_rows']
                      for u in plan['units'])
    atomic_json(DINO_OUT / 'completion.json', dict(
        status='COMPLETE_SHARED_APPEARANCE_ALL74_PHYSICAL_VIDEOS',
        units=74, rows=plan['rows'], valid_rows=total_valid,
        input_plan_sha256=plan_sha, wall_seconds=round(time.perf_counter() - t0, 2),
    ))
    print(json.dumps(dict(stage='2_dino', videos=74, rows=plan['rows'], valid_rows=total_valid,
                          wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)


# ---- Stage 3: Full temporal support (exact 55,019 per-query quotas) ----
def _support_worker(case):
    from flex_uda.active.acquisition import route
    guard = generation_guard()
    pair, target, video = case['pair'], case['target'], case['video']
    folder = SUPPORT / pair / video
    if (folder / 'completion.json').is_file():
        return json.loads((folder / 'completion.json').read_text())
    m = metadata(target)
    obs = np.asarray(m['videos'][video]['observations'], dtype='int64')
    queries = [q for q in m['episodes'] if q['video_id'] == video]
    historical = json.loads((history(pair) / 'videos' / video / 'questions.json').read_text())
    budget = len(historical)
    del historical
    nq = len(queries)
    quota = np.full(nq, budget // nq, dtype=int)
    quota_order = sorted(range(nq), key=lambda q: _quota_seed(video, queries[q]['expression_id']))
    quota[quota_order[:budget % nq]] += 1
    assert int(quota.sum()) == budget
    doc = dict(
        pair=pair, target=target, video=video,
        queries=[dict(query_id=q['expression_id'], query_text=q['query_text'],
                      view=route(q['query_text']), logical_budget=int(quota[i]))
                 for i, q in enumerate(queries)],
        observations=len(obs), conceptual_actions=len(obs) * nq,
    )
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / 'observations.npy', obs)
    atomic_json(folder / 'queries.json', doc)
    rec = dict(
        pair=pair, target=target, video=video, query_count=nq,
        candidate_observations=len(obs), logical_budget=int(budget),
        output_sha256={n: file_sha(folder / n) for n in ('observations.npy', 'queries.json')},
        GT_open_attempts=len(guard),
    )
    assert not guard
    atomic_json(folder / 'completion.json', rec)
    return rec


def stage3_support(cpu_workers=16):
    t0 = time.perf_counter()
    cases = [dict(pair=pair, target=target, video=video)
             for pair, (_, target) in PAIRS.items()
             for video in sorted(metadata(target)['videos'])]
    assert len(cases) == 148
    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        records = list(pool.map(_support_worker, cases))
    total_budget = sum(r['logical_budget'] for r in records)
    assert total_budget == 55019, f'Expected exact 55019 total budget, got {total_budget}'
    atomic_json(SUPPORT / 'completion.json', dict(
        status='COMPLETE_ALL6_LAZY_FULL_TEMPORAL_ACTION_METADATA',
        video_units=len(records), total_logical_budget=total_budget,
        video_units_records=records, wall_seconds=round(time.perf_counter() - t0, 2),
    ))
    print(json.dumps(dict(stage='3_support', videos=148, total_budget=total_budget,
                          wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)


# ---- Stage 4: Auxiliary 100-sample pool per pair (from sealed A100 mechanism responses.jsonl) ----
def _aux_worker(pair):
    import yaml
    from flex_uda.active.joint_observation_inputs import JointObservationVideo, use_verified_local_features
    from flex_uda.active.factor_rsi_learning import Inputs
    from flex_uda.active.full_appearance_learning_inputs import augment_paid
    from flex_uda.teacher.decompose_inputs import CLIP_PROMPT, FRAME_PROMPT
    guard = generation_guard()
    use_verified_local_features()
    _, target = PAIRS[pair]
    folder = AUX_OUT / pair / 'AUX'
    final = folder / 'completion.json'
    if final.is_file() and (folder / 'teacher_inputs.npz').is_file():
        return json.loads(final.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    aux_path = BANK / 'evidence/responses.jsonl'
    aux_receipt = json.loads((BANK / 'evidence/completion.json').read_text())
    assert file_sha(aux_path) == aux_receipt['responses_sha256']
    original_sha = aux_receipt['teacher']['teacher_weight_sha256']
    rows = [json.loads(s) for s in aux_path.read_text().splitlines()]
    rows = [r for r in rows if r['target'] == target]
    assert len(rows) == 300, (pair, target, len(rows))
    templates = yaml.safe_load((ROOT / 'configs/teacher/prompts_v1.yaml').read_text())
    pattern = re.escape(templates['official_single']).replace(re.escape('{coord}'), r'-?\d+(?:\.\d+)? -?\d+(?:\.\d+)?')
    pattern = pattern.replace(re.escape('{sentence}'), '__LITERAL_QUERY__')
    before, after = pattern.split('__LITERAL_QUERY__')
    groups = defaultdict(list)
    for row in rows:
        assert row['frozen_weight_sha256'] == original_sha
        view = row['effective_view']
        text = row['query_text']
        prompt = row['input']['prompt']
        assert row['input']['method'] == view
        if view == 'CROP':
            assert re.fullmatch(before + re.escape(text) + after, prompt)
        else:
            assert prompt == (CLIP_PROMPT if view == 'CLIP' else FRAME_PROMPT).format(expression=text)
        key = row['video_id'], row['query_id'], int(row['track_id']), int(row['frame_id'])
        groups[key].append(row)
    keys = sorted(groups)
    probability = np.full((len(keys), 3), np.nan, dtype='float64')
    counts = np.zeros((len(keys), 3), dtype='int32')
    for i, key in enumerate(keys):
        for j, view in enumerate(('CROP', 'CLIP', 'FRAME_BOX')):
            vals = [r['yes_probability'] for r in groups[key] if r['effective_view'] == view]
            if vals:
                probability[i, j] = np.mean(vals)
                counts[i, j] = len(vals)
    base = np.empty((len(keys), 5508), dtype='float32')
    for video in sorted({k[0] for k in keys}):
        observation = JointObservationVideo(pair, video)
        inputs = Inputs(observation)
        qi = {q['expression_id']: i for i, q in enumerate(observation.queries)}
        ti = {int(t): i for i, t in enumerate(observation.tracks)}
        selected = [i for i, k in enumerate(keys) if k[0] == video]
        records = []
        for i in selected:
            _, query, track, frame = keys[i]
            assert all(r['query_text'] == observation.queries[qi[query]]['query_text'] for r in groups[keys[i]])
            records.append(dict(local_query=qi[query], local_track=ti[track], track_id=track, frame_id=frame))
        a = inputs.arrays(records)
        base[selected] = np.column_stack((a['bags'].reshape(len(selected), -1), a['present'], a['current'], a['coarse']))
    features = augment_paid(base, keys, target)
    assert features.shape == (len(keys), 9352) and np.isfinite(features).all()
    assert np.isfinite(probability).any(1).all() and not guard
    np.savez(folder / 'teacher_inputs.npz', features=features, probability=probability, response_counts=counts)
    atomic_json(folder / 'row_keys.json', dict(keys=keys, view_order=['CROP', 'CLIP', 'FRAME_BOX']))
    rec = dict(pair=pair, target=target, unit='AUX', events=len(keys), raw_responses=len(rows),
               output_sha256={nm: file_sha(folder / nm) for nm in ('teacher_inputs.npz', 'row_keys.json')},
               GT_open_attempts=0)
    atomic_json(final, rec)
    return rec


def stage4_aux():
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(_aux_worker, list(PAIRS.keys())))
    print(json.dumps(dict(stage='4_aux', pairs=len(res), events=[r['events'] for r in res],
                          wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)


# ---- Stage 5: fullscope registration.json + deterministic unlabeled_normalizer.npz ----
def _norm_worker(case):
    from flex_uda.active.fullscope_visual_runtime import Context
    guard = generation_guard()
    folder = FULLSCOPE / 'units' / case['pair'] / case['evaluated_video']
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'unlabeled_normalizer.npz').is_file():
        return dict(pair=case['pair'], video=case['evaluated_video'], skipped=True)
    ctx = Context(case, folder, None, 0)
    assert (folder / 'unlabeled_normalizer.npz').is_file() and not guard
    return dict(pair=case['pair'], video=case['evaluated_video'], n=ctx.n, nq=ctx.nq, skipped=False)


def stage5_fullscope(cpu_workers=16):
    t0 = time.perf_counter()
    support = json.loads((SUPPORT / 'completion.json').read_text())
    cases = []
    for unit in support['video_units_records']:
        pair, video = unit['pair'], unit['video']
        aux = AUX_OUT / pair / 'AUX/teacher_inputs.npz'
        queries = SUPPORT / pair / video / 'queries.json'
        observations = SUPPORT / pair / video / 'observations.npy'
        cases.append(dict(
            pair=pair, target=unit['target'], evaluated_video=video,
            temporal_queries=str(queries), temporal_queries_sha256=file_sha(queries),
            observations=str(observations), observations_sha256=file_sha(observations),
            auxiliary_path=str(aux), auxiliary_sha256=file_sha(aux),
            logical_budget=unit['logical_budget'],
        ))
    assert len(cases) == 148
    plan = dict(status='A800_FULLSCOPE_FOUNDATION_REGISTERED', cases=cases, planned_video_units=148,
                total_logical_budget=sum(c['logical_budget'] for c in cases), GT_open_attempts=0)
    atomic_json(FULLSCOPE / 'registration.json', plan)
    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        res = list(pool.map(_norm_worker, cases))
    print(json.dumps(dict(stage='5_fullscope_normalizers', videos=len(res),
                          wall_seconds=round(time.perf_counter() - t0, 2))), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dino-worker', type=str, default=None)
    p.add_argument('--gpus', type=str, default='0,1,2,3,4,5,6,7')
    p.add_argument('--cpu-workers', type=int, default=16)
    args = p.parse_args()
    if args.dino_worker is not None:
        _dino_gpu_worker(args.dino_worker)
        return
    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    stage1_anchors(args.cpu_workers)
    stage2_dino(gpus)
    stage3_support(args.cpu_workers)
    stage4_aux()
    stage5_fullscope(args.cpu_workers)
    print(json.dumps(dict(status='ALL_FIVE_A800_FOUNDATION_STAGES_COMPLETE')), flush=True)


if __name__ == '__main__':
    main()
