"""Extract frozen foveal representations and replay purchases in causal order."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from flex_uda.active.identity_edge import student_probability
from scripts.a800_face_point_glance import WORD, PAIRS
from scripts.a800_face_measured_crop import (
    EXPECTED_WEIGHT_SHA, OUT as PRIOR, REPO, PeripheralFovealTeacher, admit, atomic_json,
    configure_worker, file_sha, generation_guard, inputs, read,
)

OUT = PRIOR.parent / 'face_foveal_embedding_20261201'
METHODS = ('STUDENT', 'SAME_ID', 'RGB', 'QWEN', 'SHUFFLED', 'RECURSIVE')


def normalize(rows):
    rows = rows - np.mean(rows, axis=0)
    return rows / np.maximum(1e-8, np.linalg.norm(rows, axis=1, keepdims=True))


def embedding_path(frame):
    return OUT / 'features' / frame['target'] / frame['video'] / f"{frame['t']}.npz"


@torch.inference_mode()
def encode(backend, crops):
    predictions = []
    total_tokens = 0
    torch.cuda.synchronize()
    start = perf_counter()
    for j in range(0, len(crops), 4):
        batch = backend.processor.image_processor(crops[j:j+4], return_tensors='pt')
        pixels = batch['pixel_values'].to(backend.device)
        grid = batch['image_grid_thw'].to(backend.device)
        visual, _ = backend.model.model.get_image_features(pixels, grid)
        # Accumulate the mean in FP32, with exactly one vector per candidate.
        predictions.append(torch.stack([x.float().mean(dim=0) for x in visual]).cpu().numpy())
        total_tokens += sum(len(x) for x in visual)
    torch.cuda.synchronize()
    return np.vstack(predictions), perf_counter() - start, total_tokens


def feature_worker(shard):
    configure_worker()
    guard = generation_guard()
    frames, entries = inputs()
    plan = read(OUT/'plan.json')
    teacher = PeripheralFovealTeacher(REPO, [], OUT/f'worker_{shard}.sqlite', pf_mode='FACE_V6')
    assert teacher.backend.weight_sha == EXPECTED_WEIGHT_SHA
    backend = teacher.backend
    hashes, cost = {}, Counter()
    for i in plan['shards'][str(shard)]:
        start = perf_counter()
        f = frames[i]
        path = embedding_path(f)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            hashes[str(path)] = file_sha(path)
            continue
        src = Path(f['image'])
        assert file_sha(src) == f['image_sha']
        with Image.open(src) as loaded:
            im = loaded.convert('RGB')
        ids = f['track_ids']
        boxes = entries[f['queries'][0]['id']]['boxes']
        assert all(entries[q['id']]['boxes'] == boxes and entries[q['id']]['track_ids'] == ids for q in f['queries'])
        crops = [backend.upstream['crop_with_margin'](im, box, .2, None, 8).resize((320,320)) for box in boxes]
        rgb = normalize(np.array([np.asarray(im.resize((4,4), Image.Resampling.BOX)).ravel() for im in crops], 'float32'))
        torch.cuda.reset_peak_memory_stats()
        features, secs, tokens = encode(backend, crops)
        backend.check_versions()
        qwen = normalize(features)
        wall = perf_counter() - start
        assert np.isfinite(qwen).all() and len(qwen) == len(ids)
        np.savez_compressed(path, ids=np.asarray(ids), rgb=rgb, qwen=qwen, image=f['image_sha'],
                            wall=wall, vision=secs, tokens=tokens, peak=torch.cuda.max_memory_allocated())
        hashes[str(path)] = file_sha(path)
        cost.update(crops=len(ids), wall=wall, vision=secs, tokens=tokens)
    frozen = backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(OUT/f'feature_{shard}.json', dict(hashes=hashes, cost=cost, gt=len(guard), frozen=frozen))


def features():
    guard = generation_guard()
    frames, _ = inputs()
    OUT.mkdir(exist_ok=True)
    cards, snapshot = admit()
    cards = cards[:6]
    assert cards
    shards = {str(i): [] for i in range(len(cards))}
    work = np.zeros(len(cards), dtype=int)
    for i in sorted(range(len(frames)), key=lambda i: -len(frames[i]['track_ids'])):
        n = int(np.argmin(work))
        shards[str(n)].append(i)
        work[n] += len(frames[i]['track_ids'])
    atomic_json(OUT/'plan.json', dict(shards=shards, cards=cards, admission=snapshot, cap=.16))

    def job(n):
        with (OUT/f'feature_{n}.log').open('a') as stream:
            subprocess.run([sys.executable, '-m', 'scripts.a800_face_foveal_embedding', 'worker', str(n)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=cards[n]),
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(job, range(len(cards))))
    hashes = {}
    for i in range(len(cards)):
        rc = read(OUT/f'feature_{i}.json')
        assert rc['gt'] == 0 and rc['frozen']['frozen_parameters_unchanged']
        hashes.update(rc['hashes'])
    assert len(hashes) == len(frames) and not guard
    assert all(file_sha(Path(path)) == sha for path, sha in hashes.items())
    atomic_json(OUT/'feature_seal.json', dict(files=hashes, gt=len(guard), plan=file_sha(OUT/'plan.json')))


def forecast(prior, ids, vectors, memory, strength):
    """Predict exclusively with records from earlier frames of the same expression."""
    offsets = {track: residual for track, residual, _ in memory}
    same = np.clip(prior + np.array([.5 * offsets.get(track, 0.) for track in ids]), 0, 1)
    correction = np.zeros((3, len(ids)))
    if memory:
        old_tracks = np.array([i for i, _, _ in memory])
        allowed = np.asarray(ids)[:, None] != old_tracks
        residuals = np.array([r for _, r, _ in memory])
        for k, emb in enumerate(vectors):
            ref = np.vstack([record[k] for _, _, record in memory])
            weights = np.maximum(emb @ ref.T, 0.)**4 * allowed
            correction[k] = (weights @ residuals)/(1 + weights.sum(axis=1))
    pred = np.vstack((prior, same, same + correction, same + strength * correction[1]))
    return np.clip(pred, 0, 1), correction[1]


def audited_forecast():
    guard = generation_guard()
    seal = read(OUT/'feature_seal.json')
    fs, entries = inputs()
    grouped = defaultdict(list)
    for f in fs:
        grouped[f['target'],f['video']].append(f)
    original = read(WORD/'count_seal.json')
    hashes = {}
    for pair, (model, target) in PAIRS.items():
        for (dataset, video), frames in sorted(grouped.items()):
            if dataset != target:
                continue
            src = WORD/'count'/pair/(video+'.json')
            assert file_sha(src) == original['seals'][pair+'/'+video]
            masks = {q['key']: q['indices'][0] for q in read(src) if q['view']=='CROP'}
            memory = defaultdict(lambda: deque(maxlen=6))
            seen = defaultdict(set)
            numerator, denominator = 1., 2.
            rows = []
            for f in sorted(frames, key=lambda f: f['t']):
                path = embedding_path(f)
                assert seal['files'][str(path)] == file_sha(path)
                with np.load(path) as b:
                    ids, rgb, qwen = b['ids'], b['rgb'], b['qwen']
                    assert b['image'].item() == f['image_sha'] and ids.tolist() == f['track_ids']
                order = np.argsort(ids)
                shuffled = np.empty_like(qwen)
                shuffled[order] = qwen[np.roll(order,-1)]
                vectors = (rgb, qwen, shuffled)
                strength = float(np.clip(numerator/denominator, 0, 1))
                offers = []
                for q in sorted(f['queries'], key=lambda x: x['query']):
                    key = q['id']
                    name = q['query']
                    entry = entries[key]
                    assert entry['track_ids'] == ids.tolist()
                    parent = np.isin(np.arange(len(ids)), masks[key])
                    prob = student_probability(parent, expit(np.array(entry['margins'][model])))
                    j = int(np.lexsort((ids, abs(prob-.5)))[0])
                    pred, delta = forecast(prob, ids, vectors, memory[name], strength)
                    rows.append(dict(key=key, q=name, t=f['t'], frame=f['frame'], track=ids.tolist(), j=j,
                                     parent=parent.tolist(), method=pred.tolist(), strength=strength,
                                     unseen=np.isin(ids, list(seen[name]), invert=True).tolist()))
                    offers.append((key, name, j, prob, pred[1,j], delta[j]))
                for key, name, j, prior, same, delta in offers:
                    paid = float(entries[key]['probabilities']['TEACHER_CROP'][j])
                    memory[name].append((ids[j], paid-prior[j], [v[j] for v in vectors]))
                    seen[name].add(ids[j])
                    numerator += delta*(paid-same)
                    denominator += delta**2
            result = OUT/'forecast'/pair/(video+'.json')
            result.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(result, rows)
            hashes[str(result)] = file_sha(result)
    assert not guard and len(hashes) == 2*len(grouped)
    atomic_json(OUT/'before_GT.json', dict(files=hashes, gt=len(guard), feature_seal=file_sha(OUT/'feature_seal.json')))


def contract():
    ids = np.array([1,2,3])
    base = np.array([.3,.4,.6])
    emb = np.array([[1.,0.],[1.,0.],[0.,1.]])
    norm = normalize(emb)
    np.testing.assert_allclose(np.linalg.norm(norm, axis=1), 1.)
    memory = [(ids[0], .6, [emb[0]]*3)]
    pred, delta = forecast(base, ids, (emb,emb,emb), memory, .5)
    np.testing.assert_allclose(pred[1], [.6,.4,.6])
    np.testing.assert_allclose(delta, [0,.3,0])
    np.testing.assert_allclose(pred[-1], [.6,.55,.6])
    np.testing.assert_array_equal(forecast(base,ids,(emb,emb,emb),[],.5)[0], np.broadcast_to(base,(6,3)))


if __name__ == '__main__':
    contract()
    if sys.argv[1] == 'worker':
        feature_worker(int(sys.argv[2]))
    elif sys.argv[1] == 'features':
        features()
    elif sys.argv[1] == 'forecast':
        audited_forecast()
