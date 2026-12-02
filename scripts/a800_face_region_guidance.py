"""Matched frozen-teacher probe of decoder attention toward a candidate region."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from flex_uda.teacher.branch_foveal_views import expand_placeholders
from flex_uda.teacher.visual_prefix import readout, token_sha
from scripts.a800_face_probability_sampling import generation_guard
from scripts.a800_face_shared_region import (EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher,
                                                ROOT, admit, configure_worker, encode, resize)
from scripts.a800_face_token_attention import OUT as INPUT, PUBLIC
from scripts.a800_face_track_allocation import atomic_json, file_sha, read
from scripts.a800_face_transfer_dense_probe import runtime

NAME = 'face_region_guidance_20261202'
OUT = INPUT.parent / NAME
ARMS = ('BASE', 'FOCUS', 'WRONG')
MODELS = {'Dance': ('V2-best', 'LaMOT-best'),
          'KITTI-V2': ('Dance-best', 'LaMOT-best'),
          'SportsMOT': ('V2-best', 'Dance-best')}
PROMPT = ('Image 1 shows the full scene. Image 2 is a close-up of the object at normalized '
          'center ({x:.3f}, {y:.3f}) in Image 1. Does that object match {query}? Answer Yes or No.')


def digest(s):
    return sha256(s.encode()).hexdigest()


def regions(boxes, rows, cols):
    """Choose equal-size, disjoint regions near two bounding-box centers."""
    xy = (np.indices((rows, cols))[[1, 0]].reshape(2, -1).T + .5) / [cols, rows]
    start, end = boxes[:, :2], boxes[:, 2:]
    center = (start + end) / 2
    span = np.maximum(end-start, [1/cols, 1/rows])
    distance = (((xy[None] - center[:, None]) / span[:, None])**2).sum(2)
    # Partition by proximity to the two centers in image space.
    owned = ((((xy[None] - center[:, None]) * [cols, rows])**2).sum(2)).argmin(0)
    areas = ((end - start).prod(1) * rows * cols)
    count = min(max(1, round(float(min(areas)))), 16, *(np.bincount(owned, minlength=2)))
    if count:
        return [np.lexsort((np.arange(len(xy)), distance[j], owned != j))[:count].tolist() for j in range(2)]
    closest = np.argsort(distance, axis=1, kind='stable')
    a, b = closest[:, 0]
    if a == b:
        b = closest[1, 1]
    return [[int(a)], [int(b)]]


def masks(valid, visual, scene_tokens, region_indices, strength):
    n, length = valid.shape
    key = torch.arange(length, device=valid.device)
    allowed = valid[:, None, None, :] & (key[None, None, None, :] <= key[None, None, :, None])
    base = torch.where(allowed, 0., torch.finfo(torch.bfloat16).min).to(torch.bfloat16)
    slots = torch.stack([x.nonzero().flatten()[:scene_tokens] for x in visual])
    results = {'BASE': base}
    for mode, columns in [('FOCUS', region_indices), ('WRONG', region_indices[::-1])]:
        b = base.clone()
        b[torch.arange(n, device=valid.device)[:, None], 0, -1,
          slots.gather(1, torch.as_tensor(columns, device=valid.device))] = strength
        results[mode] = b
    return results


def contract():
    r = regions(np.array([[0, 0, .5, .5], [.5, .5, 1, 1]]), 4, 4)
    assert r == [[0, 1, 4, 5], [10, 11, 14, 15]]
    valid = torch.tensor([[False, True, True, True, True], [True]*5])
    vis = torch.tensor([[False, True, True, False, False], [True, True, False, False, False]])
    modes = masks(valid, vis, 2, [[0], [1]], math.log(4))
    assert modes['FOCUS'][:, 0, -1].argmax(1).tolist() == [1, 1]
    assert modes['WRONG'][:, 0, -1].argmax(1).tolist() == [2, 0]
    assert torch.equal(modes['FOCUS'][:, :, :-1], modes['BASE'][:, :, :-1])
    assert modes['FOCUS'][0, 0, -1, 0] < -1e30 and modes['BASE'][1, 0, 0, 1] < -1e30
    assert all(torch.equal(m, modes['BASE']) for m in masks(
        valid, vis, 2, [[0], [1]], 0).values())
    print('region ownership, swap symmetry, padding, causal mask, and zero-bias parity passed')


def plan():
    guard = generation_guard()
    manifest = INPUT/'inputs.json'
    h = file_sha(manifest)
    assert h == read(INPUT/'input_seal.json')['inputs']
    lookup = {x['list_id']: x for x in runtime()}
    by = defaultdict(list)
    for frame in read(manifest):
        if len(frame['track_ids']) >= 2:
            by[frame['target'], frame['video']].append(frame)
    selected = []
    for (target, video), frames in sorted(by.items()):
        frames.sort(key=lambda f: f['frame'])
        for j in np.unique(np.rint(np.linspace(0, len(frames)-1, min(4, len(frames)))).astype(int)):
            frame = frames[j]
            model = MODELS[target][j % 2]
            top = min(frame['queries'], key=lambda r: (-max(lookup[r['id']]['margins'][model]), r['id']))
            rest = [r for r in frame['queries'] if r != top]
            qrs = [top] + sorted(rest, key=lambda r: digest(r['id']))[:1]
            ids = frame['track_ids']
            for q in qrs:
                vals = lookup[q['id']]
                assert ids == vals['track_ids']
                ix = np.lexsort((ids, -np.asarray(vals['margins'][model])))[:2].tolist()
                q.update(indices=ix, model=model)
            selected.append(dict(frame, queries=qrs))
    OUT.mkdir(exist_ok=True, parents=True)
    assert not guard and len(by) == 24
    atomic_json(OUT/'plan.json', dict(source=h, frames=selected, GT_open_attempts=0))
    print(Counter(f['target'] for f in selected), sum(len(f['queries']) for f in selected), flush=True)


def sync(backend):
    torch.cuda.synchronize(backend.device)
    return perf_counter()


def pack(backend, scene, crops, prompts):
    processor = backend.processor
    model = backend.model.model
    visual_marker = backend.model.config.image_token_id
    dummy = Image.new('RGB', (1, 1))
    messages = [[dict(role='user', content=[dict(type='image', image=dummy),
        dict(type='image', image=dummy), dict(type='text', text=p)])] for p in prompts]
    texts = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    raw = processor.tokenizer(texts, add_special_tokens=False)['input_ids']
    sequences = [expand_placeholders(t, visual_marker, [len(scene.tokens), len(c.tokens)])
                 for t, c in zip(raw, crops, strict=True)]
    length = max(map(len, sequences))
    pad = processor.tokenizer.pad_token_id
    ids = scene.grid.new_tensor([[pad]*(length-len(s))+s for s in sequences])
    valid = ids.ne(pad)
    grid = torch.cat([v.grid for crop in crops for v in (scene, crop)])
    features = torch.cat([v.tokens for crop in crops for v in (scene, crop)])
    deep = [torch.cat([v.deep[k] for crop in crops for v in (scene, crop)])
            for k in range(len(scene.deep))]
    emb = model.get_input_embeddings()(ids)
    visual_pos, _ = model.get_placeholder_mask(ids, emb, image_features=features)
    pos, _ = model.get_rope_index(ids, grid, attention_mask=valid)
    emb = emb.masked_scatter(visual_pos, features.to(emb))
    return emb, visual_pos[..., 0], valid, pos, deep, sequences


def inputs_for(backend, im, boxes):
    scene = resize(im, 448)
    c = np.clip(np.asarray(boxes), 0, 1)
    pixels = c * [im.width, im.height, im.width, im.height]
    wh = pixels[:, 2:] - pixels[:, :2]
    assert (wh > 0).all()
    crops = [backend.upstream['crop_with_margin'](im, [*xy, *size], .20, None, 8).resize(
        (320, 320), Image.Resampling.BICUBIC) for xy, size in zip(pixels[:, :2], wh, strict=True)]
    return scene, crops, c


@torch.inference_mode()
def score(backend, scene, crops, boxes, phrase, order, parity):
    s = sync(backend)
    visual_tokens = len(scene.tokens) + sum(len(x.tokens) for x in crops)
    prompts = [PROMPT.format(x=x, y=y, query=json.dumps(phrase, ensure_ascii=False))
               for x, y in (boxes[:, :2] + boxes[:, 2:]) / 2]
    emb, visual, valid, pos, deep, seq = pack(backend, scene, crops, prompts)
    _, gh, gw = scene.grid[0].tolist()
    merge = backend.processor.image_processor.merge_size
    indexes = regions(boxes, gh//merge, gw//merge)
    sec = sync(backend)-s
    model = backend.model.model.language_model

    def run(mask):
        h = model(inputs_embeds=emb, position_ids=pos, attention_mask=mask, use_cache=False,
                  visual_pos_masks=visual, deepstack_visual_embeds=deep).last_hidden_state
        return readout(backend, h[:, -1, :])

    def hooked(mask):
        # Scope the bias to the readout query in the final four layers.
        def add_bias(_layer, args, kwargs):
            kwargs['attention_mask'] = mask
            return args, kwargs
        handles = [layer.self_attn.register_forward_pre_hook(add_bias, with_kwargs=True)
                   for layer in model.layers[-4:]]
        try:
            return run(valid)
        finally:
            for handle in handles:
                handle.remove()

    result = {}
    proof = None
    arm_masks = masks(valid, visual, len(scene.tokens), indexes, math.log(4))
    for arm in order:
        start = sync(backend)
        vals = hooked(arm_masks[arm])
        elapsed = sync(backend)-start
        result[arm] = dict(values=vals, seconds=elapsed)
    if parity:
        def error(a, b):
            return max(abs(x[k]-y[k]) for x,y in zip(a,b,strict=True) for k in ('yes','no'))
        native_drift = error(run(valid), result['BASE']['values'])
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            err = error(run(valid), hooked(arm_masks['BASE']))
        assert err <= .125, err
        proof = dict(same_math_backend_error=err, default_dispatch_drift=native_drift)
    return dict(result=result, preparation_seconds=sec, region=indexes, parity=proof,
                encoder_visual_tokens=visual_tokens, decoder_visual_tokens=visual_tokens+len(scene.tokens),
                token_sha=[token_sha(s) for s in seq])


def worker(shard):
    configure_worker()
    guard = generation_guard()
    path = OUT/'plan.json'
    m = read(path)
    weights = PeripheralFovealTeacher(ROOT, [], OUT/f'worker_{shard}.sqlite', pf_mode='FACE_V6')
    backend = weights.backend
    assert backend.weight_sha == EXPECTED_WEIGHT_SHA
    language = backend.model.model.language_model
    assert language.config._attn_implementation in ('sdpa', 'eager')
    rows = []
    frame_seconds = 0.
    start = perf_counter()
    for x, f in enumerate(m['frames']):
        if x % 2 != shard:
            continue
        t0 = perf_counter()
        file = Path(f['image'])
        assert file_sha(file) == f['image_sha'] and int(file.stem) == f['t']
        with Image.open(file) as image:
            im = image.convert('RGB')
        fs = perf_counter()-t0
        frame_seconds += fs
        for q in f['queries']:
            sec = sync(backend)
            sc, rgb, boxes = inputs_for(backend, im, np.asarray(f['boxes'])[q['indices']])
            scene = encode(backend, sc)
            crops = [encode(backend, pic) for pic in rgb]
            encoding = sync(backend)-sec
            j = len(rows) % len(ARMS)
            a = score(backend, scene, crops, boxes, q['text'], ARMS[j:]+ARMS[:j], not rows)
            rows.append(dict(a, list_id=q['id'], indices=q['indices'], image_sha=f['image_sha'],
                             target=f['target'], video=f['video'], image_frame=f['t'],
                             encoding_seconds=encoding, frame_seconds=fs/len(f['queries'])))
    final = backend.seal_frozen()
    weights.close()
    assert not guard and rows
    dest = OUT/f'responses_{shard}.json'
    atomic_json(dest, dict(rows=rows, plan=file_sha(path), weight=final, GT_open_attempts=len(guard),
                          cache_hits=0, frame_seconds=frame_seconds, worker_seconds=perf_counter()-start,
                          peak_bytes=torch.cuda.max_memory_allocated(),
                          attention=language.config._attn_implementation))
    print(shard, len(rows), file_sha(dest), flush=True)


def acquire():
    plan_file = OUT/'plan.json'
    cards, snapshot = admit()
    todo = [i for i in range(2) if not (OUT/f'responses_{i}.json').exists()]
    assert len(cards) >= len(todo)
    atomic_json(OUT/'admission_resume.json', dict(cards=dict(zip(todo,cards)), snapshot=snapshot, cap=.16))
    def run(shard_card):
        shard, card = shard_card
        with (OUT/f'worker_{shard}.log').open('w') as f:
            command = [sys.executable, '-m', 'scripts.a800_face_region_guidance', 'worker', '--shard', str(shard)]
            subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=card),
                           stdout=f, stderr=subprocess.STDOUT, check=True)
    s = perf_counter()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, zip(todo, cards)))
    files = [OUT/f'responses_{i}.json' for i in range(2)]
    parts = [read(f) for f in files]
    expected = {q['id']: (f['image_sha'], f['t'], q['indices']) for f in read(plan_file)['frames'] for q in f['queries']}
    actual = {r['list_id']: (r['image_sha'], r['image_frame'], r['indices']) for a in parts for r in a['rows']}
    assert expected == actual and len(actual) == sum(len(a['rows']) for a in parts)
    assert all(not a['GT_open_attempts'] and a['plan'] == file_sha(plan_file) for a in parts)
    atomic_json(OUT/'before_GT.json', dict(plan=file_sha(plan_file), files={str(f):file_sha(f) for f in files},
                GT_open_attempts=0, questions=len(actual)*2, acquire_seconds=perf_counter()-s))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
    seal_path = OUT/'before_GT.json'
    seal = read(seal_path)
    assert not seal['GT_open_attempts'] and seal['plan'] == file_sha(OUT/'plan.json')
    lookup = {x['list_id']: x for x in runtime()}
    gt = {}
    results = defaultdict(list)
    workers = []
    for path, h in seal['files'].items():
        assert file_sha(Path(path)) == h
        raw = read(Path(path))
        workers.append({k: v for k, v in raw.items() if k != 'rows'})
        for r in raw['rows']:
            f = lookup[r['list_id']]
            key = (f['target'], f['video'], f['query'])
            if key not in gt:
                gt[key] = load_eval_gt(gt_root(key[0]), *key[1:])
            boxes = np.asarray(f['boxes'], dtype=float)
            boxes[:, 2:] += boxes[:, :2]
            reference = gt[key].get(f['frame'], [])
            match = matched_pairs(overlaps(boxes, [b for _, b in reference]), list(range(len(boxes))))
            y = np.isin(r['indices'], list(match))
            out = {}
            for arm in ARMS:
                a = r['result'][arm]
                z = np.array([v['yes']-v['no'] for v in a['values']])
                p = expit(z)
                rank = np.sign(z[y][0]-z[~y][0])*.5+.5 if y.sum() == 1 else 0.
                out[arm] = [(2-y.sum()), ((p>.5) & ~y).sum(), y.sum(), ((p>.5) & y).sum(),
                            ((p-y)**2).sum(), float(y.sum()==1), rank, a['seconds'], 1.]
            results[key[:2]].append(out)
    domains = (*MODELS, 'ALL')
    metrics = {}
    def stats(a):
        neg, fp, pos, tp, brier, mixed, hits, seconds, n = a
        return dict(pairs=int(n), mixed=int(mixed), positives=int(pos), negatives=int(neg),
                    pair_accuracy=hits/mixed if mixed else None, brier=brier/(pos+neg),
                    recall=tp/pos if pos else None, fpr=fp/neg if neg else None,
                    forward_seconds=seconds, seconds_per_pair=seconds/n)
    for k in domains:
        videos = sorted(v for v in results if k=='ALL' or k==v[0])
        a = np.array([[np.sum([r[arm] for r in results[v]],axis=0) for arm in ARMS] for v in videos])
        m = {arm: stats(a[:,j,:].sum(0)) for j, arm in enumerate(ARMS)}
        rs = np.random.RandomState(0)
        groups = [[i for i, v in enumerate(videos) if v[0]==t] for t in MODELS]
        boot = np.concatenate([rs.choice(g, size=(2000,len(g))) for g in groups if g],axis=1)
        bs = a[boot].sum(1)
        comparisons = {}
        for control in ('BASE','WRONG'):
            j = ARMS.index(control)
            vals = {}
            for name, num, den in [('pair_accuracy',6,5), ('brier',4,None)]:
                denom = bs[:,:,den] if den is not None else bs[:,:,0]+bs[:,:,2]
                with np.errstate(divide='ignore', invalid='ignore'):
                    d = bs[:,1,num]/denom[:,1] - bs[:,j,num]/denom[:,j]
                finite = d[np.isfinite(d)]
                vals[name] = dict(delta=m['FOCUS'][name]-m[control][name] if m['FOCUS'][name] is not None else None,
                                  ci=np.quantile(finite,[.025,.975]).tolist() if len(finite) and len(videos)>4 else None,
                                  defined_bootstrap=len(finite))
            comparisons[control] = vals
        metrics[k] = dict(metrics=m, comparisons=comparisons, videos=len(videos))
    p = metrics['ALL']
    gate = all(p['comparisons'][c]['pair_accuracy']['delta'] >= .03 and p['comparisons'][c]['pair_accuracy']['ci'][0] > 0
               for c in ('BASE','WRONG')) and p['comparisons']['BASE']['brier']['delta'] <= 0
    combined = [r for path in seal['files'] for r in read(Path(path))['rows']]
    cost = {k: sum(r[k] for r in combined) for k in ('encoder_visual_tokens','decoder_visual_tokens',
            'preparation_seconds','encoding_seconds','frame_seconds')}
    atomic_json(PUBLIC/(NAME+'.json'), dict(metrics=metrics, workers=workers, gate=gate,
        response=seal, response_seal=file_sha(seal_path), cost=cost, GT_open_attempts=0))
    print(json.dumps(dict(gate=gate, metrics=metrics),indent=2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('command', choices=['contract', 'plan', 'acquire', 'worker', 'evaluate'])
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    if args.command == 'worker':
        worker(args.shard)
    else:
        globals()[args.command]()
