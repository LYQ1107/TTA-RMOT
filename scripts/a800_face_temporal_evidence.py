"""Isolate real historical pixels from a duplicate-current-frame montage on paid questions."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard
from flex_uda.presence.predictions import seal_mask, verify_predictions
from flex_uda.teacher.peripheral_foveal_views import (
    EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, _draw_foveal_crop, images_sha, request_key,
)
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_matched_visual_control import scheduled
from scripts.a800_face_prefix_pilot import CASES, ROOT, stream
from scripts.a800_face_stream25 import cases, read, PUBLIC, V6
from scripts.a800_face_stream25_kd import FRESH

OUT = V6.parent / 'face_temporal_evidence_20261201'
ARMS = ('DUPLICATE', 'HISTORY')
NOTE = ' Image 2 has two target crops side by side: the left is the reference and the right is the current observation.'


def panel(left, right):
    joined = Image.new('RGB', (320, 320), (128, 128, 128))
    for i, im in enumerate((left, right)):
        joined.paste(im.convert('RGB').resize((160, 160), Image.Resampling.BICUBIC), (160*i, 80))
    return joined


def contract():
    first = Image.new('RGB', (90, 120), (255, 0, 0))
    now = Image.new('RGB', (40, 40), (0, 0, 255))
    before, control = np.asarray(panel(first, now)), np.asarray(panel(now, now))
    assert before.shape == control.shape == (320, 320, 3)
    assert np.all(before[:, 160:] == control[:, 160:])
    assert np.count_nonzero((before != control).any(axis=-1)) == 160*160


class PairedTeacher:
    def __init__(self, folder, arm, rows, batches):
        self.folder, self.arm = folder, arm
        self.original = {r['key']: r for r in rows}
        self.batches = {b['frame']: b for b in batches}
        self.trace = []
        self.client = None

    def render(self, client, req, frame, images, prompt, clip):
        prior = min(clip['causal_frames'])
        assert max(clip['causal_frames']) <= frame
        eligible = clip['route'] == 'DORSAL_EGO_KINEMATIC' and prior < frame
        if eligible:
            assert len(images) == 2
            current = images[1]
            left = current
            if self.arm == 'HISTORY':
                video_key = req['target'], req['video_id']
                obs = client.views.observations[video_key, prior, req['track_id']]
                left = _draw_foveal_crop(client.views.frame(video_key, prior)[0], obs, client.views.upstream,
                                         image_size=320, margin_ratio=.2, draw_inner_box=False)
            images = [images[0], panel(left, current)]
            prompt += NOTE

        return images, prompt, eligible, dict(first_frame=prior)

    def ask(self, spec, requests):
        if self.client is None:
            self.client = PeripheralFovealTeacher(ROOT, [spec], self.folder/'teacher.sqlite', pf_mode='FACE_V6')
        else:
            self.client.set_videos([spec])
        client = self.client
        frame = requests[0]['frame_id']
        original_batch = self.batches[frame]
        before, after, input_images, prompts, audit = [], [], [], [], []
        for req in requests:
            assert req['frame_id'] == frame
            key, images, prompt, info = client.prepare(req)
            before.append(key)
            clip = info['clip']
            images, prompt, eligible, details = self.render(client, req, frame, images, prompt, clip)
            if eligible:
                key = request_key(dict(info['input'], visual=images_sha(images), prompt=prompt))
            after.append(key)
            input_images.append(images)
            prompts.append(prompt)
            audit.append(dict(eligible=eligible, **details, query=req['query_id'], track=req['track_id'],
                              visual_sha=images_sha(images), causal_frames=clip['causal_frames']))
        assert before == original_batch['keys']
        reused = before == after
        if reused:
            logits = original_batch['logits']
            probs = [self.original[k]['probability'] for k in before]
            sec = 0.
        else:
            batch = client.backend.forward(input_images, prompts)
            assert len(batch) == len(requests)
            assert all(r['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA and r['batch_size'] == len(batch) for r in batch)
            probs = [r['yes_probability'] for r in batch]
            logits = [[r['yes_logit'], r['no_logit']] for r in batch]
            sec = batch[0]['batch_forward_seconds']
        self.trace.append(dict(frame=frame, before=before, after=after, inputs=audit, reused=reused,
                               logits=logits, probs=probs, seconds=sec))
        return [dict(request_id=k, clip=dict(causal_frames=d['causal_frames']), yes_probability=p, cache_hit=reused)
                for k, d, p in zip(after, audit, probs)]


def generate(pair, video=None, teacher_type=PairedTeacher, ranker_hook=None):
    import torch
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    guard = generation_guard()
    video = video or dict(CASES)[pair]
    case = next(c for c in cases() if c['pair'] == pair and c['evaluated_video'] == video)
    src = FRESH/pair/video
    base = read(src/'sealed.json')
    assert base['answers_sha'] == file_sha(src/'answers.jsonl') and base['batches_sha'] == file_sha(src/'batches.json')
    assert not base['cost']['cache_hits'] and not base['GT_open_attempts']
    answers = [json.loads(line) for line in (src/'answers.jsonl').read_text().splitlines()]
    ranker = scheduled(answers, read(Path(case['temporal_queries']))['queries'])
    if ranker_hook is not None:
        ranker = ranker_hook(ranker, answers, case)
    kwargs = dict(ranker_class=ranker, external_budget=False)
    old_scores, _, _ = stream(case, None, src, journal=answers, **kwargs)
    assert np.array_equal(old_scores > 0, np.load(src/'scores.npy') > 0)
    md = subset_metadata(case['target'], video)
    for name in ARMS:
        folder = OUT/pair/video/name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder/'sealed.json').exists():
            verify_predictions(folder)
            continue
        teacher = teacher_type(folder, name, answers, read(src/'batches.json'))
        scores, result, stats = stream(case, teacher, folder, **kwargs)
        assert len(result) == len(answers) == stats['actual_calls']
        teacher.client.close()
        atomic_json(folder/'batches.json', teacher.trace)
        seal_mask(folder, md, scores.ravel()>0, target=case['target'], model=PAIRS[pair][0], method=name,
                  GT_open_attempts=len(guard))
        assert not guard
        atomic_json(folder/'sealed.json', dict(batch_sha=file_sha(folder/'batches.json'), inherited=base['answers_sha'],
                    GT_open_attempts=0, weight_sha=EXPECTED_WEIGHT_SHA, stats=stats))
        del teacher


def evaluate(filename="face_temporal_evidence_20261201.json"):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
    tasks = []
    for pair, video in CASES:
        for name in ARMS:
            folder = OUT/pair/video/name
            assert read(folder/'sealed.json')['batch_sha'] == file_sha(folder/'batches.json')
            verify_predictions(folder)
            tasks.append(dict(pair=pair, video=video, method=name, folder=str(folder)))
    atomic_json(OUT/'all_sealed_before_GT.json', dict(tasks=tasks))
    evaluate_many(tasks, max_workers=4)
    results = {}
    for pair, video in CASES:
        target = PAIRS[pair][1]
        md = subset_metadata(target, video)['videos'][video]
        obs = np.asarray(md['observations'])
        mot = np.asarray([line.split(',')[:6] for line in md['lines']], dtype=float)
        boxes = mot[:, 2:].copy()
        boxes[:, 2:] += boxes[:, :2]
        gt, labelled = {}, []
        record = dict(arms={})
        for name in ARMS:
            folder = OUT/pair/video/name
            trace = read(folder/'batches.json')
            info = [row for batch in trace for row in batch['inputs'] if row['eligible']]
            out = {}
            for b in trace:
                for row, prob in zip(b['inputs'], b['probs']):
                    if not row['eligible']:
                        continue
                    q, f = row['query'], b['frame']
                    if q not in gt:
                        gt[q] = load_eval_gt(gt_root(target), video, q)
                    ids = np.flatnonzero(obs[:,0] == f)
                    true = [box for _,box in gt[q].get(int(mot[ids[0],0]), [])]
                    matches = matched_pairs(overlaps(boxes[ids], true), list(range(len(ids))))
                    positive = row['track'] in {int(obs[ids[i],1]) for i in matches}
                    out[(q,f,row['track'])] = (positive,prob)
            labelled.append(out)
            group = {}
            for is_pos in (False, True):
                probs = [p for y,p in out.values() if y == is_pos]
                group[str(is_pos)] = dict(n=len(probs), mean=float(np.mean(probs)) if probs else None,
                                          wrong=sum((p>=.5)!=is_pos for p in probs))
            record['arms'][name] = dict(HOTA=read(folder/'official_completion.json')['HOTA_unrounded'],
                    opportunities=len(info), new_calls=sum(len(b['inputs']) for b in trace if not b['reused']),
                    logical=sum(len(b['inputs']) for b in trace), forward_seconds=sum(b['seconds'] for b in trace),
                    groups=group, evidence_sha=file_sha(folder/'batches.json'))
        assert labelled[0].keys() == labelled[1].keys()
        record['original']=read(FRESH/pair/video/'DIRECT'/'official_completion.json')['HOTA_unrounded']
        record['delta']=record['arms'][ARMS[1]]['HOTA']-record['arms'][ARMS[0]]['HOTA']
        results[pair+'/'+video] = record
    atomic_json(PUBLIC/filename,dict(results=results, GT_open_attempts=0))
    print(results,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract','generate','evaluate'))
    parser.add_argument('--pair', choices=dict(CASES))
    args = parser.parse_args()
    if args.phase == 'contract':
        contract()
    elif args.phase == 'generate':
        generate(args.pair)
    else:
        evaluate()
