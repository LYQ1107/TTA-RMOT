"""Remove only the computed world-motion clause from registered FACE questions."""
import argparse
import json
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard
from flex_uda.presence.predictions import seal_mask
from flex_uda.teacher.peripheral_foveal_views import (
    EXPECTED_WEIGHT_SHA, PF_EGO_ROUTED_PROMPT, PeripheralFovealTeacher, request_key,
)
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_gaze_replay import journal
from scripts.a800_face_matched_visual_control import (
    ORIGINAL_READOUT, PUBLIC, THIRD, V6, read, scheduled, stream,
)
from scripts.a800_foveated_route1_v6_primary import ROOT

VIDEO = '0005'
PAIR = 'C2'
FOLDER = V6.parent / 'face_motion_wording_20261130' / PAIR / VIDEO
SOURCE = THIRD / PAIR / VIDEO
ORIGINAL = ORIGINAL_READOUT / 'COSTED' / PAIR / VIDEO


class PreparedTeacher(PeripheralFovealTeacher):
    def prepare(self, req):
        return self.batch_inputs[(req['query_id'], req['track_id'])]


class MotionAblation:
    def __init__(self, rows):
        self.rows = {(r['frame_id'], r['query_id'], r['track_id']): r for r in rows}
        self.client = None
        self.audit = []

    def ask(self, spec, requests):
        if self.client is None:
            self.client = PreparedTeacher(ROOT, [spec], FOLDER / 'teacher.sqlite', pf_mode='FACE_V6')
        else:
            self.client.set_videos([spec])
        self.client.batch_inputs = {}
        answers, pending = [], []
        for i, req in enumerate(requests):
            original_key, images, prompt, info = PeripheralFovealTeacher.prepare(self.client, req)
            row = self.rows[req['frame_id'], req['query_id'], req['track_id']]
            assert original_key == row['key']
            assert max(info['clip']['causal_frames']) <= req['frame_id']
            cue = info['clip'].get('ego_info', {}).get('text', '')
            keep, delimiter, _ = cue.partition(', world_motion=')
            self.audit.append(dict(frame=req['frame_id'], query=req['query_id'], track=req['track_id'],
                                   changed=bool(delimiter), source_probability=row['probability'],
                                   visual_sha=info['input']['visual'], source_key=original_key))
            if delimiter:
                assert prompt == PF_EGO_ROUTED_PROMPT.format(causal_cue=cue, expression=req['query_text'])
                neutral = PF_EGO_ROUTED_PROMPT.format(causal_cue=keep, expression=req['query_text'])
                info['input'] = dict(info['input'], prompt=neutral)
                key = request_key(info['input'])
                assert key != original_key
                self.client.batch_inputs[(req['query_id'], req['track_id'])] = key, images, neutral, info
                pending.append((i, req))
                answers.append(None)
            else:
                answers.append(dict(request_id=original_key, yes_probability=row['probability'],
                                    clip=info['clip'], cache_hit=True))
        if pending:
            for (i, _), result in zip(pending, self.client.ask_many([req for _, req in pending])):
                assert result['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA
                answers[i] = result
        self.client.batch_inputs = {}
        return answers


def generate():
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    torch.cuda.set_per_process_memory_fraction(.17)
    guard = generation_guard()
    FOLDER.mkdir(parents=True, exist_ok=True)
    receipt = read(SOURCE / 'receipt.json')
    assert receipt['GT_open_attempts'] == 0 and receipt['answers_sha256'] == file_sha(SOURCE / 'answers.jsonl')
    rows = journal(SOURCE)
    case = next(c for c in read(V6 / 'registration.json')['cases'] if (c['pair'], c['evaluated_video']) == (PAIR, VIDEO))
    ranker = scheduled(rows, read(Path(case['temporal_queries']))['queries'])
    scores, _, _ = stream(case, None, FOLDER, journal=rows, ranker_class=ranker)
    assert np.array_equal(scores, np.load(ORIGINAL / 'scores.npy'))
    teacher = MotionAblation(rows)
    scores, records, stats = stream(case, teacher, FOLDER, ranker_class=ranker)
    cost = teacher.client.close()
    assert stats['actual_calls'] == len(rows) == len(teacher.audit) == 473
    assert cost['logical_calls'] == sum(r['changed'] for r in teacher.audit)
    for a, rec in zip(teacher.audit, records):
        a.update(new_probability=rec['probability'], new_key=rec['key'])
    paired = FOLDER / 'paired.jsonl'
    paired.write_text(''.join(json.dumps(row) + '\n' for row in teacher.audit))
    md = subset_metadata(PAIRS[PAIR][1], VIDEO)
    seal_mask(FOLDER, md, scores.ravel() > 0, target=PAIRS[PAIR][1], model=PAIRS[PAIR][0],
              method='WITHOUT_MOTION_WORDS', GT_open_attempts=len(guard))
    assert not guard
    atomic_json(FOLDER/'sealed.json', dict(cost=cost, calls=len(rows), stats=stats, paired_sha=file_sha(paired),
                                          original_sha=receipt['answers_sha256'], GT_open_attempts=len(guard)))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
    receipt = read(FOLDER/'sealed.json')
    assert file_sha(FOLDER/'paired.jsonl') == receipt['paired_sha']
    evaluate_many([dict(pair=PAIR, video=VIDEO, method='WITHOUT_MOTION_WORDS', folder=str(FOLDER))], max_workers=1)
    md = subset_metadata(PAIRS[PAIR][1], VIDEO)['videos'][VIDEO]
    obs = np.array(md['observations'])
    mot = np.array([line.split(',')[:6] for line in md['lines']], dtype=float)
    boxes = mot[:, 2:].copy()
    boxes[:, 2:] += boxes[:, :2]
    truths, outcomes = {}, []
    for row in (json.loads(s) for s in (FOLDER/'paired.jsonl').read_text().splitlines()):
        if not row['changed']:
            continue
        q, frame = row['query'], row['frame']
        if q not in truths:
            truths[q] = load_eval_gt(gt_root(PAIRS[PAIR][1]), VIDEO, q)
        ids = np.flatnonzero(obs[:, 0] == frame)
        target_frames = np.unique(mot[ids, 0])
        assert len(target_frames) == 1
        gt = [b for _, b in truths[q].get(int(target_frames[0]), [])]
        matches = matched_pairs(overlaps(boxes[ids], gt), list(range(len(ids))))
        y = row['track'] in {int(obs[ids[i], 1]) for i in matches}
        outcomes.append([y, row['source_probability'], row['new_probability']])
    a = np.asarray(outcomes)
    groups = {}
    for label in [0, 1]:
        part = a[a[:, 0] == label, 1:]
        groups[str(label)] = dict(n=len(part), errors_at_half=((part >= .5) != label).sum(0).tolist(),
                                  brier=((part-label)**2).mean(0).tolist() if len(part) else None)
    result = dict(video=VIDEO, pair=PAIR, calls=receipt['calls'], changed=len(outcomes), teacher=receipt['cost'],
                  GT_open_attempts=receipt['GT_open_attempts'], paired_sha=receipt['paired_sha'],
                  original_HOTA=read(ORIGINAL/'official_completion.json')['HOTA_unrounded'],
                  neutral_HOTA=read(FOLDER/'official_completion.json')['HOTA_unrounded'],
                  error_order=['original_motion_text','without_motion_text'], changed_questions_by_GT=groups,
                  predictions=str(FOLDER))
    atomic_json(PUBLIC/'face_motion_wording_20261130.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['generate', 'evaluate'])
    generate() if p.parse_args().phase == 'generate' else evaluate()
