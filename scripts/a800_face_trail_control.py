"""Fixed-question removal of only the peripheral trajectory overlay."""
import argparse
import json
from pathlib import Path
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import generation_guard
from flex_uda.presence.predictions import seal_mask, verify_predictions
from flex_uda.teacher.peripheral_foveal_views import (
    EXPECTED_WEIGHT_SHA, PF_EGO_ROUTED_PROMPT, PeripheralFovealTeacher,
    _draw_peripheral_frame, images_sha, request_key,
)
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_motion_wording import PreparedTeacher, FOLDER as WORDING
from scripts.a800_face_kitti_prefix_confirmation import (
    COSTED, MODEL, TARGET, OUT as KITTI, PAIR, PUBLIC, REPLAY, V6, VIDEOS, read, task,
)
from scripts.a800_face_matched_visual_control import scheduled
from scripts.a800_face_gaze_replay import journal
from scripts.a800_face_prefix_pilot import ROOT, stream

OUT = V6.parent / 'face_trail_control_20261130'


def original(video):
    if video == '0005':
        return COSTED/PAIR/video, REPLAY/'COSTED'/PAIR/video
    root = KITTI/video/'COSTED'
    return root, root/'ABSOLUTE'


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class TrailIntervention:
    def __init__(self, baseline, folder, remove_words):
        self.baseline = {(r['frame'],r['query'],r['track']):r for r in baseline}
        self.folder = folder
        self.remove_words = remove_words
        self.client = None
        self.audit = []

    def ask(self, spec, requests):
        if self.client is None:
            self.client = PreparedTeacher(ROOT, [spec], self.folder/'teacher.sqlite', pf_mode='FACE_V6')
        else:
            self.client.set_videos([spec])
        client = self.client
        client.batch_inputs = {}
        pending, answers = [], []
        for i, req in enumerate(requests):
            key, images, prompt, info = PeripheralFovealTeacher.prepare(client, req)
            t, tid, q = req['frame_id'], req['track_id'], req['query_id']
            row = self.baseline[t,q,tid]
            assert key == row['source_key']
            assert max(info['clip']['causal_frames']) <= t
            if self.remove_words:
                cue = info['clip'].get('ego_info',{}).get('text','')
                pos, sep, _ = cue.partition(', world_motion=')
                if sep:
                    assert PF_EGO_ROUTED_PROMPT.format(causal_cue=cue,expression=req['query_text']) == prompt
                    prompt = PF_EGO_ROUTED_PROMPT.format(causal_cue=pos,expression=req['query_text'])
                info['input'] = dict(info['input'],prompt=prompt)
            assert request_key(info['input']) == row['reference_key']
            changed = False
            if info['clip'].get('has_trail',False):
                k = req['target'],req['video_id']
                clean, drawn = _draw_peripheral_frame(client.views.frame(k,t)[0],client.views.observations[k,t,tid],
                                                      max_side=client.periph_max_side,draw_trail=False)
                assert not drawn and len(images)==2
                images = [clean,images[1]]
                clean_sha = images_sha(images)
                changed = clean_sha != info['input']['visual']
                info['input'] = dict(info['input'],visual=clean_sha)
            key = request_key(info['input'])
            self.audit.append(dict(frame=t,query=q,track=tid,changed=changed,reference=row['reference'],
                                   reference_key=row['reference_key'],new_key=key))
            if changed:
                assert key != row['reference_key']
                client.batch_inputs[q,tid] = key,images,prompt,info
                pending.append((i,req))
                answers.append(None)
            else:
                assert key == row['reference_key']
                answers.append(dict(request_id=key,yes_probability=row['reference'],clip=info['clip'],cache_hit=True))
        if pending:
            for (i,_),a in zip(pending,client.ask_many([req for _,req in pending])):
                assert a['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA
                answers[i] = a
        client.batch_inputs = {}
        return answers


def folder(video,words):
    return OUT/video/('NO_TRAIL_NO_WORDS' if words else 'NO_TRAIL')


def generate(video,words):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    guard = generation_guard()
    p = folder(video,words)
    p.mkdir(exist_ok=True,parents=True)
    src, absolute = original(video)
    reference = read(src/'receipt.json')
    assert file_sha(src/'answers.jsonl') == reference['answers_sha256'] and not reference['GT_open_attempts']
    rows = journal(src)
    base = [dict(frame=r['frame_id'],query=r['query_id'],track=r['track_id'],source_key=r['key'],
                 reference_key=r['key'],reference=r['probability']) for r in rows]
    if words:
        assert video == '0005'
        assert file_sha(WORDING/'paired.jsonl') == read(WORDING/'sealed.json')['paired_sha']
        alt = records(WORDING/'paired.jsonl')
        assert len(alt) == len(base)
        for row,word in zip(base,alt):
            assert all(row[k]==word[k] for k in ('frame','query','track','source_key'))
            row.update(reference_key=word['new_key'],reference=word['new_probability'])
    case = next(c for c in read(V6/'registration.json')['cases'] if (c['pair'],c['evaluated_video']) == (PAIR,video))
    ranker = scheduled(rows,read(Path(case['temporal_queries']))['queries'])
    teacher = TrailIntervention(base,p,words)
    scores,outputs,stats = stream(case,teacher,p,ranker_class=ranker)
    cost = teacher.client.close()
    assert len(base)==len(teacher.audit)==stats['actual_calls']
    assert cost['logical_calls']==sum(r['changed'] for r in teacher.audit)
    for r,a in zip(teacher.audit,outputs):
        assert r['new_key']==a['key']
        r['neutral']=a['probability']
    paired=p/'paired.jsonl'
    paired.write_text(''.join(json.dumps(r)+'\n' for r in teacher.audit))
    seal_mask(p,subset_metadata(TARGET,video),scores.ravel()>0,target=TARGET,model=MODEL,
              method=p.name,GT_open_attempts=len(guard))
    assert not guard
    atomic_json(p/'sealed.json',dict(cost=cost,stats=stats,original_answers_sha=reference['answers_sha256'],
                                     GT_open_attempts=0,paired_sha=file_sha(paired)))
    print(video,p.name,cost['new_calls'],flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    cells=[(v,False) for v in VIDEOS]+[('0005',True)]
    tasks=[]
    for v,w in cells:
        p=folder(v,w)
        rec=read(p/'sealed.json')
        assert file_sha(p/'paired.jsonl')==rec['paired_sha'] and not rec['GT_open_attempts']
        verify_predictions(p)
        tasks.append(task(v,p.name,p))
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks))
    evaluate_many(tasks,max_workers=5)
    outputs={}
    for v,w in cells:
        p=folder(v,w)
        bank=subset_metadata(TARGET,v)['videos'][v]
        obs=np.array(bank['observations'])
        mot=np.array([l.split(',')[:6] for l in bank['lines']],dtype=float)
        boxes=mot[:,2:].copy()
        boxes[:,2:]+=boxes[:,:2]
        truths, matches, outcomes = {}, {}, []
        for r in records(p/'paired.jsonl'):
            if not r['changed']:
                continue
            q,t=r['query'],r['frame']
            if q not in truths:
                truths[q]=load_eval_gt(gt_root(TARGET),v,q)
            if (q,t) not in matches:
                ids=np.flatnonzero(obs[:,0]==t)
                frame=np.unique(mot[ids,0])
                assert len(frame)==1
                gt=[b for _,b in truths[q].get(int(frame[0]),[])]
                pairs=matched_pairs(overlaps(boxes[ids],gt),list(range(len(ids))))
                matches[q,t]={int(obs[ids[i],1]) for i in pairs}
            outcomes.append([r['track'] in matches[q,t],r['reference'],r['neutral']])
        a=np.asarray(outcomes).reshape(-1,3)
        groups={}
        for y in [0,1]:
            part=a[a[:,0]==y,1:]
            groups[str(y)]=dict(n=len(part),error_at_half=((part>=.5)!=y).sum(0).tolist(),
                                brier=((part-y)**2).mean(0).tolist() if len(part) else None)
        ref=WORDING if w else original(v)[1]
        rec=read(p/'sealed.json')
        outputs[f'{v}/{p.name}']=dict(old=read(ref/'official_completion.json')['HOTA_unrounded'],
            new=read(p/'official_completion.json')['HOTA_unrounded'],cost=rec['cost'],calls=rec['stats']['actual_calls'],
            changed=len(a),groups=groups,journal_sha=rec['paired_sha'],GT_open_attempts=rec['GT_open_attempts'])
    combined={}
    for label,vs in [('all',VIDEOS),('other_three',VIDEOS[1:])]:
        combined[label]=[pool([task(v,'BASE',original(v)[1]) for v in vs]),
                         pool([task(v,'NO_TRAIL',folder(v,False)) for v in vs])]
    atomic_json(PUBLIC/'face_trail_control_20261130.json', dict(cells=outputs,official_aggregate=combined,
                                                                actual_predictions_root=str(OUT)))
    print(combined,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['generate','evaluate'])
    parser.add_argument('--video',choices=VIDEOS)
    parser.add_argument('--remove-words',action='store_true')
    args=parser.parse_args()
    generate(args.video,args.remove_words) if args.phase=='generate' else evaluate()
