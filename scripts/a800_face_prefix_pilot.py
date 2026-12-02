"""Separate streaming generation, truncated-prefix replay and official evaluation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard, margin_bank, metadata
from flex_uda.active import observation_learning_inputs
from flex_uda.active.joint_observation_inputs import use_verified_local_features
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.presence.predictions import seal_mask
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a100_dino_fullsix_collect import OUT as FEATURES
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_foveated_route1_v6_primary import OUT as V6, ROOT

CASES = [('C1','dancetrack0004'),('C2','0005'),('C3','v_00HRwkvvjtQ_c001')]
OUT = V6.parent / 'face_strict_prefix_pilot1_20261130'


def frame_one_pcd(target, model, video, queries, observations, *, path=None):
    if path is None:
        use_verified_local_features()
        path = observation_learning_inputs.HISTORY / 'features' / target / model / 'videos' / video
    source_obs = np.load(path/'observations.npy')
    row_for = {tuple(o):i for i,o in enumerate(source_obs)}
    query_for = {q['expression_id']:i for i,q in enumerate(json.loads((path/'metadata.json').read_text())['queries'])}
    rows = np.array([row_for[tuple(o)] for o in observations])
    qi = np.array([query_for[q['query_id']] for q in queries])
    offsets = qi[:,None]*len(source_obs)+rows
    index = np.load(path/'index.npy',mmap_mode='r')[offsets]
    assert (index[:,:,0]==qi[:,None]).all() and (index[:,:,1:]==observations).all()
    return np.load(path/'pcd.npy',mmap_mode='r')[offsets].astype('float32')


class OnlineTeacher:
    def __init__(self, cache_path=None):
        self.client = None
        self.cache_path = cache_path or OUT / "teacher.sqlite"

    def ask(self, spec, requests):
        if self.client is None:
            self.client = PeripheralFovealTeacher(ROOT,[spec],self.cache_path,pf_mode='FACE_V6')
        else:
            self.client.set_videos([spec])
        answers = self.client.ask_many(requests)
        for req, ans in zip(requests, answers):
            assert ans['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA
            assert all(req[k]==ans[k] for k in ('query_id','track_id','frame_id','target','video_id'))
            assert max(ans['clip']['causal_frames']) <= req['frame_id']
        return answers


def stream(case, teacher, folder, cutoff=None, journal=None, *, ranker_class=PrefixRanker, extra_readouts=None, external_budget=True, feature_root=None):
    # Only the reader uses row counts/offsets. The learner receives one frame and an external call cap.
    model, target = PAIRS[case['pair']]
    video = case['evaluated_video']
    meta = metadata(target)
    bank = meta['videos'][video]
    episodes = [ep for ep in meta['episodes'] if ep['video_id']==video]
    queries = json.loads(Path(case['temporal_queries']).read_text())['queries']
    assert [q['query_id'] for q in queries]==[ep['expression_id'] for ep in episodes]
    episode_starts = np.array([ep['start'] for ep in episodes])
    observations = np.asarray(bank['observations'])
    features_dir = (FEATURES if feature_root is None else Path(feature_root)) / target / video
    assert np.array_equal(observations, np.load(features_dir/'observations.npy'))
    fs = np.load(features_dir/'features.npy',mmap_mode='r')
    valid = np.load(features_dir/'valid.npy',mmap_mode='r')
    native = margin_bank(target, model)
    groups = defaultdict(list)
    for i,(frame,_) in enumerate(observations):
        if cutoff is None or frame<=cutoff:
            groups[int(frame)].append(i)
    seen_frames = sorted(groups)
    first = np.array(groups[seen_frames[0]])
    qpcd = frame_one_pcd(target,model,video,queries,observations[first])
    cap = max(1,round(.25*case['logical_budget'])) if external_budget else None
    ranker = ranker_class([q['query_text'] for q in queries],qpcd,cap)
    history = []
    spec = dict(target=target, video_id=video, image_root=bank['image_root'], observations=history,
                image_offset=0, extension='.jpg' if target=='SportsMOT' else '.png',
                delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[target])
    with Image.open(Path(bank['image_root']) / f"{seen_frames[0]:06d}{spec['extension']}") as im:
        width,height = im.size
    records = []
    cursor = 0
    scores = np.full((len(queries),len(observations)),np.nan,dtype='float32')
    teacher_s = 0
    fit_s = 0
    for frame in seen_frames:
        ids = np.array(groups[frame])
        tracks = observations[ids,1]
        boxes = np.array([bank['lines'][i].split(',')[2:6] for i in ids],dtype=float)
        history.extend(dict(frame_id=frame, track_id=int(t), bbox_xywh=box.tolist()) for t,box in zip(tracks,boxes))
        norm = boxes / np.array([width,height,width,height])
        norm[:,:2] += .5*norm[:,2:]
        def ask(qi, ki):
            nonlocal teacher_s, cursor
            start = time.perf_counter()
            requests = [dict(target=target, video_id=video, frame_id=frame, track_id=int(tracks[k]),
                             query_text=queries[q]['query_text'], query_id=queries[q]['query_id'],
                             view=queries[q]['view']) for q,k in zip(qi,ki)]
            if journal is None:
                answers = teacher.ask(spec,requests)
                for request,answer in zip(requests,answers):
                    records.append(dict(**request, probability=answer['yes_probability'], key=answer['request_id'],
                                        cache_hit=answer['cache_hit'], causal_frames=answer['clip']['causal_frames']))
                result = [r['yes_probability'] for r in answers]
            else:
                saved = journal[cursor:cursor+len(requests)]
                assert len(saved)==len(requests)
                for req,record in zip(requests,saved):
                    assert all(req[k]==record[k] for k in req)
                result = [r['probability'] for r in saved]
                cursor += len(requests)
            teacher_s += time.perf_counter()-start
            return result
        start = time.perf_counter()
        scores[:,ids] = ranker.step(frame,tracks,norm,fs[ids],valid[ids],native[episode_starts[:,None]+ids],ask)
        if extra_readouts is not None:
            for name, values in ranker.readouts.items():
                if name not in extra_readouts:
                    extra_readouts[name] = np.full_like(scores, np.nan)
                extra_readouts[name][:,ids] = values
        fit_s += time.perf_counter()-start
    if cutoff is not None:
        assert cursor==len([r for r in journal if r['frame_id']<=cutoff])
    assert np.isfinite(scores[:,observations[:,0]<=seen_frames[-1]]).all()
    if extra_readouts is not None:
        extra_readouts['diagnostic'] = dict(pairs=ranker.trace,changed_batches=ranker.next_changed,pair_batches=ranker.pair_actions)
        if hasattr(ranker,'action_stats'):
            extra_readouts['diagnostic']['action_stats']=ranker.action_stats
    return scores,records,dict(frames=len(groups), observed_queries=len(queries),actual_calls=ranker.count,
                               calls_cap=ranker.cap,adapt_and_emit_sec=fit_s-teacher_s,teacher_path_sec=teacher_s)


def generate():
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.2)
    attempts = generation_guard()
    plan=json.loads((V6/'registration.json').read_text())
    cases={(c['pair'],c['evaluated_video']):c for c in plan['cases']}
    teacher=OnlineTeacher()
    all_tasks=[]
    for pair,vid in CASES:
        folder=OUT/pair/vid
        folder.mkdir(parents=True,exist_ok=True)
        record=folder/'complete.json'
        if record.exists():
            all_tasks.extend(json.loads(record.read_text())['tasks'])
            continue
        case=cases[pair,vid]
        begin=time.perf_counter()
        scores,answers,stats=stream(case,teacher,folder)
        elapsed=time.perf_counter()-begin
        (folder/'answers.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in answers))
        target=case['target']
        md=subset_metadata(target,vid)
        obs=np.asarray(md['videos'][vid]['observations'])
        cutoff=np.unique(obs[:,0])[len(np.unique(obs[:,0]))//2]
        replay,_,_=stream(case,None,folder,cutoff=cutoff,journal=answers)
        compared=obs[:,0]<=cutoff
        assert np.array_equal(replay[:,compared],scores[:,compared])
        assert np.isnan(replay[:,~compared]).all()
        raw=margin_bank(target,PAIRS[pair][0])
        baseline=np.stack([raw[q['start']:q['stop']] for q in metadata(target)['episodes'] if q['video_id']==vid])
        tasks=[]
        for method,mat in [('PREFIX',scores),('NATIVE',baseline)]:
            path=folder/method
            path.mkdir(exist_ok=True)
            np.save(path/'scores.npy',mat)
            seal_mask(path,md,mat.ravel()>0,target=target,model=PAIRS[pair][0],method=method,GT_open_attempts=len(attempts))
            tasks.append(dict(pair=pair,video=vid,method=method,folder=str(path)))
        assert not attempts
        receipt=dict(**stats,stream_wall_sec=elapsed,cache_hits=sum(r['cache_hit'] for r in answers),
                     prefix_cutoff=int(cutoff),prefix_scores_checked=int(compared.sum()*len(scores)),prefix_max_error=0,
                     answers_sha=file_sha(folder/'answers.jsonl'), tasks=tasks, GT_open_attempts=len(attempts))
        atomic_json(record,receipt)
        all_tasks.extend(tasks)
        print(json.dumps(receipt),flush=True)
    final=teacher.client.close() if teacher.client else None
    atomic_json(OUT/'all_sealed.json',dict(tasks=all_tasks, teacher_close=final, GT_open_attempts=len(attempts)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('generate','evaluate'))
    args=p.parse_args()
    if args.phase=='generate':
        generate()
    else:
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        tasks=json.loads((OUT/'all_sealed.json').read_text())['tasks']
        assert len(tasks)==6
        atomic_json(OUT/'evaluation.json',evaluate_many(tasks,max_workers=4))
