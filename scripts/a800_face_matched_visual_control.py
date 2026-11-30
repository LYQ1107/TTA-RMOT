"""Freeze the causal question stream and isolate the frozen teacher's visual input."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.presence.predictions import seal_mask
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, classify_semantic_cortical_route
from scripts.a100_factor_rsi_primary_quality import projection,subset_metadata
from scripts.a800_face_gaze_replay import journal
from scripts.a800_face_kitti_prefix_confirmation import OUT as KITTI,read
from scripts.a800_face_costed_pilot import OUT as THIRD
from scripts.a800_face_gaze_replay import OUT as ORIGINAL_READOUT
from scripts.a800_face_prefix_pilot import CASES as PILOT, V6, stream
from scripts.a800_face_contrast_pilot import PUBLIC

CASES = PILOT+[('C2',v) for v in ('0011','0013','0019')]
OUT=V6.parent/'face_matched_visual_interface_20261130'


class SingleCropTeacher:
    def __init__(self, path, records):
        self.path=path
        self.record={(r['frame_id'],r['query_id'],r['track_id']):r for r in records}
        self.client=None
        self.same=0

    def ask(self,spec,requests):
        from flex_uda.a100.runtime import teacher
        from flex_uda.teacher.decompose_inputs import PairedViews
        if self.client is None:
            self.client=teacher([spec],self.path)
        else:
            self.client.views=PairedViews([spec],self.client.backend.upstream)
            self.client.image_shas={}
        answers=[None]*len(requests)
        pending=[]
        for i,r in enumerate(requests):
            crop=dict(r,view='CROP')
            old=self.record[r['frame_id'],r['query_id'],r['track_id']]
            key,*_=self.client.prepare(crop)
            if key==old['key']:
                self.same+=1
                answers[i]=dict(request_id=key,yes_probability=old['probability'],cache_hit=True)
            else:
                pending.append((i,crop))
        if pending:
            new=self.client.ask_many([r for _,r in pending])
            for (i,_),a in zip(pending,new):
                assert a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
                answers[i]=a
        for r,a in zip(requests,answers):
            a['clip']=dict(causal_frames=[r['frame_id']])
        return answers


def scheduled(rows,queries):
    qi={q['query_id']:i for i,q in enumerate(queries)}
    actions=defaultdict(list)
    for r in rows:
        actions[r['frame_id']].append((qi[r['query_id']],r['track_id']))

    class Scheduled(PrefixRanker):
        def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
            ti={int(t):i for i,t in enumerate(tracks)}
            cells=[(q,ti[t]) for q,t in actions[frame]]
            assert len(cells)==batch and len(set(cells))==batch
            return np.asarray(cells,dtype=int).T
    return Scheduled


def generate(pair,video):
    guard=generation_guard()
    folder=OUT/pair/video
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'sealed.json').is_file():
        return
    if (pair,video) in PILOT:
        source=THIRD/pair/video
        reference=ORIGINAL_READOUT/'COSTED'/pair/video
    else:
        source=KITTI/video/'COSTED'
        reference=source/'ABSOLUTE'
    receipt=read(source/'receipt.json')
    assert receipt['GT_open_attempts']==0 and receipt['answers_sha256']==file_sha(source/'answers.jsonl')
    rows=journal(source)
    case=next(c for c in read(V6/'registration.json')['cases'] if c['pair']==pair and c['evaluated_video']==video)
    queries=read(Path(case['temporal_queries']))['queries']
    ranker=scheduled(rows,queries)
    md=subset_metadata(case['target'],video)
    obs=np.asarray(md['videos'][video]['observations'])
    expected=np.load(reference/'scores.npy',mmap_mode='r')
    face,_,_=stream(case,None,folder,journal=rows,ranker_class=ranker)
    assert np.array_equal(face,expected)
    teacher=SingleCropTeacher(folder/'single.sqlite',rows)
    start=time.perf_counter()
    single,records,stats=stream(case,teacher,folder,ranker_class=ranker)
    elapsed=time.perf_counter()-start
    cost=teacher.client.close()
    assert cost['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
    assert len(records)==len(rows)==teacher.same+cost['logical_calls']==stats['actual_calls']
    combined=[]
    for old,new in zip(rows,records):
        for k in ('target','video_id','frame_id','query_id','track_id'):
            assert old[k]==new[k]
        route,_=classify_semantic_cortical_route(old['query_text'],old['view'])
        combined.append(dict(frame=old['frame_id'],query=old['query_id'],track=old['track_id'],
                         route=route,face=old['probability'],crop=new['probability'],
                         face_key=old['key'],crop_key=new['key']))
    (folder/'paired.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in combined))
    tasks=[dict(pair=pair,video=video,method='FACE',folder=str(reference))]
    for name,g in [('CROP',single>0),('FACE_AT_CROP',projection(face,single>0,obs)),
                   ('CROP_AT_FACE',projection(single,face>0,obs))]:
        p=folder/name
        p.mkdir(exist_ok=True)
        seal_mask(p,md,g.ravel(),target=case['target'],model=PAIRS[pair][0],method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=video,method=name,folder=str(p)))
    assert not guard
    atomic_json(folder/'sealed.json',dict(tasks=tasks,source_journal_sha256=file_sha(source/'answers.jsonl'),
          paired_sha256=file_sha(folder/'paired.jsonl'),GT_open_attempts=0,stats=stats,
          stream_wall_sec=elapsed,same_input_key=teacher.same,teacher=cost,
          face_absolute_values_reproduced=int(face.size),all_reference_actions_reproduced=len(rows)))
    print(pair,video,stats['actual_calls'],'same_input',teacher.same,'new',cost['new_calls'],flush=True)


def analyze():
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_v6_verify_trackeval import pool
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    tasks=[t for p,v in CASES for t in read(OUT/p/v/'sealed.json')['tasks']]
    assert len(tasks)==24
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks,GT_open_attempts=0))
    evaluate_many(tasks,max_workers=10)
    by_video={}
    allroutes=defaultdict(list)
    for p,v in CASES:
        folder=OUT/p/v
        r=read(folder/'sealed.json')
        assert r['paired_sha256']==file_sha(folder/'paired.jsonl')
        bank=subset_metadata(PAIRS[p][1],v)['videos'][v]
        obs=np.asarray(bank['observations'])
        mot=np.asarray([line.split(',')[:6] for line in bank['lines']],dtype=float)
        assert np.array_equal(mot[:,1],obs[:,1])
        boxes=mot[:,2:6].copy()
        boxes[:,2:]+=boxes[:,:2]
        truths={}
        frame_match={}
        gtbase=gt_root(PAIRS[p][1])
        for line in (folder/'paired.jsonl').read_text().splitlines():
            row=json.loads(line)
            q,t=row['query'],row['frame']
            if q not in truths:
                truths[q]=load_eval_gt(gtbase,v,q)
            if (q,t) not in frame_match:
                ids=np.flatnonzero(obs[:,0]==t)
                frames=np.unique(mot[ids,0]).astype(int)
                assert len(frames)==1
                gt_boxes=[box for _,box in truths[q].get(frames[0],[])]
                m=matched_pairs(overlaps(boxes[ids],gt_boxes),list(range(len(ids))))
                frame_match[q,t]={int(obs[ids[i],1]) for i in m}
            y=int(row['track'] in frame_match[q,t])
            allroutes[p,row['route']].append([y,row['face'],row['crop']])
        by_video[p+'/'+v]=dict(metrics={t['method']:read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded']
                                     for t in r['tasks']},calls=r['stats']['actual_calls'],same_input=r['same_input_key'],
                                     new=r['teacher']['new_calls'],cache_hits=r['teacher']['cache_hits'])
    route_stats={}
    for (p,route),rows in sorted(allroutes.items()):
        arr=np.array(rows); y=arr[:,0]
        route_stats[p+'/'+route]=dict(n=len(y),pos=int(y.sum()),
           brier_face=float(np.mean((arr[:,1]-y)**2)),brier_crop=float(np.mean((arr[:,2]-y)**2)),
           accuracy_face=float(np.mean((arr[:,1]>=.5)==y)),accuracy_crop=float(np.mean((arr[:,2]>=.5)==y)),
           changed_answers=int(((arr[:,1]>=.5)!=(arr[:,2]>=.5)).sum()))
        for flag,subset in [('positive',y==1),('negative',y==0)]:
            route_stats[p+'/'+route][flag]={
                view:float(np.mean((arr[subset,i]-y[subset])**2)) if subset.any() else None
                for i,view in [(1,'brier_face'),(2,'brier_crop')]}
    result={k:r['HOTA'] for k,r in pool(tasks).items()}
    atomic_json(PUBLIC/'face_matched_visual_interface_20261130.json',dict(pooled=result,videos=by_video,routes=route_stats))
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['pilot','kitti','evaluate'])
    args=p.parse_args()
    if args.phase=='evaluate':
        analyze()
    else:
        from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
        configure_before_cuda()
        import torch
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.15)
        units=PILOT if args.phase=='pilot' else CASES[len(PILOT):]
        for pair,v in units:
            generate(pair,v)
