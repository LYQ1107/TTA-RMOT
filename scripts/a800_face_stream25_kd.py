"""Fixed 4800-step historical controls with matching episode-local VLM costs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import metadata,generation_guard
from flex_uda.presence.predictions import verify_predictions
from scripts.a800_face_v6_fixed_kd import DEST as BASE,fit_case
from scripts.a800_face_kitti_kd_controls import DEST as PRIOR_KITTI
from scripts.a800_face_stream25 import V6,PUBLIC,read,cases

OUT=V6.parent/'face_stream25_fixed4800_20261130'
FRESH=V6.parent/'face_stream25_fresh_20261130'


def spent(case):
    meta=metadata(case['target'])
    v=case['evaluated_video']
    nq=sum(e['video_id']==v for e in meta['episodes'])
    frames=defaultdict(list)
    for t,k in meta['videos'][v]['observations']:
        frames[t].append(k)
    seen=set()
    total=0
    for t in sorted(frames):
        seen.update(frames[t])
        allowance=max(1,round(.075*nq*len(seen)))
        total+=min(4,allowance-total,nq*len(frames[t]))
    return total


def reusable(pair,v,calls):
    for root,tag in [(BASE,'25'),(PRIOR_KITTI,'ACTUAL25')]:
        paths=[root/'units'/pair/v/view/tag/'receipt.json' for view in ('SINGLE','FACE')]
        if all(p.exists() and read(p)['logical_budget']==calls for p in paths):
            return paths
    return None


def generate(shard,workers):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    from scripts.a800_foveated_route1_v6_primary import V4_DIR
    hp=read(V6/'registration.json')['hyperparams']
    guard=generation_guard()
    items=sorted(cases(),key=lambda c:(-c['logical_budget'],c['pair'],c['evaluated_video']))
    for c in items[shard::workers]:
        pair,v=c['pair'],c['evaluated_video']
        root=OUT/'units'/pair/v
        root.mkdir(exist_ok=True,parents=True)
        done=root/'sealed.json'
        if done.exists():
            for t in read(done)['tasks']:
                verify_predictions(Path(t['folder']))
            continue
        calls=spent(c)
        paths=reusable(pair,v,calls)
        reused=paths is not None
        if paths is None:
            fit_case(c,hp,['MATCH25'],guard,destination=OUT,extra_budgets={'MATCH25':calls})
            paths=[root/view/'MATCH25/receipt.json' for view in ('SINGLE','FACE')]
        tasks=[]
        seconds=0.
        for view,path,source in zip(('SINGLE','FACE'),paths,(V4_DIR,V6)):
            a=read(path)
            answers=source/'units'/pair/v/'uniform_nested_answers.jsonl'
            assert file_sha(answers)==a['teacher_log_sha256'] and a['GT_open_attempts']==0
            assert a['steps']==a['fit']['fit']['steps']==4800 and a['input_dims']==9352
            assert a['logical_budget']==a['fit']['events']==calls
            seconds+=a['fit']['wall_seconds']
            for t in a['tasks']:
                verify_predictions(Path(t['folder']))
                kind='POOLED' if '_POOLED_' in t['method'] else 'SOFT_KD'
                tasks.append(dict(t,method=f'FIXED4800_{kind}_{view}_MATCH25'))
        assert not guard
        atomic_json(done,dict(tasks=tasks,calls=calls,views=2,reused=reused,recorded_fit_seconds=seconds,
            fit_receipts=[str(p) for p in paths],GT_open_attempts=0))
        print('sealed',pair,v,calls,reused,flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    tasks=[]
    for c in cases():
        pair,v=c['pair'],c['evaluated_video']
        r=read(OUT/'units'/pair/v/'sealed.json')
        primary=read(FRESH/pair/v/'sealed.json')
        assert primary['stats']['actual_calls']==r['calls']
        for t in r['tasks']:
            verify_predictions(Path(t['folder']))
        tasks.extend(r['tasks'])
    assert len(tasks)==592
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks))
    evaluate_many(tasks,max_workers=10)
    totals=pool(tasks)
    atomic_json(PUBLIC/'face_stream25_fixed4800_20261130.json',dict(results=totals,
              seal_sha=file_sha(OUT/'all_sealed_before_GT.json'),root=str(OUT),new_teacher_calls=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    generate(a.shard,a.workers) if a.phase=='generate' else evaluate()
