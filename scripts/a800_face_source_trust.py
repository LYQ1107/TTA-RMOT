"""Registered two-video-per-direction fixed-question source-trust test."""
import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
import numpy as np
import torch

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,generation_guard
from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
from flex_uda.active.source_trust import SourceTrust
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_stream25 import cases,read,V6,PUBLIC,stream
from scripts.a800_face_stream25_kd import FRESH

OUT=V6.parent/'face_source_trust_20261201'


def pilot(offset=0):
    selected=[]
    for pair in PAIRS:
        ordered=sorted([c for c in cases() if c['pair']==pair],key=lambda c:c['evaluated_video'])
        selected.extend((ordered[offset],ordered[-1-offset]))
    return selected


def generate(ranker=SourceTrust, offset=0, expected=48):
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    guard=generation_guard()
    tasks=[]
    trace={}
    for c in pilot(offset):
        pair,v=c['pair'],c['evaluated_video']
        src=FRESH/pair/v
        root=OUT/pair/v
        root.mkdir(exist_ok=True,parents=True)
        rec=read(src/'sealed.json')
        assert rec['fresh_same_frame'] and rec['answers_sha']==file_sha(src/'answers.jsonl')
        rows=[json.loads(l) for l in (src/'answers.jsonl').read_text().splitlines()]
        queries=read(Path(c['temporal_queries']))['queries']
        index={q['query_id']:i for i,q in enumerate(queries)}
        actions=defaultdict(list)
        for r in rows:
            actions[r['frame_id']].append((index[r['query_id']],r['track_id']))
        extra={}
        reference,_,stats=stream(c,None,root,journal=rows,ranker_class=partial(ranker,actions=actions),
                                 extra_readouts=extra,external_budget=False)
        old=np.load(src/'scores.npy',mmap_mode='r')
        assert np.array_equal(old>0,reference>0) and np.max(np.abs(old-reference))<1e-5 and stats['actual_calls']==len(rows)
        events=extra.pop('diagnostic')['pairs']
        costs={k:sum(a['loss'][k] for a in events)/len(rows) for k in extra}
        trace[pair+'/'+v]=dict(calls=len(rows),preanswer_logloss=costs,source_score_delta=float(np.max(np.abs(old-reference))),
                                source_weight_before_last_batch=events[-1]['source_weight'])
        atomic_json(root/'forecast_trace.json',events)
        md=subset_metadata(PAIRS[pair][1],v)
        for name,val in extra.items():
            p=root/name
            p.mkdir(exist_ok=True)
            seal_mask(p,md,val.ravel()>0,target=c['target'],model=PAIRS[pair][0],method=name,GT_open_attempts=len(guard))
            tasks.append(dict(pair=pair,video=v,method=name,folder=str(p)))
    assert not guard and len(tasks)==expected
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks,trace=trace,GT_open_attempts=0,new_calls=0))


def evaluate(filename='face_source_trust_20261201.json'):
    from scripts.a800_face_v6_verify_trackeval import pool
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    record=read(OUT/'all_sealed_before_GT.json')
    for t in record['tasks']:verify_predictions(Path(t['folder']))
    evaluate_many(record['tasks'],max_workers=8)
    result={k:v['HOTA'] for k,v in pool(record['tasks']).items()}
    for t in record['tasks']:
        d=record['trace'][t['pair']+'/'+t['video']]
        d.setdefault('HOTA',{})[t['method']]=read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded']
    atomic_json(PUBLIC/filename,dict(pooled=result,videos=record['trace'],GT_open_attempts=0,new_calls=0))
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    generate() if p.parse_args().phase=='generate' else evaluate()
