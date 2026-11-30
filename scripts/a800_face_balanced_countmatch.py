"""Separate changes in identity order from changes in count on the same frame and query."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import numpy as np
from scripts.a800_face_balanced_gaze import (
    OUT, PUBLIC, KD, PAIRS, FEATURES, cohort, read, file_sha, atomic_json, generation_guard,
    subset_metadata, verify_predictions, seal_mask, stream)
from scripts.a800_face_gaze_replay import journal
from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from scripts.a800_face_stream25_counts import project_framewise

DEST = OUT.parent / 'face_balanced_countmatch_20261201'


def unit(case):
    import torch
    torch.set_num_threads(1)
    guard = generation_guard()
    pair,video = case['pair'],case['evaluated_video']
    model,target = PAIRS[pair]
    md = subset_metadata(target,video)
    bank = md['videos'][video]
    obs = np.asarray(bank['observations'])
    rank = {}
    for policy in ('SURVEY','FOCUS'):
        path = OUT/policy/pair/video
        seal = read(path/'sealed.json')
        assert file_sha(path/'answers.jsonl') == seal['sha256']['answers']
        saved = journal(path)
        main,_,stats = stream(case,None,path,journal=saved,external_budget=False,feature_root=FEATURES,
            ranker_class=partial(FastBalancedGaze,video=video,policy=policy,device='cpu'))
        assert stats['actual_calls'] == len(saved)
        for row,ep in zip(main,verify_predictions(path/'MIXED')['episodes'],strict=True):
            content = ''.join(bank['lines'][i]+'\n' for i in np.flatnonzero(row>0))
            assert hashlib.sha256(content.encode()).hexdigest()==ep['prediction_sha256']
        rank[policy]=main
    kd = read(KD/'units'/pair/video/'sealed.json')
    for tag,name in [('SINGLE','SOFT_KD_SINGLE'),('FACE','SOFT_KD_FACE'),('POOL','POOLED_FACE')]:
        t = next(t for t in kd['tasks'] if t['method']==f'FIXED4800_{name}_MATCH25')
        verify_predictions(t['folder'])
        rank[tag]=np.load(t['folder']+'/scores.npy',mmap_mode='r').reshape(rank['FOCUS'].shape)
    pairs = [('SURVEY','FOCUS'),('FOCUS','SURVEY')]
    for kd in ('SINGLE','FACE','POOL'):
        pairs.extend([('FOCUS',kd),(kd,'FOCUS')])
    tasks=[]
    for order,donor in pairs:
        name=order+'_AT_'+donor
        path=DEST/pair/video/name
        path.mkdir(exist_ok=True,parents=True)
        mask=project_framewise(rank[order],rank[donor]>0,obs)
        seal_mask(path,md,mask.ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
        tasks.append(dict(method=name,folder=str(path),pair=pair,video=video))
    assert not guard
    return tasks


def gen():
    master = OUT/'all_sealed_before_GT.json'
    assert len(read(master)['units'])==24
    with ProcessPoolExecutor(6) as pool:
        tasks = [t for u in pool.map(unit,cohort()) for t in u]
    assert len(tasks)==96
    atomic_json(DEST/'all_sealed_before_GT.json',dict(tasks=tasks,upstream=file_sha(master),GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    master=DEST/'all_sealed_before_GT.json'
    tasks=read(master)['tasks']
    for t in tasks: verify_predictions(t['folder'])
    evaluate_many(tasks,max_workers=10)
    parts=defaultdict(lambda:defaultdict(list))
    for t in tasks:
        parts[t['pair']][t['method']].append(official([t]))
    vals={p:{k:float(hota(np.sum(x,axis=0))) for k,x in rows.items()} for p,rows in parts.items()}
    atomic_json(PUBLIC/'face_balanced_countmatch_20261201.json',dict(results=vals,seal_sha=file_sha(master)))


if __name__ == '__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('phase',choices=['gen','evaluate'])
    globals()[arg.parse_args().phase]()

