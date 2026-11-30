"""Pilot-only fixed-gaze intervention on the weights assigned to the four count estimates."""
import argparse
import hashlib
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import numpy as np
from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from flex_uda.active.balanced_gaze import rank_bands
from scripts.a800_face_balanced_gaze import (
    PAIRS,OUT,PUBLIC,FEATURES,cohort,read,file_sha,atomic_json,generation_guard,
    stream,seal_mask,subset_metadata,verify_predictions)
from scripts.a800_face_gaze_replay import journal

DEST=OUT.parent/'face_balanced_readout_check_20261201'


class EqualCountReadout(FastBalancedGaze):
    def emit(self,margin,prediction):
        main=super().emit(margin,prediction)
        direct=self.readouts['DIRECT']
        expected=self.experts((direct>0).astype(float),rank_bands(margin)).sum(-1)
        rank=np.argsort(np.argsort(-direct,axis=1,kind='stable'),axis=1)
        self.readouts={'EQUAL':(np.floor(expected.mean(0)+.5)[:,None]-rank-.5).astype('f')}
        return main


def one(case):
    import torch
    torch.set_num_threads(1)
    guard=generation_guard()
    pair,video=case['pair'],case['evaluated_video']
    source=OUT/'FOCUS'/pair/video
    head=read(source/'sealed.json')
    saved=journal(source)
    assert file_sha(source/'answers.jsonl')==head['sha256']['answers']
    extra={}
    main,_,stat=stream(case,None,source,journal=saved,external_budget=False,feature_root=FEATURES,
        extra_readouts=extra,ranker_class=partial(EqualCountReadout,video=video,policy='FOCUS',device='cpu'))
    assert stat['actual_calls']==len(saved)
    model,target=PAIRS[pair]
    md=subset_metadata(target,video)
    lines=md['videos'][video]['lines']
    for scores,entry in zip(main,verify_predictions(source/'MIXED')['episodes'],strict=True):
        text=''.join(lines[i]+'\n' for i in np.flatnonzero(scores>0))
        assert hashlib.sha256(text.encode()).hexdigest()==entry['prediction_sha256']
    dest=DEST/pair/video
    dest.mkdir(exist_ok=True,parents=True)
    assert not guard
    seal_mask(dest,md,(extra['EQUAL']>0).ravel(),model=model,target=target,method='EQUAL',GT_open_attempts=0)
    return dict(pair=pair,video=video,method='EQUAL',folder=str(dest))


def gen():
    master=OUT/'all_sealed_before_GT.json'
    assert len(read(master)['units'])==24
    with ProcessPoolExecutor(6) as pool: tasks=list(pool.map(one,cohort()))
    atomic_json(DEST/'sealed.json',dict(tasks=tasks,upstream=file_sha(master),GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    tasks=read(DEST/'sealed.json')['tasks']
    for t in tasks: verify_predictions(t['folder'])
    evaluate_many(tasks,max_workers=8)
    v=defaultdict(list)
    for t in tasks: v[t['pair']].append(official([t]))
    prior=read(PUBLIC/'face_balanced_gaze_pilot_20261201.json')['results']
    results={}
    for p,values in sorted(v.items()):
        equal=float(hota(np.sum(values,axis=0)))
        mixed=prior[p]['FOCUS_MIXED']
        results[p]=dict(equal=equal,recursive=mixed,delta=mixed-equal)
    atomic_json(PUBLIC/'face_balanced_readout_check_20261201.json',dict(
        scope='pilot only, post-hoc, fixed FOCUS observations and q/track identity order',
        seal_sha=file_sha(DEST/'sealed.json'),results=results))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('phase',choices=['gen','evaluate'])
    globals()[arg.parse_args().phase]()

