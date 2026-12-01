"""Replay half-video prefixes and compare pre-answer forecasts and sealed readouts."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scripts.a800_face_set_online import (SetGaze, Reader, OUT, ARMS, READS, generation_guard, subset_metadata,
    cases, read, atomic_json, file_sha, stream, FEATURES, mask_from_seal)
from scripts.a800_face_shared_scene import CORE
from scripts.a800_face_shared_scene_report import PUBLIC


def verify(item):
    c,arm=item
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video']
    d=OUT/arm/p/v
    seal=read(d/'sealed.json')
    for f in ('actions.json','forecasts.json'):
        assert file_sha(d/f)==seal['files'][f]
    md=subset_metadata(c['target'],v)
    obs=np.asarray(md['videos'][v]['observations'])
    frames=np.unique(obs[:,0])
    cutoff=int(frames[len(frames)//2])
    prefix=obs[:,0]<=cutoff
    actions=[r for r in read(d/'actions.json') if r['frame_id']<=cutoff]
    logs={r['frame']:r for r in read(d/'forecasts.json') if r['frame']<=cutoff}
    checked=set()
    class Replay(SetGaze):
        def choose(self,frame,*args):
            selected=super().choose(frame,*args)
            before=logs[frame]
            without_answers=[{k:v for k,v in r.items() if k!='answer'} for r in before['forecasts']]
            assert self.set_record==dict(before,forecasts=without_answers)
            checked.add(frame)
            return selected
    readouts={}
    stream(c,None,d,cutoff=cutoff,journal=actions,ranker_class=lambda *a:Replay(*a,reader=Reader(c),arm=arm),
           feature_root=FEATURES,extra_readouts=readouts,external_budget=False)
    assert checked==set(logs)
    for tag in READS:
        mask=mask_from_seal(d/tag,md)
        np.testing.assert_array_equal(mask[:,prefix],readouts[tag][:,prefix]>0)
    assert not guard
    return dict(pair=p,video=v,arm=arm,cutoff=cutoff,questions=len(actions),batches=len(logs),
                readouts=len(READS),membership_cells=int(mask[:,prefix].size),GT_open_attempts=0)


if __name__=='__main__':
    sample=[(c,a) for c in cases() if c['evaluated_video']==CORE[c['target']] for a in ARMS]
    with ProcessPoolExecutor(6) as workers:
        result=list(workers.map(verify,sample))
    atomic_json(PUBLIC/'face_set_prefix_20261201.json',result)
    print(len(result),'prefix units',sum(r['questions'] for r in result),'paid records',flush=True)
