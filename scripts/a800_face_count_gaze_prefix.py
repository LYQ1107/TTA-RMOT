"""Check recorded forecasts before providing each saved teacher answer, on truncated streams."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from scripts.a800_face_count_gaze import OUT,ARMS,PAIRS,CountGaze,Reader,cohort,read,file_sha,stream,FEATURES,subset_metadata,generation_guard,atomic_json
from scripts.a800_face_membership_value import mask_from_seal
from scripts.a800_face_conditional_transfer import PUBLIC


def unit(item):
    c,arm=item
    torch.set_num_threads(1)
    guard=generation_guard()
    v,p=c['evaluated_video'],c['pair']
    d=OUT/arm/p/v
    seal=read(d/'sealed.json')
    for name in ('actions.json','forecasts.json'):
        assert file_sha(d/name)==seal['files'][name]
    actions=read(d/'actions.json')
    records=read(d/'forecasts.json')
    md=subset_metadata(c['target'],v)
    observations=np.asarray(md['videos'][v]['observations'])
    frames=np.unique(observations[:,0])
    cutoff=frames[len(frames)//2]
    expected={r['frame']:r for r in records if r['frame']<=cutoff}
    checked=set()
    class Replay(CountGaze):
        def choose(self,frame,*args):
            selected=super().choose(frame,*args)
            saved=expected[frame]
            locked={**saved,'predictions':[{k:x for k,x in r.items() if k!='answer'} for r in saved['predictions']]}
            assert self.batch_record==locked
            checked.add(frame)
            return selected
    model=lambda *args:Replay(*args,reader=Reader(c),arm=arm)
    scores,paid,_=stream(c,None,d,cutoff=cutoff,journal=[a for a in actions if a['frame_id']<=cutoff],
                         ranker_class=model,feature_root=FEATURES,external_budget=False)
    mask=mask_from_seal(d/'VISUAL',md)
    before=observations[:,0]<=cutoff
    np.testing.assert_array_equal(scores[:,before]>0,mask[:,before])
    assert np.isnan(scores[:,~before]).all() and checked==set(expected) and not guard and not paid
    return dict(arm=arm,pair=p,video=v,forecast_batches=len(checked),verified_cells=int(len(mask)*sum(before)))


if __name__=='__main__':
    seal=OUT/'pilot_before_GT.json'
    assert len(read(seal)['units'])==24
    jobs=[(c,a) for p in PAIRS for c in cohort(p,False) for a in ARMS]
    with ProcessPoolExecutor(8) as pool:
        results=list(pool.map(unit,jobs))
    atomic_json(PUBLIC/'face_count_gaze_prefix_20261201.json',dict(units=results,master=file_sha(seal),new_teacher_calls=0,GT_open_attempts=0))
    print(sum(r['forecast_batches'] for r in results),sum(r['verified_cells'] for r in results))

