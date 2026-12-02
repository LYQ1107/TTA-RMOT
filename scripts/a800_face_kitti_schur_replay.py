"""Check exact archive parity while relocating the actual Schur solver to one A800."""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from scripts import a800_face_kitti_visible_replay as replay

OUT=replay.OUT/'schur_device_probe'
gaze,read,sha,write=replay.gaze,replay.read,replay.sha,replay.write


def measure(video, devices):
    guard=gaze.generation_guard()
    card=os.environ['CUDA_VISIBLE_DEVICES']
    if 'cuda' in devices:
        detail=replay.full.run.cold.snapshot()[card]
        assert replay.full.run.cold.admitted(detail) and not detail['jobs']
        torch.cuda.set_per_process_memory_fraction(.10)
        torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(1)
    row=next(r for r in replay.joint.fixed.registration()
             if (r['unit']['case']['pair'],r['unit']['case']['evaluated_video'])==('C2',video))
    case=row['unit']['case']
    source,book,answers,md,obs,_=replay.joint.input_for(row)
    expected=gaze.mask_from_seal(Path(source['task']['folder']),md)
    prior=replay.joint.OUT/'prior'/'C2'/video
    pin=read(prior/'sealed.json')
    assert pin['input']==row['reference_sha256'] and sha(prior/'order.npy')==pin['order']
    assert sha(prior/'sealed.json')==read(replay.joint.OUT/'priors.json')['units'][str(prior)]
    expected_order=np.load(prior/'order.npy',mmap_mode='r')
    root=OUT/video
    results={}
    base=replay.LedgerGaze
    for device in devices:
        class DeviceGaze(base):
            schur_device=device

            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                assert all(type(s).__name__=='SchurStream' and s.device.type==device for s in self.streams)

        if 'cuda' in devices:
            torch.cuda.synchronize()
        start=perf_counter()
        with patch.object(replay,'LedgerGaze',DeviceGaze):
            pred,order,stats,overrides=replay.kernel(case,md,answers,root/device)
        if 'cuda' in devices:
            torch.cuda.synchronize()
        results[device]=dict(wall=perf_counter()-start,adapt=stats['adapt_and_emit_sec'],calls=stats['actual_calls'],
                             archive_changed_rows=int((pred!=expected).sum()),
                             archive_order_changes=int((replay.fair.operational_order(order,pred,obs)!=expected_order).sum()),
                             internal_choice_changes=overrides)
    assert not guard
    receipt=dict(source=sha(book),archived_order=pin['order'],results=results,
                 allocated_peak_bytes=torch.cuda.max_memory_allocated() if 'cuda' in devices else 0,
                 GPU=card,GT_open_attempts=0)
    write(root/('actual_'+'_'.join(devices)+'.json'),receipt)
    print(video,results,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('video',choices=('0005','0011','0019'))
    p.add_argument('device',nargs='+',choices=('cpu','cuda'))
    a=p.parse_args()
    measure(a.video,a.device)
