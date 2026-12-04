"""Validate first 32 frames from raw pixels without opening a later frame."""
from pathlib import Path
import json
import os
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

import a800_face_mask_source as pipeline
from scripts import presence_export_target as exporter
from flex_uda.a100.mechanism import generation_guard, metadata
from flex_tta.runtime.pf_receipts import file_sha as sha, atomic_json as write

OUT=Path('/dev/shm/face_exact_mask_cold_20261204')

def read(path):
    return json.loads(path.read_text())


def prefix():
    target,direction='KITTI-V2', 'C2'
    video='0005'
    guard=generation_guard()
    bank=metadata(target)['videos'][video]
    frames=sorted(set(map(int,np.asarray(bank['observations'])[:,0])))
    subset=frames[:32]
    image_root=Path(bank['image_root']).resolve()
    forbidden=[]
    opened=set()

    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,Path)):
            return
        p=Path(os.fsdecode(args[0]))
        if p.suffix!='.png' or not p.stem.isdecimal():
            return
        if p.parent.resolve()!=image_root:
            return
        frame=int(p.stem)
        if frame>subset[-1]:
            forbidden.append(frame)
            raise PermissionError('Raw later image entered prefix')
        opened.add(frame)

    sys.addaudithook(audit)
    original=exporter.export_video

    def limited(*args,**kwargs):
        kwargs['frame_ids']=subset
        return original(*args,**kwargs)

    out=OUT/'prefix'
    start=perf_counter()
    with patch.object(exporter,'export_video',limited):
        pipeline.export(direction,video,out,True)
    assert not forbidden and not guard and opened==set(subset)
    src=read(out/'sealed.json')
    full=read(OUT/'source_pairs'/'C2'/'R1'/'BROADCAST'/'data'/'sealed.json')
    p,q=Path(src['asset']),Path(full['asset'])
    early=np.load(p/'observations.npy')
    data=np.load(q/'observations.npy')
    n,k=len(data),len(early)
    np.testing.assert_array_equal(early,data[:k])
    assert data[k,0]>subset[-1]
    nq=src['elements']//k
    for file,tail in (('margin.npy',()),('pcd.npy',(768,)),('index.npy',(3,))):
        compact=np.load(p/file,mmap_mode='r').reshape((nq,k,*tail))
        prior=np.load(q/file,mmap_mode='r').reshape((nq,n,*tail))
        np.testing.assert_array_equal(compact,prior[:,:k])
    for file in ('boxes.npy','sentence.npy'):
        prev=np.load(q/file)
        if file=='boxes.npy':
            prev=prev[:k]
        np.testing.assert_array_equal(np.load(p/file),prev)
    out_receipt=dict(cutoff=subset[-1],frames=subset,observations=k,queries=nq,rows=k*nq,
                    later_images=len(forbidden),GT_open_attempts=0,exact=True,
                    source_hash=sha(out/'sealed.json'),
                    full_hash=sha(OUT/'source_pairs'/'C2'/'R1'/'BROADCAST'/'data'/'sealed.json'),
                    seconds=perf_counter()-start)
    write(OUT/'prefix.json',out_receipt)
    print('PREFIX EXACT',out_receipt,flush=True)


if __name__=='__main__':
    prefix()
