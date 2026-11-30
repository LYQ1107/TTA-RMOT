"""Run each fixed-frame DINO extraction once, reusing only verified completed videos."""
import argparse
import subprocess
import sys
from pathlib import Path
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import metadata,PAIRS
from scripts.a800_face_frame_appearance import OUT,BANK,PUBLIC,read


def list_videos():
    vids=[]
    for pair in ('C1','C2','C3'):
        target=PAIRS[pair][1]
        for v,b in metadata(target)['videos'].items():
            vids.append((len(b['observations']),pair,target,v))
    assert len(vids)==74
    return sorted(vids,reverse=True)


def verify(target,v):
    p=OUT/target/v
    a=read(p/'receipt.json')
    assert a['fresh_sha']==file_sha(p/'features.npy') and not a['GT_open_attempts']
    assert np.array_equal(np.load(p/'observations.npy'),np.load(BANK/target/v/'observations.npy'))
    assert np.array_equal(np.load(p/'valid.npy'),np.load(BANK/target/v/'valid.npy'))
    return a


def run(shard):
    load=np.zeros(8)
    groups=[[] for _ in load]
    for n,pair,target,v in list_videos():
        i=int(np.argmin(load));groups[i].append((pair,target,v));load[i]+=n
    for pair,target,v in groups[shard]:
        if not (OUT/target/v/'receipt.json').is_file():
            subprocess.run([sys.executable,'-m','scripts.a800_face_frame_appearance',pair,'--video',v],check=True)
        verify(target,v)
        print('verified',target,v,flush=True)


def seal():
    data=[verify(target,v) for _,_,target,v in list_videos()]
    atomic_json(PUBLIC/'face_raw_frame_features_20261201.json',dict(videos=data,
        rows=sum(a['rows'] for a in data),GT_open_attempts=0,root=str(OUT)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run','seal'])
    p.add_argument('--shard',type=int)
    a=p.parse_args()
    run(a.shard) if a.phase=='run' else seal()
