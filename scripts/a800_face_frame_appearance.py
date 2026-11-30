"""Remeasure the inherited frozen appearance descriptors with only a single frame per batch."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import generation_guard,PAIRS
from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
from flex_uda.active.frozen_appearance import crop_tensor,load_model,WEIGHT
from scripts.a100_dino_appearance_collect import input_arrays
from scripts.a100_dino_fullsix_collect import OUT as BANK
from scripts.a800_face_prefix_pilot import CASES,V6
from scripts.a800_face_kitti_prefix_confirmation import PUBLIC,read

OUT=V6.parent/'face_frame_appearance_20261130'


def extract(pair,v):
    configure_before_cuda()
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(1)
    guard=generation_guard()
    target=PAIRS[pair][1]
    spec=read(PUBLIC/'query_independent_DINO_asset_verification_20261125.json')
    assert file_sha(WEIGHT)==spec['weight_sha256']
    bank,obs,boxes=input_arrays(target,v)
    p=OUT/target/v
    p.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    model=load_model('cuda')
    torch.cuda.synchronize()
    loaded=time.perf_counter()-start
    values=np.zeros((len(obs),768),dtype=np.float32)
    valid=np.zeros(len(obs),dtype=bool)
    forward=0.
    for t in np.unique(obs[:,0]):
        ids=np.flatnonzero(obs[:,0]==t)
        images=[]
        selected=[]
        suffix='.jpg' if target=='SportsMOT' else '.png'
        with Image.open(Path(bank['image_root'])/f'{int(t):06d}{suffix}') as source:
            rgb=source.convert('RGB')
            for idx in ids:
                tensor=crop_tensor(rgb,boxes[idx])
                if tensor is not None:
                    images.append(tensor)
                    selected.append(idx)
        for a in range(0,len(images),32):
            begin=time.perf_counter()
            with torch.inference_mode():
                feats=model(torch.stack(images[a:a+32]).cuda()).cpu().float().numpy()
            forward+=time.perf_counter()-begin
            valid[selected[a:a+32]]=True
            values[selected[a:a+32]]=feats
    elapsed=time.perf_counter()-start
    old=BANK/target/v
    assert np.array_equal(np.load(old/'observations.npy'),obs)
    assert np.array_equal(np.load(old/'valid.npy'),valid)
    orig=np.load(old/'features.npy',mmap_mode='r')
    delta=np.abs(values-orig)
    np.save(p/'features.npy',values)
    np.save(p/'valid.npy',valid)
    np.save(p/'observations.npy',obs)
    assert not guard
    receipt=dict(pair=pair,video=v,frames=int(len(np.unique(obs[:,0]))),rows=len(obs),frozen_weight_sha=spec['weight_sha256'],
        parameters=spec['model_parameters'],seconds_from_model_load=elapsed,loading_seconds=loaded,forward_seconds=forward,
        exact_rows=int((delta.max(1)==0).sum()),max_abs=float(delta.max()),mean_abs=float(delta.mean()),
        minimum_cosine=float(np.min((values[valid]*orig[valid]).sum(1)/(np.linalg.norm(values[valid],axis=1)*np.linalg.norm(orig[valid],axis=1)))),
        archive_sha=file_sha(old/'features.npy'),fresh_sha=file_sha(p/'features.npy'),GT_open_attempts=len(guard))
    atomic_json(p/'receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair',choices=list(PAIRS))
    parser.add_argument('--video')
    args=parser.parse_args()
    extract(args.pair,args.video or dict(CASES)[args.pair])
