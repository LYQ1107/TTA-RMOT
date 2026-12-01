"""Measure the shared frozen student on raw images; compare regenerated features separately."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,generation_guard,metadata,margin_bank
from flex_uda.a100.runtime import load_student
from scripts.presence_export_target import export_video
from scripts import multidomain_kitti_scores, multidomain_sports_smoke
from flex_uda.active.joint_observation_inputs import use_verified_local_features
from flex_uda.active import observation_learning_inputs

ROOT=Path(__file__).resolve().parents[1]
VENDOR=Path('/data2/user/FlexHook-TTA/vendor/FlexHook')
OUT=ROOT/'a100_runs/visual_classical_20261121/six_direction_20261122/face_set_raw_inputs_20261201'
VIDEO={'C1':'dancetrack0004','C2':'0005','C3':'v_00HRwkvvjtQ_c001'}


def run(pair):
    guard=generation_guard()
    multidomain_kitti_scores.VENDOR=VENDOR
    multidomain_sports_smoke.VENDOR=VENDOR
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.20)
    model,target=PAIRS[pair]
    video=VIDEO[pair]
    folder=OUT/pair
    folder.mkdir(parents=True,exist_ok=True)
    staged=folder/'export'/'videos'/video/'seal.json'
    if (folder/'raw_cost.json').exists():return
    if staged.exists():
        raise RuntimeError('Previous export complete; recover original timings from log before repeating')
    md=metadata(target)
    start=time.perf_counter()
    device=torch.device('cuda:0')
    net,tok,transform,model_receipt=load_student(folder/'student',device,model_name=model,target=target)
    begin=time.perf_counter()
    result=export_video(net,tok,transform,device,md,video,target,model,folder/'export',None,False)
    torch.cuda.synchronize()
    end=time.perf_counter()
    del net
    torch.cuda.empty_cache()
    atomic_json(folder/'timings.json',dict(load_seconds=begin-start,export_seconds=end-begin,wall_seconds=end-start,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak_bytes=torch.cuda.max_memory_allocated(),student=model_receipt))
    compare(pair,guard)


def compare(pair,guard):
    model,target=PAIRS[pair];video=VIDEO[pair];folder=OUT/pair
    fresh=folder/'export'/'videos'/video
    assert read_receipt(fresh/'seal.json')['status']=='FEATURES_SEALED'
    use_verified_local_features()
    legacy=observation_learning_inputs.HISTORY/'features'/target/model/'videos'/video
    md=metadata(target)
    bank=margin_bank(target,model)
    original=np.asarray(md['videos'][video]['observations'])
    obs=np.load(fresh/'observations.npy')
    old_obs=np.load(legacy/'observations.npy')
    old_index={tuple(o):i for i,o in enumerate(old_obs)}
    assert {tuple(o) for o in obs}==set(old_index)==set(map(tuple,original))
    rows=np.array([old_index[tuple(o)] for o in obs])
    native_row={tuple(o):i for i,o in enumerate(original)}
    offset=np.array([native_row[tuple(o)] for o in obs])
    oq={q['expression_id']:i for i,q in enumerate(read_receipt(legacy/'metadata.json')['queries'])}
    starts={q['expression_id']:q['start'] for q in md['episodes'] if q['video_id']==video}
    pcd=np.load(fresh/'pcd.npy',mmap_mode='r')
    old=np.load(legacy/'pcd.npy',mmap_mode='r')
    new_margins=np.load(fresh/'margin.npy',mmap_mode='r')
    exact=flip=count=0;peak=0.;margin_peak=0.
    qs=read_receipt(fresh/'metadata.json')['queries']
    for j,q in enumerate(qs):
        name=q['expression_id']
        for first in range(0,len(obs),2048):
            ix=np.arange(first,min(first+2048,len(obs)))
            a=pcd[j*len(obs)+ix]
            b=old[oq[name]*len(old_obs)+rows[ix]]
            exact+=int(np.all(a==b,axis=1).sum())
            peak=max(peak,float(np.max(np.abs(a.astype(float)-b))))
            m=new_margins[j*len(obs)+ix];n=bank[starts[name]+offset[ix]]
            assert np.isfinite(n).all() and np.isfinite(m).all()
            flip+=int(np.count_nonzero((m>0)!=(n>0)));count+=len(ix)
            margin_peak=max(margin_peak,float(np.max(np.abs(m-n))))
    assert not guard
    store=dict(pair=pair,target=target,video=video,rows=count,pcd_exact_rows=exact,pcd_max_abs=peak,
        official_margin_sign_changes=flip,official_margin_max_abs=margin_peak,feature_seal=file_sha(fresh/'seal.json'),
        GT_open_attempts=len(guard),**read_receipt(folder/'timings.json'))
    atomic_json(folder/'raw_cost.json',store)
    print(json.dumps(store),flush=True)


def read_receipt(path):
    return json.loads(path.read_bytes())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('pair',choices=VIDEO)
    ap.add_argument('--compare',action='store_true')
    a=ap.parse_args()
    if a.compare:compare(a.pair,generation_guard())
    else:run(a.pair)
