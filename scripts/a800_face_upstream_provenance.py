"""Verify the six sealed source margin and 148 PCD inputs used by the online learner."""
from pathlib import Path
import json
import hashlib
import numpy as np
from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,metadata,generation_guard
from flex_uda.a100.runtime import relocate
from flex_uda.active.joint_observation_inputs import use_verified_local_features
from flex_uda.active import observation_learning_inputs as source
from scripts.a800_face_stream25 import PUBLIC,read,cases
from scripts.a800_face_prefix_pilot import frame_one_pcd

def run():
    guard=generation_guard()
    use_verified_local_features()
    bank=read(Path('results/multidomain_generality/margin_paths.json'))['files']
    pairs={}
    episodes={}
    for pair,(model,target) in PAIRS.items():
        d=next(d for d in bank if (d['target'],d['model'],d['coverage'])==(target,model,'complete'))
        fp=relocate(d['path'])
        assert fp.stat().st_size==d['bytes'] and file_sha(fp)==d['sha256']
        pairs[pair]=dict(target=target,source=model,path=str(fp),sha=d['sha256'],bytes=d['bytes'])
    for c in cases():
        pair,v=c['pair'],c['evaluated_video']
        model,target=PAIRS[pair]
        p=source.HISTORY/'features'/target/model/'videos'/v
        seal=read(p/'seal.json')
        for name in ('pcd.npy','index.npy','observations.npy','metadata.json'):
            assert file_sha(p/name)==seal['files_sha256'][name],(pair,v,name)
        observations=np.asarray(metadata(target)['videos'][v]['observations'])
        first=observations[observations[:,0]==observations[:,0].min()]
        queries=read(Path(c['temporal_queries']))['queries']
        a=frame_one_pcd(target,model,v,queries,first)
        assert np.isfinite(a).all()
        episodes[pair+'/'+v]=dict(first_frame=int(first[0,0]),first_observations=len(first),
            queries=len(queries),reference_seal_sha=file_sha(p/'seal.json'),pcd_path=str(p/'pcd.npy'),
            pcd_sha=seal['files_sha256']['pcd.npy'],first_frame_input_sha=hashlib.sha256(a.tobytes()).hexdigest())
    assert len(episodes)==148 and len(pairs)==6 and not guard
    result=dict(pairs=pairs,units=episodes,GT_open_attempts=0,
        producer_modules={p:file_sha(Path(p)) for p in ('scripts/presence_export_target.py','flex_uda/presence/runtime.py',
                'flex_tta/runtime/dance_episode.py','flex_tta/runtime/frozen_features.py','flex_uda/model/flexhook_uda.py',
                'scripts/multidomain_kitti_scores.py','scripts/multidomain_sports_smoke.py')})
    atomic_json(PUBLIC/'face_stream25_upstream_integrity_20261201.json',result)
    print('verified',len(pairs),len(episodes),flush=True)


if __name__=='__main__':run()
