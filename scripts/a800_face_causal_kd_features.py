"""Verify the 9352-D prefix feature path on three complete streams, CPU only."""
from collections import defaultdict
import hashlib

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.a100.mechanism import generation_guard
from flex_uda.active.causal_full_features import CausalFullFeatures
from flex_uda.active.joint_observation_inputs import trajectory_features
from scripts.a800_face_contrast_pilot import PUBLIC
from scripts.a800_face_prefix_pilot import CASES


def check(pair,v):
    cut=None
    result={}
    for run in ('truncated','full'):
        f=CausalFullFeatures(pair,v)
        by=defaultdict(list)
        for i,(t,tr) in enumerate(f.obs):
            by[t].append(i)
        frames=sorted(by)
        cut=frames[len(frames)//2]
        digest=hashlib.sha256()
        n=0
        for t in frames:
            if run=='truncated' and t>cut:break
            ids=np.array(by[t])
            f.ingest(t,ids)
            q=(t+np.arange(len(ids)))%len(f.query_ids)
            xs=f.rows(q,np.arange(len(ids)))
            assert np.isfinite(xs).all()
            assert (f.obs[f.anchors[f.present],0]<=t).all()
            if t<=cut:
                digest.update(xs.tobytes())
                n+=len(q)
        result[run]=digest.hexdigest()
        if run=='full':
            reference=trajectory_features(f.obs,f.kinematics[:,12:16],f.stride)
            result['max_absolute_trajectory_error']=float(np.max(abs(reference-f.kinematics[:,:12])))
            assert result['max_absolute_trajectory_error']<2e-5
    assert result['truncated']==result['full']
    return dict(**result,cutoff=int(cut),observations_checked=n,dim=9352)


if __name__=='__main__':
    guard=generation_guard()
    res={p+'/'+v:check(p,v) for p,v in CASES}
    assert not guard
    atomic_json(PUBLIC/'face_causal_9352_input_check_20261130.json',dict(results=res,GT_open_attempts=len(guard)))
    print(res)
