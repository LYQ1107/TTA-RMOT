"""Dense algebra contract and journal-checked, autonomous GPU timing."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import generation_guard
from flex_uda.active.costed_fixation import CostedFixation
from flex_uda.active.prefix_rkhs import EvidenceStream, PrefixRanker
from flex_uda.active.schur_fixation import SchurStream,SchurFixation
from scripts.a800_face_gaze_replay import journal
from scripts.a800_face_kitti_prefix_confirmation import PUBLIC,V6,read
from scripts.a800_face_prefix_pilot import stream
from scripts.a800_face_trail_control import original

OUT = V6.parent/'face_schur_replay_20261130'


def contract():
    rng=np.random.RandomState(17)
    x=rng.normal(size=(11,5))
    texts=rng.normal(size=(8,6))
    texts/=np.linalg.norm(texts,axis=1,keepdims=True)
    kernel=.8*texts@texts.T+.2*np.eye(8)
    cpu=EvidenceStream(kernel)
    fast=SchurStream(kernel,'cpu')
    errors=[]
    def compare(a,b):
        errors.append(float(np.max(np.abs(a-b))))
        np.testing.assert_allclose(a,b,atol=3e-10,rtol=1e-10)
    for n in range(31):
        tracks=np.arange(len(x))
        k=rng.randint(0,len(x),size=n%4+1)
        q=rng.randint(0,len(kernel),size=len(k))
        y=rng.normal(size=len(k))
        for s in [cpu,fast]:
            s.append(q,tracks[k],x[k],y)
        compare(cpu.alpha,fast.alpha.numpy())
        compare(np.linalg.inv(cpu.factor@cpu.factor.T),fast.precision.numpy())
        K=cpu.track_cross(tracks,x)
        F=fast.track_cross(tracks,x)
        compare(cpu.residuals(K),fast.residuals(F))
        cells=rng.randint(0,8,size=(20,2))
        u,v=cells.T
        compare(cpu.variance(K,u,v),fast.variance(F,u,v))
        j=(v+1)%len(x)
        prior=2-np.exp(-.5*((x[v]-x[j])**2).sum(1))
        compare(CostedFixation.relative_variance(cpu,K,u,v,j,prior),fast.contrast_variance(F,u,v,j,prior))
        left=np.arange(14)
        right=np.r_[np.full(8,-1),np.arange(14,20)]
        risk=rng.uniform(size=len(left))
        proposals=(cells[:3],cells[3:6])
        compare(CostedFixation.proposal_gains(cpu,tracks,x,K,cells,proposals,left,right,risk),
                fast.reductions(tracks,x,F,cells,proposals,left,right,risk))
    return dict(checks=len(errors),worst_absolute_error=max(errors))


class WithAbsolute(SchurFixation):
    def emit(self,margin,prediction):
        ranks=super().emit(margin,prediction)
        self.readouts['ABSOLUTE']=PrefixRanker.emit(self,margin,prediction)
        return ranks


def run(video):
    torch.cuda.set_per_process_memory_fraction(.13)
    guard=generation_guard()
    src,absolute=original(video)
    rows=journal(src)
    assert file_sha(src/'answers.jsonl')==read(src/'receipt.json')['answers_sha256']
    case=next(c for c in read(V6/'registration.json')['cases'] if (c['pair'],c['evaluated_video'])==('C2',video))
    extra={}
    torch.cuda.synchronize()
    start=time.perf_counter()
    scores,_,stats=stream(case,None,src,journal=rows,ranker_class=WithAbsolute,extra_readouts=extra)
    torch.cuda.synchronize()
    wall=time.perf_counter()-start
    checks={}
    for name,path in [('ABSOLUTE',absolute)]+[(name,src/name) for name in ('NATIVE_RANK','EVIDENCE_RANK','FIXED_RANK')]:
        old=np.load(path/'scores.npy')
        now=extra[name]
        err=np.max(np.abs(old-now))
        checks[name]=dict(exact_scores=bool(np.array_equal(old,now)),max_abs=float(err),
                          nonidentical=int(np.count_nonzero(now!=old)),different_output_rows=int(np.count_nonzero((old>0)!=(now>0))))
        assert checks[name]['different_output_rows']==0 and err<1e-5
    assert not guard and stats['actual_calls']==len(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    result=dict(video=video,metrics=checks,rows=int(scores.size),stats=stats,wall_sec=wall,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),
                GT_open_attempts=len(guard),calls_replayed=len(rows),new_teacher_calls=0,source_sha=file_sha(src/'answers.jsonl'))
    atomic_json(OUT/(video+'.json'),result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['contract','run'])
    p.add_argument('--video')
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.phase=='contract':
        result=contract()
        atomic_json(PUBLIC/'face_schur_cpu_contract_20261130.json',result)
        print(result)
    else:
        run(args.video)
