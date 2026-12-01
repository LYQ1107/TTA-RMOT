"""Seal two causal rosters and the time at which a question can change the chosen readout."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from flex_uda.a100.runtime import ROOT as REPO,relocate
from scripts.a800_face_entailment import (ROOT as STRICT,EDGE,PAIRS,task,cohort,read,file_sha,atomic_json,
    subset_metadata,metadata,mask_from_seal,margin_bank,generation_guard)

OUT=STRICT.parent/'face_roster_choice_20261201'


def prepare(case):
    guard=generation_guard()
    d,v,t=case['pair'],case['evaluated_video'],case['target']
    seal=read(STRICT/'full_seal.json')
    root=STRICT/d/v;assert seal['units'][str(root)]==file_sha(root/'sealed.json')
    md=subset_metadata(t,v)
    a=mask_from_seal(Path(task(root,'STRICT')['folder']),md)
    n=a.shape[1];model=PAIRS[d][0]
    episodes=[e for e in metadata(t)['episodes'] if e['video_id']==v]
    ids=[e['expression_id'] for e in episodes]
    assert ids==[e['expression_id'] for e in md['episodes']]
    native=margin_bank(t,model);b=np.stack([native[e['start']:e['start']+n]>0 for e in episodes])
    source=EDGE/'RSI'/d/v;file=source/'actions.json';s=read(source/'sealed.json')
    assert file_sha(file)==s['files']['actions.json']
    acts=read(file);paid=defaultdict(set)
    for x in acts:
        assert max(x['causal_frames'])<=x['frame_id'] and x['query_id'] in ids
        paid[x['query_id']].add(x['frame_id'])
    frames=np.asarray(md['videos'][v]['observations'])[:,0]
    bins=np.stack([np.searchsorted(sorted(paid[q]),frames,side='right') for q in ids])
    out=OUT/'proposals'/d/v;out.mkdir(exist_ok=True,parents=True)
    f=out/'masks.npz';np.savez_compressed(f,a=a,b=b,bins=bins,frames=frames)
    assert not guard and a.shape==b.shape==bins.shape
    atomic_json(out/'seal.json',dict(sha=file_sha(f),questions=len(acts),queries=len(ids),
        action_sha=file_sha(file),source_parent=seal['units'][str(root)],gt=len(guard)))
    return str(out),file_sha(out/'seal.json')


def main():
    guard=generation_guard()
    registry=read(REPO/'results/multidomain_generality/margin_paths.json')['files']
    sources={}
    for p,(model,target) in PAIRS.items():
        s=next(x for x in registry if x['target']==target and x['model']==model and x['coverage']=='complete')
        f=relocate(s['path']);actual=file_sha(f);assert actual==s['sha256']
        sources[p]=dict(path=str(f),sha=actual)
    with ProcessPoolExecutor(8) as pool:units=dict(pool.map(prepare,cohort('full')))
    assert not guard and len(units)==148
    atomic_json(OUT/'sealed.json',dict(units=units,sources=sources,gt=len(guard)))


if __name__=='__main__':main()
