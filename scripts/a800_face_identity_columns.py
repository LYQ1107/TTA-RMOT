"""Reveal only paid, immutable soft answers after choosing each causal fixation."""
from collections import defaultdict,Counter
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from flex_uda.active.identity_edge import student_probability
from flex_uda.active.representative_fixations import contract,identity_kernel,purchase_mask,reconstruct
from scripts.a800_face_point_glance import WORD,PAIRS,inputs,generation_guard,file_sha,read,atomic_json
from scripts.a800_face_measurement_tables import PUBLIC,table

ROOT=WORD.parent/'face_identity_columns_20261201'
POLICIES=('SCATTER','UNIFORM_COLUMN','PIVOT_COLUMN','FEEDBACK_COLUMN')
READS=('LOCAL','KERNEL','RECURSIVE')


def run():
    contract();guard=generation_guard();fs,bank=inputs();donor=read(WORD/'count_seal.json')
    grouped=defaultdict(list)
    for f in fs:grouped[f['target'],f['video']].append(f)
    raw=ROOT/'raw';raw.mkdir(parents=True,exist_ok=True)
    hashes={}
    for direction,(model,t) in PAIRS.items():
        for (target,v),frames in sorted(grouped.items()):
            if target!=t:continue
            parent_file=WORD/'count'/direction/(v+'.json')
            assert file_sha(parent_file)==donor['seals'][direction+'/'+v]
            masks={q['key']:q['indices'][0] for q in read(parent_file) if q['view']=='CROP'}
            sums={p:np.array([.5,1.]) for p in POLICIES}
            dest=raw/direction/v;dest.mkdir(parents=True,exist_ok=True)
            for f in sorted(frames,key=lambda a:a['frame']):
                keys=[q['id'] for q in sorted(f['queries'],key=lambda q:q['query'])]
                ids=np.array(f['track_ids'])
                assert all(np.array_equal(ids,bank[k]['track_ids']) for k in keys)
                source=np.array([expit(np.asarray(bank[k]['margins'][model],float)) for k in keys])
                selected=np.array([np.isin(np.arange(len(ids)),masks[k]) for k in keys])
                prior=student_probability(selected,source)
                kernel=identity_kernel(source)
                seed=int.from_bytes(hashlib.sha256(f"{direction}/{v}/{f['frame']}".encode()).digest()[:4],'little')
                meta={};arrays=dict(ids=ids,keys=np.array(keys),prior=prior,parent=selected)
                for i,policy in enumerate(POLICIES):
                    w=float(np.clip(sums[policy][0]/sums[policy][1],0,1))
                    paid=purchase_mask(policy,kernel,ids,prior.shape,np.random.RandomState(seed),w)
                    answers=np.full(prior.shape,np.nan)
                    for a,b in zip(*np.nonzero(paid)):
                        answers[a,b]=bank[keys[a]]['probabilities']['TEACHER_CROP'][b]
                    pred,num,den,ev=reconstruct(prior,kernel,paid,answers,w)
                    sums[policy]+=np.array([num,den])
                    arrays[f'p{i}']=pred;arrays[f'b{i}']=paid
                    arrays[f'e{i}']=np.asarray(ev,float).reshape(-1,3)
                    meta[policy]=dict(w=w,num=num,den=den,budget=int(paid.sum()),pictures=int(paid.any(0).sum()))
                path=dest/(str(f['frame'])+'.npz');np.savez_compressed(path,**arrays)
                receipt=path.with_suffix('.json');atomic_json(receipt,meta)
                hashes[str(path)]=[file_sha(path),file_sha(receipt)]
    assert not guard
    atomic_json(ROOT/'forecast_seal.json',dict(files=hashes,gt=len(guard),frames=len(fs)))


if __name__=='__main__':run()
