"""Finite-population risk of a paid count audit, using only already sealed teacher predictions."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.special import expit

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import generation_guard, PAIRS
from scripts.a800_face_stream25 import PUBLIC,read


def risk(source,teacher,budget):
    n=len(teacher)
    m=min(budget,n)
    residual=teacher-source
    coefficient=n*n*(1-m/n)/m
    ss=float(np.var(residual,ddof=1))
    dense=float(teacher.sum())
    native=float(source.sum())
    estim=n*residual+native
    out=[(native-dense)**2,coefficient*np.var(teacher,ddof=1),coefficient*ss]
    if budget==1:
        assert abs(estim.mean()-dense)<1e-11
        assert abs(np.mean((estim-dense)**2)-out[2])<1e-9
        out+= [abs(native-dense),np.abs(n*teacher-dense).mean(),np.abs(estim-dense).mean(),
               np.mean((estim<0)|(estim>n))]
    return out


def main():
    guard=generation_guard()
    source=read(Path('results/search_feasibility/input_inventory.json'))['runtime']
    f=Path(source['path'])
    assert file_sha(f)==source['sha256']
    groups=defaultdict(list)
    unique=set()
    for line in f.open():
        row=json.loads(line)
        assert row['list_id'] not in unique and row['N']>=2
        unique.add(row['list_id'])
        for pair,(model,target) in PAIRS.items():
            if target!=row['target']:
                continue
            s=expit(np.asarray(row['margins'][model],dtype=float))
            for teacher,probs in row['probabilities'].items():
                for m in (1,2,4):
                    groups[pair,teacher,m].append(risk(s,np.asarray(probs),m))
    result={}
    for (pair,view,m),vals in groups.items():
        a=np.mean(vals,axis=0)
        keys=('native','random_dense_mean','model_plus_residual')
        item=dict(N_lists=len(vals),RMSE=dict(zip(keys,np.sqrt(a[:3]).tolist())))
        if m==1:
            item.update(MAE=dict(zip(keys,a[3:6].tolist())),residual_out_of_range=float(a[-1]))
        result[f'{pair}/{view}/{m}']=item
    assert not guard and len(result)==54
    atomic_json(PUBLIC/'face_count_audit_20261201.json',dict(results=result,lists=len(unique),
            input=source,GT_open_attempts=0,new_teacher_calls=0,unit='one frame and query; teacher soft total'))
    print(len(unique),len(result),flush=True)


if __name__=='__main__':
    main()
