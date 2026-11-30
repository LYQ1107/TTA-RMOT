"""One-step sampling risks conditional on a common, sparse causal audit history."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from scipy.special import expit

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,generation_guard
from scripts.a800_face_stream25 import PUBLIC,read


def probabilities(value):
    return value/value.sum() if value.sum()>0 else np.ones(len(value))/len(value)


def main():
    guard=generation_guard()
    source=read(Path('results/search_feasibility/input_inventory.json'))['runtime']
    f=Path(source['path'])
    assert file_sha(f)==source['sha256']
    with f.open() as stream:
        rows=sorted(map(json.loads,stream),key=lambda r:(r['target'],r['video'],r['query'],int(r['frame'])))
    previous={}
    totals=defaultdict(list)
    for row in rows:
        n=row['N']
        uniform=np.ones(n)/n
        chosen=np.random.RandomState(row['subseed']).randint(n)
        for pair,(model,target) in PAIRS.items():
            if target!=row['target']:
                continue
            margin=np.asarray(row['margins'][model])
            order=np.lexsort((row['track_ids'],-margin))
            rank=np.argsort(order)
            bins=4*rank//n
            p=expit(margin)
            ambiguity=4*p*(1-p)
            for view,answers in row['probabilities'].items():
                y=np.asarray(answers)
                key=(pair,row['video'],row['query'],view)
                if key not in previous:
                    previous[key]=np.vstack((np.ones(4),np.full(4,.5),np.full(4,.5)))
                hist=previous[key]
                mean=hist[1]/hist[0]
                sd=np.sqrt(np.maximum(0,hist[2]/hist[0]-mean**2))
                design={'U':uniform,'B':(uniform+probabilities(ambiguity))/2,
                        'V':(uniform+probabilities(sd[bins]))/2,'RAW_U':uniform}
                for method,pr in design.items():
                    b=np.zeros(n) if method=='RAW_U' else mean[bins]
                    estimate=b.sum()+(y-b)/pr
                    assert abs(pr@estimate-y.sum())<1e-10
                    totals[pair,view,method].append([pr@(estimate-y.sum())**2,pr@ambiguity])
                hist[:,bins[chosen]]+=[1.,y[chosen],y[chosen]**2]
    results={}
    for key,values in totals.items():
        mse,amb=np.mean(values,axis=0)
        results['/'.join(key)]={'rmse':float(np.sqrt(mse)),'source_boundary_ambiguity':float(amb),'lists':len(values)}
    assert len(results)==72 and not guard
    atomic_json(PUBLIC/'face_joint_sampling_check_20261201.json',dict(results=results,lists=len(rows),
                  source=source,GT_open_attempts=len(guard),new_teacher_calls=0))


if __name__=='__main__':
    main()
