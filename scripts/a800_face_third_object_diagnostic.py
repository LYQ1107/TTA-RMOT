"""Score teacher discrimination on the already-sealed new paid addresses."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import rankdata

import a800_face_third_object as run

THRESHOLDS = (.5, .7, .9)


def observe(item):
    from scripts.a800_face_proxy_risk import truth
    receipt=run.verify(item)
    trial=run.verify(receipt['audit']['source'])
    plan=run.verify(trial['source'])
    key=receipt['key']
    d,v=key.split('/')
    _,_,(_,md,obs,_,raw,*_)=run.inputs(key,plan['input'])
    target=run.gaze.PAIRS[d][1]
    loc={tuple(p):i for i,p in enumerate(obs)}
    match=truth(md,target,v)
    baseline=run.official.fair.source_mask(receipt['tasks']['BASE'],receipt['pins']['BASE'],md)
    measures=[]
    for slot in plan['actions']:
        if slot['reason']!='NEW':
            continue
        frame=slot['t']
        k=slot['third']
        col=loc[frame,k]
        p=trial['results'][f'{frame}/{slot["slot"]}']['SPLIT_NEW']['addition']
        for q,teacher in zip(slot['addition'],p,strict=True):
            measures.append((bool(match[q,col]),float(teacher),float(raw[q,col]),bool(baseline[q,col])))
    return key,measures


def summarize(x):
    y=x[:,0].astype(bool)
    pos=int(y.sum())
    neg=len(y)-pos
    ranks=lambda k:float((rankdata(x[:,k])[y].sum()-pos*(pos+1)/2)/(pos*neg)) if pos and neg else None
    out={}
    for t in THRESHOLDS:
        selected=x[:,1]>=t
        out[str(t)]=dict(true_yes=int((selected&y).sum()),false_yes=int((selected&~y).sum()),
                         recovered_true=int((selected&y&~x[:,3].astype(bool)).sum()))
    return dict(rows=len(y),matches=pos,misses=int((y&~x[:,3].astype(bool)).sum()),
                teacher_auroc=ranks(1),source_auroc=ranks(2),thresholds=out)


def main():
    run.ledger.canonical_oracle()
    source=run.OUT/'tracking'/'before_GT.json'
    master=run.read(source)
    assert not master['GT_open_attempts']
    records=defaultdict(list)
    per_video={}
    with ProcessPoolExecutor(8) as pool:
        for k,rows in pool.map(observe,master['units'].items()):
            assert rows
            per_video[k]=summarize(np.asarray(rows))
            records[k.split('/')[0]].extend(rows)
    run.write(run.OUT/'DIAGNOSTIC.json',dict(source=run.pin(source),choice='none',
              directions={d:summarize(np.asarray(rows)) for d,rows in records.items()},video=per_video))


if __name__=='__main__':
    main()
