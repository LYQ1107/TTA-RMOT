"""Evaluate fixed thresholds on the same real answers without choosing a deployable threshold."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter
import argparse

import numpy as np

import a800_face_original_purchase as crop

OUT=Path('/dev/shm/face_real_readout_envelope_20261204')
GRID={f'P{p:02d}_N{n:02d}':(p/100.,n/100.) for p,n in product((55,65,75,85,90,95),(5,10,20,30))}
CHECK='P90_N10'
BEFORE=crop.OUT/'tracking'/'before_GT.json'
EVIDENCE=crop.OUT/'evidence.json'
read,write,verify,pin,sha=crop.read,crop.write,crop.verify,crop.pin,crop.sha
gaze,official=crop.gaze,crop.official


def age_cube(obs,shape,responses,direct,fps):
    scores=np.full(shape,np.nan)
    held={}
    before=set()
    prev=None
    for t,cols in gaze.by_frame(obs).items():
        visible={int(obs[j,1]):int(j) for j in cols}
        stable=before&set(visible) if prev==t-1 else set()
        root=direct.get(t,{})
        for cell,(tm,_) in list(held.items()):
            if cell[1] not in stable or t-tm>=10*fps or cell in root:
                del held[cell]
        event=responses.get(t)
        if event is not None:
            k=event['k']
            for q,p in zip(event['queries'],event['prob'],strict=True):
                assert (q,k) not in root
                held[q,k]=(t,p)
        for (q,k),(_,p) in held.items():
            scores[q,visible[k]]=p
        before=set(visible)
        prev=t
    return scores


def threshold(base,p,upper,lower):
    return (base|(p>=upper))&~(p<=lower)


def test():
    obs=np.array([[0,1],[0,2],[1,1],[2,1],[3,1],[5,1]])
    base=np.array([[False,True,False,False,True,True]])
    new={0:dict(k=1,queries=[0],prob=[.9]),3:dict(k=1,queries=[0],prob=[.1])}
    prior={2:{(0,1):0.6}}
    p=age_cube(obs,base.shape,new,prior,1)
    ans=threshold(base,p,.9,.1)
    assert ans.tolist()==[[True,True,True,False,False,True]]
    np.testing.assert_array_equal(p[:,:4],age_cube(obs[:4],(1,4),new,prior,1))
    print('PASS chronological thresholds, same-time root and track break',flush=True)


def one(item):
    reference,evidence=item
    guard=gaze.generation_guard()
    parent=verify(reference)
    key=parent['key']
    folder=OUT/'tracking'/'masks'/key
    origin=parent['tasks']['CROP_10']
    tasks=dict(BASE=origin)
    c=Counter()
    if evidence is None:
        tasks.update(dict.fromkeys(GRID,origin))
    else:
        pack=verify(evidence)
        assert not pack['GT_open_attempts']
        plan=verify(pack['plan'])
        card=plan['card']
        d,v=key.split('/')
        target,md,obs,base,text,_,z=crop.prior.inputs(card)
        _,_,_,originals=crop.prior.addresses(card,target,md,text,z)
        fps=crop.prior.recent.review.archive.FPS[target]
        new={r['t']:r for r in verify(pack['data'])}
        p=age_cube(obs,base.shape,new,originals,fps)
        cutoff=(int(obs[0,0])+int(obs[-1,0]))//2
        short=obs[:,0]<=cutoff
        np.testing.assert_array_equal(p[:,short],age_cube(obs[short],base[:,short].shape,new,originals,fps))
        truth_free_origin=official.fair.source_mask(origin,parent['pins']['CROP_10'],md)
        np.testing.assert_array_equal(truth_free_origin,threshold(base,p,*GRID[CHECK]))
        doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=parent['pins']['CROP_10'])
        for name,(a,b) in GRID.items():
            q=threshold(base,p,a,b)
            c[name]=int(q.sum())
            tasks[name]=origin if np.array_equal(q,truth_free_origin) else official.compact.save_mask(
                         folder/name,md,q.ravel(),doc,name,origin)
    assert not guard
    return official.seal(folder,dict(key=key,tasks=tasks,audit=dict(prefix=True,costs={},counts=c,
                             reference=reference,evidence=evidence)))


def prepare():
    s=perf_counter()
    test()
    a,b=map(read,(BEFORE,EVIDENCE))
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    assert len(a['units'])==148 and len(b['units'])==8
    jobs=[(r,b['units'].get(verify(r)['key'])) for r in a['units'].items()]
    with ProcessPoolExecutor(16) as pool:
        data=dict(pool.map(one,jobs))
    assert len(data)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=data,
                   sources=dict(map(pin,(BEFORE,EVIDENCE,OUT/'PROTOCOL.md'))),GT_open_attempts=0,
                   threshold_grid=GRID,totals=dict(videos=148,queries=3506),seconds=perf_counter()-s))
    print('SEALED COMPLETE REAL-ANSWER THRESHOLD GRID',len(data),len(GRID),flush=True)


def evaluate():
    s=perf_counter()
    dst=OUT/'tracking'
    record=read(dst/'before_GT.json')
    assert set(record['threshold_grid'])==set(GRID) and not record['GT_open_attempts']
    ck=official.evaluate(dst,methods=list(GRID),expected_units=148,comparisons=[(a,'BASE') for a in GRID],
                        aggregate_existing=(dst/'official_receipts.json').exists())
    measures=ck['metrics']['native']
    arms=('BASE',*GRID)
    means={a:float(np.mean([v[a]['HOTA'] for v in measures.values()])) for a in arms}
    assert abs(means['BASE']-48.09818987694035)<1e-10 and means[CHECK]==means['BASE']
    net=measures['C2']['BASE']['HOTA']+measures['C5']['BASE']['HOTA']
    one={d:max(GRID,key=lambda k:measures[d][k]['HOTA']) for d in ('C2','C5')}
    upper=means['BASE']+(sum(measures[d][a]['HOTA'] for d,a in one.items())-net)/6
    common=max(GRID,key=means.__getitem__)
    write(OUT/'RESULT.json',dict(scores=ck,grid=GRID,means=means,best_shared=common,best_per_direction=one,
         oracle_separate=upper,cutoff=48.819819,seconds=perf_counter()-s,
         source=pin(dst/'before_GT.json'),posthoc_envelope_only=True))
    print('OPERATING GRID',common,means[common],one,upper,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('prepare','evaluate'))
    globals()[cli.parse_args().phase]()
