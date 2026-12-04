"""Swap count and ordering sources for real directly paired foveal replies."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from scripts import a800_face_visual_dependence as parent

ROOT=parent.OUT/'matched'
PROTO=parent.OUT/'MATCHED.md'
gaze,review,lifetime,run=parent.gaze,parent.review,parent.lifetime,parent.run
read,write,pin,verify=parent.read,parent.write,parent.pin,parent.verify
VIEWS=('FOCUS_VCD','INTACT_AVG')
ARMS=('FOCUS_AT_INTACT','INTACT_AT_FOCUS')


def recompose(obs,base,margin,answer,roots,fps):
    addresses={}
    for row in answer:
        scores=parent.scores(row)
        for u,q in enumerate(row['queries']):
            addresses[row['t'],q,row['k']]=[float(scores[k][u]) for k in VIEWS]
    features=tuple(np.zeros(len(obs),dtype=np.int8) for _ in range(3))
    atlas=[dict(side=0,mot=0) for _ in base]
    live=lifetime.scopes(obs,[(*a,.5) for a in addresses],roots,features,atlas,fps)
    physical=lifetime.tracks(obs)
    scores={a:np.zeros(base.shape) for a in VIEWS}
    direct={a:base.copy() for a in VIEWS}
    for t,q,k,_,lo,hi,*_ in live:
        where=physical[k][lo:hi]
        for name,p in zip(VIEWS,addresses[t,q,k],strict=True):
            signed=review.label(p)
            if signed:
                scores[name][q,where]=signed*(1+abs(2*p-1))
                direct[name][q,where]=signed>0
    paired={a:base.copy() for a in ARMS}
    for t,ix in gaze.by_frame(obs).items():
        locked=defaultdict(set)
        tracks=obs[ix,1]
        for q,k in roots.get(t,{}):
            locked[q].add(k)
        for q in np.flatnonzero((scores[VIEWS[0]][:,ix] != 0).any(1)|(scores[VIEWS[1]][:,ix] != 0).any(1)):
            no_move=np.isin(tracks,list(locked[q]))
            for i,a in enumerate(ARMS):
                vote=direct[VIEWS[1-i]][q,ix]
                out=review.atoms.transfer_count(base[q,ix],no_move,scores[VIEWS[i]][q,ix],
                                                 vote,margin[q,ix],tracks)
                np.testing.assert_array_equal(out[no_move],base[q,ix][no_move])
                paired[a][q,ix]=out
        for i,a in enumerate(ARMS):
            assert np.array_equal(paired[a][:,ix].sum(1),direct[VIEWS[1-i]][:,ix].sum(1))
    return direct,paired


def unit(item):
    guard=gaze.generation_guard()
    z=verify(item)
    assert not z['GT_open_attempts']
    data=verify(z['audit']['evidence'])
    plan=verify(data['plan'])
    key=z['key']
    d,v=key.split('/')
    original=verify(plan['parent'])
    _,target,md,obs,base,_,scope=lifetime.shared.model_inputs(key,original)
    raw=review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
    answer=verify(data['data'])
    roots=review.original_replies(scope,md)
    fps=review.archive.FPS[target]
    masks,paired=recompose(obs,base,raw,answer,roots,fps)
    keep=obs[:,0]<=plan['mid']
    _,head=recompose(obs[keep],base[:,keep],raw[:,keep],[r for r in answer if r['t']<=plan['mid']],roots,fps)
    for arm in VIEWS:
        expected=run.official.fair.source_mask(z['tasks'][arm],z['pins'][arm],md)
        np.testing.assert_array_equal(masks[arm],expected)
    dest=ROOT/'units'/key
    archive=z['tasks']['INTACT_AVG']
    tasks={'BASE':archive,**{k:z['tasks'][k] for k in VIEWS}}
    payload=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=z['pins']['INTACT_AVG'])
    for a,x in paired.items():
        np.testing.assert_array_equal(x[:,keep],head[a])
        reused=next((k for k in VIEWS if np.array_equal(x,masks[k])),None)
        tasks[a]=tasks[reused] if reused else run.official.compact.save_mask(dest/a,md,x.ravel(),payload,a,archive)
    assert not guard
    return run.official.seal(dest,dict(key=key,tasks=tasks,audit=dict(prefix=True,counts={},source=item)))


def generate():
    start=perf_counter()
    guard=gaze.generation_guard()
    s=parent.OUT/'confirm'/'tracking'/'before_GT.json'
    z=read(s)
    assert not z['GT_open_attempts'] and len(z['units'])==148
    # The original masks must have matching official payloads before they are aliased.
    receipts=s.with_name('official_receipts.json')
    official=read(receipts)
    assert official['predictions']==parent.sha(s) and official['exact_recompute_error']==0
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(unit,z['units'].items()))
    assert not guard and len(units)==148
    write(ROOT/'before_GT.json',dict(units=units,sources=dict(map(pin,(s,receipts,PROTO))),
          GT_open_attempts=0,seconds=perf_counter()-start,totals=dict(videos=148,queries=3506)))
    print('SEALED BIDIRECTIONAL COUNT MATCHING',flush=True)


def evaluate():
    m=run.official.evaluate(ROOT,methods=(*VIEWS,*ARMS),expected_units=148,
              comparisons=[('FOCUS_AT_INTACT','INTACT_AVG'),('FOCUS_VCD','INTACT_AT_FOCUS')],
              aggregate_existing=(ROOT/'official_receipts.json').exists())
    score=m['metrics']['native']
    avg={k:float(np.mean([s[k]['HOTA'] for s in score.values()])) for k in (*VIEWS,*ARMS)}
    main=read(parent.OUT/'confirm'/'RESULT.json')['means']
    for k in VIEWS:
        assert abs(avg[k]-main[k])<1e-10
    margins=dict(intact_count=avg['FOCUS_AT_INTACT']-avg['INTACT_AVG'],
                 focus_count=avg['FOCUS_VCD']-avg['INTACT_AT_FOCUS'])
    write(ROOT/'RESULT.json',dict(metrics=m,macro=avg,margins=margins,protocol=pin(PROTO)))
    print('FULL COUNT MATCHED',avg,margins,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase')
    globals()[parser.parse_args().phase]()
