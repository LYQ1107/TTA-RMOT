"""Keep a frozen static confidence distribution while testing a causal temporal ranking."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_causal_reference_frames as windows

OUT=Path('/dev/shm/face_temporal_count_transport_20261204')
SRC=Path('/dev/shm/face_nonoccluding_fovea_20261204')
gaze,official=windows.gaze,windows.official
read,write,pin,verify,sha=windows.read,windows.write,windows.pin,windows.verify,windows.sha
ARMS=('STATIC','TEMPORAL','TRANSPORT','REVERSE','RAW_MEAN','PROB_MEAN')


def order(score,identity):
    return np.lexsort((identity,-score))


def transport(static,temporal,identity):
    steps=np.sort(static)[::-1]
    a=np.empty_like(static)
    b=np.empty_like(static)
    a[order(temporal,identity)]=steps
    b[order(-temporal,identity)]=steps
    np.testing.assert_array_equal(np.sort(a),np.sort(static))
    np.testing.assert_array_equal(np.sort(b),np.sort(static))
    return dict(STATIC=(static,static),TEMPORAL=(temporal,temporal),TRANSPORT=(a,temporal),REVERSE=(b,-temporal),
                RAW_MEAN=((static+temporal)*.5,(static+temporal)*.5),PROB_MEAN=((static+a)*.5,(static+a)*.5))


def test():
    s=np.array([.99,.55,.1,.1])
    t=np.array([.01,.99,.99,.1])
    ids=np.array([22,2,1,8])
    result=transport(s,t,ids)
    assert result['TRANSPORT'][0].tolist()==[.1,.55,.99,.1]
    for h in (.1,.11,.49,.55,.8,1.2):
        assert (result['TRANSPORT'][0]>=h).sum()==(s>=h).sum()==(result['REVERSE'][0]>=h).sum()
    assert order(result['TEMPORAL'][1],ids).tolist()==order(result['TRANSPORT'][1],ids).tolist()
    print('PASS exact probability multiset, threshold counts, and deterministic temporal ranking',flush=True)


def prediction_unit(stamp):
    guard=gaze.generation_guard()
    e=verify(stamp)
    assert not e['GT_open_attempts']
    key=e['key']
    rows=[]
    for source in verify(e['scores']):
        xs=source['candidates']
        ids=np.asarray([x['k'] for x in xs])
        s=np.asarray([x['arms']['CLEAR_REPEAT']['yes_probability_fp32'] for x in xs])
        v=np.asarray([x['arms']['HELD_ORDER']['yes_probability_fp32'] for x in xs])
        choices=transport(s,v,ids)
        masks={a:dict(p=p.tolist(),rank=r.tolist()) for a,(p,r) in choices.items()}
        rows.append(dict(t=source['t'],q=source['q'],tracks=ids.tolist(),cols=[x['cols'][-1] for x in xs],choices=masks))
    assert not guard
    f=OUT/'predictions'/key/'seal.json'
    write(f,dict(key=key,rows=rows,input=stamp,GT_open_attempts=0))
    return key,pin(f)


def predict():
    t=perf_counter()
    test()
    src=SRC/'before_GT.json'
    a=read(src)
    assert not a['GT_open_attempts']
    with ProcessPoolExecutor(6) as pool:
        r=dict(pool.map(prediction_unit,a['units'].values()))
    assert len(r)==6
    write(OUT/'before_GT.json',dict(units=r,wall=perf_counter()-t,GT_open_attempts=0,
                                sources=dict(map(pin,(src,OUT/'PROTOCOL.md')))))
    print('SEALED TEMPORAL TRANSPORT PREDICTIONS',len(r),flush=True)


def matched(job):
    from scripts.a800_face_proxy_risk import truth
    e,old=map(verify,job)
    d,v=e['key'].split('/')
    assert not e['GT_open_attempts']
    md=gaze.subset_metadata('KITTI-V2',v)
    gold=truth(md,'KITTI-V2',v)
    anchor=official.fair.source_mask(old['tasks']['MIXED_RSI'],old['pins']['MIXED_RSI'],md)
    sum_by=defaultdict(Counter)
    for r in e['rows']:
        q=r['q']
        idx=r['cols']
        ids=np.asarray(r['tracks'])
        y=gold[q,idx]
        k=int(anchor[q,idx].sum())
        gt_count=int(y.sum())
        is_mixed=bool(y.any() and not y.all())
        for a,x in r['choices'].items():
            p=np.asarray(x['p'])
            rank=np.asarray(x['rank'])
            chosen=np.asarray(order(rank,ids)[:k])
            p0=p>=.5
            n=int(p0.sum())
            c=sum_by[a]
            c.update(lists=1,population=len(y),positive=gt_count,error=float(np.square(y-p).sum()),
                     hits=int(y[chosen].sum()),anchor_hits=int((y&anchor[q,idx]).sum()),
                     threshold_matches=int((p0&y).sum()),count_error=abs(n-gt_count),predicted=n,
                     presence=int((n>0)==(gt_count>0)))
            if is_mixed:
                compare=rank[y,None]-rank[None,~y]
                c.update(auc=float(((compare>0)+.5*(compare==0)).mean()),mixed=1)
    return e['key'],sum_by


def assess():
    start=perf_counter()
    f=OUT/'before_GT.json'
    before=read(f)
    assert not before['GT_open_attempts'] and all(sha(Path(p))==h for p,h in before['sources'].items())
    anchor=windows.old.previous.OUT/'tracking'/'before_GT.json'
    refs={k:stamp for stamp in read(anchor)['units'].items()
          if (k:=str(Path(stamp[0]).parent.relative_to(anchor.parent/'masks'))) in before['units']}
    with ProcessPoolExecutor(6) as pool:
        pieces=dict(pool.map(matched,[(e,refs[k]) for k,e in before['units'].items()]))
    combined=defaultdict(lambda:defaultdict(Counter))
    for k,x in pieces.items():
        for m,c in x.items():
            combined[k[:2]][m].update(c)

    def summary(group):
        return {m:dict(c,brier=c['error']/c['population'],auroc=c['auc']/c['mixed'] if c['mixed'] else None,
                       count_mae=c['count_error']/c['lists'],presence_accuracy=c['presence']/c['lists'])
                for m,c in group.items()}
    result={k:summary(v) for k,v in combined.items()}
    passed={}
    for d,r in result.items():
        assert r['TRANSPORT']['hits']==r['TEMPORAL']['hits']
        assert r['TRANSPORT']['predicted']==r['STATIC']['predicted']==r['REVERSE']['predicted']
        assert r['TRANSPORT']['count_mae']==r['STATIC']['count_mae']==r['REVERSE']['count_mae']
        passed[d]=(min(r['STATIC']['brier'],r['TEMPORAL']['brier'])-r['TRANSPORT']['brier']>=.005)
    write(OUT/'RESULT.json',dict(direction=result,by_video={k:summary(v) for k,v in pieces.items()},passes=passed,
         pass_all=all(passed.values()),generation_cpu_wall=before['wall'],evaluation_cpu_wall=perf_counter()-start,
         GT_open_attempts=0,new_teacher_calls=0,source=dict(map(pin,(f,anchor,SRC/'before_GT.json')))))
    print('TEMPORAL TRANSPORT DIAGNOSIS',passed,
          {d:{a:(v['brier'],v['auroc'],v['hits'],v['threshold_matches']) for a,v in r.items()} for d,r in result.items()},
          flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('test','predict','evaluate'))
    dict(test=test,predict=predict,evaluate=assess)[p.parse_args().phase]()
