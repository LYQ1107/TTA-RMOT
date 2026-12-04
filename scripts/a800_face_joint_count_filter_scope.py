"""Isolate the observation lifetime from conservative pair-count decoding."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

import a800_face_joint_count_filter as main

OUT = main.OUT/'scope'
gaze, official, ledger = main.gaze, main.official, main.ledger
pair = main.pair
read, write, pin, verify = main.read, main.write, main.pin, main.verify
arms = ('DIRECT10', 'DIRECT2', 'BOUND2', 'BOUND10', 'RSI2', 'RSI10')
comparisons = tuple(f'{vision}_{arm}' for vision in main.Vision for arm in arms)


def direct_decode(obs, base, roots, attrs, fps, early, moved, shortened):
    coords = pair.focus.lifetime.tracks(obs)
    channels = tuple(np.zeros(len(obs),np.int8) for _ in range(3))
    tape = early+moved
    extras = {(t,q,k) for t,q,k,p in moved}
    links = pair.focus.lifetime.scopes(obs,tape,roots,channels,attrs,fps)
    signs = np.zeros(base.shape,dtype=np.int8)
    for t,q,k,p,i,end,short,*_ in links:
        extent = short if shortened and (t,q,k) in extras else end
        signs[q,coords[k][i:extent]] = pair.parent.review.label(p)
    return np.where(signs!=0,signs>0,base)


def one(stamp):
    guard = gaze.generation_guard()
    prev = verify(stamp)
    assessment,_ = map(verify,prev['audit']['inputs'])
    original = verify(assessment['source'])
    raw = verify(original['parent'])
    plan = verify(raw['plan'])
    key = prev['key']
    assert key==original['key']
    d,v = key.split('/')
    _,md,obs,base,raw,attrs,_,fps,books,roots,mid = pair.parent.setup(key,plan['basis'])
    stable = []
    for row in plan['schedules']['SPREAD']:
        if not row['moved']:
            t,k = row['t'],row['source_k']
            p = pair.focus.scores(books['focus'][t,k])['FOCUS_VCD']
            stable.extend((t,q,k,float(z)) for q,z in zip(row['queries'],p,strict=True))
    mask = obs[:,0]<=mid
    early_roots = {t:x for t,x in roots.items() if t<=mid}
    early_stable = [r for r in stable if r[0]<=mid]
    anchor = official.fair.source_mask(prev['tasks']['DEBIT'],prev['pins']['DEBIT'],md)
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=prev['pins']['BASE'])
    area = OUT/'masks'/key
    tasks = {'BASE':prev['tasks']['BASE']}
    alias = {}

    def cached(a,old):
        f=prev['tasks'][old]
        m=official.fair.source_mask(f,prev['pins'][old],md)
        alias[np.packbits(m).tobytes()]=f
        tasks[a]=f
        return m

    def save(a,m):
        sig=np.packbits(m).tobytes()
        if sig not in alias:
            alias[sig] = official.compact.save_mask(area/a,md,m.ravel(),card,a,tasks['BASE'])
        tasks[a]=alias[sig]

    sources = (original['records'],assessment['variants']['FOVEAL_XY'])
    for vi,rows in zip(main.Vision,sources,strict=True):
        events = main.event_rows(rows)
        moved = [(t,q,k,float(p)) for t,units in events.items()
                 for q,ks,ps in units for k,p in zip(ks,ps,strict=True)]
        early_moved = [r for r in moved if r[0]<=mid]
        identity = 'BASE' if vi=='UNIFORM' else 'XY_DIRECT'
        last10 = cached(vi+'_DIRECT10',identity)
        np.testing.assert_array_equal(direct_decode(obs,base,roots,attrs,fps,stable,moved,False),last10)
        now = direct_decode(obs,base,roots,attrs,fps,stable,moved,True)
        np.testing.assert_array_equal(now[:,mask],direct_decode(
            obs[mask],base[:,mask],early_roots,attrs,fps,early_stable,early_moved,True))
        save(vi+'_DIRECT2',now)
        predictions,_,feedback = main.apply(obs,anchor,raw,roots,events,fps,support_seconds=10)
        assert feedback==prev['audit']['summary'][vi]['feedback']
        early,_,observed = main.apply(obs[mask],anchor[:,mask],raw[:,mask],early_roots,
                        {t:x for t,x in events.items() if t<=mid},fps,support_seconds=10)
        assert [x for x in feedback if x[0]<=mid]==observed
        for m in ('BOUND','RSI'):
            cached(vi+'_'+m+'2',vi+'_'+m)
            np.testing.assert_array_equal(predictions[m][:,mask],early[m])
            save(vi+'_'+m+'10',predictions[m])
    assert not guard
    return official.seal(area,dict(key=key,tasks=tasks,audit=dict(previous=stamp,verified_prefix=True)))


def generate():
    guard = gaze.generation_guard()
    start = perf_counter()
    parent=main.OUT/'tracking'/'before_GT.json'
    source=read(parent)
    assert not source['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(one,source['units'].items()))
    assert len(units)==8 and not guard
    write(OUT/'before_GT.json',dict(units=units,totals=source['totals'],
          sources=dict(map(pin,(parent,main.OUT/'SCOPE_DIAGNOSTIC.md'))),
          GT_open_attempts=0,seconds=perf_counter()-start))


def pair_edits(stamp):
    from scripts.a800_face_proxy_risk import truth

    u = verify(stamp)
    d,v = u['key'].split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    pred = {a:official.fair.source_mask(x,u['pins'][a],md) for a,x in u['tasks'].items()}
    summaries={}
    for a in comparisons:
        if a.endswith('DIRECT10'):
            continue
        ref=pred[a.split('_')[0]+'_DIRECT10']
        new=pred[a]
        plus,minus=new&~ref,ref&~new
        summaries[a]=[int(x.sum()) for x in (plus&y,minus&y,plus&~y,minus&~y)]
    return u['key'],summaries


def evaluate():
    ledger.canonical_oracle()
    original = read(main.OUT/'RESULT.json')['result']['metrics']['native']
    r=official.evaluate(OUT,methods=comparisons,expected_units=8,
        aggregate_existing=(OUT/'official_receipts.json').exists())
    m=r['metrics']['native']
    for d,s in m.items():
        for vi in main.Vision:
            for a in ('BOUND','RSI'):
                assert abs(s[f'{vi}_{a}2']['HOTA']-original[d][f'{vi}_{a}']['HOTA'])<1e-9
    with ProcessPoolExecutor(8) as pool:
        rows=dict(pool.map(pair_edits,read(OUT/'before_GT.json')['units'].items()))
    write(OUT/'RESULT.json',dict(result=r,matched_edits=rows,predictions=pin(OUT/'before_GT.json')))
    print('SCOPE', {d:{a:f"{x['HOTA']:.6f}" for a,x in m.items()} for d,m in m.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('generate','evaluate'))
    globals()[parser.parse_args().stage]()
