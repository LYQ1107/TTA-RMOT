"""Combine sealed experimental receipt cohorts by query-catalogue protocol."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_observation_router as routing
from scripts import a800_face_dance_fused_head as dance

OUT=routing.OUT
gaze,run=routing.gaze,routing.run
read,write,pin,verify,sha=routing.read,routing.write,routing.pin,routing.verify,routing.sha
LABELS=('BASE','MATCHED_WHOLE','PURE_ATOM',*(a+'_'+b for a in ('ALT','COVER','COVER_FEEDBACK') for b in ('FIXED','RSI')))


def catalogue(target):
    md=gaze.metadata(target)
    by=defaultdict(set)
    for ep in md['episodes']:
        by[ep['video_id']].add(ep['query_text'])
    all_sets=set(map(frozenset,by.values()))
    if len(all_sets)==1 and len(next(iter(all_sets)))==17:
        return 'CHECKLIST',len(by),len(all_sets)
    return 'OPEN',len(by),len(all_sets)


def coherent_record(key,parent,studio,raw,arms):
    d=key.split('/')[0]
    parent=verify(parent)
    assert parent['key']==key and not parent['GT_open_attempts']
    source=dict(BASE=parent['tasks']['BASE'],
                PURE_ATOM=parent['tasks']['ATOM'],
                MATCHED_WHOLE=parent['tasks']['WHOLE'])
    if studio is not None:
        studio=verify(studio)
        assert studio['key']==key and not studio['GT_open_attempts']
        assert studio['pins']['BASE']==parent['pins']['BASE']
        audit=studio['audit']
        gpu=verify(raw)
        assert gpu['key']==key and not gpu['GT_open_attempts']
        cost=gpu['cost']
        assert cost['packed_visual']<=cost['stock_visual']==100*cost['size']
        assert cost['packed_forward']==cost['stock_forward']
        source['MATCHED_WHOLE']=studio['tasks']['TEXT']
        for a in arms:
            for method in ('FIXED','RSI'):
                source[a+'_'+method]=studio['tasks']['PACKED_'+method+'_ANY']
        price={'packed':cost,'stock':'this video; ordinary TEXT'}
    else:
        for a in arms:
            for method in ('FIXED','RSI'):
                source[a+'_'+method]=parent['tasks'][a]
        costs={k:u['cost'] for k,u in parent['audit'].items()}
        assert len({u['visual'] for u in costs.values()})==1
        assert len({u['observed_questions'] for u in costs.values()})==1
        price=costs
    return run.official.seal(OUT/'composition'/'references'/key,dict(key=key,tasks=source,
                             audit=dict(ledger=price,protocol='CHECKLIST' if studio is not None else 'OPEN')))


def bind():
    tick=perf_counter()
    guard=gaze.generation_guard()
    p=OUT/'routing'/'before_GT.json'
    q=OUT/'dance'/'tracking'/'before_GT.json'
    raw=OUT/'dance'/'evidence.json'
    a,b=read(p),read(q)
    price=read(raw)
    assert len(a['units'])==148 and len(b['units'])==50 and len(price['units'])==50 and price['gate']
    assert not any(z['GT_open_attempts'] for z in (a,b,price))
    lists={target:catalogue(target) for target in {r[1] for r in gaze.PAIRS.values()}}
    assert lists['Dance'][0]=='CHECKLIST' and all(v[0]=='OPEN' for k,v in lists.items() if k!='Dance')
    later={verify(p)['key']:p for p in b['units'].items()}
    merged={}
    for p0,h in a['units'].items():
        key=verify((p0,h))['key']
        direction=key.split('/')[0]
        typ=lists[gaze.PAIRS[direction][1]][0]
        studio=later[key] if typ=='CHECKLIST' else None
        sealed=coherent_record(key,(p0,h),studio,price['units'].get(key),routing.MODES)
        merged[sealed[0]]=sealed[1]
    assert len(merged)==148 and not guard
    write(OUT/'composition'/'before_GT.json',dict(units=merged,GT_open_attempts=0,
       sources=dict(map(pin,(p,q,raw,routing.PROTOCOL))),totals=dict(videos=148,queries=3506),
       observed_catalogues=lists,seconds=perf_counter()-tick))
    print('SEALED QUERY-PROTOCOL COMPOSITION',lists,flush=True)


def evaluate():
    master=OUT/'composition'
    comparisons=[(a,'BASE') for a in LABELS[1:]]+[(a,'MATCHED_WHOLE') for a in LABELS[3:]]
    order=[verify(x)['key'] for x in read(routing.answered.parent.formal.previous.OUT/'before_GT.json')['units'].items()]
    o=run.official.evaluate(master,methods=LABELS[1:],expected_units=148,comparisons=comparisons,unit_order=order,
                            aggregate_existing=(master/'official_receipts.json').exists())
    results=o['metrics']['native']
    ra=read(OUT/'ROUTING.json')['official']['metrics']['native']
    rb=read(OUT/'dance'/'DANCE.json')['score']['metrics']['native']
    for d,v in results.items():
        for a in routing.MODES:
            for band in ('FIXED','RSI'):
                z=rb[d]['PACKED_'+band+'_ANY'] if d in rb else ra[d][a]
                assert v[a+'_'+band]['HOTA']==z['HOTA']
    macro={a:float(np.mean([r[a]['HOTA'] for r in results.values()])) for a in LABELS}
    source=read(master/'before_GT.json')
    write(OUT/'COMPOSITION.json',dict(macro=macro,number_of_queries=source['totals']['queries'],
          combined_protocols=source['observed_catalogues'],official=o))
    print('CONDITIONAL COMPOSITION',macro,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase')
    globals()[p.parse_args().phase]()
