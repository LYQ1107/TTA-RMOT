"""Separate attention's pooled ranking from same-view error discrimination."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import a800_face_packed_spatial_witness as study

OUT = study.OUT


def read_clip(ref):
    from scripts.a800_face_proxy_risk import truth

    seal = study.verify(ref)
    evidence = study.verify(seal['audit']['source'])
    source = study.verify(evidence['strict'])
    direction, video = evidence['key'].split('/')
    target = study.gaze.PAIRS[direction][1]
    md = study.gaze.subset_metadata(target, video)
    y = truth(md, target, video)
    lookup = {tuple(row): j for j,row in enumerate(md['videos'][video]['observations'])}
    arms = defaultdict(list)
    for slot_i, (slot, signed) in enumerate(zip(source['rows'], evidence['slots'], strict=True)):
        when = slot['t']
        for arm, record in signed['measured'].items():
            if record['density'] is None:
                continue
            j = lookup[when, slot['targets'][arm]]
            absolute, corrected = study.contrasts(record['density'])
            for q, prob, a, b in zip(slot['queries'], slot['probability'][arm], absolute, corrected, strict=True):
                if prob >= .90:
                    arms[arm].append(dict(video=video, view=slot_i, frame=when, expression=q, false=not bool(y[q,j]),
                                          score=[-prob,-float(a),-float(b)]))
    return evidence['key'], dict(arms)


def compare(records):
    flags=np.array([a['false'] for a in records], dtype=bool)
    measure=np.array([a['score'] for a in records], dtype=float)
    pairs=np.argwhere(flags[:,None] & ~flags[None,:])
    shape=3
    keys=('all_pairs','same_view','other_views','same_query_other_views')
    raw={k:np.zeros(shape) for k in keys}
    counts=defaultdict(int)
    for i,j in pairs:
        a,b=records[i],records[j]
        same=a['video']==b['video'] and a['view']==b['view']
        correct=(measure[i]>measure[j])+.5*(measure[i]==measure[j])
        include=['all_pairs','same_view' if same else 'other_views']
        if not same and a['video']==b['video'] and a['expression']==b['expression']:
            include.append('same_query_other_views')
        for k in include:
            raw[k]+=correct
            counts[k]+=1
    return {k:{'pairs':counts[k], 'auc':(raw[k]/counts[k]).tolist() if counts[k] else [None]*3}
            for k in keys}


if __name__=='__main__':
    pred=OUT/'tracking'/'before_GT.json'
    s=study.read(pred)
    final=study.read(OUT/'RESULT.json')
    assert list(study.pin(pred))==final['predictions'] and not s['GT_open_attempts']
    study.ledger.canonical_oracle()
    with ProcessPoolExecutor(8) as pool:
        videos=dict(pool.map(read_clip,s['units'].items()))
    result={}
    for direction in ('C2','C5'):
        result[direction]={}
        for arm in study.ARMS:
            rows=[x for k,r in videos.items() if k.startswith(direction+'/') for x in r[arm]]
            stats=compare(rows)
            np.testing.assert_allclose(stats['all_pairs']['auc'],final['calibration'][direction][arm]['auc'],atol=1e-12)
            result[direction][arm]=stats
    study.write(OUT/'conditional.json',dict(source=study.pin(pred),coverage=final['result']['scope'],
                                           metrics=['confidence','absolute','corrected'],stats=result))
    print(result,flush=True)
