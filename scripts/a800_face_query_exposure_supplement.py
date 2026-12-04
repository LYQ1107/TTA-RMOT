"""Audit exposure after including the actual supplemental FOCUS observations."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

import a800_face_query_exposure as study
from scripts.a800_face_proxy_risk import truth


def review(job):
    mark,focus=job
    p=study.verify(mark)
    card=p['card']
    target,md,obs,base,txt,_,z=study.inputs(card)
    _,_,_,roots=study.addresses(card,target,md,txt,z)
    key=card['key']
    d,v=key.split('/')
    f=study.verify(focus)
    assert f['key']==key and not f['GT_open_attempts']
    extra=defaultdict(list)
    for row in study.verify(f['data']):
        extra[row['t']].extend((q,row['k']) for q in row['queries'])
    labels=truth(md,target,v)
    mistakes=base!=labels
    versions=[defaultdict(set),defaultdict(set)]
    results=[Counter(),Counter()]
    for t,cols in study.gaze.by_frame(obs).items():
        entries=roots.get(t,{})
        for table in versions:
            for q,k in entries:
                table[k].add(q)
        for q,k in extra.get(t,()):
            versions[1][k].add(q)
        for j in cols:
            identifier=int(obs[j,1])
            iq=np.flatnonzero(mistakes[:,j])
            for memo,a in zip(versions,results,strict=True):
                seen=memo.get(identifier,())
                for q in iq:
                    typ='fp' if base[q,j] else 'fn'
                    bin='same_query' if q in seen else 'other_query' if seen else 'no_roots'
                    a[typ+'/'+bin]+=1
    return d,results


if __name__=='__main__':
    anchor=study.OUT/'plan.json'
    p=study.read(anchor)
    assert not p['GT_open_attempts'] and all(study.sha(Path(f))==h for f,h in p['inputs'].items())
    e=study.recent.earlier.OUT/'confirm'/'evidence.json'
    scope=study.read(e)
    jobs=[(r,scope['units'][k]) for k,r in p['units'].items()]
    assert len(jobs)==148 and not scope['GT_open_attempts']
    data=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(12) as pool:
        for d,tables in pool.map(review,jobs):
            for name,v in zip(('roots','roots_plus_focus'),tables,strict=True):
                data[d][name].update(v)
    study.write(study.OUT/'supplemental_exposure.json',
                dict(results=data,sources=dict(map(study.pin,(anchor,e))),offline_GT_only=True))
    print('ALSO AUDITED PREVIOUS REAL FOCUS PURCHASES',flush=True)
