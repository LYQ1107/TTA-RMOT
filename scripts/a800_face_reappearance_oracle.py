"""Post-hoc membership optimum within already purchased carry/reset alternatives."""
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_reappearance import OUT, PAIRS, atomic_json, file_sha, input_data, inputs, read, seal_mask
from scripts.a800_face_track_allocation import live_masks
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_delayed_oracle import oracle_evaluate

MODE = 'ORACLE_RESET'


def optimize(base, y, obs, track_columns, paid):
    old = live_masks(base,obs,paid,track_columns)[0]['LAST']
    out = old.copy()
    changes = []
    for (q,tr), answers in paid.items():
        ix = track_columns[tr]
        times = obs[ix,0]
        starts = np.searchsorted(times,[a[0] for a in answers])
        for j, pos in enumerate(starts):
            end = starts[j+1] if j+1<len(starts) else len(ix)
            cols = ix[pos:end]
            t = times[pos:end]
            if len(t)<2 or answers[j][1]==.5:
                continue
            switches = np.flatnonzero(np.diff(t)>1)+1
            if not len(switches):
                continue
            err_carry = (old[q,cols]!=y[q,cols]).astype(int)
            err_reset = (base[q,cols]!=y[q,cols]).astype(int)
            net = np.cumsum((err_carry-err_reset)[::-1])[::-1][switches]
            loc = int(np.argmax(net))
            if net[loc]>0:
                switch = switches[loc]
                a = cols[switch:]
                out[q,a] = base[q,a]
                changes.append(dict(q=q,tr=tr,start=int(t[0]),cut=int(t[switch]),rows=len(a),gain=int(net[loc])))
    return out, old, changes


def contract():
    f=np.array([1,2,4,5,8,9])
    obs=np.column_stack((f,np.full(len(f),7)))
    base=np.array([[0,0,0,0,0,0]],bool)
    y=np.array([[1,1,1,0,0,0]],bool)
    out,old,e=optimize(base,y,obs,{7:np.arange(len(f))},{(0,7):[(1,.99)]})
    candidates=[np.ones_like(base)]
    for pos in (2,4):
        b=base.copy()
        b[:,:pos]=True
        candidates.append(b)
    optimum=min(int((s!=y).sum()) for s in candidates)
    assert int((out!=y).sum())==optimum
    assert e[0]['cut']==4 and e[0]['gain']==2


def unit(c):
    d,t,v=(c[k] for k in ('pair','target','evaluated_video'))
    md,obs,base,paid,cols=input_data(c)
    before=OUT/'before_GT.json'
    unit=OUT/'deploy'/d/v
    assert read(before)['units'][str(unit)]==file_sha(unit/'sealed.json')
    ref=read(unit/'sealed.json')
    hold=Path(next(t for t in ref['tasks'] if t['method']=='HOLD')['folder'])
    assert not ref['gt'] and file_sha(hold/'predictions_seal.json')==ref['prediction']['HOLD']
    y=truth(md,t,v)
    output,old,changes=optimize(base,y,obs,cols,paid)
    gain=int((old!=y).sum())-int((output!=y).sum())
    assert gain==sum(e['gain'] for e in changes)
    path=OUT/'oracle_reset'/d/v
    seal_mask(path,md,output.ravel(),target=t,model=PAIRS[d][0],method=MODE,GT_open_attempts=len(md['episodes']),
              status='SEALED_ORACLE_AFTER_GT',extra=dict(offline_oracle_uses_GT=True))
    book=path/'resets.json'
    atomic_json(book,changes)
    atomic_json(path/'sealed.json',dict(gain=gain, resets=len(changes), rows=int((old!=output).sum()),
        reset_file=file_sha(book),ref=file_sha(unit/'sealed.json'),prediction=file_sha(path/'predictions_seal.json')))
    return dict(pair=d,video=v,method=MODE,folder=str(path)),file_sha(path/'sealed.json')


def main():
    contract()
    start=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        rows=list(pool.map(unit,inputs()))
    assert len(rows)==148
    tasks=[r[0] for r in rows]
    source=OUT/'oracle_reset.json'
    atomic_json(source,dict(tasks=tasks,units={a['folder']:h for a,h in rows},source=file_sha(OUT/'before_GT.json')))
    with ProcessPoolExecutor(16) as pool:
        done=list(pool.map(oracle_evaluate,tasks,chunksize=1))
    assert len(done)==148
    atomic_json(OUT/'oracle_reset_official.json',dict(units={p:file_sha(Path(p)/'official_completion.json') for p in done},
              source=file_sha(source),seconds=perf_counter()-start))


if __name__=='__main__':
    main()
