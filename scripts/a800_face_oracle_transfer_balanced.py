"""Offline correction of the fixed-count projection applied to sealed oracle lists."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import a800_face_transfer_propagation as replay

OUT = Path('/dev/shm/face_oracle_transfer_balanced_20261204')
PARENT = replay.PARENT/'oracle'
gaze, official = replay.gaze, replay.official
read, write, pin, verify, sha = replay.read, replay.write, replay.pin, replay.verify, replay.sha
ORIGINAL = ('ORACLE_RANK','ORACLE_RANDOM')
BALANCED = tuple(f'{a}_BALANCED_AT_BASE' for a in ORIGINAL)


def sealed_mask(task, receipt, meta):
    p = official.stamp_for(task)
    assert sha(p) == receipt
    z = read(p)
    if not z.get('offline_oracle_uses_GT'):
        return official.fair.source_mask(task,receipt,meta)
    assert z['status']=='SEALED_ORACLE_AFTER_GT'
    video = task['video']
    rows = meta['videos'][video]['lines']
    index = {line:j for j,line in enumerate(rows)}
    episodes = [(a['expression'], a) for a in z['episodes']]
    assert len(rows) == len(index) and len(episodes) == len(meta['episodes'])
    selected = np.zeros((len(episodes), len(rows)),bool)
    for j, (expression, episode) in enumerate(episodes):
        f = Path(episode['prediction_path'])
        assert expression == meta['episodes'][j]['expression_id'] and sha(f) == episode['prediction_sha256']
        selected[j,[index[line] for line in f.read_text().splitlines()]] = True
    assert selected.sum() == z['prediction_rows']
    return selected


def unit(stamp):
    z = verify(stamp)
    assert z['oracle_after_real_predictions']
    key = z['key']
    d,v = key.split('/')
    model,target = gaze.PAIRS[d]
    tasks = {'BASE':z['tasks']['BASE']}
    pins = {'BASE':z['pins']['BASE']}
    folder = OUT/key
    changes = {}
    if target == 'KITTI-V2':
        source = verify(z['input'])
        _, _, _, _, _, meta, obs, raw, _, _, _, _, _ = replay.transfer.follow.prev.audit.inputs(source['audit']['source'])
        base = sealed_mask(tasks['BASE'],pins['BASE'],meta)
        end = (obs[:,0].min()+obs[:,0].max())//2
        seen = obs[:,0] <= end
        def project(x,m,y,z):
            out = m.copy()
            for cols in gaze.by_frame(x).values():
                out[:,cols] = replay.bounded_pair(m[:,cols],y[:,cols],z[:,cols],x[cols,1])
            return out
        for name, arm in zip(ORIGINAL,BALANCED,strict=True):
            moved = sealed_mask(z['tasks'][name],z['pins'][name],meta)
            projected = project(obs,base,moved,raw)
            prefix = project(obs[seen],base[:,seen],moved[:,seen],raw[:,seen])
            np.testing.assert_array_equal(prefix,projected[:,seen])
            agreed = base==moved
            np.testing.assert_array_equal(projected[agreed],base[agreed])
            changes[arm]=int((base!=projected).sum())
            if np.array_equal(projected,base):
                tasks[arm], pins[arm] = tasks['BASE'], pins['BASE']
            else:
                dst=folder/arm
                gaze.seal_mask(dst,meta,projected.ravel(),target=target,model=model,method=arm,
                    GT_open_attempts=len(meta['episodes']),status='SEALED_ORACLE_AFTER_GT',
                    extra=dict(offline_oracle_uses_GT=True,projected_oracle=stamp))
                tasks[arm] = dict(folder=str(dst),method=arm,pair=d,video=v)
                pins[arm] = sha(dst/'predictions_seal.json')
    else:
        tasks.update(dict.fromkeys(BALANCED,tasks['BASE']))
        pins.update(dict.fromkeys(BALANCED,pins['BASE']))
    f=folder/'seal.json'
    write(f,dict(key=key,tasks=tasks,pins=pins,changes=changes,prefix=True,oracle=True,source=stamp))
    return key,pin(f)


def generate():
    start=perf_counter()
    q=PARENT/'before_oracle_TrackEval.json'
    r=read(q)
    assert r['mode']=='ORACLE_AFTER_REAL_PREDICTIONS' and len(r['units'])==148
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(unit,r['units'].values()))
    assert len(units)==148
    write(OUT/'before_TrackEval.json',dict(units=units,oracle=True,scope=r['scope'],
          sources=dict(map(pin,(q,PARENT/'RESULT.json',OUT/'PROTOCOL.md'))),seconds=perf_counter()-start))
    print('ORACLE PROJECTION SEALED',len(units),flush=True)


def evaluate():
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    start=perf_counter()
    q=OUT/'before_TrackEval.json'
    r=read(q)
    assert r['oracle'] and all(sha(Path(f))==h for f,h in r['sources'].items())
    prior=read(PARENT/'RESULT.json')
    by_dir=defaultdict(list)
    new={}
    for receipt in r['units'].values():
        s=verify(receipt)
        by_dir[s['key'][:2]].append(s)
        for arm in BALANCED:
            task=s['tasks'][arm]
            f=official.stamp_for(task)
            assert sha(f)==s['pins'][arm]
            if f.is_relative_to(OUT):
                new[f.parent]=task
    with ProcessPoolExecutor(12) as pool:
        completion={d:sha(Path(d)/'official_completion.json') for d in pool.map(uncached_oracle,new.values())}
    scores={}
    with TemporaryDirectory(prefix='oracle_balanced_',dir='/dev/shm') as tmp:
        restored=dict(new)
        for d, group in by_dir.items():
            scores[d]=dict(BASE=prior['scores'][d]['BASE'])
            for arm in BALANCED:
                if d not in ('C2','C5'):
                    assert all(s['tasks'][arm]==s['tasks']['BASE'] for s in group)
                    scores[d][arm]=scores[d]['BASE']
                    continue
                tasks=[]
                for s in group:
                    task=s['tasks'][arm]
                    folder=Path(task['folder'])
                    if folder not in restored:
                        stamp=official.stamp_for(task)
                        rtask=official.compact.rehydrate(task,Path(tmp)/sha(stamp)[:16])
                        if stamp.name=='packed.json':
                            assert official.context.balance.restore_official(task,rtask)
                        restored[folder]=rtask
                    tasks.append(restored[folder])
                scores[d][arm],_,err=official.fair.result(tasks)
                assert err==0.
    means={m:float(np.mean([a[m]['HOTA'] for a in scores.values()])) for m in ('BASE',*BALANCED)}
    assert abs(means['BASE']-prior['means']['BASE'])<1e-10
    write(OUT/'RESULT.json',dict(scores=scores,means=means,original_means=prior['means'],oracle=True,
          exact_recompute_error=0.,completion=completion,before=pin(q),seconds=perf_counter()-start))
    print('ORACLE PRESERVE AGREEMENT',means,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('generate','evaluate'))
    a=p.parse_args()
    globals()[a.phase]()
