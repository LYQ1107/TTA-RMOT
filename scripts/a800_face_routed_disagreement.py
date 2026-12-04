"""Offline label-only diagnostics on the disagreement of sealed causal predictions."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts import a800_face_routed_composition as current
from scripts.a800_face_dividend_neighbors import uncached_oracle

ROOT=current.OUT
OUT=ROOT/'disagreement'
PROTOCOL=ROOT/'DISAGREEMENT_PROTOCOL.md'
read,write,pin,verify,sha=current.read,current.write,current.pin,current.verify,current.sha
gaze,run=current.gaze,current.run
METHODS=('ORACLE_ROSTER','ORACLE_DISAGREE')


def changes(obs,series,truth):
    anchor=series[0]
    domain=np.any(series!=anchor,axis=0)
    row=anchor.copy()
    switched=0
    for ix in gaze.by_frame(obs).values():
        visible=series[:,:,ix]
        dist=(visible!=truth[:,ix]).sum(axis=2)
        b=np.argmin(dist,axis=0)
        row[:,ix]=visible[b,np.arange(len(anchor))]
        switched+=int((b>0).sum())
    best=np.where(domain,truth,anchor)
    assert np.array_equal(row[~domain],anchor[~domain])
    assert (best!=truth).sum()<=(row!=truth).sum()<=(anchor!=truth).sum()
    return (row,best),dict(switches=switched,disagreement=int(domain.sum()),
          original_missed=int((truth&~anchor).sum()),original_wrong=int((~truth&anchor).sum()),
          touched_missed=int((truth&~anchor&domain).sum()),touched_wrong=int((~truth&anchor&domain).sum()))


def contract():
    coords=np.array([(1,1),(1,2),(2,1),(2,2)])
    base=np.array([[True,False,True,False],[False,True,False,True]])
    other=np.array([[False,True,False,True],[True,False,True,False]])
    truth=np.array([[True,True,False,True],[False,False,True,False]])
    h,s=changes(coords,np.stack([base,other]),truth)
    assert np.array_equal(h[0][:,:2],base[:,:2])
    assert np.array_equal(h[0][:,2:],other[:,2:])
    np.testing.assert_array_equal(h[1],truth)
    assert s['switches']==2


def offline_unit(job):
    from scripts.a800_face_proxy_risk import truth

    key,pp,route,dance=job
    root, a=verify(pp),verify(route)
    assert root['key']==a['key']==key and not root['GT_open_attempts'] and not a['GT_open_attempts']
    d,v=key.split('/')
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    pivot=root['tasks']['COVER_FIXED']
    primary=root['pins']['COVER_FIXED']
    masks=[run.official.fair.source_mask(pivot,primary,md)]
    competitor=a if dance is None else verify(dance)
    assert competitor['key']==key and not competitor['GT_open_attempts']
    labels=('WHOLE','ATOM','ALT','COVER','COVER_FEEDBACK','BASE') if dance is None else (
            'TEXT','PACKED_FIXED_ANY','PACKED_RSI_ANY','BASE')
    for key0 in labels:
        masks.append(run.official.fair.source_mask(competitor['tasks'][key0],competitor['pins'][key0],md))
    y=truth(md,target,v)
    results,coverage=changes(obs,np.stack(masks),y)
    sealer={'BASE':pivot}
    nodes={'BASE':primary}
    for a,z in zip(METHODS,results,strict=True):
        change=z&~masks[0]
        lost=masks[0]&~z
        coverage[a]=dict(correct_add=int((change&y).sum()),wrong_add=int((change&~y).sum()),
                         correct_lost=int((lost&y).sum()),wrong_removed=int((lost&~y).sum()))
        if np.array_equal(z,masks[0]):
            sealer[a]=pivot
            nodes[a]=primary
            continue
        p=OUT/'units'/key/a
        gaze.seal_mask(p,md,z.ravel(),target=target,model=model,method=a,
                       GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                       extra={'offline_oracle_uses_GT':True,'source_composition_sha':pp[1]})
        sealer[a]=dict(folder=str(p),method=a,pair=d,video=v)
        nodes[a]=sha(p/'predictions_seal.json')
    f=OUT/'units'/key/'seal.json'
    write(f,dict(offline_oracle_uses_GT=True,key=key,tasks=sealer,pins=nodes,diagnostics=coverage))
    return key,pin(f)


def cutoff():
    contract()
    phase=perf_counter()
    paths={k:folder/'before_GT.json' for k,folder in (
           ('composition',ROOT/'composition'),('routing',ROOT/'routing'),('dance',ROOT/'dance'/'tracking'))}
    masters={k:read(p) for k,p in paths.items()}
    assert all(not x['GT_open_attempts'] for x in masters.values())
    refs={k:{verify(p)['key']:p for p in m['units'].items()} for k,m in masters.items()}
    assert len(refs['composition'])==len(refs['routing'])==148 and len(refs['dance'])==50
    jobs=[(k,a,refs['routing'][k],refs['dance'].get(k)) for k,a in refs['composition'].items()]
    with ProcessPoolExecutor(14) as pool:
        units=dict(pool.map(offline_unit,jobs))
    assert len(units)==148
    write(OUT/'before_eval.json',dict(units=units,sources=dict(map(pin,(*paths.values(),PROTOCOL))),
                               offline_oracle_uses_GT=True,seconds=perf_counter()-phase))
    print('SEALED OFFLINE DISAGREEMENT MASKS',perf_counter()-phase,flush=True)


def evaluate():
    from scripts.a800_face_deferred_gaze import result

    phase=perf_counter()
    plan=OUT/'before_eval.json'
    p=read(plan)
    assert p['offline_oracle_uses_GT'] and len(p['units'])==148
    assert all(sha(Path(a))==b for a,b in p['sources'].items())
    units={k:verify(s) for k,s in p['units'].items()}
    apply={}
    aliases={}
    for u in units.values():
        assert u['offline_oracle_uses_GT']
        for a,t in u['tasks'].items():
            folder=Path(t['folder'])
            assert sha(run.official.stamp_for(t))==u['pins'][a]
            if t['method'] in METHODS:
                apply[folder]=t
            else:
                aliases[folder]=t
    with ProcessPoolExecutor(24) as pool:
        evaluated=list(pool.map(uncached_oracle,apply.values()))
    scores={}
    with TemporaryDirectory(prefix='routed-disagreement-',dir='/dev/shm') as scratch:
        copies={}
        for p,t in aliases.items():
            fingerprint=run.official.stamp_for(t)
            a=run.official.compact.rehydrate(t,Path(scratch)/sha(fingerprint)[:16])
            if fingerprint.name=='packed.json':
                assert run.official.context.balance.restore_official(t,a)
            copies[p]=a
        for d in gaze.PAIRS:
            picked=[v for k,v in units.items() if k.startswith(d+'/')]
            table={}
            for a in ('BASE',*METHODS):
                z=[]
                for u in picked:
                    task=u['tasks'][a]
                    p=Path(task['folder'])
                    z.append(copies.get(p,task))
                h,_,err=result(z)
                assert err==0.
                table[a]=h
            scores[d]=table
    old=read(ROOT/'COMPOSITION.json')['official']['metrics']['native']
    for d,x in scores.items():
        assert abs(x['BASE']['HOTA']-old[d]['COVER_FIXED']['HOTA'])<1e-10
    results={a:float(np.mean([r[a]['HOTA'] for r in scores.values()])) for a in ('BASE',*METHODS)}
    grouped={}
    for d in scores:
        rows=[a['diagnostics'] for key,a in units.items() if key.startswith(d+'/')]
        summary={k:sum(a[k] for a in rows) for k in ('switches','disagreement','original_missed','original_wrong',
                                                    'touched_missed','touched_wrong')}
        summary.update({m:{k:sum(a[m][k] for a in rows) for k in rows[0][m]} for m in METHODS})
        grouped[d]=summary
    pins={x:sha(Path(x)/'official_completion.json') for x in evaluated}
    write(OUT/'ORACLE.json',dict(metrics=scores,macro=results,slices=grouped,proofs=pins,source=pin(plan),
                                elapsed=perf_counter()-phase,offline_oracle_uses_GT=True))
    print('OFFLINE DISAGREEMENT',results,'new',len(pins),flush=True)


if __name__=='__main__':
    cmd=ArgumentParser()
    cmd.add_argument('phase')
    globals()[cmd.parse_args().phase]()
