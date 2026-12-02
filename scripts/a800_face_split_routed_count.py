"""Same-count TrackEval for the all-evidence routing contrast."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_uda.presence.predictions import seal_mask
from scripts import a800_face_split_fixation as experiment

ref=experiment.ref
NAME='face_split_routed_count_20261202'
OUT=experiment.OUT.parent/NAME
HEAD='ROUTED_AT_LOCAL'


def project(entry):
    guard=ref.generation_guard()
    path,h=entry
    root=Path(path)
    f=root/'sealed.json'
    assert ref.file_sha(f)==h
    x=ref.read(f)
    assert not x['GT_open_attempts']
    d,v=root.parts[-2:]
    model,t=ref.PAIRS[d]
    md=ref.subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'])
    prior=experiment.old_unit(dict(pair=d,evaluated_video=v))
    local=next(Path(k['folder']).parent/'scores.npy' for k in prior['tasks'] if k['method']=='LOCAL')
    assert ref.file_sha(local)==prior['unit']['LOCAL']['artifacts']['scores.npy']
    k=np.load(local,mmap_mode='r')>0
    z=root/'readouts.npz'
    assert ref.file_sha(z)==x['files']['readouts.npz']
    with np.load(z) as f:
        order=f['all']
    projected=experiment.parent.project_framewise(order,k,obs)
    mid=(obs[:,0].min()+obs[:,0].max())//2
    keep=obs[:,0]<=mid
    np.testing.assert_array_equal(projected[:,keep],experiment.parent.project_framewise(order[:,keep],k[:,keep],obs[keep]))
    room=OUT/'units'/d/v
    file=room/HEAD
    seal_mask(file,md,projected.ravel(),target=t,model=model,method=HEAD,GT_open_attempts=len(guard))
    a=dict(pair=d,video=v,method=HEAD,folder=str(file))
    baseline=[r for r in x['tasks'] if r['method'] in ('LOCAL','ROUTED_ALL','LOCAL_AT_SPLIT')]
    assert len(baseline)==3 and not guard
    ref.atomic_json(room/'sealed.json',dict(tasks=[a,*baseline],GT_open_attempts=0,source=h))
    return str(room),ref.file_sha(room/'sealed.json')


def generate():
    guard=ref.generation_guard()
    f=experiment.OUT/'pilot'/'before_GT.json'
    x=ref.read(f)
    assert not x['GT_open_attempts'] and len(x['units'])==24
    with ProcessPoolExecutor(max_workers=8) as pool:
        pins=dict(pool.map(project,x['units'].items()))
    tasks=[t for p in pins for t in ref.read(Path(p)/'sealed.json')['tasks'] if t['method']==HEAD]
    assert len(tasks)==24 and not guard
    ref.atomic_json(OUT/'before_GT.json',dict(units=pins,tasks=tasks,GT_open_attempts=0,source=ref.file_sha(f)))


def evaluate():
    p=OUT/'before_GT.json'
    a=ref.read(p)
    assert not a['GT_open_attempts']
    prior=experiment.OUT/'pilot'/'before_GT.json'
    assert a['source']==ref.file_sha(prior)
    experiment.parent.official_part(prior,prior.with_name('official.json'))
    experiment.parent.official_part(p,p.with_name('official.json'))
    units=defaultdict(list)
    for f,h in a['units'].items():
        pin=Path(f)/'sealed.json'
        assert ref.file_sha(pin)==h
        values=ref.read(pin)['tasks']
        units[values[0]['pair']].extend(values)
    out,draws={},defaultdict(list)
    for d,tasks in sorted(units.items()):
        m0,m1={},{}
        for m in sorted({r['method'] for r in tasks}):
            r,v,err=experiment.parent.result([a for a in tasks if a['method']==m])
            m0[m]=dict(r,error=err)
            k=defaultdict(lambda:np.zeros((2,19)))
            for vid,row in v.items():
                k[vid.rsplit('_c',1)[0] if d in ('C3','C4') else vid]+=row
            m1[m]=k
        ids=sorted(m1['LOCAL'])
        ix=np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))
        score={}
        for m,k in m1.items():
            num,den=np.stack([k[v] for v in ids])[ix].sum(1).transpose(1,0,2)
            score[m]=100*np.sqrt(num/np.maximum(den,1)).mean(1)
        delta={}
        for m,b in ((HEAD,'LOCAL'),('ROUTED_ALL','LOCAL_AT_SPLIT')):
            k=m+'-'+b
            samples=score[m]-score[b]
            draws[k].append(samples)
            delta[k]=dict(delta=m0[m]['HOTA']-m0[b]['HOTA'],
                          ci=None if d in ('C2','C5') else np.quantile(samples,[.025,.975]).tolist())
        out[d]=dict(metrics=m0,delta=delta)
    macro={k:dict(delta=float(np.mean([a['delta'][k]['delta'] for a in out.values()])),
                   ci=np.quantile(np.mean(x,axis=0),[.025,.975]).tolist()) for k,x in draws.items()}
    ref.atomic_json(ref.PUBLIC/(NAME+'.json'),dict(seal=ref.file_sha(p),results=out,macro=macro))
    print(macro,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('generate','evaluate'))
    globals()[p.parse_args().stage]()
