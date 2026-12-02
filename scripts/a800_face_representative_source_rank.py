"""Cross fixed native rank with each independently acquired tracking cardinality."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_uda.presence.predictions import seal_mask
from scripts.a800_face_causal_count_transport import native_scores
from scripts import a800_face_representative_fixation as study

ref=study.ref
OUT=study.OUT/'source_rank'
MODES=('LOCAL','DESIGN','LOCAL_SOURCE','DESIGN_SOURCE')
NAME='face_representative_source_rank_20261202'


def unit(job):
    guard=ref.generation_guard()
    name,h=job
    f=Path(name)/'sealed.json'
    d,v=f.parts[-3:-1]
    assert ref.file_sha(f)==h
    old=ref.read(f)
    assert not old['GT_open_attempts']
    model,t=ref.PAIRS[d]
    md=ref.subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'])
    margins=native_scores(d,v,md)
    root=OUT/'units'/d/v
    root.mkdir(exist_ok=True,parents=True)
    active={}
    stats={}
    for m in MODES[:2]:
        scores=Path(name)/m/'scores.npy'
        assert ref.file_sha(scores)==old['unit'][m]['artifacts']['scores.npy']
        selection=np.load(scores,mmap_mode='r')>0
        mapped=study.project_framewise(margins,selection,obs)
        stop=int(np.quantile(obs[:,0],.5,method='lower'))
        keep=obs[:,0]<=stop
        expected=study.project_framewise(margins[:,keep],selection[:,keep],obs[keep])
        np.testing.assert_array_equal(mapped[:,keep],expected)
        arm=m+'_SOURCE'
        box=root/arm
        seal_mask(box,md,mapped.ravel(),target=t,model=model,method=arm,GT_open_attempts=len(guard))
        active[arm]=dict(pair=d,video=v,method=arm,folder=str(box))
        stats[arm]=dict(rows=int(mapped.sum()),changed=int((mapped!=selection).sum()),calls=old['unit'][m]['cost']['calls'])
    assert not guard
    tasks=[a for a in old['tasks'] if a['method'] in MODES[:2]]+list(active.values())
    ref.atomic_json(root/'sealed.json',dict(tasks=tasks,GT_open_attempts=0,parent=h,stats=stats))
    return str(root),ref.file_sha(root/'sealed.json')


def generate():
    guard=ref.generation_guard()
    source=study.OUT/'pilot'/'before_GT.json'
    old=ref.read(source)
    assert not old['GT_open_attempts']
    with ProcessPoolExecutor(10) as p:
        done=dict(p.map(unit,old['units'].items()))
    tasks=[a for f in done for a in ref.read(Path(f)/'sealed.json')['tasks'] if a['method'] in MODES[2:]]
    assert len(done)==24 and len(tasks)==48 and not guard
    ref.atomic_json(OUT/'before_GT.json',dict(units=done,tasks=tasks,GT_open_attempts=0,parent=ref.file_sha(source)))


def evaluate():
    p=OUT/'before_GT.json'
    data=ref.read(p)
    assert not data['GT_open_attempts']
    study.official_part(p,OUT/'official.json')
    all_=defaultdict(list)
    for f,h in data['units'].items():
        pin=Path(f)/'sealed.json'
        assert ref.file_sha(pin)==h
        for a in ref.read(pin)['tasks']:
            all_[a['pair'],a['method']].append(a)
    r=defaultdict(dict)
    groups=defaultdict(dict)
    for (d,m),a in sorted(all_.items()):
        result,videos,err=study.result(a)
        r[d][m]=dict(result,recompute_error=err)
        cluster=defaultdict(lambda:np.zeros((2,19)))
        for video,stats in videos.items():
            cluster[video.rsplit('_c',1)[0] if d in ('C3','C4') else video]+=stats
        groups[d][m]=cluster
    comparisons=(('DESIGN_SOURCE','LOCAL_SOURCE'),('DESIGN_SOURCE','LOCAL'),('DESIGN_SOURCE','DESIGN'),('LOCAL_SOURCE','LOCAL'))
    effects=defaultdict(dict)
    draws=defaultdict(list)
    for d,by in sorted(groups.items()):
        keys=sorted(by['LOCAL'])
        rng=np.random.RandomState(0).randint(len(keys),size=(2000,len(keys)))
        boot={}
        for m in MODES:
            a=np.stack([by[m][k] for k in keys])[rng].sum(1)
            boot[m]=100*np.sqrt(a[:,0]/np.maximum(a[:,1],1)).mean(axis=1)
        for m,b in comparisons:
            k=m+'-'+b
            dist=boot[m]-boot[b]
            point=r[d][m]['HOTA']-r[d][b]['HOTA']
            effects[d][k]=dict(delta=point,CI=None if d in ('C2','C5') else np.quantile(dist,[.025,.975]).tolist())
            draws[k].append(dist)
    macro={k:dict(delta=float(np.mean([e[k]['delta'] for e in effects.values()])),
                   CI=np.quantile(np.mean(dist,axis=0),[.025,.975]).tolist()) for k,dist in draws.items()}
    ref.atomic_json(ref.PUBLIC/(NAME+'.json'),dict(metrics=r,effects=effects,macro=macro,seal=ref.file_sha(p),
                   mode='single_paid_stream_with_frozen_rank'))
    print(macro,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('generate','evaluate'))
    globals()[p.parse_args().stage]()
