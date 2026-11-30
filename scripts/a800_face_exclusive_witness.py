"""Replay sealed paid observations and verify a zero-extra-call membership witness."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np

from flex_uda.active.exclusive_witness import ExclusiveWitness,contract
from scripts.a800_face_rank_stream import (VISUAL,journal,subset_metadata,mask_from_seal,verify_predictions,seal_mask,PAIRS,
                                         PUBLIC,cases, generation_guard,file_sha,read,atomic_json)
OUT=VISUAL.parent/'face_exclusive_witness_20261201'
READOUTS=('SAME','HISTORY','HALF','RSI')


def one(c):
    start=time.perf_counter();guard=generation_guard()
    p,v=c['pair'],c['evaluated_video'];folder=OUT/p/v;folder.mkdir(parents=True,exist_ok=True)
    f=folder/'sealed.json'
    if f.is_file():
        s=read(f);assert file_sha(folder/'feedback.json')==s['files']['feedback.json']
        for t in s['tasks']:verify_predictions(t['folder'])
        return str(folder),file_sha(f)
    md=subset_metadata(c['target'],v);obs=np.asarray(md['videos'][v]['observations'])
    orig=mask_from_seal(VISUAL/p/v/'VISUAL',md)
    qfile=Path(c['temporal_queries']);assert file_sha(qfile)==c['temporal_queries_sha256']
    qs=read(qfile)['queries'];ix={r['query_id']:i for i,r in enumerate(qs)}
    assert list(ix)==[e['expression_id'] for e in md['episodes']]
    state=ExclusiveWitness([r['query_text'] for r in qs])
    answers,h=journal(p,v);groups=defaultdict(list);frames=defaultdict(list)
    for i,(t,_) in enumerate(obs):frames[int(t)].append(i)
    for r in answers:groups[r['frame_id']].append(r)
    masks={k:orig.copy() for k in READOUTS};calls=0
    for frame,cols in sorted(frames.items()):
        ids=obs[cols,1];jx={int(tr):j for j,tr in enumerate(ids)}
        batch=[(ix[r['query_id']],jx[r['track_id']],r['probability']) for r in groups.get(frame,())]
        out=state.step(frame,ids,orig[:,cols],batch);calls+=len(batch)
        for k in READOUTS:masks[k][:,cols]=out[k]
    assert calls==len(answers) and np.array_equal(masks['HALF'],orig) and not guard
    assert all(not (a&~orig).any() for a in masks.values())
    tasks=[]
    for k,a in masks.items():
        d=folder/k;d.mkdir(exist_ok=True)
        seal_mask(d,md,a.ravel(),target=c['target'],model=PAIRS[p][0],method=k,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=k,folder=str(d)))
    fb=folder/'feedback.json';atomic_json(fb,state.feedback)
    atomic_json(f,dict(calls=calls,journal=h,files={'feedback.json':file_sha(fb)},tasks=tasks,GT_open_attempts=0,
                       new_teacher_calls=0,seconds=time.perf_counter()-start,verified=len(state.feedback),
                       deleted={k:int((a!=orig).sum()) for k,a in masks.items()}))
    return str(folder),file_sha(f)


def generate():
    contract();start=time.perf_counter()
    with ProcessPoolExecutor(12) as pool:units=dict(pool.map(one,sorted(cases(),key=lambda c:-c['logical_budget'])))
    calls=0;tasks=[]
    for p,h in units.items():
        f=Path(p)/'sealed.json';assert file_sha(f)==h
        s=read(f);calls+=s['calls'];tasks+=s['tasks']
    assert len(units)==148 and calls==14038 and len(tasks)==592
    atomic_json(OUT/'before_GT.json',dict(units=units,tasks=tasks,calls=calls,generation_wall_seconds=time.perf_counter()-start))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    m=read(OUT/'before_GT.json');assert all(file_sha(Path(d)/'sealed.json')==h for d,h in m['units'].items())
    atomic_json(OUT/'official_eval.json',evaluate_many(m['tasks'],max_workers=12))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('contract','generate','evaluate'));globals()[ap.parse_args().phase]()

