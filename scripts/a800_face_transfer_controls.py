"""Placebo relation graphs preserve every source query's outgoing evidence mass."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from scripts.a800_face_conditional_transfer import OUT,PUBLIC,PAIRS,ConditionalTransfer,replay,validate_unit,cases,read,file_sha,atomic_json


def change_edges(state,mode):
    rng=np.random.RandomState(0)
    for source in state.q:
        dest=state.q[state.q!=source]
        if not len(dest):
            continue
        order=rng.permutation(dest)
        for mat in (state.positive,state.exclusion):
            old=mat[dest,source].copy()
            mat[dest,source]=mat[order,source] if mode=='SHUFFLE' else old.mean()
            assert np.isclose(mat[:,source].sum(),old.sum()) and mat[source,source]==0
    return state


def one(case):
    for mode in ('SHUFFLE','UNIFORM'):
        def make(text,pcd):
            return change_edges(ConditionalTransfer.from_queries(text,pcd),mode)
        replay(case,directory=OUT/mode,make_state=make,readouts=('RELATION','VERIFIED'))


def generate():
    items=cases()
    with ProcessPoolExecutor(8) as proc:
        list(proc.map(one,items))
    units={}
    for case in items:
        for mode in ['UNIFORM','SHUFFLE']:
            path=OUT/mode/case['pair']/case['evaluated_video']
            validate_unit(path)
            units[str(path)]=file_sha(path/'sealed.json')
    assert len(units)==296
    atomic_json(OUT/'placebos_seal.json',dict(units=units,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    from pathlib import Path
    master=OUT/'placebos_seal.json'
    tasks=[]
    for folder,h in read(master)['units'].items():
        path=Path(folder)
        assert file_sha(path/'sealed.json')==h
        tasks+=validate_unit(path)['tasks']
    evaluate_many(tasks,max_workers=14)
    result={}
    for pair in PAIRS:
        groups=defaultdict(list)
        losses=defaultdict(list)
        videos=sorted(c['evaluated_video'] for c in cases() if c['pair']==pair)
        for v in videos:
            models={}
            for mode in ['replay','UNIFORM','SHUFFLE']:
                src=OUT/mode/pair/v
                unit=read(src/'sealed.json')
                for t in unit['tasks']:
                    if t['method']!='SELF':
                        groups[mode+'/'+t['method']].append(official([t]))
                assert file_sha(src/'forecasts.jsonl')==unit['forecasts_sha']
                with (src/'forecasts.jsonl').open() as f:
                    models[mode]=[json.loads(l) for l in f]
            # All compare on the exact same prospective original-graph support.
            common=[i for i,r in enumerate(models['replay']) if r['first_pair'] and r['supported']]
            for mode,rows in models.items():
                for i in common:
                    r=rows[i]
                    ref=models['replay'][i]
                    assert all(r[k]==ref[k] for k in ['frame','q','track','teacher','self'])
                    losses[mode].append((r['relation']-r['teacher'])**2)
        n=len(videos)
        samples={}
        if n>4:
            weights=np.stack([np.bincount(a,minlength=n) for a in np.random.RandomState(0).randint(0,n,(2000,n))])
            samples={k:hota(np.einsum('bv,vij->bij',weights,z)) for k,z in groups.items()}
        cis={k:np.percentile(samples['replay/'+k.split('/')[1]]-s,[2.5,97.5]).tolist() for k,s in samples.items()}
        result[pair]=dict(HOTA={k:float(hota(np.sum(z,axis=0))) for k,z in groups.items()},signed_minus_other_95=cis or None,
            next_teacher_brier={k:float(np.mean(z)) for k,z in losses.items()},matched_forecasts=len(losses['replay']))
    atomic_json(PUBLIC/'face_conditional_transfer_placebos_20261201.json',dict(results=result,path=str(master),sha=file_sha(master)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    globals()[p.parse_args().phase]()
