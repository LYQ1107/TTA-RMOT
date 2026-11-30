"""Validate the unchanged C4 readouts on the remaining official directions."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from flex_uda.presence.predictions import verify_predictions
from scripts.a800_face_paid_prevalence import OUT,PUBLIC,cases,one,read,RAW,atomic_json,file_sha
from scripts.a800_face_stream25_counts import KD,CONTROLS


def generate():
    c4=read(OUT/'all_sealed_before_GT.json')['units']
    remaining=[c for c in cases() if c['pair']!='C4']
    with ProcessPoolExecutor(8) as proc:
        units=c4+list(proc.map(one,remaining))
    assert len(units)==148 and sum(u['calls'] for u in units)==14038
    assert sum(u['queries'] for u in units)==3506
    for u in units:
        for t in u['tasks']:
            verify_predictions(Path(t['folder']))
    atomic_json(OUT/'six_sealed_before_GT.json',dict(units=units,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    master=OUT/'six_sealed_before_GT.json'
    units=read(master)['units']
    tasks=[t for u in units for t in u['tasks'] if t['pair']!='C4']
    evaluate_many(tasks,max_workers=14)
    by_pair=defaultdict(list)
    for u in units:
        by_pair[u['tasks'][0]['pair']].append(u)
    report={}
    for pair,items in sorted(by_pair.items()):
        by_method=defaultdict(dict)
        rows=defaultdict(int)
        for u in items:
            v=u['tasks'][0]['video']
            kd=read(KD/'units'/pair/v/'sealed.json')
            assert kd['calls']==u['calls']
            comparisons=u['tasks']+[t for t in read(RAW/pair/v/'sealed.json')['tasks'] if t['method']=='DIRECT']
            allowed={f'FIXED4800_{name}_MATCH25' for name in CONTROLS.values()}
            comparisons += [t for t in kd['tasks'] if t['method'] in allowed]
            assert len(comparisons)==7
            for t in comparisons:
                m=t['method']
                by_method[m][v]=official([t])
                rows[m]+=read(Path(t['folder'])/'predictions_seal.json')['prediction_rows']
        n=len(items)
        weights=np.stack([np.bincount(a,minlength=n) for a in np.random.RandomState(0).randint(0,n,(2000,n))]) if n>4 else None
        point={}
        sampled={}
        for m,d in by_method.items():
            z=np.stack([d[v] for v in sorted(d)])
            point[m]=float(hota(z.sum(0)))
            if weights is not None:
                sampled[m]=hota(np.einsum('bv,vij->bij',weights,z))
        ci={m:np.percentile(sampled['PAID_QUERY']-a,[2.5,97.5]).tolist() for m,a in sampled.items()}
        report[pair]=dict(HOTA=point,rows=rows,query_minus_other_95=ci if weights is not None else None,
            calls=sum(u['calls'] for u in items),queries=sum(u['queries'] for u in items),
            covered=sum(u['covered'] for u in items),videos=n)
    atomic_json(PUBLIC/'face_paid_prevalence_six_20261201.json',dict(results=report,path=str(master),
        seal_sha=file_sha(master),new_teacher_calls=0,GT_open_attempts=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    globals()[p.parse_args().phase]()
