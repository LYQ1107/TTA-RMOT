"""Check whether an observable early count discrepancy predicts gains from query-level readout."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr,rankdata

from flex_uda.a100.mechanism import metadata,PAIRS,generation_guard
from scripts.a800_face_paid_prevalence import OUT,RAW,PUBLIC,read,atomic_json,file_sha


def generate():
    guard=generation_guard()
    units=read(OUT/'six_sealed_before_GT.json')['units']
    result={}
    for u in units:
        t=u['tasks'][0]
        pair,v=t['pair'],t['video']
        src=RAW/pair/v
        assert u['source_answers_sha']==file_sha(src/'answers.jsonl')
        assert u['source_scores_sha']==file_sha(src/'scores.npy')
        with (src/'answers.jsonl').open() as stream:
            questions=[]
            times=set()
            for line in stream:
                a=json.loads(line)
                if len(times)==3 and a['frame_id'] not in times:
                    break
                times.add(a['frame_id'])
                questions.append(a)
        assert times and all(max(a['causal_frames'])<=a['frame_id'] for a in questions)
        target=PAIRS[pair][1]
        obs=np.asarray(metadata(target)['videos'][v]['observations'])
        scores=np.load(src/'scores.npy',mmap_mode='r')
        prefix=scores[:,obs[:,0]<=max(times)]
        tau=np.mean([a['probability'] for a in questions])
        direct=np.mean(prefix>0)
        result[pair+'/'+v]=dict(signal=float(tau-direct),teacher_mean=float(tau),
            direct_rate=float(direct),questions=len(questions),frame=max(times))
    assert len(result)==148 and not guard
    atomic_json(OUT/'prefix_count_signal.json',dict(values=result,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_stream25_report import official,hota
    src=OUT/'prefix_count_signal.json'
    rows=read(src)['values']
    for key,row in rows.items():
        pair,video=key.split('/')
        def value(folder,name):
            task=dict(pair=pair,video=video,method=name,folder=str(folder/name))
            return float(hota(official([task])))
        row['gain']=value(OUT/pair/video,'PAID_QUERY')-value(RAW/pair/video,'DIRECT')
    def stats(d):
        z=np.array([[r['signal'],r['gain']] for r in d])
        pos=z[:,1]>0
        n=int(pos.sum())
        auc=(rankdata(z[:,0])[pos].sum()-n*(n+1)/2)/(n*(len(z)-n)) if 0<n<len(z) else None
        return dict(units=len(z),positive=n,auc=auc,spearman=float(spearmanr(*z.T).statistic))
    cohort={'all':stats(rows.values())}
    for pair in PAIRS:
        cohort[pair]=stats([r for k,r in rows.items() if k.startswith(pair+'/')])
    concordance={}
    for first,second in [('C1','C6'),('C2','C5'),('C3','C4')]:
        wins=ties=0
        for v in (k.split('/')[1] for k in rows if k.startswith(first+'/')):
            a,b=rows[first+'/'+v],rows[second+'/'+v]
            product=(a['signal']-b['signal'])*(a['gain']-b['gain'])
            wins+=int(product>0)
            ties+=int(product==0)
        concordance[first+'_'+second]=dict(corresponding_larger_gain=wins,ties=ties,physical_videos=cohort[first]['units'])
    atomic_json(PUBLIC/'face_count_prefix_diagnostic_20261201.json',dict(cohorts=cohort,matched_videos=concordance,
                rows=rows,input_sha=file_sha(src),new_teacher_calls=0,
                definition='First three paid frame batches: soft teacher mean minus direct selected fraction on all cells through that frame. Outcome is full-video HOTA difference. Post-hoc DEV.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    globals()[p.parse_args().phase]()
