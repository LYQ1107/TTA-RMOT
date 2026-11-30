"""Estimate video-cluster uncertainty for misses before a query's first observation."""
from collections import defaultdict
import numpy as np
from scripts.a800_face_conditional_transfer import PUBLIC,atomic_json,read,file_sha


def estimate(rows,seed):
    a=np.array(rows,dtype=float)
    sums=a.sum(0)
    ratio=lambda x:x[...,0]/np.maximum(1,x[...,1])
    point=float(ratio(sums))
    sample=np.divide(a[:,0],a[:,1],out=np.full(len(a),np.nan),where=a[:,1]>0)
    result=dict(units=len(a),nonempty=int(np.isfinite(sample).sum()),obs=int(sums[1]),before_first=int(sums[0]),
                fraction=point,unit_median=float(np.nanmedian(sample)))
    if len(a)>4:
        rng=np.random.RandomState(seed)
        draws=a[rng.randint(len(a),size=(2000,len(a)))].sum(1)
        result['ci95']=np.percentile(ratio(draws[draws[:,1]>0]),[2.5,97.5]).tolist()
    return result


def main():
    path=PUBLIC/'face_paid_coverage_horizon_20261201.json'
    data=read(path)
    out={}
    for p in sorted(data['sums']):
        rows={}
        for name,v in data['units'].items():
            if name.split('/')[0]!=p:continue
            groups=v['groups']
            rows[v['video']]=[groups['unasked_expression']['base_missed'],sum(x['base_missed'] for x in groups.values())]
        stats=estimate([rows[v] for v in sorted(rows)],0)
        if p in ('C3','C4'):
            clusters=defaultdict(list)
            for v,ns in rows.items():clusters[v.rsplit('_c',1)[0]].append(ns)
            stats['original_source_videos']=estimate([np.sum(clusters[g],axis=0) for g in sorted(clusters)],0)
        groups=data['sums'][p]
        a=groups['unasked_expression']
        stats['historical_pooled_selected_before_first']=a['missed_selected_by_pooled']
        stats['historical_pooled_selected_ratio_before_first']=a['missed_selected_by_pooled']/a['base_missed']
        out[p]=stats
    atomic_json(PUBLIC/'face_coverage_uncertainty_20261201.json',dict(results=out,n_resamples=2000,seed=0,sha=file_sha(path)))
    print(out)


if __name__=='__main__':main()

