"""Attribute the closed-loop gap by target presence, using only sealed official score sheets."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

from scripts.a800_face_conditional_transfer import OUT,PUBLIC,RAW,KD,read,file_sha,atomic_json


def main():
    sums=defaultdict(Counter)
    master=OUT/'full'/'all_sealed_before_GT.json'
    for folder,digest in read(master)['units'].items():
        path=Path(folder)
        assert file_sha(path/'sealed.json')==digest
        unit=read(path/'sealed.json')
        pair,v=unit['tasks'][0]['pair'],path.name
        previous=read(RAW/pair/v/'sealed.json')
        refs=read(KD/'units'/pair/v/'sealed.json')
        tasks=[(t['method'],Path(t['folder'])) for t in unit['tasks']]
        tasks+=[('ORIGINAL',Path(t['folder'])) for t in previous['tasks'] if t['method']=='DIRECT']
        tasks+=[('POOLED',Path(t['folder'])) for t in refs['tasks'] if t['method']=='FIXED4800_POOLED_FACE_MATCH25']
        for m,src in tasks:
            done=read(src/'official_completion.json')
            detail=src/'results/pedestrian_detailed.csv'
            assert done['detailed_sha256']==file_sha(detail)
            with detail.open() as f:
                for r in csv.DictReader(f):
                    if r['seq']=='COMBINED':
                        continue
                    d=sums[pair,m]
                    g=int(float(r['GT_Dets']))
                    tp,fp,fn=[int(float(r[key+'___50'])) for key in ('HOTA_TP','HOTA_FP','HOTA_FN')]
                    assert tp+fn==g
                    d.update(dict(GT=g,TP50=tp,FP50=fp,FN50=fn,rows=int(float(r['Dets'])),
                        empty_queries=int(g==0),empty_FP50=fp if g==0 else 0,present_queries=int(g>0)))
    result={}
    for (p,m),v in sums.items():
        result.setdefault(p,{})[m]=dict(v,recall_at_iou50=v['TP50']/v['GT'],precision_at_iou50=v['TP50']/max(1,v['TP50']+v['FP50']))
    atomic_json(PUBLIC/'face_conditional_transfer_errors_20261201.json',dict(results=result,official_filtered_rows=True,
        meaning='HOTA matches at IoU 0.50, including track alignment, grouped by official sequence GT_Dets.',seal=file_sha(master)))


if __name__=='__main__':
    main()
