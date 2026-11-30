"""Recombine identical score sheets twice and check against vendor TrackEval combine_sequences."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from flex_uda.a100.evaluation_reuse import metrics
from scripts.a800_face_balanced_gaze import PUBLIC,read,file_sha,atomic_json,master_path
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stream25_report import official,hota


def main(scope):
    master=master_path(scope)
    summary=read(PUBLIC/f'face_balanced_gaze_{scope}_20261201.json')
    assert summary['sha256']==file_sha(master)
    groups=defaultdict(list)
    for name,sha in read(master)['units'].items():
        p=Path(name)
        assert file_sha(p/'sealed.json')==sha
        u=read(p/'sealed.json')
        for t in u['tasks']: groups[t['pair'],u['policy']+'_'+t['method']].append(t)
    vendor=metrics()[0]
    report={}
    for (pair,method),tasks in groups.items():
        ordered=sorted(tasks,key=lambda t:t['video'])
        point=summary['results'][pair][method]
        repeated=float(hota(np.array([official([t]) for t in ordered]).sum(0)))
        assert point==repeated
        eps={}
        for t in ordered:
            folder=Path(t['folder'])
            detail=folder/'results/pedestrian_detailed.csv'
            assert read(folder/'official_completion.json')['detailed_sha256']==file_sha(detail)
            with detail.open() as f:
                for row in csv.DictReader(f):
                    if row['seq']=='COMBINED': continue
                    assert row['seq'] not in eps
                    eps[row['seq']]={k:np.array([float(row[f'{k}___{a}']) for a in range(5,100,5)]) for k in
                        ('HOTA_TP','HOTA_FP','HOTA_FN','AssA','AssRe','AssPr','LocA')}
        value=float(vendor.combine_sequences(eps)['HOTA'].mean()*100)
        assert abs(value-point)<1e-10
        report[pair+'/'+method]=dict(videos=len(tasks),expressions=len(eps),official_vendor_HOTA=value,
            repeat_error=abs(point-repeated),vendor_error=abs(point-value),metrics=full_metrics(ordered))
    assert len(report)==72
    atomic_json(PUBLIC/f'face_balanced_{scope}_official_audit_20261201.json',dict(
        seal_sha=file_sha(master),methods=report,max_vendor_error=max(r['vendor_error'] for r in report.values()),
        max_repeat_error=max(r['repeat_error'] for r in report.values())))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('scope',choices=['pilot','full'])
    main(arg.parse_args().scope)

