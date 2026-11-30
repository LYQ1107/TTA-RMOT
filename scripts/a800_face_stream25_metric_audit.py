"""Compare the sealed full-cohort HOTA formula with TrackEval's own sequence combiner."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.evaluation_reuse import metrics
from scripts.a800_face_stream25_counts import KD,RAW,RAW_COUNTS
from scripts.a800_face_stream25 import PUBLIC,read
from scripts.a800_face_v6_verify_trackeval import pool


def main():
    metric=metrics()[0]
    targets=[(RAW,'face_stream25_raw_frame_20261201.json'),(KD,'face_stream25_fixed4800_20261130.json'),
             (RAW_COUNTS,'face_stream25_raw_counts_20261201.json')]
    errors={}
    for root,filename in targets:
        reference=read(PUBLIC/filename)['results']
        tasks=read(root/'all_sealed_before_GT.json')['tasks']
        repeated=pool(tasks)
        per_method=defaultdict(list)
        for t in tasks:
            per_method[t['pair']+'/'+t['method']].append(t)
        for key,group in per_method.items():
            episodes={}
            for t in group:
                folder=Path(t['folder'])
                detail=folder/'results/pedestrian_detailed.csv'
                assert file_sha(detail)==read(folder/'official_completion.json')['detailed_sha256']
                with detail.open() as fp:
                    for row in csv.DictReader(fp):
                        seq=row['seq']
                        if seq=='COMBINED':
                            continue
                        assert seq not in episodes
                        fields=('HOTA_TP','HOTA_FP','HOTA_FN','AssA','AssRe','AssPr','LocA')
                        episodes[seq]={f:np.array([float(row[f'{f}___{a}']) for a in range(5,100,5)]) for f in fields}
            official=float(100*metric.combine_sequences(episodes)['HOTA'].mean())
            repeated_error=abs(repeated[key]['HOTA']-reference[key]['HOTA'])
            errors[key]=dict(episodes=len(episodes),same_formula_error=repeated_error,
                             vendor_error=abs(official-reference[key]['HOTA']),vendor_HOTA=official)
    assert len(errors)==78 and all(r['same_formula_error']==0. for r in errors.values())
    assert max(r['vendor_error'] for r in errors.values())<1e-10
    atomic_json(PUBLIC/'face_raw_metric_audit_20261201.json',dict(groups=errors,
        max_same_formula_error=max(r['same_formula_error'] for r in errors.values()),
        max_vendor_error=max(r['vendor_error'] for r in errors.values())))
    print(len(errors),max(r['vendor_error'] for r in errors.values()),flush=True)


if __name__=='__main__':
    main()
