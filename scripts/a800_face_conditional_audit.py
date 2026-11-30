"""Rebuild direction-level HOTA from sealed CSVs, using an independent vendor aggregation."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from flex_uda.a100.evaluation_reuse import metrics
from scripts.a800_face_conditional_transfer import OUT,PUBLIC,atomic_json,read,file_sha
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stream25_report import official,hota


def main():
    master=OUT/'full'/'all_sealed_before_GT.json'
    summary=read(PUBLIC/'face_conditional_transfer_full_20261201.json')
    assert summary['sha']==file_sha(master)
    groups=defaultdict(list)
    costs=defaultdict(list)
    for name,digest in read(master)['units'].items():
        folder=Path(name)
        assert file_sha(folder/'sealed.json')==digest
        item=read(folder/'sealed.json')
        pair=item['tasks'][0]['pair']
        assert item['GT_open_attempts']==0 and item['cost']['cache_hits']==0
        costs[pair].append(item)
        for t in item['tasks']:
            groups[pair,t['method']].append((folder,t))
    vendor=metrics()[0]
    result={}
    cost={}
    for (pair,m),group in groups.items():
        ordered=[t for _,t in sorted(group)]
        by_video=np.stack([official([t]) for t in ordered])
        point=summary['results'][pair]['HOTA'][m]
        identical=float(hota(by_video.sum(0)))
        assert identical==point
        eps={}
        for t in ordered:
            p=Path(t['folder'])/'results/pedestrian_detailed.csv'
            with p.open() as f:
                for r in csv.DictReader(f):
                    if r['seq']=='COMBINED':
                        continue
                    assert r['seq'] not in eps
                    eps[r['seq']]={k:np.array([float(r[f'{k}___{a}']) for a in range(5,100,5)]) for k in
                        ('HOTA_TP','HOTA_FP','HOTA_FN','AssA','AssRe','AssPr','LocA')}
        check=float(vendor.combine_sequences(eps)['HOTA'].mean()*100)
        assert abs(check-point)<1e-10
        result[pair+'/'+m]=dict(episodes=len(eps),videos=len(group),same_formula_error=abs(identical-point),
            vendor_error=abs(check-point),vendor_HOTA=check,metrics=full_metrics(ordered))
    for pair,units in costs.items():
        cost[pair]=dict(episodes=sum(u['queries'] for u in units),videos=len(units),
            calls=sum(u['calls'] for u in units),cache_hits=sum(u['cost']['cache_hits'] for u in units),
            forward_s=sum(u['cost']['forward_seconds'] for u in units),
            elapsed_stream_s=sum(u['wall'] for u in units),
            adapt_and_emit_s=sum(u['stats']['adapt_and_emit_sec'] for u in units),
            changed_proposals=sum(u['replaced'] for u in units),tested_proposals=sum(u['proposals'] for u in units))
    assert len(result)==24 and sum(x['episodes'] for x in cost.values())==3506
    assert sum(x['calls'] for x in cost.values())==14038
    log=Path('a100_runs/face_conditional_logs_20261201/full_start_epoch.txt')
    generation_scheduler_wall=master.stat().st_mtime-float(log.read_text()) if log.exists() else None
    atomic_json(PUBLIC/'face_conditional_transfer_audit_20261201.json',dict(groups=result,cost=cost,
        new_142_scheduler_wall_to_seal_s=generation_scheduler_wall,
        max_same_formula_error=max(d['same_formula_error'] for d in result.values()),
        max_vendor_error=max(d['vendor_error'] for d in result.values())))


if __name__=='__main__':
    main()
