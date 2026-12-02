"""Combine official sufficient statistics for registered KITTI query slices."""
import csv
from collections import defaultdict
from pathlib import Path

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts.a800_face_road_motion import query_group
from scripts.analyze_pf_video_uncertainty import HOTA, unpack
from scripts.a800_face_kitti_nomination_only import OUT, read, registration, sha

CATEGORIES=Path('results/runs/multidomain_generality_20261101/source_query_categories.json')
METHODS=('DENSE','HOLD_NOMINATION','H_at_D','D_at_H')


def complete_statistics(tasks):
    official=HOTA({'PRINT_CONFIG':False})
    category=read(CATEGORIES)['mapping']
    jobs=registration()
    fields=defaultdict(dict)
    labels={}
    for job in jobs:
        c=job['unit']['case']
        d,v=(c[k] for k in ('pair','evaluated_video'))
        path=Path(c['temporal_queries'])
        assert sha(path)==c['temporal_queries_sha256']
        for q in read(path)['queries']:
            key=v+'+'+q['query_id']
            semantics=parse_v4_query_semantics([q['query_text']])[0]
            slices=['ALL',category[key]]
            if semantics['side']:
                slices.append('side')
            trait=query_group(q['query_text'])[0]
            if trait in ('moving','still'):
                slices.append(trait)
            labels[d,key]=slices
    source_receipts={}
    for task in tasks:
        d=task['pair']
        p=Path(task['folder'])
        official_rec=read(p/'official_completion.json')
        detail=p/'results/pedestrian_detailed.csv'
        assert sha(detail)==official_rec['detailed_sha256']
        assert sha(p/'predictions_seal.json')==official_rec['prediction_seal_sha256']
        with detail.open() as f:
            for row in csv.DictReader(f):
                seq=row['seq']
                if seq!='COMBINED':
                    s=unpack(row,official)
                    for label in labels[d,seq]:
                        rows=fields[d,label,task['method']]
                        assert seq not in rows
                        rows[seq]=s
        source_receipts[str(detail)]=sha(detail)
    records=defaultdict(dict)
    for (d,group,method),rows in fields.items():
        assert len(rows)
        statistics=official.combine_sequences(rows)
        records[d,group][method]=dict(expressions=len(rows),**{k:100*float(statistics[k].mean())
                               for k in ('HOTA','DetA','AssA','DetPr','DetRe')})
    return records, source_receipts


def table_rows(tasks, comparison):
    p=OUT/'before_GT.json'
    marker=read(OUT/'official.json')
    assert marker['seal']==sha(p) and marker['official']['total_tasks']==32
    stats, sources=complete_statistics(tasks)
    rows=[]
    values={}
    for (d,group),z in sorted(stats.items()):
        dense,held,h_at_d,d_at_h=[z[m]['HOTA'] for m in METHODS]
        if group=='ALL':
            assert abs(dense-comparison[d]['ALL']['DENSE']['HOTA'])<1e-9
            assert abs(held-comparison[d]['ALL']['HOLD_NOMINATION']['HOTA'])<1e-9
        assert len({r['expressions'] for r in z.values()})==1
        rows.append([d,group,z['DENSE']['expressions'],dense,held,held-dense,h_at_d-dense,held-d_at_h])
        values[f'{d}_{group}']=z
    return rows,dict(category_sha256=sha(CATEGORIES),values=values,details_sha256=sources)
