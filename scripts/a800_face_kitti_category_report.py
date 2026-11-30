"""Post-seal official HOTA for registered KITTI car/pedestrian and semantic slices."""
import csv
from pathlib import Path
import re

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from scripts.a800_face_kitti_prefix_confirmation import OUT,PAIR,VIDEOS,PUBLIC,V6,read
from scripts.a800_face_kitti_kd_controls import DEST
from scripts.a800_face_matched_visual_control import OUT as VISUAL
from scripts.analyze_pf_video_uncertainty import HOTA,unpack


def main():
    root=Path(__file__).resolve().parents[1]
    receipts=[read(p/'all_sealed_before_GT.json') for p in (OUT,DEST,VISUAL)]
    tasks=[t for r in receipts for t in r['tasks'] if t['pair']==PAIR]
    category=read(root/'results/runs/multidomain_generality_20261101/source_query_categories.json')['mapping']
    queries={}
    for c in read(V6/'registration.json')['cases']:
        if c['pair']==PAIR:
            for q in read(Path(c['temporal_queries']))['queries']:
                queries[c['evaluated_video']+'+'+q['query_id']]=q
    metric=HOTA({'PRINT_CONFIG':False})
    fields={}
    # Reuse old methods' rows and GT-derived source categories only after all streams are sealed.
    for task in tasks:
        p=Path(task['folder'])
        done=read(p/'official_completion.json')
        assert done['status']=='PASS' and done['prediction_seal_sha256']==file_sha(p/'predictions_seal.json')
        name=task['method']
        for r in csv.DictReader((p/'results/pedestrian_detailed.csv').read_text().splitlines()):
            key=r['seq']
            if key=='COMBINED':continue
            assert key in category
            q=queries[key]
            for group in (category[key],q['view'],'ALL'):
                dest=fields.setdefault((name,group),{})
                assert key not in dest
                dest[key]=unpack(r,metric)
    result={}
    for (name,group),rows in fields.items():
        if group=='ALL':assert len(rows)==862
        c=metric.combine_sequences(rows)
        result.setdefault(name,{})[group]=dict(HOTA=100*float(c['HOTA'].mean()),queries=len(rows))
    atomic_json(PUBLIC/'face_kitti_prefix_categories_20261130.json',dict(results=result,
        categories='official post-seal car/pedestrian; historical requested view group CROP/FRAME_BOX/CLIP is descriptive'))
    print('category groups',len(fields),'methods',len(result))


if __name__=='__main__':
    main()
