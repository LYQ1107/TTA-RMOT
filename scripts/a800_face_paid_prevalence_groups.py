"""Post-seal query coverage and presence breakdown of the fixed paid-stream comparison."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from scripts.a800_face_paid_prevalence import OUT,PUBLIC,RAW,read,atomic_json,file_sha


def main():
    master=OUT/'six_sealed_before_GT.json'
    report={}
    for u in read(master)['units']:
        methods=u['tasks']
        pair,v=methods[0]['pair'],methods[0]['video']
        original=RAW/pair/v
        assert file_sha(original/'answers.jsonl')==u['source_answers_sha']
        asked={json.loads(l)['query_id'] for l in (original/'answers.jsonl').read_text().splitlines()}
        assert len(asked)==u['covered']
        keep={'PAID_QUERY','PAID_VIDEO','DIRECT'}
        direct=next(t for t in read(original/'sealed.json')['tasks'] if t['method']=='DIRECT')
        hashes={}
        for t in [*methods,direct]:
            name=t['method']
            if name not in keep:
                continue
            path=Path(t['folder'])
            ps=path/'predictions_seal.json'
            ds=path/'results/pedestrian_detailed.csv'
            done=read(path/'official_completion.json')
            assert file_sha(ps)==done['prediction_seal_sha256'] and file_sha(ds)==done['detailed_sha256']
            records=read(ps)['episodes']
            hashes[name]={r['expression']:r['prediction_sha256'] for r in records if r['expression'] not in asked}
            with ds.open() as f:
                for row in csv.DictReader(f):
                    if row['seq']=='COMBINED':
                        continue
                    video,expr=row['seq'].split('+',1)
                    assert video==v
                    presence='present' if int(row['GT_Dets']) else 'empty'
                    coverage='asked' if expr in asked else 'never_asked'
                    for group in (presence,coverage,presence+'_'+coverage):
                        key='/'.join((pair,name,group))
                        d=report.setdefault(key,dict(episodes=0,rows=0,gt_rows=0,tp=0,fp=0,fn=0))
                        d['episodes']+=1
                        for k,field in [('rows','Dets'),('gt_rows','GT_Dets'),('tp','CLR_TP'),('fp','CLR_FP'),('fn','CLR_FN')]:
                            d[k]+=int(row[field])
        assert hashes['PAID_QUERY']==hashes['PAID_VIDEO']
    atomic_json(PUBLIC/'face_paid_prevalence_groups_20261201.json',dict(results=report,seal_sha=file_sha(master),
        grouping='query ever asked in this video; post-hoc only',never_asked_query_equals_video_bytewise=True))


if __name__=='__main__':
    main()
