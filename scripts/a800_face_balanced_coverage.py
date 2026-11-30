"""Locate the cost of switching to round-robin allocation, after all predictions are sealed."""
import argparse
from collections import Counter,defaultdict
import csv,json
from pathlib import Path
from scripts.a800_face_balanced_gaze import OUT,LAST,PUBLIC,PAIRS,VIDEO,cases,read,atomic_json,file_sha,master_path


def sequence_stats(path):
    detail=path/'results/pedestrian_detailed.csv'
    assert file_sha(detail)==read(path/'official_completion.json')['detailed_sha256']
    with detail.open() as f:
        return {r['seq']:tuple(int(float(r[k])) for k in ('GT_Dets','HOTA_TP___50','HOTA_FP___50','Dets'))
                for r in csv.DictReader(f) if r['seq']!='COMBINED'}


def asked(path):
    counts=defaultdict(Counter)
    for line in (path/'answers.jsonl').read_text().splitlines():
        r=json.loads(line)
        counts[r['query_id']].update(calls=1,yes=int(r['probability']>=.5))
    return counts


def main(scope):
    groups=defaultdict(lambda:defaultdict(Counter))
    from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
    catalog={(c["pair"],c["evaluated_video"]):c for c in cases()}
    master=master_path(scope)
    for name,sha in read(master)['units'].items():
        path=Path(name)
        if path.parents[1].name!='FOCUS':
            continue
        assert file_sha(path/'sealed.json')==sha
        p,v=path.parent.name,path.name
        prev=LAST/('pilot' if v==VIDEO[PAIRS[p][1]] else 'full')/p/v
        queries={e['query_id']:e for e in read(Path(catalog[p,v]['temporal_queries']))['queries']}
        stats=sequence_stats(path/'MIXED')
        old=sequence_stats(prev/'VERIFIED')
        assert set(stats)==set(old)
        paid,past=asked(path),asked(prev)
        for seq,(gt,tp,fp,rows) in stats.items():
            q=seq[len(v)+1:]
            assert seq.startswith(v+'+')
            g,t,f,n=old[seq]
            assert g==gt
            a,b=paid[q],past[q]
            diff=a['calls']-b['calls']
            change='more' if diff>0 else 'less' if diff<0 else 'equal'
            population='present' if gt else 'empty'
            result=dict(sequences=1,old_paid=past[q]['calls'],new_paid=paid[q]['calls'],
                old_yes=b['yes'],new_yes=a['yes'],GT=gt,previous_TP=t,previous_FP=f,TP=tp,FP=fp,
                delta_TP=tp-t,delta_FP=fp-f,delta_rows=rows-n)
            item=queries[q]
            route,attr=classify_semantic_cortical_route(item['query_text'],item['view'])
            strata=['route/'+route]
            if p in ('C2','C5'):
                entity={1:'vehicle',-1:'human',0:'unspecified'}[attr['ent']]
                strata.append('entity/'+entity)
                for flag in ('mot','hdir','side'):
                    if attr[flag]:
                        strata.append('cue/'+flag)
            for label in (population,change,population+'/'+change,*strata):
                groups[p][label].update(result)
    atomic_json(PUBLIC/f'face_balanced_{scope}_expression_cost_20261201.json',
        dict(results=groups,seal=file_sha(master),offline_GT=True,
             note='Conditional accounting by observed question counts. Both allocation and readout changed together.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scope',choices=['pilot','full'])
    main(p.parse_args().scope)

