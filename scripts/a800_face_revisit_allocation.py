"""Locate actual changes in teacher coverage and conditional errors after changing gaze."""
import csv
from collections import Counter,defaultdict
import json
from pathlib import Path

from scripts.a800_face_pair_revisit_pilot import ROOT,OUT,PUBLIC,PAIRS,VIDEO,atomic_json,file_sha,read


def record(path,method):
    d=read(path/'sealed.json')
    journal=path/'answers.jsonl'
    assert file_sha(journal)==d.get('answers_sha',d.get('journal_sha'))
    questions=[json.loads(line) for line in journal.read_text().splitlines()]
    spent=Counter(r['query_id'] for r in questions)
    task=next(t for t in d['tasks'] if t['method']==method)
    folder=Path(task['folder'])
    detail=folder/'results/pedestrian_detailed.csv'
    assert file_sha(detail)==read(folder/'official_completion.json')['detailed_sha256']
    eps=read(folder/'predictions_seal.json')['episodes']
    seqs={e['video']+'+'+e['expression']:e['expression'] for e in eps}
    with detail.open() as f:
        scores={seqs[r['seq']]:[int(float(r[n])) for n in ('HOTA_TP___50','HOTA_FP___50','HOTA_FN___50','Dets')] for r in csv.DictReader(f) if r['seq']!='COMBINED'}
    assert set(spent)<=set(scores) and set(scores)==set(seqs.values())
    return spent,scores,len({(r['query_id'],r['track_id']) for r in questions})


def main():
    master=ROOT/'all_sealed_before_GT.json'
    assert len(read(master)['units'])==6
    results={}
    for pair,(_,target) in PAIRS.items():
        v=VIDEO[target]
        old,ref,prev_pairs=record(OUT/'pilot'/pair/v,'VERIFIED')
        new,after,new_pairs=record(ROOT/pair/v,'REVISIT')
        assert ref.keys()==after.keys()
        by=defaultdict(Counter)
        for q in ref:
            name=('both_asked' if old[q] else 'newly_asked') if new[q] else ('now_unasked' if old[q] else 'neither')
            d=by[name]
            d['queries']+=1
            d['old_questions']+=old[q]
            d['new_questions']+=new[q]
            for k,x,y in zip(('TP50','FP50','FN50','Dets'),ref[q],after[q]):
                d['old_'+k]+=x
                d['new_'+k]+=y
        results[pair]=dict(old_paid_queries=len(old),new_paid_queries=len(new),old_unique_query_tracks=prev_pairs,
            new_unique_query_tracks=new_pairs,groups=by)
    atomic_json(PUBLIC/'face_pair_revisit_allocation_20261201.json',dict(results=results,seal_sha=file_sha(master),
        uses_sealed_posthoc_TrackEval=True))


if __name__=='__main__':
    main()
