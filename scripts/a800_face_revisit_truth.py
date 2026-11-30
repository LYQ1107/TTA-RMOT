"""Post-seal check of whether a paid second look distinguishes a real target from a distractor."""
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt,overlaps,matched_pairs
from scripts.a800_face_pair_revisit_pilot import ROOT,PUBLIC,PAIRS,read,file_sha,atomic_json
from flex_uda.a100.mechanism import metadata


def main():
    master=ROOT/'all_sealed_before_GT.json'
    results={}
    for unit,sha in read(master)['units'].items():
        path=Path(unit)
        assert file_sha(path)==sha
        receipt=read(path)
        checks=path.parent/'confirmations.json'
        assert file_sha(checks)==receipt['checks_sha']
        pair=receipt['tasks'][0]['pair']
        video=path.parent.name
        target=PAIRS[pair][1]
        md=metadata(target)
        obs=np.array(md['videos'][video]['observations'])
        official=np.array([l.split(',')[:6] for l in md['videos'][video]['lines']],float)
        eps=[e['expression_id'] for e in md['episodes'] if e['video_id']==video]
        truth={}
        counts=Counter()
        squared=Counter()
        for r in read(checks):
            q=r['q']
            if q not in truth:
                truth[q]=load_eval_gt(gt_root(target),video,eps[q])
            idx=np.flatnonzero(obs[:,0]==r['frame'])
            boxes=official[idx,2:].copy()
            boxes[:,2:]+=boxes[:,:2]
            gt=truth[q].get(int(official[idx[0],0]),[])
            selected=matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes))))
            ids=set(obs[idx[list(selected)],1])
            a,b=r['a'] in ids,r['b'] in ids
            counts['rechecked']+=1
            if a==b:
                counts['both_positive' if a else 'both_negative']+=1
                continue
            counts['different']+=1
            for m in ('teacher','source','corrected'):
                squared[m]+=(r[m]-int(a))**2
                counts[m+'_correct']+=int((r[m]>.5)==a and r[m]!=.5)
                counts[m+'_ties']+=int(r[m]==.5)
        results[pair]=dict(counts=counts,mixed_pair_Brier={m:z/counts['different'] for m,z in squared.items()})
    atomic_json(PUBLIC/'face_pair_revisit_truth_20261201.json',dict(results=results,seal_sha=file_sha(master),offline_GT_only=True))


if __name__=='__main__':
    main()
