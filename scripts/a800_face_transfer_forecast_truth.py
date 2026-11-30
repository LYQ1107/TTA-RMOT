"""Independent, post-seal audit of prospective cross-query forecasts against official GT."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
from scripts.a800_face_conditional_transfer import OUT,PUBLIC,PAIRS,metadata,read,file_sha,atomic_json


def one(args):
    folder,expected=args
    p=Path(folder)
    assert file_sha(p/'sealed.json')==expected
    u=read(p/'sealed.json')
    pair,v=u['tasks'][0]['pair'],p.name
    target=PAIRS[pair][1]
    meta=metadata(target)
    bank=meta['videos'][v]
    expressions=[e['expression_id'] for e in meta['episodes'] if e['video_id']==v]
    obs=np.asarray(bank['observations'])
    official_frames=np.array([int(float(l.split(',')[0])) for l in bank['lines']])
    boxes=np.array([r.split(',')[2:6] for r in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    by_frame={t:np.flatnonzero(obs[:,0]==t) for t in np.unique(obs[:,0])}
    truths={}
    matches={}
    result=defaultdict(list)
    assert u['forecasts_sha']==file_sha(p/'forecasts.jsonl')
    with (p/'forecasts.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            if not row['first_pair'] or not row['supported']:
                continue
            q,t=row['q'],row['frame']
            if q not in truths:
                truths[q]=load_eval_gt(gt_root(target),v,expressions[q])
            if (q,t) not in matches:
                idx=by_frame[t]
                assert np.all(official_frames[idx]==official_frames[idx[0]])
                labels=truths[q].get(official_frames[idx[0]],[])
                matched=matched_pairs(overlaps(boxes[idx],[b for _,b in labels]),list(range(len(idx))))
                matches[q,t]=set(obs[idx[list(matched)],1])
            label=int(row['track'] in matches[q,t])
            for name in ['self','relation','mixed','teacher']:
                for subset in ['first_pair']+(['first_query'] if row['first_query'] else []):
                    result[subset+'/'+name].append((row[name]-label)**2)
    return pair,{k:[sum(x),len(x)] for k,x in result.items()}


def main(mode):
    master=OUT/mode/'all_sealed_before_GT.json'
    by_pair=defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
    with ProcessPoolExecutor(6) as pool:
        for pair,data in pool.map(one,read(master)['units'].items()):
            for k,values in data.items():
                by_pair[pair][k]+=values
    out={p:{k:dict(brier=float(a/n),count=int(n)) for k,(a,n) in d.items()} for p,d in by_pair.items()}
    atomic_json(PUBLIC/f'face_conditional_transfer_{mode}_forecast_GT_20261201.json',dict(
        results=out,mode=mode,predictions_seal_sha=file_sha(master),offline_uses_GT=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['replay','pilot'])
    main(p.parse_args().mode)
