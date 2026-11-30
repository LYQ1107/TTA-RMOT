"""Test whether new paid observations distinguish helpful from harmful source-to-kernel switches."""
import argparse
import json
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import numpy as np
from scripts.a800_face_balanced_gaze import OUT,PUBLIC,PAIRS,read,file_sha,atomic_json,master_path,generation_guard,subset_metadata

DEST=OUT.parent/'face_transfer_validation_20261201'


def gen_one(item):
    guard=generation_guard()
    path,sha=item
    path=Path(path)
    assert file_sha(path/'sealed.json')==sha
    u=read(path/'sealed.json')
    assert file_sha(path/'choices.jsonl')==u['sha256']['choices']
    counts=np.ones((2,2))
    evidence=[]
    with (path/'choices.jsonl').open() as f:
        stream=(json.loads(line) for line in f)
        for frame,items in groupby(stream,key=lambda x:x['frame']):
            updates=[]
            for row in items:
                if not (row['fresh'] and row['full_support']): continue
                src=int(row['source']>.5)
                new=int(row['forecast'][0]>.5)
                if src==new: continue
                trust=counts[new,1]/counts[new].sum()
                y=row['teacher']
                evidence.append(dict(frame=frame,q=row['q'],track=row['track'],source=src,kernel=new,
                    trust=float(trust),use=bool(trust>.5),earlier=int(counts[new].sum()-2),
                    teacher=y,weight=row['weight']))
                updates.append((new,y if new else 1-y))
            for sign,agreement in updates:
                counts[sign]+=[1-agreement,agreement]
    assert not guard
    dest=DEST/path.parent.name/path.name/'decisions.json'
    dest.parent.mkdir(exist_ok=True,parents=True)
    atomic_json(dest,dict(rows=evidence,source=sha,GT_open_attempts=0))
    return str(dest),file_sha(dest)


def gen():
    master=master_path('full')
    files=[(p,sha) for p,sha in read(master)['units'].items() if Path(p).parents[1].name=='FOCUS']
    with ProcessPoolExecutor(6) as pool:
        receipts=dict(pool.map(gen_one,files))
    assert len(receipts)==148
    atomic_json(DEST/'all_sealed.json',dict(files=receipts,master_sha=file_sha(master),GT_open_attempts=0))


def match_one(item):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    fname,sha=item
    path=Path(fname)
    assert file_sha(path)==sha
    p,v=path.parents[1].name,path.parent.name
    target=PAIRS[p][1]
    md=subset_metadata(target,v)
    lines=md['videos'][v]['lines']
    ids=np.array(md['videos'][v]['observations'])
    boxes=np.array([line.split(',')[2:6] for line in lines],float)
    boxes[:,2:]+=boxes[:,:2]
    frames=np.array([int(float(line.split(',')[0])) for line in lines])
    labels={};cache={};result=defaultdict(Counter)
    for r in read(path)['rows']:
        q,t=r['q'],r['frame']
        if q not in labels: labels[q]=load_eval_gt(gt_root(target),v,md['episodes'][q]['expression_id'])
        if (q,t) not in cache:
            idx=np.flatnonzero(ids[:,0]==t)
            gt=labels[q].get(frames[idx[0]],[])
            matches=matched_pairs(overlaps(boxes[idx],[b for _,b in gt]),list(range(len(idx))))
            cache[q,t]=set(ids[idx[list(matches)],1])
        y=int(r['track'] in cache[q,t])
        correct=int(r['kernel']==y)
        gated=int((r['kernel'] if r['use'] else r['source'])==y)
        ty=int(r['teacher']>=.5)
        for tag in ('all','add' if r['kernel'] else 'remove'):
            result[tag].update(n=1,previous_support=int(r['earlier']>0),accepted=int(r['use']),
                kernel_correct=correct,source_correct=1-correct,gated_correct=gated,
                teacher_would_validate=int(ty==r['kernel']),teacher_aligned_with_GT=int(ty==y),
                gated_minus_kernel=gated-correct,gated_minus_source=gated-(1-correct))
    return p,v,result


def evaluate():
    master=DEST/'all_sealed.json';totals=defaultdict(lambda:defaultdict(Counter))
    vids={}
    with ProcessPoolExecutor(6) as pool:
        for p,v,rows in pool.map(match_one,read(master)['files'].items()):
            vids[p+'/'+v]=dict(rows)
            for tag,c in rows.items(): totals[p][tag].update(c)
    atomic_json(PUBLIC/'face_transfer_validation_20261201.json',dict(totals=totals,videos=vids,
        upstream_sha=file_sha(master),note='First visits only on the fixed paid FOCUS distribution. Source versus pre-answer fused kernel switches only. Descriptive GT matches, no deployment HOTA.'))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('phase',choices=['gen','evaluate'])
    globals()[a.parse_args().phase]()

