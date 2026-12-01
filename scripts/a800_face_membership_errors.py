"""Offline rematching of changed prediction lists after the full prediction seal."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.a800_face_membership_value import OUT,cases,read,file_sha,atomic_json,mask_from_seal,subset_metadata
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt, overlaps, matched_pairs
from scripts.a800_face_conditional_transfer import PUBLIC

EDGES=(('ORIGINAL/VISUAL','VALUE/RSI'),('ORIGINAL/VISUAL','VALUE/VISUAL'),('VALUE/VISUAL','VALUE/POSTERIOR'),
       ('VALUE/POSTERIOR','VALUE/RSI'),('ORIGINAL/RSI','VALUE/RSI'))


def one(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    md=subset_metadata(t,v);bank=md['videos'][v]
    masks={}
    for a,b in EDGES:
        for key in (a,b):
            if key not in masks:
                policy,method=key.split('/')
                masks[key]=mask_from_seal(OUT/policy/p/v/method,md)
    n=masks[EDGES[0][0]].shape
    xy=np.array([l.split(',')[2:6] for l in bank['lines']],float);xy[:,2:]+=xy[:,:2]
    times=np.array([int(float(l.split(',')[0])) for l in bank['lines']])
    blocks={f:np.flatnonzero(times==f) for f in np.unique(times)}
    acc=defaultdict(Counter)
    for q,e in enumerate(md['episodes']):
        union=np.logical_or.reduce([masks[a][q]!=masks[b][q] for a,b in EDGES])
        if not union.any():continue
        gt=load_eval_gt(gt_root(t),v,e['expression_id'])
        for f in np.unique(times[union]):
            ix=blocks[f];truth=gt.get(int(f),[])
            iou=overlaps(xy[ix],[box for _,box in truth])
            cache={}
            for a,b in EDGES:
                first=masks[a][q,ix];second=masks[b][q,ix]
                if np.array_equal(first,second):continue
                def match(mask):
                    bits=mask.tobytes()
                    if bits not in cache:
                        select=np.flatnonzero(mask).tolist();assign=matched_pairs(iou,select)
                        cache[bits]=(set(select),set(assign),set(assign.values()))
                    return cache[bits]
                set_a,correct_a,gt_a=match(first);set_b,correct_b,gt_b=match(second)
                unchanged=set_a&set_b;added=set_b-set_a;removed=set_a-set_b
                old_fp=set_a-correct_a;new_fp=set_b-correct_b
                cnt=acc[a+' -> '+b]
                cnt.update(changed_lists=1,added=len(added),removed=len(removed),recovered_gt=len(gt_b-gt_a),
                    lost_gt=len(gt_a-gt_b),added_fp=len(added&new_fp),removed_fp=len(removed&old_fp),
                    reallocated_new_fp=len(unchanged&(new_fp-old_fp)),reallocated_removed_fp=len(unchanged&(old_fp-new_fp)),
                    new_fp_net=len(new_fp)-len(old_fp),empty_frame_add=int(not truth)*len(added),
                    empty_frame_remove=int(not truth)*len(removed))
    for a,b in EDGES:
        w=acc[a+' -> '+b]
        assert w['new_fp_net']==w['added_fp']-w['removed_fp']+w['reallocated_new_fp']-w['reallocated_removed_fp']
        assert w['added']-w['removed']==w['recovered_gt']-w['lost_gt']+w['new_fp_net']
    return p,v,dict(acc)


def main():
    seal=read(OUT/'before_GT.json')
    assert not seal['GT_open_attempts'] and all(file_sha(Path(f)/'sealed.json')==h for f,h in seal['units'].items())
    totals=defaultdict(lambda:defaultdict(Counter));per={}
    with ProcessPoolExecutor(10) as pool:
        for p,v,z in pool.map(one,cases()):
            per[p+'/'+v]=z
            for k,row in z.items():totals[p][k].update(row)
    atomic_json(PUBLIC/'face_membership_errors_20261201.json',dict(total=totals,per_video=per,source=file_sha(OUT/'before_GT.json')))


if __name__=='__main__':main()

