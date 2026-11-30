"""Post-seal attribution of missed recoverable observations to the timing of paid visual evidence."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_conditional_transfer import (OUT,PAIRS,PUBLIC,KD,atomic_json,cases,file_sha,read,subset_metadata)
from scripts.a800_face_identity_witness import source

STAGES=['unasked_expression','asked_no_matched_positive','matched_positive_without_yes','yes_on_other_id','yes_on_this_id']


def unit(items):
    c0=items[0]
    v,target=c0['evaluated_video'],c0['target']
    md=subset_metadata(target,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    frames=obs[:,0]
    tracks=obs[:,1]
    order=list(dict.fromkeys(tracks))
    cols={t:i for i,t in enumerate(order)}
    cid=np.array([cols[t] for t in tracks])
    addr={tuple(r):i for i,r in enumerate(obs)}
    boxes=np.array([row.split(',')[2:6] for row in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    by_eval=defaultdict(list)
    for i,line in enumerate(bank['lines']):
        by_eval[int(float(line.split(',')[0]))].append(i)
    qi={ep['expression_id']:i for i,ep in enumerate(md['episodes'])}
    truth=np.zeros((len(qi),len(obs)),bool)
    for expr,q in qi.items():
        gt=load_eval_gt(gt_root(target),v,expr)
        for tf,targets in gt.items():
            ix=by_eval.get(tf)
            if not ix or not targets:continue
            m=matched_pairs(overlaps(boxes[ix],[b for _,b in targets]),list(range(len(ix))))
            truth[q,[ix[i] for i in m]]=True
    result={}
    for c in items:
        p=c['pair']
        src=source(c)
        seal=read(src/'sealed.json')
        assert seal['answers_sha']==file_sha(src/'answers.jsonl') and seal['GT_open_attempts']==0
        prev=next(t for t in seal['tasks'] if t['method']=='VERIFIED')
        pool=next(t for t in read(KD/'units'/p/v/'sealed.json')['tasks'] if t['method']=='FIXED4800_POOLED_FACE_MATCH25')
        base=mask_from_seal(Path(prev['folder']),md)
        control=mask_from_seal(Path(pool['folder']),md)
        qs=len(qi)
        end=int(frames.max())+1
        asked=np.full(qs,end)
        positive=asked.copy()
        yes=asked.copy()
        identity=np.full((qs,len(order)),end)
        stats=Counter()
        for line in (src/'answers.jsonl').read_text().splitlines():
            a=json.loads(line)
            t,tr,q=a['frame_id'],a['track_id'],qi[a['query_id']]
            assert max(a['causal_frames'])<=t
            hit=truth[q,addr[t,tr]]
            stats['questions']+=1
            asked[q]=min(asked[q],t)
            if hit:
                stats['asked_true']+=1
                positive[q]=min(positive[q],t)
                if a['probability']>=.5:
                    stats['asked_true_yes']+=1
                    yes[q]=min(yes[q],t)
                    identity[q,cols[tr]]=min(identity[q,cols[tr]],t)
            elif a['probability']>=.5:
                stats['asked_false_yes']+=1
        stage=(frames>=asked[:,None]).astype(np.uint8)
        stage+=(frames>=positive[:,None])
        stage+=(frames>=yes[:,None])
        stage+=(frames>=identity[:,cid])
        groups={}
        for j,name in enumerate(STAGES):
            z=truth&(stage==j)
            groups[name]=dict(retrievable=int(z.sum()),base_selected=int((base&z).sum()),
                base_missed=int((~base&z).sum()),missed_selected_by_pooled=int((~base&control&z).sum()),
                base_only=int((base&~control&z).sum()))
        assert sum(z['retrievable'] for z in groups.values())==truth.sum()
        result[p]=dict(groups=groups,stats=stats,video=v,answers_sha=seal['answers_sha'])
    return result


if __name__=='__main__':
    all_sealed=OUT/'full'/'all_sealed_before_GT.json'
    original=read(all_sealed)
    assert all_sealed.is_file() and len(cases())==148
    groups=defaultdict(list)
    for c in cases():groups[c['target'],c['evaluated_video']].append(c)
    assert len(groups)==74 and all(len(g)==2 for g in groups.values())
    with ProcessPoolExecutor(10) as workers:
        units=list(workers.map(unit,groups.values()))
    sums={p:defaultdict(Counter) for p in PAIRS}
    details={}
    for entry in units:
        for p,v in entry.items():
            details[p+'/'+v['video']]=v
            for k,z in v['groups'].items():sums[p][k].update(z)
            sums[p]['questions'].update(v['stats'])
    atomic_json(PUBLIC/'face_paid_coverage_horizon_20261201.json',dict(target_GT='offline diagnosis only',
        master_sha=file_sha(all_sealed),stages=STAGES,units=details,sums=sums,unit_count=len(details),
        protocol='At or before current frame. Each GT-matched official MOT observation assigned once. Positive answer uses p_yes>=0.5. One-to-one IoU>=0.5 on all candidates, not official HOTA TP. Pooled is the previous same-budget all-video 4800-step reference.'))
    print(json.dumps(sums))

