"""Only rank possible paid questions. Never use a counterfactual reply as a label."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import expit,softmax
from flex_uda.a100.mechanism import PAIRS, generation_guard, metadata, margin_bank
from scripts.a800_face_balanced_gaze import LAST,OUT as PAIRED,PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_gaze_replay import journal

OUT=PAIRED.parent/'face_query_priority_shadow_20261201'
RULES=('ROUND_ROBIN','INDEPENDENT','COMPETITIVE','EQUAL_MIX','VERIFIED_MIX')


def nominate(prob,counts,slots,order=None):
    cells=[]
    remaining=prob.copy()
    mass=prob.sum(1)
    for _ in range(slots):
        if order is not None:
            q=order[counts.sum()%len(counts)]
        else:
            q=np.argmax(np.where(np.isfinite(remaining).any(1),mass/(1+counts),-np.inf))
        k=np.argmax(remaining[q])
        assert np.isfinite(remaining[q,k])
        cells.append((int(q),int(k)))
        counts[q]+=1
        remaining[q,k]=-np.inf
    return cells


def gen_one(item):
    guard=generation_guard()
    path,digest=item
    path=Path(path)
    assert file_sha(path/'sealed.json')==digest
    header=read(path/'sealed.json')
    assert file_sha(path/'answers.jsonl')==header['answers_sha']
    pair,video=header['tasks'][0]['pair'],path.name
    dest=OUT/pair/video
    dest.mkdir(exist_ok=True,parents=True)
    model,target=PAIRS[pair]
    meta=metadata(target)
    bank=meta['videos'][video]
    obs=np.asarray(bank['observations'])
    entries=[e for e in meta['episodes'] if e['video_id']==video]
    lookup={e['expression_id']:i for i,e in enumerate(entries)}
    starts=np.array([e['start'] for e in entries])
    nq=len(entries)
    source=margin_bank(target,model)
    answers=journal(path)
    at=defaultdict(list)
    for a in answers: at[a['frame_id']].append(a)
    assert [a['frame_id'] for a in answers]==sorted(a['frame_id'] for a in answers)
    counts={k:np.zeros(nq,dtype=int) for k in RULES}
    seed=int.from_bytes(hashlib.sha256(('balanced-gaze/0/'+video).encode()).digest()[:4],'little')
    order=np.random.RandomState(seed).permutation(nq)
    seen=set()
    losses=np.zeros(2)
    proposed=[]
    for frame,paid in sorted(at.items()):
        idx=np.flatnonzero(obs[:,0]==frame)
        tracks=obs[idx,1]
        logits=source[starts[:,None]+idx].astype(float)
        independent=expit(logits)
        competitive=softmax(logits,axis=0)
        trust=softmax(-losses)
        blend=trust[0]*independent+trust[1]*competitive
        real=[(lookup[a['query_id']],int(np.flatnonzero(tracks==a['track_id'])[0])) for a in paid]
        decisions=dict(ACTUAL=real)
        for rule,probability in zip(RULES,(independent,independent,competitive,.5*(independent+competitive),blend),strict=True):
            decisions[rule]=nominate(probability,counts[rule],len(paid),order if rule=='ROUND_ROBIN' else None)
        for slot in range(len(paid)):
            proposed.append(dict(frame=int(frame),trust_independent=float(trust[0]),choices={
                name:[q,int(tracks[k])] for name,cells in decisions.items() for q,k in [cells[slot]]}))
        for (q,k),a in zip(real,paid,strict=True):
            key=q,int(tracks[k])
            if key not in seen:
                losses+=(np.array([independent[q,k],competitive[q,k]])-a['probability'])**2
                seen.add(key)
    assert len(proposed)==len(answers) and not guard
    atomic_json(dest/'proposals.json',dict(rows=proposed,queries=nq,pair=pair,video=video,
        source_seal_sha=digest,answers_sha=header['answers_sha'],GT_open_attempts=0))
    return str(dest),file_sha(dest/'proposals.json')


def gen():
    original=LAST/'full'/'all_sealed_before_GT.json'
    with ProcessPoolExecutor(6) as pool:
        units=dict(pool.map(gen_one,read(original)['units'].items(),chunksize=2))
    assert len(units)==148
    atomic_json(OUT/'all_sealed_before_GT.json',dict(units=units,original_sha=file_sha(original),GT_open_attempts=0))


def eval_one(item):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    path,digest=item
    path=Path(path)/'proposals.json'
    assert file_sha(path)==digest
    u=read(path)
    pair,video=u['pair'],u['video']
    target=PAIRS[pair][1]
    meta=metadata(target)
    expr=[e['expression_id'] for e in meta['episodes'] if e['video_id']==video]
    bank=meta['videos'][video]
    obs=np.asarray(bank['observations'])
    frames=np.array([int(float(x.split(',')[0])) for x in bank['lines']])
    boxes=np.array([x.split(',')[2:6] for x in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    labels={}
    cache={}
    query=defaultdict(set)
    targets=defaultdict(set)
    out=defaultdict(Counter)
    for row in u['rows']:
        frame=row['frame']
        for name,(q,track) in row['choices'].items():
            if q not in labels:
                labels[q]=load_eval_gt(gt_root(target),video,expr[q])
            if (q,frame) not in cache:
                ix=np.flatnonzero(obs[:,0]==frame)
                assert np.all(frames[ix]==frames[ix[0]])
                g=labels[q].get(frames[ix[0]],[])
                hits=matched_pairs(overlaps(boxes[ix],[b for _,b in g]),list(range(len(ix))))
                cache[q,frame]=bool(g),{int(obs[ix[i],1]):int(g[j][0]) for i,j in hits.items()}
            frame_nonempty,matched=cache[q,frame]
            query[name].add(q)
            if track in matched: targets[name].add((q,frame,matched[track]))
            out[name].update(calls=1,episode_present=int(bool(labels[q])),frame_present=int(frame_nonempty),
                matched_person=int(track in matched),sum_trust_independent=row['trust_independent'])
    for name,c in out.items():
        c.update(asked_distinct_expressions=len(query[name]),distinct_frame_query_targets=len(targets[name]))
    return pair,video,out


def evaluate():
    master=OUT/'all_sealed_before_GT.json'
    totals=defaultdict(lambda:defaultdict(Counter))
    videos={}
    with ProcessPoolExecutor(8) as pool:
        for p,v,rows in pool.map(eval_one,read(master)['units'].items(),chunksize=2):
            videos[p+'/'+v]=rows
            for name,r in rows.items(): totals[p][name].update(r)
    comparisons={}
    for pair in sorted(totals):
        records=[row for k,row in sorted(videos.items()) if k.split('/')[0]==pair]
        sample=np.random.RandomState(0).randint(len(records),size=(2000,len(records)))
        def rates(arm,field,draw):
            n=np.array([x[arm]['calls'] for x in records])
            good=np.array([x[arm][field] for x in records])
            return 100*good[draw].sum(-1)/n[draw].sum(-1)
        out={}
        for alternative in ('ROUND_ROBIN','INDEPENDENT','COMPETITIVE','EQUAL_MIX','ACTUAL'):
            for field in ('frame_present','matched_person'):
                delta=rates('VERIFIED_MIX',field,np.arange(len(records)))-rates(alternative,field,np.arange(len(records)))
                stat={'percentage_points':float(delta)}
                if pair not in ('C2','C5'):
                    diff=rates('VERIFIED_MIX',field,sample)-rates(alternative,field,sample)
                    stat['CI95']=np.quantile(diff,[.025,.975]).tolist()
                out[alternative+'/'+field]=stat
        comparisons[pair]=out
    atomic_json(PUBLIC/'face_query_priority_shadow_20261201.json',dict(
        totals=totals,videos=videos,paired_video_bootstrap=comparisons,seal_sha=file_sha(master),offline_evaluation_uses_GT=True,
        training=False,extra_teacher_calls=0,mode='Fixed historical feedback; simulated choice quality only'))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('phase',choices=['gen','evaluate'])
    globals()[a.parse_args().phase]()

