"""Isolate static-scene epipolar violations before measuring their referring value."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_conditional_transfer import (PAIRS, V6, PUBLIC, all_units, cases, read, file_sha,
    atomic_json, generation_guard, subset_metadata, seal_mask, verify_predictions)
from scripts.a800_face_identity_witness import source

ROOT=V6.parent/'face_epipolar_20261201'


def stationary_vehicle(text):
    toks=set(re.findall(r'[a-z]+',text.lower()))
    return bool(toks & {'car','cars','vehicle','vehicles','automobile','automobiles','autos'}) and bool(
        toks & {'parked','stationary','stopped','motionless'}) and not bool(toks & {'not','no','never','moving'})


def sampson(p,q,F):
    x=np.column_stack((p,np.ones(len(p))))
    y=np.column_stack((q,np.ones(len(q))))
    fx=x@F.T
    fy=y@F
    denominator=np.square(fx[:,:2]).sum(1)+np.square(fy[:,:2]).sum(1)
    return abs((y*fx).sum(1))/np.sqrt(denominator.clip(1e-15))


def hits(points,boxes,trim=0.):
    xy=boxes[:,:2]
    wh=boxes[:,2:]
    return ((points[:,None]>=xy+trim*wh)&(points[:,None]<xy+(1-trim)*wh)).all(-1)


def extract(image,box=None):
    H,W=image.shape
    if box is None:
        origin=np.zeros(2,int)
        crop=image
        n=1400
    else:
        x,y,w,h=box
        origin=np.maximum(0,np.floor([x+.1*w,y+.1*h]).astype(int))
        stop=np.minimum([W,H],np.ceil([x+.9*w,y+.9*h]).astype(int))
        if (stop-origin<5).any():
            return np.empty((0,2),'float32')
        crop=image[origin[1]:stop[1],origin[0]:stop[0]]
        n=28
    pts=cv2.goodFeaturesToTrack(crop,n,.01,4)
    if pts is None:
        return np.empty((0,2),'float32')
    return (pts.reshape(-1,2)+origin).astype('float32')


def flow(prev,cur,points):
    if not len(points):
        return points.copy(),np.empty(0,bool)
    p=points.reshape(-1,1,2)
    settings=dict(winSize=(21,21),maxLevel=3)
    b,ok,_=cv2.calcOpticalFlowPyrLK(prev,cur,p,None,**settings)
    a,back,_=cv2.calcOpticalFlowPyrLK(cur,prev,b,None,**settings)
    return b[:,0], ok[:,0].astype(bool)&back[:,0].astype(bool)&(np.linalg.norm(a[:,0]-points,axis=1)<=1.5)


def measure(prev,cur,ids0,b0,ids1,b1):
    out={}
    points=extract(prev)
    points=points[~hits(points,b0).any(1)]
    matched,good=flow(prev,cur,points)
    good &= ~hits(matched,b1).any(1)
    points,matched=points[good],matched[good]
    hold=np.arange(len(points))%4==0
    if hold.sum()<12 or (~hold).sum()<24:
        return out,'few_background'
    cv2.setRNGSeed(0)
    F,inliers=cv2.findFundamentalMat(points[~hold],matched[~hold],cv2.FM_RANSAC,1.,.99)
    if F is None or F.shape!=(3,3) or inliers.mean()<.5:
        return out,'background_fit'
    errors=sampson(points[hold],matched[hold],F)
    median=np.median(errors)
    threshold=max(1.5,median+3*1.4826*np.median(abs(errors-median)))
    fg=[]
    labels=[]
    shared=set(ids0)&set(ids1)
    for tr,box in zip(ids0,b0):
        if tr in shared:
            p=extract(prev,box)
            fg.extend(p)
            labels.extend([tr]*len(p))
    if not fg:
        return out,'no_texture'
    fg=np.asarray(fg)
    end,ok=flow(prev,cur,fg)
    ok &= (hits(fg,b0).sum(1)==1)&(hits(end,b1).sum(1)==1)
    ok &= hits(end,b1,trim=.1)[np.arange(len(end)),np.array([ids1.index(t) for t in labels])]
    labels=np.asarray(labels)[ok]
    residual=sampson(fg[ok],end[ok],F)
    assert np.isfinite(residual).all()
    for track in set(labels):
        err=residual[labels==track]
        if len(err)>=5:
            score=float(np.median(err))
            out[int(track)]=[len(err),score,float(threshold),bool(score>threshold)]
    return out,'ok'


def contract():
    F=np.array([[0,0,0],[0,0,1],[0,-1,0.]])
    p=np.array([[20,25],[50,55],[30,42.]])
    np.testing.assert_allclose(sampson(p,p+[10,0],F),0.)
    np.testing.assert_allclose(sampson(p,p+[10,5],F),5/np.sqrt(2))
    assert stationary_vehicle('the parked cars') and not stationary_vehicle('a car not parked')
    assert not stationary_vehicle('a motionless person') and not stationary_vehicle('moving vehicle')
    print('PASS rigid epipolar geometry and scope')


def units():
    return [c for c in cases() if c['pair'] in ('C2','C5')]


def generate(video):
    guard=generation_guard()
    cv2.setNumThreads(1)
    base=ROOT/video
    base.mkdir(parents=True,exist_ok=True)
    receipt=base/'sealed.json'
    if receipt.exists():
        for t in read(receipt)['tasks']: verify_predictions(Path(t['folder']))
        return
    md=subset_metadata('KITTI-V2',video)
    bank=md['videos'][video]
    rows=np.asarray(bank['observations'])
    boxes=np.asarray([s.split(',')[2:6] for s in bank['lines']],float)
    frames=defaultdict(list)
    for j,(t,k) in enumerate(rows): frames[int(t)].append(j)
    hist={}
    violations=np.zeros(len(rows),bool)
    observed=np.zeros(len(rows),bool)
    reasons=Counter()
    all_measure=[]
    tic=time.perf_counter()
    for t,idx in sorted(frames.items()):
        img=cv2.imread(str(Path(bank['image_root'])/f'{t:06d}.png'),cv2.IMREAD_GRAYSCALE)
        assert img is not None
        hist[t]=img
        if t-3 in hist:
            past=frames[t-3]
            scores,status=measure(hist[t-3],img,rows[past,1].tolist(),boxes[past],rows[idx,1].tolist(),boxes[idx])
            reasons[status]+=1
            for j in idx:
                tr=int(rows[j,1])
                if tr in scores:
                    observed[j]=True
                    violations[j]=scores[tr][-1]
                    all_measure.append([t,tr,*scores[tr]])
        for old in tuple(hist):
            if old<=t-3: del hist[old]
    wall=time.perf_counter()-tic
    signals=base/'geometry.json'
    atomic_json(signals,dict(rows=all_measure,frames=len(frames),frame_status=reasons,seconds=wall))
    selected=np.array([stationary_vehicle(ep['query_text']) for ep in md['episodes']])
    tasks=[]
    refs={}
    for c in units():
        if c['evaluated_video']!=video: continue
        p=c['pair']
        previous=source(c)/'sealed.json'
        ref=next(t for t in read(previous)['tasks'] if t['method']=='VERIFIED')
        old=mask_from_seal(Path(ref['folder']),md)
        keep=old & ~(selected[:,None]&violations)
        path=base/p
        path.mkdir(exist_ok=True)
        seal_mask(path,md,keep.ravel(),target='KITTI-V2',model=PAIRS[p][0],method='EPIPOLAR_VETO',GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=video,method='EPIPOLAR_VETO',folder=str(path)))
        refs[p]=dict(task=ref,source_sha=file_sha(Path(ref['folder'])/'predictions_seal.json'),
                     removed=int(old.sum()-keep.sum()),answers=str(previous.parent/'answers.jsonl'),
                     answers_sha=read(previous)['answers_sha'])
    assert not guard
    atomic_json(receipt,dict(tasks=tasks,sources=refs,geometry_sha=file_sha(signals),eligible_queries=int(selected.sum()),
        measured=int(observed.sum()),violations=int(violations.sum()),total=len(rows),GT_open_attempts=0))
    print(video,'sealed',len(all_measure),round(wall,2),flush=True)


def posthoc(video):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    from scripts.a800_face_stream25_report import official
    src=ROOT/video
    u=read(src/'sealed.json')
    assert file_sha(src/'geometry.json')==u['geometry_sha']
    data=read(src/'geometry.json')
    signal={(int(t),int(k)):flag for t,k,_,_,_,flag in data['rows']}
    md=subset_metadata('KITTI-V2',video)
    bank=md['videos'][video]
    obs=np.asarray(bank['observations'])
    lines=bank['lines']
    boxes=np.asarray([s.split(',')[2:6] for s in lines],float)
    boxes[:,2:]+=boxes[:,:2]
    groups=defaultdict(list)
    for j,(t,k) in enumerate(obs): groups[int(t)].append(j)
    frame_match={}
    for q,ep in enumerate(md['episodes']):
        if not stationary_vehicle(ep['query_text']):continue
        labels=load_eval_gt(gt_root('KITTI-V2'),video,ep['expression_id'])
        for t,idx in groups.items():
            mot_frame=int(float(lines[idx[0]].split(',')[0]))
            g=labels.get(mot_frame,[])
            matches=matched_pairs(overlaps(boxes[idx],[b for _,b in g]),list(range(len(idx))))
            frame_match[q,t]=set(obs[np.array([idx[j] for j in matches],int),1])
    vals={}
    qindex={ep['expression_id']:j for j,ep in enumerate(md['episodes'])}
    for task in u['tasks']:
        p=task['pair']
        ref=u['sources'][p]
        assert file_sha(Path(ref['answers']))==ref['answers_sha']
        old=mask_from_seal(Path(ref['task']['folder']),md)
        new=mask_from_seal(Path(task['folder']),md)
        counts=Counter()
        for q,j in zip(*np.nonzero(old & ~new)):
            t,k=map(int,obs[j])
            counts['removed_matched' if k in frame_match[q,t] else 'removed_unmatched']+=1
        for row in Path(ref['answers']).read_text().splitlines():
            a=json.loads(row)
            q,t,k=qindex[a['query_id']],a['frame_id'],a['track_id']
            if (q,t) not in frame_match:continue
            flag=signal.get((t,k))
            tag='unmeasured' if flag is None else 'violation' if flag else 'within'
            counts['paid_'+tag]+=1
            if a['probability']>=.5:
                counts['paid_yes_'+tag]+=1
                if k in frame_match[q,t]:
                    counts['paid_yes_GTmatch_'+tag]+=1
        assert counts['removed_matched']+counts['removed_unmatched']==ref['removed']
        vals[p]=dict(counts=counts,official={name:official([tar]).tolist() for name,tar in
                    [('BASE',ref['task']),('VETO',task)]})
    return dict(video=video,results=vals,seconds=data['seconds'],**{k:u[k] for k in
                ('measured','violations','total','eligible_queries','geometry_sha','GT_open_attempts')})


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import hota
    master=ROOT/'all_sealed_before_GT.json'
    data=read(master)
    for path,sha in data['seals'].items(): assert file_sha(Path(path))==sha
    evaluate_many(data['tasks'],max_workers=8)
    with ProcessPoolExecutor(4) as pool:
        videos=list(pool.map(posthoc,sorted({c['evaluated_video'] for c in units()})))
    results={}
    for p in ('C2','C5'):
        totals=Counter()
        for v in videos: totals.update(v['results'][p]['counts'])
        points={m:float(hota(np.sum([v['results'][p]['official'][m] for v in videos],axis=0))) for m in ('BASE','VETO')}
        results[p]=dict(counts=totals,HOTA=points)
    atomic_json(PUBLIC/'face_epipolar_20261201.json',dict(videos=videos,results=results,seal_sha=file_sha(master),
                new_teacher_calls=0,validation_videos=4))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['contract','generate','evaluate'])
    args=p.parse_args()
    if args.phase=='contract':contract()
    elif args.phase=='generate':
        videos=sorted({c['evaluated_video'] for c in units()})
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(generate,videos))
        seals=[ROOT/v/'sealed.json' for v in videos]
        tasks=[t for u in seals for t in read(u)['tasks']]
        assert len(tasks)==8
        for t in tasks:verify_predictions(Path(t['folder']))
        atomic_json(ROOT/'all_sealed_before_GT.json',dict(tasks=tasks,seals={str(u):file_sha(u) for u in seals},GT_open_attempts=0))
    else:evaluate()

