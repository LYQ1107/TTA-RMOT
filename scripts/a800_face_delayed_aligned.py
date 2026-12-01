"""Causal strong-list-aligned local and cross-person innovation replay."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.special import expit
from scripts.a800_face_delayed_online import (OUT as PREVIOUS,mask_from_seal,seal_mask,verify_predictions,
    generation_guard,subset_metadata,cases,file_sha,read,atomic_json,PAIRS)
from scripts.a800_face_delayed_panel import metadata,margin_bank
from scripts.a800_face_chromatic import Reader,FPS

OUT=PREVIOUS.parent/'face_aligned_readout_20261201'
METHODS=('RAW_LOCAL','D_ALIGNED','R_ALIGNED','PEER_FLAT','PEER_FIXED','PEER_LEARNED')


def align(strong,native,updated):
    return np.where(updated!=native,updated,strong)


def one(c):
    g=generation_guard();start=perf_counter()
    p,v,t=c['pair'],c['evaluated_video'],c['target'];dest=OUT/p/v;src=PREVIOUS/'online'/'B0'/p/v
    if (dest/'sealed.json').exists():
        s=read(dest/'sealed.json')
        for task in s['tasks']:verify_predictions(task['folder'])
        return str(dest),file_sha(dest/'sealed.json'),s['tasks']
    old=read(src/'sealed.json');bank=margin_bank(t,PAIRS[p][0]);md=subset_metadata(t,v)
    eps=[e for e in metadata(t)['episodes'] if e['video_id']==v]
    qs={e['expression_id']:i for i,e in enumerate(eps)};ids=np.asarray(md['videos'][v]['observations']);reader=Reader(c)
    assert all(e['expression_id']==md['episodes'][i]['expression_id'] for i,e in enumerate(eps))
    assert np.array_equal(ids,reader.obs) and file_sha(src/'actions.json')==old['files']['actions.json']
    m=np.stack([bank[e['start']:e['stop']] for e in eps])
    base,direct,recursive=[mask_from_seal(src/k,md) for k in ('VISUAL','DIRECT','RECURSIVE')]
    masks={key:base.copy() for key in METHODS};paid=defaultdict(list)
    for a in read(src/'actions.json'):paid[a['frame_id']].append(a)
    last_id={};last_query={};num=0.;den=1.;counts=Counter();feedback=[]
    for frame,ix in sorted(reader.by.items()):
        tracks=ids[ix,1];where={tr:j for j,tr in enumerate(tracks)};raw=m[:,ix]>0
        hist=reader(frame,tracks)[:,:2,:9].astype(float);hist=np.sqrt(hist/np.maximum(1,hist.sum(-1,keepdims=True)))
        b=expit(m[:,ix].astype(float));u=paid.get(frame,[])
        for a in u:last_id[(qs[a['query_id']],a['track_id'])]=frame
        # Exactly the support of the historical two-second readouts, including the exclusion of a new same-ID purchase at t.
        for (q,tr),f in list(last_id.items()):
            if frame-f>2*FPS[t]:
                del last_id[q,tr];continue
            j=where.get(tr)
            if j is None or frame==f:continue
            pos=ix[j];counts['id_support']+=1;masks['RAW_LOCAL'][q,pos]=raw[q,j]
            for key,prev in (('D_ALIGNED',direct),('R_ALIGNED',recursive)):
                masks[key][q,pos]=align(base[q,pos],raw[q,j],prev[q,pos])
        gain=float(np.clip(num/den,0,1))
        queried={(qs[a['query_id']],a['track_id']):a for a in u}
        pre=[]
        for q,(f,donor,innov,feature) in last_query.items():
            assert f<frame
            js=np.flatnonzero(tracks!=donor)
            if not len(js):continue
            positions=np.asarray(ix)[js];strong=base[q,positions];native=raw[q,js]
            k=np.einsum('nrc,rc->n',hist[js],feature)/2
            movement=k*innov
            counts['peer_supported']+=len(js)
            if frame-f>2*FPS[t]:counts['older_than_two_seconds']+=len(js)
            for key,delta in [('PEER_FLAT',innov),('PEER_FIXED',movement),('PEER_LEARNED',gain*movement)]:
                out=align(strong,native,b[q,js]+delta>.5)
                masks[key][q,positions]=out
            for idx,j in enumerate(js):
                tr=int(tracks[j])
                if (q,tr) in queried:
                    pre.append((q,tr,float(movement[idx]),float(b[q,j]),float(queried[q,tr]['probability'])))
        # Apply the just-observed labels only after the common pre-batch forecasts.
        for q,tr,x,prior,y in pre:
            num+=x*(y-prior);den+=x*x
            feedback.append(dict(frame=int(frame),q=q,track=tr,base=prior,x=x,gain_before=gain,answer=y))
        next_donor={}
        for a in u:
            q=qs[a['query_id']];tr=a['track_id'];j=where[tr]
            if q not in next_donor or next_donor[q][1]>tr:
                next_donor[q]=(frame,tr,a['probability']-b[q,j],hist[j])
        last_query.update(next_donor)
    assert counts['id_support']==old['supported'] and not g
    tasks=[]
    for key,x in masks.items():
        d=dest/key;seal_mask(d,md,x.ravel(),target=t,model=PAIRS[p][0],method=key,GT_open_attempts=0)
        tasks.append(dict(folder=str(d),pair=p,video=v,method=key))
        counts[key+'_changed']=int(np.count_nonzero(x!=base))
    f=dest/'prequential_feedback.json';atomic_json(f,feedback)
    atomic_json(dest/'sealed.json',dict(tasks=tasks,cost=dict(counts),GT_open_attempts=len(g),extra_teacher_calls=0,
        paid=old['original_calls'],feedback=len(feedback),feedback_sha=file_sha(f),seconds=perf_counter()-start,source=file_sha(src/'sealed.json')))
    return str(dest),file_sha(dest/'sealed.json'),tasks


if __name__=='__main__':
    b=np.array([1,0,0,1],bool);a=~b;assert np.array_equal(align(b,a,a),b)
    assert np.array_equal(align(b,a,~a),~a)
    with ProcessPoolExecutor(8) as pool:items=list(pool.map(one,sorted(cases(),key=lambda c:-c['logical_budget'])))
    ts=[t for _,_,tasks in items for t in tasks];assert len(ts)==888
    atomic_json(OUT/'before_GT.json',dict(units={d:s for d,s,_ in items},tasks=ts,GT_open_attempts=0))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'eval.json',evaluate_many(ts,max_workers=10))
