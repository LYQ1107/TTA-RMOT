"""Held-out, causal epipolar motion evidence on the fixed official KITTI bank."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_road_motion as prior
from scripts.a800_face_measurement_tables import table

NAME='face_kitti_epipolar_motion_20261202'
OUT=prior.OUT.with_name(NAME)
LABEL='KITTI-V2'
METRICS=('RAW_FLOW','HOMOGRAPHY','EPIPOLAR')


def inside(points,rect):
    return (points>=rect[:2]).all(axis=1)&(points<=rect[2:]).all(axis=1)


def residuals(a,b,matrix,epipolar):
    if not epipolar:
        projected=cv2.perspectiveTransform(a[:,None,:],matrix)[:,0]
        return np.linalg.norm(b-projected,axis=1)
    x,z=(np.column_stack((p,np.ones(len(p)))) for p in (a,b))
    lo,hi=x@matrix.T,z@matrix
    denominator=(lo[:,:2]**2+hi[:,:2]**2).sum(axis=1)
    error=np.abs(np.einsum('ij,ij->i',z,lo))
    return np.divide(error,np.sqrt(denominator),out=np.full(len(a),np.inf),where=denominator>1e-12)


def fit(a,b,epipolar):
    probe=np.arange(len(a))%5==0
    train=~probe
    if probe.sum()<4 or train.sum()<12:
        return None
    if epipolar:
        m,inliers=cv2.findFundamentalMat(a[train],b[train],cv2.FM_RANSAC,1.,.999)
    else:
        m,inliers=cv2.findHomography(a[train],b[train],cv2.RANSAC,1.)
    if m is None or m.shape!=(3,3) or int(inliers.sum())<12:
        return None
    return m if np.median(residuals(a[probe],b[probe],m,epipolar))<=1.5 else None


def flow(a,b,x):
    p,status,_=cv2.calcOpticalFlowPyrLK(a,b,x.astype(np.float32).reshape(-1,1,2),None,
                                      winSize=(15,15),maxLevel=3)
    back,reverse,_=cv2.calcOpticalFlowPyrLK(b,a,p,None,winSize=(15,15),maxLevel=3)
    observed=p[:,0]
    valid=status[:,0].astype(bool)&reverse[:,0].astype(bool)
    valid &= np.isfinite(observed).all(axis=1)&(np.linalg.norm(back[:,0]-x,axis=1)<=1)
    return observed,valid


def features(gray,boxes,positions,tracks):
    mask=np.full(gray.shape,255,np.uint8)
    height,width=gray.shape
    for x0,y0,x1,y1 in boxes[positions].astype(int):
        mask[max(y0-2,0):min(y1+3,height),max(x0-2,0):min(x1+3,width)]=0
    bg=cv2.goodFeaturesToTrack(gray,220,.01,5,mask=mask)
    if bg is None:
        return None,()
    out=[bg[:,0]]
    lengths=[len(bg)]
    for i in tracks:
        x0,y0,x1,y1=boxes[i]
        expand=np.array([x1-x0,y1-y0])*.15
        x,y=np.maximum([x0,y0]+expand,0).astype(int)
        r,t=np.minimum([x1,y1]-expand,[width,height]).astype(int)
        crop=gray[y:t,x:r]
        p=cv2.goodFeaturesToTrack(crop,24,.01,3) if min(crop.shape)>=5 else None
        block=p[:,0]+[x,y] if p is not None else np.empty((0,2))
        out.append(block)
        lengths.append(len(block))
    return np.concatenate(out).astype(np.float32),np.cumsum([0,*lengths])


def measure(obs,box,root,end,*,witness=False):
    @lru_cache(maxsize=9)
    def image(f):
        with Image.open(root/f'{f:06d}.png') as handle:
            gray=np.asarray(handle.convert('L'))
        return cv2.resize(gray,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)

    boxes=box/2
    by=defaultdict(dict)
    for i,(f,tr) in enumerate(obs):
        if f<=end:
            by[int(f)][int(tr)]=i
    data=np.full((3,len(prior.LAGS),len(obs)),np.nan)
    excess=np.full_like(data[1:],np.nan) if witness else None
    fits=np.zeros((len(prior.LAGS),3),int)
    for f,now in sorted(by.items()):
        for lag_index,lag in enumerate(prior.LAGS):
            before=by.get(f-lag,{})
            retained=sorted(now.keys()&before.keys())
            if not retained:
                continue
            fits[lag_index,0]+=1
            a,b=image(f-lag),image(f)
            old,edges=features(a,boxes,list(before.values()),[before[tr] for tr in retained])
            if old is None:
                continue
            new,ok=flow(a,b,old)
            stop=edges[1]
            bg=ok[:stop]&prior.in_background(new[:stop],boxes[list(now.values())])
            bg &= inside(new[:stop],np.array([0,0,b.shape[1]-1,b.shape[0]-1]))
            x,z=old[:stop][bg],new[:stop][bg]
            fundamental=fit(x,z,True)
            if fundamental is None:
                continue
            fits[lag_index,1]+=1
            plane=fit(x,z,False)
            if plane is None:
                continue
            fits[lag_index,2]+=1
            if witness:
                probe=np.arange(len(x))%5==0
                background=np.array([residuals(x[probe],z[probe],m,e)
                                     for m,e in ((plane,False),(fundamental,True))])
                threshold=np.quantile(background,.9,axis=1)
            for j,tr in enumerate(retained):
                sl=slice(edges[j+1],edges[j+2])
                i=now[tr]
                selected=ok[sl]&inside(new[sl],boxes[i])
                if selected.sum()<3:
                    continue
                x,z=old[sl][selected],new[sl][selected]
                scale=max(9.,np.linalg.norm(boxes[i,2:]-boxes[i,:2]))*lag
                error=(np.linalg.norm(z-x,axis=1),residuals(x,z,plane,False),residuals(x,z,fundamental,True))
                if all(np.isfinite(a).all() for a in error):
                    data[:,lag_index,i]=[np.median(a)/scale for a in error]
                    if witness and np.isfinite(threshold).all():
                        excess[:,lag_index,i]=(np.median(error[1:],axis=1)-threshold)/scale
    out=np.ma.median(np.ma.masked_invalid(data),axis=1).filled(np.nan)
    out[np.isfinite(data).sum(axis=1)<2]=np.nan
    if witness:
        confirmed=(excess>0).sum(axis=1)>=2
        return out,fits,confirmed
    return out,fits


def contract():
    # Known translation along x leaves equal y-coordinate on epipolar lines.
    x=np.array([[1.,1.],[2.,5.],[3.,7.]])
    f=np.array([[0.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    z=x+np.array([2.,0.])
    np.testing.assert_array_equal(residuals(x,z,f,True),np.zeros(3))
    bad=z+np.array([0.,2.])
    np.testing.assert_allclose(residuals(x,bad,f,True),np.sqrt(2))
    np.testing.assert_allclose(residuals(x,bad,5*f,True),np.sqrt(2))
    print('PASS known epipolar displacement and scale invariance',flush=True)


def prepare_video(case):
    guard=prior.generation_guard()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    start=perf_counter()
    v=case['evaluated_video']
    md=prior.subset_metadata(LABEL,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    boxes=np.array([row.split(',')[2:6] for row in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    p=Path(case['temporal_queries'])
    assert prior.file_sha(p)==case['temporal_queries_sha256']
    queries=prior.read(p)['queries']
    assert [r['query_id'] for r in queries]==[r['expression_id'] for r in md['episodes']]
    end=int(obs[:,0].max())
    cut=(end+int(obs[:,0].min()))//2
    filename=Path(bank['image_root'])
    full,fits=measure(obs,boxes,filename,end)
    cv2.setRNGSeed(0)
    prefix,_=measure(obs,boxes,filename,cut)
    np.testing.assert_array_equal(full[:,obs[:,0]<=cut],prefix[:,obs[:,0]<=cut])
    root=OUT/v
    root.mkdir(parents=True,exist_ok=True)
    series=root/'evidence.npz'
    typ,_=prior.typed_candidates(bank)
    np.savez_compressed(series,obs=obs,signals=full,types=typ,fits=fits)
    r=root/'sealed.json'
    assert not guard
    prior.atomic_json(r,dict(fingerprint=prior.file_sha(series),queries=[prior.query_group(q['query_text']) for q in queries],
                             query_sha=prior.file_sha(p),prefix_end=cut,GT_open_attempts=0,seconds=perf_counter()-start))
    print(v,int(np.isfinite(full).all(0).sum()),'supported candidate rows',flush=True)
    return str(r),prior.file_sha(r)


def generate():
    guard=prior.generation_guard()
    cases=[c for c in prior.cohort('full') if c['pair']=='C2']
    assert len(cases)==4
    with ProcessPoolExecutor(4) as pool:
        units=dict(pool.map(prepare_video,cases))
    assert len(units)==4 and not guard
    prior.atomic_json(OUT/'before_GT.json',dict(units=units,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    r=prior.read(p)
    assert len(r['units'])==4 and not r['GT_open_attempts']
    rows=[]
    passes=defaultdict(int)
    quality={}
    for name,pin in sorted(r['units'].items()):
        s=Path(name)
        assert prior.file_sha(s)==pin
        receipt=prior.read(s)
        f=s.with_name('evidence.npz')
        assert prior.file_sha(f)==receipt['fingerprint'] and not receipt['GT_open_attempts']
        v=s.parent.name
        with np.load(f) as file:
            obs,score,types,fits=(file[k] for k in ('obs','signals','types','fits'))
        available=np.isfinite(score).all(0)
        y=truth(prior.subset_metadata(LABEL,v),LABEL,v)
        frames=defaultdict(list)
        for j,(i,_) in enumerate(obs):
            frames[int(i)].append(j)
        for group in ('moving','still'):
            legal=0
            summaries=[]
            for k,(tag,category) in enumerate(receipt['queries']):
                if tag!=group:
                    continue
                for ids in frames.values():
                    ids=np.asarray(ids)[types[ids]==category]
                    if 0<y[k,ids].sum()<len(ids):
                        legal+=1
                        ids=ids[available[ids]]
                        z=prior.compare(y[k,ids],(1 if group=='moving' else -1)*score[:,ids])
                        if z is not None:
                            summaries.append(z)
            avg=np.mean(summaries,axis=0).tolist() if summaries else [None]*3
            if summaries and avg[2]>max(avg[:2]):
                passes[group]+=1
            rows.append([v,group,legal,len(summaries),*avg])
        quality[v]=dict(lag_checks=fits.tolist(),available=int(available.sum()),seconds=receipt['seconds'])
    status=all(passes[k]>=3 for k in ('moving','still'))
    prior.atomic_json(prior.PUBLIC/(NAME+'.json'),dict(seal=prior.file_sha(p),rows=rows,quality=quality,
                      gate=status,winning_videos=dict(passes),GT_open_attempts_in_generation=0))
    print(rows,status,flush=True)
    doc='# KITTI 极线运动反证\n\n'
    doc+=table(['视频','语义切面','可比较句–帧','共同支持',*METRICS],
               [[f'{x:.4f}' if isinstance(x,float) else '—' if x is None else x for x in row] for row in rows])
    doc+=f'\n\n预登记门槛{"通过" if status else "未通过"}。所有结果来自同点的因果尾迹，'
    doc+='零新教师、零新 GPU、零跟踪预测。 [定义与边界](face_kitti_epipolar_motion_20261202_PROTOCOL.md)\n'
    (prior.PUBLIC/(NAME+'.md')).write_text(doc,encoding='utf-8')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
