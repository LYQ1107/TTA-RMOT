"""Measure static-world three-view reprojection without teacher or target labels."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_kitti_epipolar_motion as pair

OUT=Path('/dev/shm/face_kitti_three_frame_20261204')
CALIB=Path('/dev/shm/face_kitti_world_motion_audit_20261204/assets/data_tracking_calib.zip')
TARGET='KITTI-V2'
LAG=4
METRICS=('RAW','EPI2','REP3')
prior=pair.prior
write,read,sha=prior.atomic_json,prior.read,prior.file_sha


def calibrate(video):
    with ZipFile(CALIB) as archive:
        value=archive.read(f'training/calib/{video}.txt').decode()
    p=next(line for line in value.splitlines() if line.startswith('P2:'))
    matrix=np.asarray(p.split()[1:],float).reshape(3,4)[:,:3].copy()
    matrix[:2] *= .5
    return matrix


def projection(points,K,R,t):
    camera=points@R.T+np.asarray(t).reshape(3)
    image=camera@K.T
    with np.errstate(divide='ignore',invalid='ignore'):
        uv=image[:,:2]/image[:,2:]
    return uv,camera[:,2]>1e-8


def triangulate(a,b,K,R,t):
    zero=np.zeros(3)
    identity=np.eye(3)
    p0=K@np.c_[identity,zero]
    p1=K@np.c_[R,t]
    h=cv2.triangulatePoints(p0,p1,a.astype(np.float64).T,b.astype(np.float64).T).T
    with np.errstate(divide='ignore',invalid='ignore'):
        xyz=h[:,:3]/h[:,3:]
    u,ob0=projection(xyz,K,identity,zero)
    v,ob1=projection(xyz,K,R,t)
    rays=np.c_[a,np.ones(len(a))]@np.linalg.inv(K).T
    spin,_=projection(rays,K,R,zero)
    valid=ob0&ob1&np.isfinite(xyz).all(1)&(np.linalg.norm(b-spin,axis=1)>=1.5)
    reproj=np.maximum(np.linalg.norm(u-a,axis=1),np.linalg.norm(v-b,axis=1))
    return xyz,valid,reproj


def solve(x,y,z,K):
    held=np.arange(len(x))%5==0
    train=~held
    if train.sum()<24 or held.sum()<8:
        return None
    E,rows=cv2.findEssentialMat(x[train],y[train],K,method=cv2.RANSAC,prob=.999,threshold=1.)
    if E is None or E.shape!=(3,3) or np.count_nonzero(rows)<20:
        return None
    n,R,t,fit_mask=cv2.recoverPose(E,x[train],y[train],K,mask=rows)
    if n<20:
        return None
    x3,valid,_=triangulate(x,y,K,R,t)
    idx=np.flatnonzero(train)
    selected=idx[fit_mask.ravel()!=0]
    selected=selected[valid[selected]]
    if len(selected)<16:
        return None
    ok,r3,t3,inliers=cv2.solvePnPRansac(x3[selected],z[selected],K,None,
                           iterationsCount=100,reprojectionError=1.5,confidence=.99,
                           flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<16:
        return None
    rotation=cv2.Rodrigues(r3)[0]
    projected,depth=projection(x3,K,rotation,t3)
    check=held&valid&depth
    if check.sum()<8:
        return None
    _,_,early=triangulate(x[check],y[check],K,R,t)
    last=np.linalg.norm(projected[check]-z[check],axis=1)
    error=np.array([np.median(early),np.median(last)])
    if not np.isfinite(error).all() or error.max()>1.5:
        return None
    return R,t,rotation,t3,error,int(check.sum())


def signals(x,y,z,K,pose,F,scale):
    R,t,R3,t3,*_=pose
    xyz,valid,_=triangulate(x,y,K,R,t)
    projected,depth=projection(xyz,K,R3,t3)
    raw=np.linalg.norm(z-y,axis=1)
    epi=pair.residuals(y,z,F,True)
    rep=np.linalg.norm(projected-z,axis=1)
    values=np.stack((raw,epi,rep))
    used=valid&depth&np.isfinite(values).all(0)
    if used.sum()<3:
        return None,int(used.sum())
    return np.median(values[:,used],axis=1)/scale,int(used.sum())


def contract():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    gen=np.random.RandomState(7)
    points=gen.uniform([-2,-1,7],[2,1,20],size=(140,3))
    K=np.array([[700,0,320],[0,700,140],[0,0,1]],float)
    R=np.eye(3)
    centers=np.array([[0,0,0],[1,0,0],[2,.4,0]],float)
    x,y,z=[projection(points,K,R,-pos)[0] for pos in centers]
    pose=solve(x,y,z,K)
    assert pose is not None
    F=pair.fit(y,z,True)
    assert F is not None
    static,n=signals(x,y,z,K,pose,F,1.)
    shifted=projection(points+.5*(centers[2]-centers[1]),K,R,-centers[2])[0]
    moving,m=signals(x,y,shifted,K,pose,F,1.)
    assert n==m==len(points)
    assert static[2]<1e-3 and moving[1]<1e-3 and moving[2]>5.
    print('PASS known static world and motion consistent with the two-frame epipolar line',
          static.tolist(),moving.tolist(),flush=True)


def measure(obs,boxes,root,K,cutoff,fence):
    @lru_cache(maxsize=12)
    def gray(frame):
        assert frame<=fence['t']<=cutoff
        with Image.open(root/f'{frame:06d}.png') as image:
            return cv2.resize(np.asarray(image.convert('L')),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)

    by=defaultdict(dict)
    for i,(frame,tr) in enumerate(obs):
        if frame<=cutoff:
            by[int(frame)][int(tr)]=i
    scaled=boxes*.5
    counts=Counter()
    values=np.full((3,len(obs)),np.nan)
    support=np.zeros(len(obs),np.int16)
    fits=[]
    for t,now in sorted(by.items()):
        early,mid=by.get(t-2*LAG,{}),by.get(t-LAG,{})
        common=sorted(early.keys()&mid.keys()&now.keys())
        if not common:
            continue
        fence['t']=t
        counts['windows']+=1
        a,b,c=(gray(f) for f in (t-2*LAG,t-LAG,t))
        x,edges=pair.features(a,scaled,list(early.values()),[early[k] for k in common])
        if x is None:
            continue
        y,ok1=pair.flow(a,b,x)
        z,ok2=pair.flow(b,c,y)
        n=edges[1]
        bg=ok1[:n]&ok2[:n]
        bg &= prior.in_background(y[:n],scaled[list(mid.values())])
        bg &= prior.in_background(z[:n],scaled[list(now.values())])
        frame=np.array([0,0,a.shape[1]-1,a.shape[0]-1])
        bg &= pair.inside(y[:n],frame)&pair.inside(z[:n],frame)
        xp,yp,zp=(f[:n][bg] for f in (x,y,z))
        F=pair.fit(yp,zp,True)
        if F is None:
            continue
        counts['epipolar_supported']+=1
        pose=solve(xp,yp,zp,K)
        if pose is None:
            continue
        R,t1,R3,t3,error,held=pose
        counts['three_view_supported']+=1
        fits.append([t,held,*error])
        for j,tr in enumerate(common):
            pick=slice(edges[j+1],edges[j+2])
            i=now[tr]
            good=ok1[pick]&ok2[pick]
            good &= pair.inside(y[pick],scaled[mid[tr]])&pair.inside(z[pick],scaled[i])
            if good.sum()<3:
                continue
            scale=max(9.,np.linalg.norm(scaled[i,2:]-scaled[i,:2]))
            v,k=signals(x[pick][good],y[pick][good],z[pick][good],K,pose,F,scale)
            support[i]=k
            if v is not None:
                values[:,i]=v
    return values,support,counts,fits


def work(case):
    guard=prior.generation_guard()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    start=perf_counter()
    v=case['evaluated_video']
    md=prior.subset_metadata(TARGET,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    box=np.array([row.split(',')[2:6] for row in bank['lines']],float)
    box[:,2:]+=box[:,:2]
    metadata=Path(case['temporal_queries'])
    assert sha(metadata)==case['temporal_queries_sha256']
    queries=read(metadata)['queries']
    assert [q['query_id'] for q in queries]==[e['expression_id'] for e in md['episodes']]
    root=Path(bank['image_root']).resolve()
    fence={'t':-1}
    denied=[]

    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,Path)):
            return
        f=Path(os.fsdecode(args[0]))
        if f.suffix=='.png' and f.stem.isdecimal() and f.parent==root and int(f.stem)>fence['t']:
            denied.append(str(f))
            raise PermissionError('Window cannot open a later image')

    sys.addaudithook(audit)
    K=calibrate(v)
    end=int(obs[:,0].max())
    middle=int(obs[:,0].min()+end)//2
    scores,points,counters,fits=measure(obs,box,root,K,end,fence)
    cv2.setRNGSeed(0)
    pre,p,*_=measure(obs,box,root,K,middle,fence)
    keep=obs[:,0]<=middle
    np.testing.assert_array_equal(pre[:,keep],scores[:,keep])
    np.testing.assert_array_equal(p[keep],points[keep])
    folder=OUT/v
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/'signals.npz'
    kinds,_=prior.typed_candidates(bank)
    np.savez_compressed(f,obs=obs,score=scores,points=points,kinds=kinds,fits=np.asarray(fits).reshape(-1,4))
    marker=folder/'sealed.json'
    assert not denied and not guard
    write(marker,dict(video=v,signals=[str(f),sha(f)],queries=[prior.query_group(q['query_text']) for q in queries],
               metadata=case['temporal_queries_sha256'],counters=counters,cutoff=middle,
               candidate_supported=int(np.isfinite(scores[2]).sum()),future_opens=0,GT_open_attempts=0,
               seconds=perf_counter()-start))
    print(v,counters,int(np.isfinite(scores[2]).sum()),flush=True)
    return str(marker),sha(marker)


def generate():
    cases=[c for c in prior.cohort('full') if c['pair']=='C2']
    assert len(cases)==4
    with ProcessPoolExecutor(4) as pool:
        units=dict(pool.map(work,cases))
    write(OUT/'before_GT.json',dict(units=units,GT_open_attempts=0,calib=[str(CALIB),sha(CALIB)],
          protocol=sha(OUT/'PROTOCOL.md'),implementation=sha(Path(__file__))))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    marker=OUT/'before_GT.json'
    data=read(marker)
    assert not data['GT_open_attempts'] and len(data['units'])==4
    summary=[]
    quality={}
    for pathname,expected in sorted(data['units'].items()):
        f=Path(pathname)
        assert sha(f)==expected
        r=read(f)
        assert not r['GT_open_attempts'] and not r['future_opens']
        saved=Path(r['signals'][0])
        assert sha(saved)==r['signals'][1]
        v=r['video']
        with np.load(saved) as z:
            obs,scores,kinds,points,fits=(z[k] for k in ('obs','score','kinds','points','fits'))
        frames=defaultdict(list)
        for i,(t,_) in enumerate(obs):
            if kinds[i]==1:
                frames[int(t)].append(i)
        supported=np.isfinite(scores).all(0)
        y=truth(prior.subset_metadata(TARGET,v),TARGET,v)
        quality[v]=dict(counters=r['counters'],supported=int(supported.sum()),peak_points=int(points.max()),
                    median_errors=np.median(fits[:,2:],axis=0).tolist() if fits.size else [],
                    seconds=r['seconds'])
        for goal in ('moving','still'):
            all_lists=0
            comparison=[]
            for idx,(tag,kind) in enumerate(r['queries']):
                if kind!=1 or tag!=goal:
                    continue
                for columns in frames.values():
                    cols=np.asarray(columns)
                    if not 0<int(y[idx,cols].sum())<len(cols):
                        continue
                    all_lists+=1
                    cols=cols[supported[cols]]
                    matched=prior.compare(y[idx,cols],scores[:,cols]*(1 if goal=='moving' else -1))
                    if matched is not None:
                        comparison.append(matched)
            auc=np.mean(comparison,axis=0).tolist() if comparison else [None]*3
            summary.append(dict(video=v,group=goal,mixed_lists=all_lists,common_support=len(comparison),
                                 auroc=dict(zip(METRICS,auc,strict=True))))
    passes={g:sum(x['common_support']>=50 and x['auroc']['REP3']>x['auroc']['EPI2']
                  for x in summary if x['group']==g) for g in ('moving','still')}
    write(OUT/'RESULT.json',dict(rows=summary,quality=quality,gate=min(passes.values())>=3,passing=passes,
                                source=[str(marker),sha(marker)],GT_open_attempts_generation=0))
    print(summary,passes,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().stage]()
