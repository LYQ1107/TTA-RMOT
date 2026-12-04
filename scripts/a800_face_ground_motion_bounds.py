"""Estimate camera-compensated vehicle foot displacement and pixel-error bounds."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0,'/dev/shm/face_kitti_three_frame_20261204')
import a800_face_kitti_three_frame as tri

OUT=Path('/dev/shm/face_ground_motion_bounds_20261204')
LABELS=('RAW','HOMOGRAPHY','GROUND','LOWER','UPPER')
prior, pair = tri.prior, tri.pair
read, write, sha = tri.read, tri.write, tri.sha
COS=np.cos(np.deg2rad(20))
OFFSETS=np.array([[0,0],[-2,-2],[2,-2],[-2,2],[2,2]],float)


def ground_plane(points, seed):
    # Pass only points with matched, physically plausible three-view background geometry.
    if len(points)<28:
        return None
    held=np.arange(len(points))%5==0
    if held.sum()<8:
        return None
    train=points[~held]
    gen=np.random.RandomState(seed)
    sample=np.array([gen.choice(len(train),3,replace=False) for _ in range(160)])
    a,b,c=train[sample].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    length=np.linalg.norm(n,axis=1)
    good=length>1e-8
    if not good.any():
        return None
    normals=n[good]/length[good,None]
    normals *= np.where(normals[:,1:2]<0,-1.,1.)
    d=-np.einsum('ij,ij->i',normals,a[good])
    good=(normals[:,1]>=COS)&(d< -1e-6)
    if not good.any():
        return None
    normals,d=normals[good],d[good]
    delta=np.abs(train@normals.T+d)/(-d)
    inliers=delta<=.08
    i=np.lexsort((np.median(delta,axis=0),-inliers.sum(0)))[0]
    fit=train[inliers[:,i]]
    if len(fit)<16:
        return None
    center=fit.mean(0)
    _,_,plane_axes=np.linalg.svd(fit-center,full_matrices=False)
    n=plane_axes[-1]
    if n[1]<0:
        n=-n
    d=float(-(n@center))
    if n[1]<COS or d>=-1e-6:
        return None
    held_error=float(np.median(np.abs(points[held]@n+d)/(-d)))
    if held_error>.08:
        return None
    return n,d,held_error,int(held.sum())


def project_feet(uv, inverse_K, rotation, offset, plane):
    n,d,*_=plane
    location=-rotation.T@np.asarray(offset).reshape(3)
    rays=np.c_[uv,np.ones(len(uv))]@inverse_K.T@rotation
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    denom=rays@n
    height=-(location@n+d)
    if height<=0 or np.any(denom<=.04):
        return None
    return location+(height/denom)[:,None]*rays


def bounded_motion(mid, now, inverse_K, pose, plane):
    R,t,R3,t3,*_=pose
    a=project_feet(mid+OFFSETS,inverse_K,R,t,plane)
    b=project_feet(now+OFFSETS,inverse_K,R3,t3,plane)
    if a is None or b is None:
        return None
    dist=np.linalg.norm(b[0]-a[0])
    radius=np.linalg.norm(a-a[0],axis=1).max()+np.linalg.norm(b-b[0],axis=1).max()
    return np.array([dist,max(0.,dist-radius),dist+radius])/(-plane[1])


def contract():
    K=np.array([[700,0,320],[0,700,140],[0,0,1]],float)
    inv=np.linalg.inv(K)
    I=np.eye(3)
    mid_t=np.array([-.3,0,-1.])
    now_t=np.array([-.5,0,-2.])
    pose=I,mid_t,I,now_t
    rng=np.random.default_rng(0)
    road=rng.uniform([-5,1.6,6],[5,1.6,24],size=(100,3))
    plane=ground_plane(road,0)
    assert plane is not None
    np.testing.assert_allclose(plane[0],[0,1,0],atol=1e-10)
    np.testing.assert_allclose(plane[1],-1.6,atol=1e-10)
    obj=np.array([[1.1,1.6,11]])
    a=tri.projection(obj,K,I,mid_t)[0][0]
    b=tri.projection(obj,K,I,now_t)[0][0]
    c=tri.projection(obj+[[0,0,2]],K,I,now_t)[0][0]
    static=bounded_motion(a,b,inv,pose,plane)
    noisy=bounded_motion(a,b+[2,2],inv,pose,plane)
    moving=bounded_motion(a,c,inv,pose,plane)
    assert static[0]<1e-9 and static[1]==0 and noisy[1]==0
    assert moving[1]>0 and abs(moving[0]-1.25)<1e-9
    assert bounded_motion(a,np.array([320.,140.]),inv,pose,plane) is None
    print('PASS static, axial motion, bounded pixel error and horizon rejection',
          static.tolist(),noisy.tolist(),moving.tolist(),flush=True)


def fit_ground(x,y,z,K,pose,height,frame):
    R,t,R3,t3,*_=pose
    xyz,depth,_=tri.triangulate(x,y,K,R,t)
    uv,front=tri.projection(xyz,K,R3,t3)
    stable=depth&front&(np.linalg.norm(uv-z,axis=1)<=1.5)
    stable &= (np.stack((x[:,1],y[:,1],z[:,1]))>=height*.45).all(0)
    return ground_plane(xyz[stable],int(frame))


def measure(obs,boxes,root,K,cutoff,fence):
    @lru_cache(maxsize=12)
    def gray(frame):
        assert frame<=fence['t']<=cutoff
        with Image.open(root/f'{frame:06d}.png') as image:
            return cv2.resize(np.asarray(image.convert('L')),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)

    lookup=defaultdict(dict)
    for i,(frame,tr) in enumerate(obs):
        if frame<=cutoff:
            lookup[int(frame)][int(tr)]=i
    scaled=boxes*.5
    feet=np.c_[(scaled[:,0]+scaled[:,2])*.5,scaled[:,3]]
    inverse_K=np.linalg.inv(K)
    counters=Counter()
    score=np.full((len(LABELS),len(obs)),np.nan)
    support=np.zeros(len(obs),np.int16)
    fits=[]
    for frame,now in sorted(lookup.items()):
        early=lookup.get(frame-2*tri.LAG,{})
        mid=lookup.get(frame-tri.LAG,{})
        usable=sorted(mid.keys()&now.keys())
        if not early or not usable:
            continue
        counters['windows']+=1
        fence['t']=frame
        a,b,c=(gray(t) for t in (frame-2*tri.LAG,frame-tri.LAG,frame))
        x,_=pair.features(a,scaled,list(early.values()),())
        if x is None:
            continue
        y,f1=pair.flow(a,b,x)
        z,f2=pair.flow(b,c,y)
        frame_box=np.array([0,0,a.shape[1]-1,a.shape[0]-1])
        good=f1&f2&pair.inside(y,frame_box)&pair.inside(z,frame_box)
        good &= prior.in_background(y,scaled[list(mid.values())])
        good &= prior.in_background(z,scaled[list(now.values())])
        x,y,z=(a[good] for a in (x,y,z))
        pose=tri.solve(x,y,z,K)
        if pose is None:
            continue
        counters['pose']+=1
        H=pair.fit(y,z,False)
        if H is None:
            continue
        counters['homography']+=1
        plane=fit_ground(x,y,z,K,pose,a.shape[0],frame)
        if plane is None:
            continue
        counters['plane']+=1
        _,_,error,held=plane
        fits.append([frame,held,error,pose[-2][-1]])
        for tr in usable:
            i=now[tr]
            foot1,foot2=feet[mid[tr]],feet[i]
            bounds=bounded_motion(foot1,foot2,inverse_K,pose,plane)
            if bounds is None:
                continue
            scale=max(9.,np.linalg.norm(scaled[i,2:]-scaled[i,:2]))
            displacement=np.linalg.norm(foot2-foot1)/scale
            residual=pair.residuals(foot1[None].astype(np.float64),foot2[None],H,False)[0]/scale
            score[:,i]=[displacement,residual,*bounds]
            support[i]=held
    return score,support,counters,fits


def generate():
    with ExitStack() as stack:
        stack.enter_context(patch.object(tri,'measure',measure))
        stack.enter_context(patch.object(tri,'OUT',OUT))
        stack.enter_context(patch.object(tri,'__file__',__file__))
        tri.generate()


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    marker=OUT/'before_GT.json'
    data=read(marker)
    assert len(data['units'])==4 and not data['GT_open_attempts']
    summary,quality=[],{}
    for path,h in sorted(data['units'].items()):
        p=Path(path)
        assert sha(p)==h
        receipt=read(p)
        f=Path(receipt['signals'][0])
        assert sha(f)==receipt['signals'][1] and not receipt['GT_open_attempts'] and not receipt['future_opens']
        v=receipt['video']
        with np.load(f) as a:
            obs,scores,kinds,fit=(a[k] for k in ('obs','score','kinds','fits'))
        car=kinds==1
        common=np.isfinite(scores).all(0)
        y=truth(prior.subset_metadata(tri.TARGET,v),tri.TARGET,v)
        frames=defaultdict(list)
        for i,(t,_) in enumerate(obs):
            if car[i]:
                frames[int(t)].append(i)
        quality[v]=dict(counters=receipt['counters'],supported=int((common&car).sum()),
             vehicles=int(car.sum()),median_errors=np.median(fit[:,2:],axis=0).tolist() if fit.size else [],
             seconds=receipt['seconds'])
        for group in ('moving','still'):
            source_lists=0
            jointly=[]
            for i,(query,category) in enumerate(receipt['queries']):
                if category!=1 or query!=group:
                    continue
                for chosen in frames.values():
                    cols=np.asarray(chosen)
                    if not 0<int(y[i,cols].sum())<len(cols):
                        continue
                    source_lists+=1
                    cols=cols[common[cols]]
                    auc=prior.compare(y[i,cols],scores[:,cols]*(1 if group=='moving' else -1))
                    if auc is not None:
                        jointly.append(auc)
            result=np.mean(jointly,axis=0).tolist() if jointly else [None]*5
            summary.append(dict(video=v,group=group,mixed_lists=source_lists,
                                common_support=len(jointly),auroc=dict(zip(LABELS,result,strict=True))))
    wins={}
    for group,bound in (('moving','LOWER'),('still','UPPER')):
        wins[group]=sum(r['common_support']>=50 and r['auroc'][bound]>max(r['auroc'][k] for k in LABELS[:2])
                          for r in summary if r['group']==group)
    write(OUT/'RESULT.json',dict(rows=summary,quality=quality,passing=wins,gate=min(wins.values())>=3,
                            source=[str(marker),sha(marker)],GT_open_attempts_generation=0))
    print(summary,wins,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().stage]()
