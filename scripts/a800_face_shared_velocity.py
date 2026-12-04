"""Require out-of-history pixel support for a shared vehicle velocity."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import a800_face_kitti_three_frame as tri
from scripts.a800_face_kitti_foreground_flow import exclusive
from scripts.a800_face_observable_clock import blocks

OUT=Path('/dev/shm/face_shared_velocity_20261204')
NAMES=('CENTER','EPIPOLAR','STATIC','HELD_GAIN')
prior,pair=tri.prior,tri.pair
read,write,sha=tri.read,tri.write,tri.sha


def solve_motion(uv, K_inv, rotations, translations):
    rays=np.concatenate((uv,np.ones((*uv.shape[:2],1))),axis=-1)@K_inv.T
    norm=rays[:,:,:2]/rays[:,:,2,None]
    a=rotations[:,None,:2]-norm[:,:,:,None]*rotations[:,None,2:3]
    b=norm*translations[:,None,2,None]-translations[:,None,:2]
    vel=a*np.arange(len(uv))[:,None,None,None]
    n=uv.shape[1]
    a=a.transpose(1,0,2,3).reshape(n,-1,3)
    b=b.transpose(1,0,2).reshape(n,-1)
    vel=vel.transpose(1,0,2,3).reshape(n,-1,3)
    if np.any(np.linalg.matrix_rank(a)<3):
        return None
    q,r=np.linalg.qr(a)
    qt=q.transpose(0,2,1)
    residual_vel=vel-q@(qt@vel)
    residual_b=b-(q@(qt@b[...,None]))[...,0]
    vs=residual_vel.reshape(-1,3)
    singular=np.linalg.svd(vs,compute_uv=False)
    ratio=singular[-1]/max(np.finfo(float).tiny,singular[0])
    if ratio<.02:
        return None
    speed=np.linalg.lstsq(vs,residual_b.ravel(),rcond=None)[0]
    static=np.linalg.solve(r,qt@b[...,None])[...,0]
    moving=np.linalg.solve(r,qt@(b-vel@speed)[...,None])[...,0]
    return static,moving,speed,float(ratio)


def foreground_errors(model,K,rotations,translations,uv,present):
    static,moving,speed,ratio=model
    rs,ts=rotations[-1],translations[-1]
    a,valid_a=tri.projection(static,K,rs,ts)
    b,valid_b=tri.projection(moving+3*speed,K,rs,ts)
    usable=present & valid_a & valid_b & np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if usable.sum()<6:
        return None
    errors=np.array([np.median(np.linalg.norm(out[usable]-uv[usable],axis=1)) for out in (a,b)])
    return errors,usable,ratio


def camera_pose(bg,K):
    x,y,z,now=bg
    if len(x)<40:
        return None
    fit=tri.solve(x,y,z,K)
    if fit is None:
        return None
    r1,t1,r2,t2,err,held_n=fit
    xyz,good,_=tri.triangulate(x,y,K,r1,t1)
    pred,depth=tri.projection(xyz,K,r2,t2)
    keep=good & depth & (np.linalg.norm(pred-z,axis=1)<=1.5)
    held=np.arange(len(x))%5==0
    if (held & keep).sum()<8 or (~held & keep).sum()<16:
        return None
    use=~held & keep
    ok,r3,t3,inside=cv2.solvePnPRansac(xyz[use],now[use],K,None,
        iterationsCount=100,reprojectionError=1.5,confidence=.99,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inside is None or len(inside)<16:
        return None
    r3=cv2.Rodrigues(r3)[0]
    sample=held & keep
    points,front=tri.projection(xyz[sample],K,r3,t3)
    if front.sum()<8:
        return None
    error=float(np.median(np.linalg.norm(points[front]-now[sample][front],axis=1)))
    if not np.isfinite(error) or error>1.5:
        return None
    return np.stack((np.eye(3),r1,r2,r3)),np.stack((np.zeros(3),t1.ravel(),t2.ravel(),t3.ravel())),int(front.sum()),error,float(err[-1])


def epipolar(rotations,translations,inverse):
    r=rotations[-1]@rotations[-2].T
    x,y,z=translations[-1]-r@translations[-2]
    cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
    return inverse.T@cross@r@inverse


def contract():
    K=np.array([[700,0,320],[0,700,140],[0,0,1]],float)
    inv=np.linalg.inv(K)
    rng=np.random.default_rng(33)
    body=rng.uniform([-.8,.3,11],[1.1,1.5,13],size=(16,3))
    rotations=np.array([cv2.Rodrigues(np.array([0.,a,0.]))[0] for a in (0,.04,-.08,-.02)])
    curved=np.array([[0.,0.,0.],[-.5,0,-1.4],[-.1,.2,-2.2],[-1.,.4,-4.]])
    # A straight camera path is constant velocity in world coordinates.
    centers=np.arange(4)[:,None]*np.array([[0.,0.,1.]])
    straight=-np.einsum('kij,kj->ki',rotations,centers)
    def view(v,trans=curved):
        return np.array([tri.projection(body+k*v,K,r,t)[0]
                         for k,(r,t) in enumerate(zip(rotations,trans,strict=True))])
    for speed in (np.array([0.,0.,1.1]),np.zeros(3)):
        pixels=view(speed)
        m=solve_motion(pixels[:3],inv,rotations[:3],curved[:3])
        assert m is not None
        np.testing.assert_allclose(m[2],speed,atol=1e-10)
        errors,_,condition=foreground_errors(m,K,rotations,curved,pixels[-1],np.ones(len(body),bool))
        assert errors[1]<1e-8 and (errors[0]>1 if speed.any() else errors[0]<1e-8)
    hidden=view(np.zeros(3))
    m=solve_motion(hidden[:3],inv,rotations[:3],curved[:3])
    errors,_,_=foreground_errors(m,K,rotations,curved,hidden[-1]+[21.,9.],np.ones(len(body),bool))
    assert errors.min()>20 and abs(errors[0]-errors[1])<1e-8
    ambiguous=view(np.array([0.,0.,.6]),straight)
    assert solve_motion(ambiguous[:3],inv,rotations[:3],straight[:3]) is None
    print('PASS exact shared velocity, static fit, corrupt fourth view and straight-camera degeneracy',flush=True)


def measure(obs, boxes, root, K, cutoff, fence):
    @lru_cache(maxsize=16)
    def gray(t):
        assert t<=fence['t']<=cutoff
        with Image.open(root/f'{t:06d}.png') as im:
            return cv2.resize(np.asarray(im.convert('L')),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)

    _,_,entered=blocks(obs)
    frames=defaultdict(dict)
    boxes=boxes*.5
    for j,(t,track) in enumerate(obs):
        if t<=cutoff:
            frames[int(t)][int(track)]=j
    cx=(boxes[:,:2]+boxes[:,2:])/2
    inverse=np.linalg.inv(K)
    scores=np.full((len(NAMES),len(obs)),np.nan)
    counts=Counter()
    points=np.zeros(len(obs),np.int16)
    fits=[]
    for t,now in sorted(frames.items()):
        times=[t-3*tri.LAG,t-2*tri.LAG,t-tri.LAG,t]
        views=[frames.get(at) for at in times]
        if any(not v for v in views):
            continue
        tracks=sorted(set.intersection(*(set(v) for v in views)))
        tracks=[k for k in tracks if entered[now[k]]<=times[0]]
        if not tracks:
            continue
        counts['windows']+=1
        counts['candidate_windows']+=len(tracks)
        fence['t']=t
        images=[gray(at) for at in times]
        order=[list(v.values()) for v in views]
        selected=[[v[k] for k in tracks] for v in views]
        old,edges=pair.features(images[0],boxes,order[0],selected[0])
        if old is None:
            continue
        hull=np.array([0,0,images[0].shape[1]-1,images[0].shape[0]-1])
        pixels=[old]
        viable=[np.ones(len(old),bool)]
        for a,b in zip(images[:-1],images[1:]):
            moved,good=pair.flow(a,b,pixels[-1])
            viable.append(viable[-1]&good&pair.inside(moved,hull))
            pixels.append(moved)
        n=edges[1]
        bg=viable[-1][:n].copy()
        for layer in range(1,4):
            bg &= prior.in_background(pixels[layer][:n],boxes[order[layer]])
        pose=camera_pose(np.asarray(pixels)[:,:n][:,bg],K)
        if pose is None:
            continue
        counts['poses']+=1
        rs,ts,held,e,older=pose
        fits.append([t,held,e,older])
        F=epipolar(rs,ts,inverse)
        order_lookup=[{j:i for i,j in enumerate(u)} for u in order]
        for i,track in enumerate(tracks):
            j=now[track]
            sl=slice(edges[i+1],edges[i+2])
            inside=np.array([exclusive(p[sl],boxes[order[h]],order_lookup[h][selected[h][i]])
                             for h,p in enumerate(pixels)])
            train=viable[2][sl]&inside[:3].all(0)
            last=viable[3][sl]&inside[-1]
            if (train&last).sum()<6:
                continue
            counts['foreground_support']+=1
            uv=np.asarray(pixels)[:,sl][:,train]
            model=solve_motion(uv[:3],inverse,rs[:3],ts[:3])
            if model is None:
                counts['rank_reject']+=1
                continue
            check=foreground_errors(model,K,rs,ts,uv[-1],last[train])
            if check is None:
                counts['projection_reject']+=1
                continue
            error,used,condition=check
            diameter=max(9.,np.linalg.norm(boxes[j,2:]-boxes[j,:2]))
            center=np.linalg.norm(cx[j]-cx[views[-2][track]])/diameter
            raw_epi=pair.residuals(uv[-2,used],uv[-1,used],F,True)
            if not np.isfinite(raw_epi).all():
                continue
            scores[:,j]=[center,np.median(raw_epi)/diameter,error[0]/diameter,(error[0]-error[1])/diameter]
            points[j]=int(used.sum())
            counts['held_gain_positive']+=bool(error[0]>error[1])
            counts['supported']+=1
    return scores,points,counts,fits


def generate():
    with patch.object(tri,'measure',measure), patch.object(tri,'OUT',OUT), patch.object(tri,'__file__',__file__):
        tri.generate()


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    seal=OUT/'before_GT.json'
    master=read(seal)
    assert len(master['units'])==4 and not master['GT_open_attempts']
    summaries=[]
    quality={}
    for path,digest in sorted(master['units'].items()):
        p=Path(path)
        assert sha(p)==digest
        r=read(p)
        v=r['video']
        f,h=r['signals']
        assert not r['GT_open_attempts'] and not r['future_opens'] and sha(Path(f))==h
        with np.load(f) as a:
            obs,score,kinds,fit=(a[k] for k in ('obs','score','kinds','fits'))
        y=truth(prior.subset_metadata(tri.TARGET,v),tri.TARGET,v)
        cand=defaultdict(list)
        cars=kinds==1
        support=np.isfinite(score).all(0)
        for i,(t,_) in enumerate(obs):
            if cars[i]:
                cand[int(t)].append(i)
        quality[v]=dict(counters=r['counters'],cars=int(cars.sum()),supported_cars=int((cars&support).sum()),
            seconds=r['seconds'],median_held_error=float(np.median(fit[:,2])) if len(fit) else None)
        for group in ('moving','still'):
            mixed=0
            aucs=[]
            for q,(mode,kind) in enumerate(r['queries']):
                if mode!=group or kind!=1:
                    continue
                for rows in cand.values():
                    if not 0<y[q,rows].sum()<len(rows):
                        continue
                    mixed+=1
                    ids=np.asarray(rows)[support[rows]]
                    val=prior.compare(y[q,ids],score[:,ids]*(1 if group=='moving' else -1))
                    if val is not None:
                        aucs.append(val)
            value=np.mean(aucs,axis=0).tolist() if aucs else [None]*len(NAMES)
            summaries.append(dict(video=v,group=group,total_mixed=mixed,matched_support=len(aucs),
                auroc=dict(zip(NAMES,value,strict=True))))
    passed={g:sum(r['matched_support']>=50 and r['auroc']['HELD_GAIN']>
        max(r['auroc'][k] for k in NAMES[:-1]) for r in summaries if r['group']==g)
        for g in ('moving','still')}
    out=dict(rows=summaries,quality=quality,passing=passed,gate=min(passed.values())>=3,
             source=[str(seal),sha(seal)],GT_open_attempts_generation=0)
    print(out,flush=True)
    write(OUT/'RESULT.json',out)


if __name__=='__main__':
    args=ArgumentParser(description=__doc__)
    args.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[args.parse_args().stage]()
