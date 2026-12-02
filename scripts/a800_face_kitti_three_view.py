"""Transfer a static point from two past KITTI views to the current view."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_kitti_epipolar_motion as two
from scripts import a800_face_kitti_joint_clock as joint
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_three_view_20261202'
OUT = two.OUT.with_name(NAME)
REPORT = joint.REPORT.with_name(NAME)
gaze, read, write, sha = joint.gaze, joint.read, joint.write, joint.sha
LAGS = ((7, 3), (15, 7))
SIGNALS = ('RAW', 'PAIR_EPIPOLAR', 'PLANE', 'THREE_VIEW')


def reference_cameras(fundamental):
    u, _, _ = np.linalg.svd(fundamental)
    e = u[:, -1]
    x, y, z = e
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3, 4), np.column_stack((cross @ fundamental, e))


def homogeneous(points):
    return np.column_stack((points, np.ones(len(points))))


def triangulate(cameras, a, b):
    xyz = cv2.triangulatePoints(*cameras, np.ascontiguousarray(a.T), np.ascontiguousarray(b.T)).T
    return xyz / np.linalg.norm(xyz, axis=1, keepdims=True)


def transfer(camera, world, target):
    image = world @ camera.T
    numer = np.linalg.norm(image[:, :2] - target*image[:, 2:], axis=1)
    scale = np.abs(image[:, 2])
    return np.divide(numer,scale,out=np.full(len(world),np.inf),where=scale>1e-10)


def dlt_rows(world, target):
    rows = np.zeros((len(world), 2, 12))
    rows[:, 0, :4] = world
    rows[:, 1, 4:8] = world
    rows[:, :, 8:] = -target[:, :, None]*world[:, None, :]
    return rows


def fit_projection(world, target, threshold, seed):
    rows = dlt_rows(world, target)
    rng = np.random.RandomState(seed)
    best = (0, -np.inf)
    consensus = None
    for idx in (np.arange(len(rows)), *(rng.choice(len(rows), 8, replace=False) for _ in range(48))):
        _, singular, v = np.linalg.svd(rows[idx].reshape(-1, 12),full_matrices=False)
        if singular[-2] < 1e-9:
            continue
        err = transfer(v[-1].reshape(3,4),world,target)
        keep = err <= threshold
        quality = (int(keep.sum()), -float(np.minimum(err, threshold).sum()))
        if quality > best:
            consensus, best = keep, quality
    if consensus is None or consensus.sum()<12:
        return None
    _, _, v = np.linalg.svd(rows[consensus].reshape(-1,12),full_matrices=False)
    return v[-1].reshape(3,4)


def fit(a, b, c, width, height, seed):
    # All points are in the same fixed image coordinate system.
    focal_scale = float(max(width,height))
    origin = np.array([width,height])*.5
    normal = np.diag([1/focal_scale,1/focal_scale,1.])
    normal[:2,2] = -origin/focal_scale
    inverse = np.linalg.inv(normal)
    f01 = two.fit(a,b,True)
    f02 = two.fit(a,c,True)
    f12 = two.fit(b,c,True)
    plane = two.fit(a,c,False)
    if any(x is None for x in (f01,f02,f12,plane)):
        return None
    fundamental = inverse.T @ f01 @ inverse
    cameras = reference_cameras(fundamental/np.linalg.norm(fundamental))
    norm = lambda x:(x-origin)/focal_scale
    world = triangulate(cameras,norm(a),norm(b))
    target = norm(c)
    valid = np.isfinite(world).all(axis=1)
    train = valid & (np.arange(len(a))%5!=0) & (two.residuals(a,b,f01,True)<=1.5)
    probe = valid & (np.arange(len(a))%5==0)
    if train.sum()<16 or probe.sum()<4:
        return None
    final = fit_projection(world[train],target[train],2./focal_scale,seed)
    if final is None:
        return None
    error = focal_scale*transfer(final, world[probe], target[probe])
    median, q80 = np.quantile(error,[.5,.8])
    if not (median<=1.5 and q80<=3):
        return None
    family = (f02,f12,plane,cameras,final,norm,focal_scale)
    return family, (float(median),float(q80),int(probe.sum()))


def residual(a,b,c,model):
    f02,f12,plane,cameras,last,norm,scale = model
    xyz = triangulate(cameras,norm(a),norm(b))
    return np.array([
        np.linalg.norm(c-a,axis=1),
        (two.residuals(a,c,f02,True) + two.residuals(b,c,f12,True))*.5,
        two.residuals(a,c,plane,False),
        scale*transfer(last,xyz,norm(c)),
    ])


def contract():
    rng = np.random.RandomState(0)
    world = np.column_stack((rng.uniform(-1,1,(50,2)),rng.uniform(3,8,50),np.ones(50)))
    p0=np.eye(3,4)
    p1=p0.copy()
    p1[0,3]=-.2
    p2=p0.copy()
    p2[0,3]=-.55
    projected = [world @ p.T for p in (p0,p1,p2)]
    a,b,c = [x[:,:2]/x[:,2:] for x in projected]
    fundamental = np.array([[0.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    cameras = reference_cameras(fundamental)
    points = triangulate(cameras,a,b)
    fit = fit_projection(points[:40],c[:40],1e-4,13)
    assert fit is not None
    np.testing.assert_allclose(transfer(fit,points[40:],c[40:]),0,atol=1e-12)
    moved=c[40:] + np.array([.05,0])
    np.testing.assert_allclose(two.residuals(a[40:],moved,fundamental,True),0,atol=1e-12)
    np.testing.assert_allclose(transfer(fit,points[40:],moved),.05,atol=1e-12)
    print('PASS uncalibrated static transfer and off-model motion along the epipolar line',flush=True)


def measure(obs, boxes, root, cutoff):
    @lru_cache(maxsize=22)
    def image(frame):
        with Image.open(root/f'{frame:06d}.png') as f:
            gray = np.asarray(f.convert('L'))
        return cv2.resize(gray,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)

    by = defaultdict(dict)
    for j,(f,tr) in enumerate(obs):
        if f<=cutoff:
            by[int(f)][int(tr)]=j
    estimates = np.full((len(LAGS),len(SIGNALS),len(obs)),np.nan,dtype=np.float32)
    boxes = boxes*.5
    quality = []
    for now,current in sorted(by.items()):
        for i,(long,short) in enumerate(LAGS):
            old = by.get(now-long,{})
            mid = by.get(now-short,{})
            tracks = sorted(old.keys() & mid.keys() & current.keys())
            if not tracks:
                continue
            first, middle, last = (image(f) for f in (now-long,now-short,now))
            a,bounds = two.features(first,boxes,list(old.values()),[old[tr] for tr in tracks])
            if a is None:
                continue
            b,ab = two.flow(first,middle,a)
            c,bc = two.flow(middle,last,b)
            good = ab & bc
            split = bounds[1]
            bg = good[:split] & two.prior.in_background(b[:split],boxes[list(mid.values())])
            bg &= two.prior.in_background(c[:split],boxes[list(current.values())])
            h,w = last.shape
            extent = np.array([0,0,w-1,h-1])
            bg &= two.inside(b[:split],extent)&two.inside(c[:split],extent)
            model = fit(a[:split][bg],b[:split][bg],c[:split][bg],w,h,now*3+i)
            if model is None:
                quality.append((now,i,float('nan'),float('nan'),0))
                continue
            geometry, check = model
            quality.append((now,i,*check))
            for j,tr in enumerate(tracks):
                s=slice(bounds[j+1],bounds[j+2])
                ix=current[tr]
                m=good[s]&two.inside(b[s],boxes[mid[tr]])&two.inside(c[s],boxes[ix])
                if m.sum()<3:
                    continue
                e=residual(a[s][m],b[s][m],c[s][m],geometry)
                finite=np.isfinite(e).all(axis=0)
                if finite.sum()>=3:
                    size=np.linalg.norm(boxes[ix,2:]-boxes[ix,:2])
                    estimates[i,:,ix]=np.median(e[:,finite],axis=1)/max(9.,size)
    return estimates,np.asarray(quality)


def one(case):
    start=perf_counter()
    guard=gaze.generation_guard()
    cv2.setNumThreads(1)
    v=case['evaluated_video']
    home=OUT/v
    pin=home/'sealed.json'
    if pin.exists():
        s=read(pin)
        assert not guard and not s['GT_open_attempts'] and sha(home/'evidence.npz')==s['evidence']
        return str(pin),sha(pin)
    meta=gaze.subset_metadata('KITTI-V2',v)
    bank=meta['videos'][v]
    obs=np.asarray(bank['observations'])
    boxes=np.array([r.split(',')[2:6] for r in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    root=Path(bank['image_root'])
    last=int(obs[:,0].max())
    cut=(last+int(obs[:,0].min()))//2
    cv2.setRNGSeed(0)
    scores,calibration=measure(obs,boxes,root,last)
    cv2.setRNGSeed(0)
    prefix,checks=measure(obs,boxes,root,cut)
    np.testing.assert_array_equal(scores[:,:,obs[:,0]<=cut],prefix[:,:,obs[:,0]<=cut])
    np.testing.assert_array_equal(calibration[calibration[:,0]<=cut],checks)
    types,_=joint.typed_candidates(bank)
    home.mkdir(parents=True,exist_ok=True)
    out=home/'evidence.npz'
    np.savez_compressed(out,observations=obs,scores=scores,types=types,calibration=calibration)
    assert not guard
    write(pin,dict(case=case,evidence=sha(out),cut=cut,seconds=perf_counter()-start,GT_open_attempts=0))
    print(v,[int(np.isfinite(x).all(axis=0).sum()) for x in scores],flush=True)
    return str(pin),sha(pin)


def generate():
    guard=gaze.generation_guard()
    rows=joint.fixed.registration()
    cases=[row['unit']['case'] for row in rows if row['unit']['case']['pair']=='C2']
    with ProcessPoolExecutor(4) as pool:
        units=dict(pool.map(one,cases))
    assert len(units)==4 and not guard
    inputs={}
    for row in rows:
        p,book,_,_,_,_=joint.input_for(row)
        c=row['unit']['case']
        inputs[f"{c['pair']}/{c['evaluated_video']}"]=dict(row=row,book=str(book),book_sha=sha(book),task=p['task'])
    write(OUT/'before_GT.json',dict(units=units,paid=inputs,GT_open_attempts=0))


def compare(y, score, types, obs, category, sign, q, mask=None, paid=None):
    values=[]
    top=[]
    legal=0
    for ids in gaze.by_frame(obs).values():
        f=int(obs[ids[0],0])
        if paid is not None and f not in paid:
            continue
        ids=ids[types[ids]==category]
        if mask is not None:
            ids=ids[~mask[q,ids]]
        if not 0<y[q,ids].sum()<len(ids):
            continue
        legal+=1
        ids=ids[np.isfinite(score[:,ids]).all(axis=0)]
        value=two.prior.compare(y[q,ids],sign*score[:,ids])
        if value is None:
            continue
        values.append(value)
        # Smaller tracker ID wins exact ties.
        ids=ids[np.argsort(obs[ids,1],kind='stable')]
        top.append(y[q,ids[np.argmax(sign*score[:,ids],axis=1)]])
    return legal,values,top


def one_report(entry):
    from scripts.a800_face_proxy_risk import truth

    name,pin,paid=entry
    p=Path(name)
    assert pin==sha(p)
    value=read(p)
    v=p.parent.name
    array=p.with_name('evidence.npz')
    assert not value['GT_open_attempts'] and sha(array)==value['evidence']
    with np.load(array) as stored:
        obs,scores,types,calibration=(stored[n] for n in ('observations','scores','types','calibration'))
    md=gaze.subset_metadata('KITTI-V2',v)
    y=truth(md,'KITTI-V2',v)
    groups=[joint.query_group(q['query_text']) for q in md['episodes']]
    settings=[('ALL',None,None)]
    for e in paid:
        _,book,_,_,_,setup=joint.input_for(e['row'])
        assert sha(book)==e['book_sha']
        routes=defaultdict(set)
        for t,items in setup['clock'].items():
            for route,_,_ in items:
                routes[route].add(t)
        pred=gaze.mask_from_seal(Path(e['task']['folder']),md)
        pair=e['row']['unit']['case']['pair']
        settings.append((pair,pred,[routes[r] for r in setup['routes']]))
    result=[]
    for scope,pred,frames in settings:
        for lag,score in zip(LAGS,scores,strict=True):
            for group,sign in (('moving',1),('still',-1)):
                count=0
                auc,r1=[],[]
                for q,(tag,cat) in enumerate(groups):
                    if tag!=group:
                        continue
                    possible,aa,rr=compare(y,score,types,obs,cat,sign,q,pred,None if frames is None else frames[q])
                    count+=possible
                    auc.extend(aa)
                    r1.extend(rr)
                result.append(dict(scope=scope,lag=lag,group=group,video=v,legal=count,
                    common=len(auc),auc=np.mean(auc,axis=0).tolist() if auc else [None]*len(SIGNALS),
                    r1=np.mean(r1,axis=0).tolist() if r1 else [None]*len(SIGNALS)))
    time=[dict(attempts=int(len(c)),accepted=int((c[:,-1]>0).sum()))
          for i in range(len(LAGS)) for c in (calibration[calibration[:,1]==i],)]
    return v,result,dict(geometry=time,seconds=value['seconds'])


def evaluate():
    p=OUT/'before_GT.json'
    receipt=read(p)
    assert not receipt['GT_open_attempts'] and len(receipt['units'])==4
    entries=[(name,pin,[r for r in receipt['paid'].values() if
               r['row']['unit']['case']['evaluated_video']==Path(name).parent.name])
            for name,pin in sorted(receipt['units'].items())]
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(one_report,entries))
    rows=[r for _,table_rows,_ in result for r in table_rows]
    groups={}
    for g in ('moving','still'):
        sub=[r for r in rows if r['scope']=='ALL' and r['lag']==LAGS[0] and r['common']>0 and r['group']==g]
        c=np.array([r['common'] for r in sub])
        a=np.array([r['auc'] for r in sub])
        avg=np.average(a,axis=0,weights=c) if len(sub) else np.full(len(SIGNALS),np.nan)
        groups[g]=dict(pooled_query_frame=avg.tolist(),gain=float(avg[-1]-max(avg[:-1])),
                       positive_videos=sum(r['auc'][-1]>=max(r['auc'][:-1])+.03 for r in sub))
    approved=all(g['positive_videos']>=3 and g['gain']>=0 for g in groups.values())
    status='通过' if approved else '未通过'
    quality={v:s for v,_,s in result}
    src=dict(GT_open_attempts=0,source=sha(p),rows=rows,quality=quality,gate=approved,groups=groups)
    write(REPORT.with_suffix('.json'),src)
    doc='# 三时刻预测当前图像位置\n\n'
    doc+=('只用原单目视频与预测框。候选内同一组角点从过去两幅图像传递到当前，'
          '使用独立背景点检查相机几何。ALL 用同类别完整候选，C2/C5 只用原 F25 在该同路由付费时刻未输出的同类候选。'
          '表中 AUROC 与第一名命中都用相同可用候选，排名不包含其他域或其他时刻。\n\n')
    doc+=table(['视频','范围','较长/较短间隔','切面','可比较','共同支持',*SIGNALS,'三视 R@1','最佳对照 R@1'],
          [[r['video'],r['scope'],str(r['lag']),r['group'],r['legal'],r['common'],*r['auc'],
            r['r1'][-1],max(r['r1'][:-1]) if r['common'] else None] for r in rows])
    doc+=f'\n\n晋级门槛{status}。四个 KITTI DEV 视频均进行真图前缀复算，生成 GT 打开 0。零新增教师、GPU 和 HOTA 测试。 [预登记]({NAME}_PROTOCOL.md)\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    print(groups,quality,status,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
