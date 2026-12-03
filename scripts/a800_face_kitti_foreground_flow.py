"""Compare compensated physical foreground features to box-foot motion at identical counts."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import csv

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_entry_budget as archive
from scripts import a800_face_road_motion as road
from scripts.a800_face_observable_clock import blocks
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_foreground_flow_20261203'
FIRST_ATTEMPT = archive.OUT.with_name(NAME)
OUT = archive.OUT.with_name(NAME+'_typed')
PUBLIC = archive.full.run.PUBLIC
gaze, read, sha, write = archive.gaze, archive.read, archive.sha, archive.write
DIRECTIONS = ('C2','C5')
ARMS = ('FOOT','FLOW','FLOW_BOUNDS')
LAGS = (1,3)


def exclusive(points, boxes, member):
    inside = ((points[:,None]>=boxes[None,:,:2]) & (points[:,None]<boxes[None,:,2:])).all(2)
    return inside[np.arange(len(points)),member] & (inside.sum(1)==1)


def windows(old,boxes):
    height,width=old.shape
    samples,labels=[],[]
    for i,(x1,y1,x2,y2) in enumerate(boxes):
        w,h=x2-x1,y2-y1
        a,b=max(0,int(np.ceil(x1+.12*w))),max(0,int(np.ceil(y1+.5*h)))
        c,d=min(width,int(np.floor(x2-.12*w))),min(height,int(np.floor(y2)))
        if c-a<4 or d-b<4:
            continue
        peaks=cv2.goodFeaturesToTrack(old[b:d,a:c],maxCorners=12,qualityLevel=.01,minDistance=3)
        if peaks is not None:
            z=peaks[:,0]+np.array([a,b])
            samples.extend(z)
            labels.extend([i]*len(z))
    pts=np.array(samples,dtype=np.float32).reshape(-1,2)
    key=np.array(labels,dtype=int)
    return pts,key


def point_flow(old,new,old_boxes,new_boxes,all_old,all_new,old_indices,new_indices,matrix):
    points,labels=windows(old,old_boxes)
    if not len(points):
        return points,points,labels
    allowed=exclusive(points,all_old,old_indices[labels])
    points,labels=points[allowed],labels[allowed]
    if not len(points):
        return points,points,labels
    p1,s1,_=cv2.calcOpticalFlowPyrLK(old,new,points[:,None,:],None,winSize=(15,15),maxLevel=3)
    p1=p1[:,0]
    keep=s1.ravel().astype(bool) & np.isfinite(p1).all(1)
    keep &= ((p1>=0)&(p1<np.array(new.shape[::-1]))).all(1)
    points,p1,labels=points[keep],p1[keep],labels[keep]
    if not len(points):
        return points,p1,labels
    p0,s0,_=cv2.calcOpticalFlowPyrLK(new,old,p1[:,None,:],None,winSize=(15,15),maxLevel=3)
    keep=s0.ravel().astype(bool) & (np.linalg.norm(p0[:,0]-points,axis=1)<=1.25)
    keep &= exclusive(p1,all_new,new_indices[labels])
    residual=p1[keep]-cv2.perspectiveTransform(points[keep,None,:],matrix)[:,0] if keep.any() else points[keep]
    return points[keep],residual,labels[keep]


def sensor(obs,boxes,root,limit):
    @lru_cache(maxsize=6)
    def gray(frame):
        with Image.open(root/f'{frame:06d}.png') as image:
            return cv2.resize(np.asarray(image.convert('L')),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    boxes=boxes*.5
    feet=np.c_[boxes[:,[0,2]].mean(1),boxes[:,3]]
    diag=np.maximum(9.,np.linalg.norm(boxes[:,2:]-boxes[:,:2],axis=1))
    _,_,entered=blocks(obs)
    frames={f:{int(obs[i,1]):i for i in cols} for f,cols in gaze.by_frame(obs).items() if f<=limit}
    readings=np.full((len(LAGS),3,len(obs)),np.nan)
    vectors=np.full((len(LAGS),len(obs),2),np.nan)
    counts=np.zeros((len(LAGS),len(obs)),dtype=int)
    for t,current in frames.items():
        for r,lag in enumerate(LAGS):
            prior=frames.get(t-lag)
            if not prior:
                continue
            shared=[k for k in current if k in prior and entered[current[k]]<=t-lag]
            if not shared:
                continue
            before=np.array(list(prior.values()))
            after=np.array(list(current.values()))
            old,new=gray(t-lag),gray(t)
            matrix,error=road.reference(old,new,boxes[before],boxes[after],True)
            if matrix is None:
                continue
            first=np.array([prior[k] for k in shared])
            last=np.array([current[k] for k in shared])
            member0={i:j for j,i in enumerate(before)}
            member1={i:j for j,i in enumerate(after)}
            i0=np.array([member0[i] for i in first])
            i1=np.array([member1[i] for i in last])
            _,flow,owner=point_flow(old,new,boxes[first],boxes[last],boxes[before],boxes[after],i0,i1,matrix)
            for j,i in enumerate(last):
                points=flow[owner==j]
                if len(points)<3 or not np.isfinite(points).all():
                    continue
                predicted=road.project(feet[first[j]],matrix)
                if not np.isfinite(predicted).all():
                    continue
                center=np.median(points,axis=0)
                noise=np.median(np.linalg.norm(points-center,axis=1))
                scale=diag[i]*lag
                readings[r,:,i]=[np.linalg.norm(feet[i]-predicted)/scale,
                                 np.linalg.norm(center)/scale,(noise+error)/scale]
                vectors[r,i]=center/scale
                counts[r,i]=len(points)
    support=counts.any(0)
    fused=np.full((3,len(obs)),np.nan)
    if support.any():
        fused[:,support]=np.ma.median(np.ma.masked_invalid(readings[:,:,support]),axis=0).filled(np.nan)
    return fused,readings,vectors,counts


def exchange(old, free, mean, width, ids, sign):
    """Swap only when compatible uncertainty intervals strictly order the candidates."""
    lower=sign*mean-width
    upper=sign*mean+width
    chosen=np.flatnonzero(old & free)
    others=np.flatnonzero(~old & free)
    if not len(chosen) or not len(others):
        return old
    delta=lower[others,None]-upper[chosen]
    added,removed=np.nonzero(delta>0)
    order=np.lexsort((ids[chosen[removed]],ids[others[added]],-delta[added,removed]))
    out=old.copy()
    for a,b in zip(others[added[order]],chosen[removed[order]],strict=True):
        if not out[a] and out[b]:
            out[a],out[b]=True,False
    return out


def allocate(obs,base,speed,types,queries,locked):
    foot,flow,width=speed
    output={a:base.copy() for a in ARMS}
    eligible=np.isfinite(speed).all(0)
    mask=np.array([t in ('moving','still') and c in (1,2) for t,c in queries])
    for frame,rows in gaze.by_frame(obs).items():
        by_type={c:(types[rows]==c)&eligible[rows] for c in (1,2)}
        for j in np.flatnonzero(mask):
            intent,c=queries[j]
            sign=1 if intent=='moving' else -1
            old=base[j,rows]
            free=by_type[c]&~locked[j,rows]
            count=int((old&free).sum())
            pool=np.flatnonzero(free)
            if count==0 or count==len(pool):
                continue
            ids=obs[rows,1]
            for a,s in [('FOOT',foot),('FLOW',flow)]:
                order=np.lexsort((ids[pool],~old[pool],-sign*s[rows[pool]]))
                new=old.copy()
                new[pool]=False
                new[pool[order[:count]]]=True
                output[a][j,rows]=new
            output['FLOW_BOUNDS'][j,rows]=exchange(old,free,flow[rows],width[rows],ids,sign)
    for a in output.values():
        assert np.array_equal(a[locked],base[locked])
        assert np.array_equal(a[~mask],base[~mask])
        for rows in gaze.by_frame(obs).values():
            assert np.array_equal(a[:,rows].sum(1),base[:,rows].sum(1))
    return output


def contract():
    points=np.array([[1.,1.],[2,2],[4,4],[7,7]])
    boxes=np.array([[0,0,5,5],[3,3,8,8]])
    np.testing.assert_array_equal(exclusive(points,boxes,np.array([0,1,0,1])),[1,0,0,1])
    old=np.array([1,0,0,1,0],bool)
    options=np.array([1,1,1,0,1],bool)
    id=np.array([2,9,3,8,1])
    mean=np.array([.1,.4,.4,.1,.8])
    width=np.array([.1,0.,0.,0.,.2])
    np.testing.assert_array_equal(exchange(old,options,mean,width,id,1),[0,0,0,1,1])
    np.testing.assert_array_equal(exchange(old,options,mean,width,id,-1),old)
    obs=np.array([[4,10],[4,11],[4,12]])
    base=np.array([[True,False,False]])
    speeds=np.array([[.1,.3,1.],[.1,.3,1.],[.01,.02,.01]])
    actual=allocate(obs,base,speeds,np.array([1,1,2]),[('moving',1)],np.zeros_like(base))
    for row in actual.values():
        np.testing.assert_array_equal(row,[[False,True,False]])
    print('PASS occlusion exclusions, equal counts, first-choice uncertainty and protected rows',flush=True)


def sources():
    m=archive.OUT/'before_GT.json'
    old=read(m)
    assert not old['GT_open_attempts'] and len(old['plans'])==148
    eligible={(Path(f).parent.name,Path(f).stem):(f,pin)
              for f,pin in old['plans'].items() if Path(f).parent.name in DIRECTIONS}
    assert len(eligible)==8
    return eligible,m


def measure(entry):
    guard=gaze.generation_guard()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    v,reference=entry
    md=gaze.subset_metadata('KITTI-V2',v)['videos'][v]
    out=FIRST_ATTEMPT/'measurements'/v
    rec=out/'seal.json'
    fp=out/'flows.npz'
    if rec.exists():
        old=read(rec)
        assert old['input']==reference and not old['GT_open_attempts'] and sha(fp)==old['file']
        return str(rec),sha(rec)
    t=perf_counter()
    obs=np.asarray(md['observations'])
    boxes=np.array([r.split(',')[2:6] for r in md['lines']],dtype=float)
    boxes[:,2:]+=boxes[:,:2]
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    data=sensor(obs,boxes,Path(md['image_root']),int(obs[:,0].max()))
    cv2.setRNGSeed(0)
    preview=sensor(obs,boxes,Path(md['image_root']),cut)
    pos=obs[:,0]<=cut
    for i,(a,b) in enumerate(zip(data,preview,strict=True)):
        ax=1 if i==2 else a.ndim-1
        sel=np.flatnonzero(pos)
        np.testing.assert_array_equal(a.take(sel,axis=ax),b.take(sel,axis=ax))
    assert not guard
    out.mkdir(parents=True,exist_ok=True)
    fused,reads,vectors,n=data
    np.savez_compressed(fp,obs=obs,speed=fused,per_lag=reads,vectors=vectors,counts=n)
    write(rec,dict(video=v,file=sha(fp),input=reference,candidates=len(obs),supported=int(n.any(0).sum()),
                  lag_support=(n>0).sum(1).tolist(),prefix=cut,seconds=perf_counter()-t,GT_open_attempts=0))
    print(v,len(obs),int(n.any(0).sum()),round(perf_counter()-t,2),flush=True)
    return str(rec),sha(rec)


def generate():
    guard=gaze.generation_guard()
    contract()
    cases,source=sources()
    source_sha=sha(source)
    first=read(FIRST_ATTEMPT/'before_GT.json')
    assert first['source']==source_sha and not first['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in first['sensors'].items())
    t=perf_counter()
    with ProcessPoolExecutor(4) as pool:
        outputs=dict(pool.map(measure,[(v,source_sha) for d,v in cases if d=='C2']))
    assert len(outputs)==4 and not guard
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(replay,[(k,plan,outputs[str(FIRST_ATTEMPT/'measurements'/k[1]/'seal.json')])
                                    for k,plan in cases.items()]))
    assert len(units)==8 and not guard
    write(OUT/'before_GT.json',dict(source=source_sha,units=units,sensors=outputs,seconds=perf_counter()-t,
                                  GT_open_attempts=0))


def replay(arg):
    guard=gaze.generation_guard()
    (d,v),(path,pin),observation=arg
    path=Path(path)
    assert sha(path)==pin
    file=FIRST_ATTEMPT/'measurements'/v/'seal.json'
    assert sha(file)==observation
    z=read(file)
    plan=read(path)
    assert not z['GT_open_attempts'] and not plan['GT_open_attempts'] and len(plan['paid'])==plan['unit']['calls']
    role,f,model,target,md,obs,base,_=archive.bank(plan['unit'])
    assert role==d and f==v and target=='KITTI-V2'
    bank=file.with_name('flows.npz')
    assert sha(bank)==z['file']
    with np.load(bank) as probe:
        np.testing.assert_array_equal(probe['obs'],obs)
        speed=probe['speed']
    types=road.typed_candidates(md['videos'][v])[0]
    query=[road.query_group(e['query_text']) for e in md['episodes']]
    _,segment,_=blocks(obs)
    address={tuple(a):i for i,a in enumerate(obs)}
    locked=np.zeros_like(base)
    already={}
    for t,q,k,*_ in plan['paid']:
        code=segment[address[t,k]]
        already.setdefault((q,code),t)
    for (q,code),t in already.items():
        locked[q,segment==code]=obs[segment==code,0]>=t
    masks=allocate(obs,base,speed,types,query,locked)
    visible=obs[:,0]<=z['prefix']
    prefix=allocate(obs[visible],base[:,visible],speed[:,visible],types[visible],query,locked[:,visible])
    root=OUT/d/v
    tasks={'BASE':dict(plan['unit']['task'],method='BASE')}
    receipts={'BASE':plan['unit']['seal_sha256']}
    for a,mask in masks.items():
        np.testing.assert_array_equal(prefix[a],mask[:,visible])
        folder=root/a
        gaze.seal_mask(folder,md,mask.ravel(),method=a,model=model,target=target,GT_open_attempts=0)
        tasks[a]=dict(pair=d,video=v,method=a,folder=str(folder))
        receipts[a]=sha(folder/'predictions_seal.json')
    assert not guard
    p=root/'sealed.json'
    write(p,dict(tasks=tasks,receipts=receipts,input=pin,sensor=observation,source=str(path),
                 calls=plan['unit']['calls'],tokens=plan['unit']['tokens'],GT_open_attempts=0))
    return str(p),sha(p)


def slices(block,queries):
    from scripts.analyze_pf_video_uncertainty import HOTA, unpack

    h=HOTA({'PRINT_CONFIG':False})
    packed=defaultdict(dict)
    for t in block:
        path=Path(t['folder'])/'results/pedestrian_detailed.csv'
        with path.open() as f:
            for row in csv.DictReader(f):
                seq=row['seq']
                if seq=='COMBINED':
                    continue
                choice=queries[t['video']][seq.split('+',1)[1]]
                for key in choice:
                    packed[key][seq]=unpack(row,h)
    return {k:dict(seqs=len(a),HOTA=float(h.combine_sequences(a)['HOTA'].mean()*100))
            for k,a in packed.items()}


def quantify(entry):
    from scripts.a800_face_proxy_risk import truth
    p,u=entry
    d,v=u['tasks']['BASE']['pair'],u['tasks']['BASE']['video']
    md=gaze.subset_metadata('KITTI-V2',v)
    obs=np.asarray(md['videos'][v]['observations'])
    valid=road.typed_candidates(md['videos'][v])[0]
    probe=FIRST_ATTEMPT/'measurements'/v/'flows.npz'
    with np.load(probe) as z:
        speed=z['speed']
    gt=truth(md,'KITTI-V2',v)
    base=gaze.mask_from_seal(Path(u['tasks']['BASE']['folder']),md)
    q=[road.query_group(e['query_text']) for e in md['episodes']]
    summary=defaultdict(list)
    for j,(group,kind) in enumerate(q):
        if group not in ('moving','still') or kind not in (1,2):
            continue
        sign=1 if group=='moving' else -1
        for frame in gaze.by_frame(obs).values():
            cols=frame[np.isfinite(speed[:,frame]).all(0)&(valid[frame]==kind)]
            point=road.compare(gt[j,cols],sign*speed[:2,cols])
            if point is not None:
                summary[group].append(point)
    rows={}
    for a in ARMS:
        select=gaze.mask_from_seal(Path(u['tasks'][a]['folder']),md)
        diff=select^base
        rows[a]=[int((select&diff&gt).sum()),int((base&diff&gt).sum()),int((select&diff&~gt).sum())]
    return d,v,{k:{'n':len(a),'sum':np.sum(a,axis=0).tolist()} for k,a in summary.items()},rows


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    file=OUT/'before_GT.json'
    master=read(file)
    assert not master['GT_open_attempts'] and len(master['units'])==8
    assert master['source']==sha(archive.OUT/'before_GT.json')
    units=[]
    for p,pin in master['units'].items():
        assert sha(Path(p))==pin
        z=read(Path(p))
        assert not z['GT_open_attempts'] and sha(Path(z['source']))==z['input']
        for a,t in z['tasks'].items():
            folder=Path(t['folder'])
            assert sha(folder/'predictions_seal.json')==z['receipts'][a]
            gaze.verify_predictions(folder)
        units.append((p,z))
    tasks=[u['tasks'][a] for _,u in units for a in ARMS]
    assert len(tasks)==24
    official=evaluate_many(tasks,max_workers=16,use_cache=False)
    pins={}
    for t in tasks:
        folder=Path(t['folder'])
        p=folder/'official_completion.json'
        done=read(p)
        assert done['status']=='PASS' and done['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        assert done['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        pins[str(p)]=sha(p)
    write(OUT/'official_receipts.json',dict(source=sha(file),receipts=pins))
    q={}
    for d,v in {(u['tasks']['BASE']['pair'],u['tasks']['BASE']['video']) for _,u in units}:
        episodes=gaze.subset_metadata('KITTI-V2',v)['episodes']
        grouped={}
        for e in episodes:
            grade,category=road.query_group(e['query_text'])
            keys=[]
            if category:
                keys.append({1:'car',2:'pedestrian'}[category])
            if grade in ('moving','still'):
                keys.extend([grade,'motion'])
            grouped[e['expression_id']]=keys
        q[v]=grouped
    rows,metrics,sliced,gates,swaps={},{},{},{},{}
    with ProcessPoolExecutor(8) as pool:
        detail=list(pool.map(quantify,units))
    for d in DIRECTIONS:
        cases=[u for _,u in units if u['tasks']['BASE']['pair']==d]
        assert len(cases)==4 and sum(u['calls'] for u in cases)==5228
        sliced[d],metrics[d]={},{}
        for a in ('BASE',*ARMS):
            block=[u['tasks'][a] for u in cases]
            metrics[d][a],_,error=result(block)
            assert error==0.
            sliced[d][a]=slices(block,q)
        rows[d]={v:{"auroc":r,"rows":s} for role,v,r,s in detail if role==d}
        for u in cases:
            v=u['tasks']['BASE']['video']
            rows[d][v]['HOTA']={a:result([t])[0]['HOTA'] for a,t in u['tasks'].items()}
        swaps[d]={a:np.sum([m['rows'][a] for m in rows[d].values()],axis=0).tolist() for a in ARMS}
        x,b=metrics[d]['FLOW_BOUNDS'],metrics[d]['BASE']
        gates[d]=dict(hota=x['HOTA']>b['HOTA'],association=x['AssA']>=b['AssA'],
                      motion=sliced[d]['FLOW_BOUNDS']['motion']['HOTA']>sliced[d]['BASE']['motion']['HOTA'])
    z=dict(metrics=metrics,slices=sliced,gates=gates,swaps=swaps,per_video=rows,
           first_attempt=dict(reason='string versus integer tracker category',seal=sha(FIRST_ATTEMPT/'before_GT.json'),
                              official=sha(FIRST_ATTEMPT/'official_receipts.json')),official=official,
           sensor=[read(Path(p)) for p in master['sensors']],source=sha(file),seconds=master['seconds'],
           official_sha=sha(OUT/'official_receipts.json'),GT_open_attempts=0,recompute_error=0.)
    z['first_attempt']['geometry_wall']=read(FIRST_ATTEMPT/'before_GT.json')['seconds']
    write(PUBLIC/(NAME+'.json'),z)
    report(z)
    print('RESULT',{d:{a:x['HOTA'] for a,x in t.items()} for d,t in metrics.items()},gates,flush=True)


def report(z):
    all_metrics=('HOTA','DetRe','DetA','AssA','IDF1','rows')
    discrimination=[]
    for direction, videos in z['per_video'].items():
        for group in ('moving','still'):
            pool=[r['auroc'][group] for r in videos.values() if group in r['auroc']]
            count=sum(r['n'] for r in pool)
            foot,flow=np.sum([r['sum'] for r in pool],axis=0)/count
            discrimination.append([direction,group,count,foot,flow,flow-foot])
    message=['# KITTI 框内像素与框脚点的同人数对照',
             'C2/C5 各四段 DEV、862 表达。引用同一正式候选、每向 5,228 个已有问答。GPU 和新问答为零。'
             '固定考察运动切面，其他候选默认逐行保留。三个评测臂共享可观测支持。',
             table(['方向','臂',*all_metrics],[[d,a,*[x[k] for k in all_metrics]]
                  for d,rs in z['metrics'].items() for a,x in rs.items()]),
             table(['方向','臂','切面','表达','HOTA'],[[d,a,g,m['seqs'],m['HOTA']] for d,rs in z['slices'].items()
                  for a,ss in rs.items() for g,m in ss.items()]),
             '官方 GT 仅用于这张离线排序诊断。切面只保留同时含正负例的同帧列表。两方向使用同一物理几何和 GT，因此这一组 AUROC 相同。',
             table(['方向','切面','列表','脚点 AUROC','像素 AUROC','差'],discrimination),
             table(['方向','臂','新增真匹配','移除真匹配','新增未匹配'],
                   [[d,a,*b] for d,x in z['swaps'].items() for a,b in x.items()]),
             table(['方向','总体 HOTA 提升','AssA 不下降','动静 HOTA 提升'],
                   [[d,*['通过' if a else '未过' for a in group.values()]] for d,group in z['gates'].items()]),
             table(['录像','原物理录像候选','共同支持','滞后 1','滞后 3','CPU 秒'],
                   [[r['video'],r['candidates'],r['supported'],*r['lag_support'],r['seconds']] for r in z['sensor']]),
             '首轮类别键类型错误导致全部候选跳过，原始收据保留。修复后复用四套已封存的感知结果。几何与名单均通过半片前缀。24 套预测先封存后独立官评，生成 GT 打开、未来帧、复算误差均为 0。'
             '同支持逐录像点估计及翻转归因在机器记录。'
             f'初次双向测量与生成墙钟 {z["first_attempt"]["geometry_wall"]:.2f} 秒，含独立半片测量。复用该测量重新生成和封存用 {z["seconds"]:.2f} 秒，官评另行执行。',
             '在共享候选上，前景运动的帧内 AUROC 略高。替换名单时 C2/C5 的 HOTA 和 AssA 均下降。'
             '下一轮应优先诊断可改变人数的直接语义答复，因为同人数运动换位受到较窄的候选支撑与误保约束。',
             '同场运动补偿借鉴视频运动理解中的几何分离思路，前景和背景的测量来自本轮的固定候选。 '
             '[Geometry-Guided Camera Motion Understanding, CVPRW 2026](https://openaccess.thecvf.com/content/CVPR2026W/PVUW/html/Feng_Geometry-Guided_Camera_Motion_Understanding_in_VideoLLMs_CVPRW_2026_paper.html)',
             f'逐组输出在 `{OUT}`。 [预登记](face_kitti_foreground_flow_20261203_PROTOCOL.md)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(message)+'\n')


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[ap.parse_args().phase]()
