"""Test independently validated causal perspective axes for absolute-side queries."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts import a800_face_causal_duplicate_audit as upstream
from scripts import a800_face_formal_reader_crossed as formal
from scripts.a800_face_kitti_epipolar_motion import flow
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_latest_count_identity import visible_age
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_road_motion import in_background

NAME='face_kitti_ego_axis_20261204'
OUT=Path('/dev/shm')/NAME
run, crossed, previous=formal.run,formal.crossed,formal.previous
read,write,sha,pinned,verified=formal.read,formal.write,formal.sha,formal.pinned,formal.verified
PUBLIC=run.PUBLIC
PROTOCOL=PUBLIC/f'{NAME}_PROTOCOL.md'
AXES=('IMAGE','LANE','CONSENSUS','MIRROR')
ARMS=(*AXES,'CONSENSUS_AT_ACTIVE','ACTIVE_AT_CONSENSUS')
MISS=np.array([np.nan]*3)


def intersection(points,directions,side,w,h,tol,minimum):
    """Fit normalized line residuals with a disjoint two-sided validation split."""
    n=len(points)
    norm=np.linalg.norm(directions,axis=1)
    if n<8 or (norm<=0).any():
        return MISS.copy()
    normals=directions[:,[1,0]]*np.array([1.,-1.])/norm[:,None]
    bias=(normals*points).sum(1)
    checks=np.arange(n)%4==0
    left=np.flatnonzero(~checks&(side<0))
    right=np.flatnonzero(~checks&(side>0))
    if min(len(left),len(right))<2 or any(np.count_nonzero(checks&(side==k))<minimum for k in (-1,1)):
        return MISS.copy()
    left=left[np.linspace(0,len(left)-1,min(len(left),18)).astype(int)]
    right=right[np.linspace(0,len(right)-1,min(len(right),18)).astype(int)]
    u,v=np.meshgrid(left,right)
    a=normals[u.ravel()]
    b=normals[v.ravel()]
    x0,x1=bias[u.ravel()],bias[v.ravel()]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    okay=np.abs(det)>.10
    if not okay.any():
        return MISS.copy()
    p=np.c_[x0*b[:,1]-a[:,1]*x1,a[:,0]*x1-x0*b[:,0]][okay]/det[okay,None]
    allowed=((p>=[.2*w,.24*h])&(p<=[.8*w,.68*h])).all(1)
    p=p[allowed]
    if not len(p):
        return MISS.copy()
    checked=np.abs(normals[~checks]@p.T-bias[~checks,None])
    good=checked<=tol
    count=good.sum(0)
    residual=np.minimum(checked,tol).sum(0)
    take=np.lexsort((p[:,1],p[:,0],residual,-count))[0]
    train=np.flatnonzero(~checks)[good[:,take]]
    if any(np.count_nonzero(side[train]==k)<2 for k in (-1,1)):
        return MISS.copy()
    fit,_,rank,_=np.linalg.lstsq(normals[train],bias[train],rcond=None)
    if rank!=2 or not ((fit>=[.2*w,.24*h])&(fit<=[.8*w,.68*h])).all():
        return MISS.copy()
    err=np.abs(normals@fit-bias)
    contributions=[]
    for k in (-1,1):
        e=err[checks&(side==k)]
        if np.count_nonzero(e<=tol)<minimum or np.median(e)>tol:
            return MISS.copy()
        contributions.append(float(np.median(e)))
    return np.r_[fit,max(contributions)]


def background_mask(shape,boxes):
    h,w=shape
    mask=np.zeros(shape,np.uint8)
    mask[round(.50*h):]=255
    for x,y,xx,yy in boxes.astype(int):
        mask[max(0,y-2):min(h,yy+3),max(0,x-2):min(w,xx+3)]=0
    return mask


def lines(gray,boxes):
    h,w=gray.shape
    mask=background_mask(gray.shape,boxes)
    borders=cv2.Canny(gray,55,145)
    found=cv2.HoughLinesP(cv2.bitwise_and(borders,mask),1,np.pi/180,16,minLineLength=18,maxLineGap=5)
    if found is None:
        return MISS.copy()
    points=found[:,0,:2].astype(float)
    dx=found[:,0,2:].astype(float)-points
    span=np.hypot(dx[:,0],dx[:,1])
    with np.errstate(divide='ignore',invalid='ignore'):
        slope=dx[:,0]/dx[:,1]
        bottom=points[:,0]+slope*(h-1-points[:,1])
    membership=np.where((slope<0)&(bottom>=.05*w)&(bottom<=.47*w),-1,
                        np.where((slope>0)&(bottom>=.53*w)&(bottom<=.95*w),1,0))
    keep=(membership!=0)&(np.abs(slope)>=.25)&(np.abs(slope)<=4.)&(span>=18)
    # Sort geometrically before reserving every fourth line for verification.
    valid=np.flatnonzero(keep)
    order=valid[np.lexsort((points[valid,1],points[valid,0],bottom[valid]))]
    return intersection(points[order],dx[order],membership[order],w,h,2.5,1)


def focus(earlier,current,boxes_earlier,boxes_current):
    h,w=current.shape
    points=cv2.goodFeaturesToTrack(earlier,260,.012,5,mask=background_mask(earlier.shape,boxes_earlier))
    if points is None or len(points)<12:
        return MISS.copy()
    a=points[:,0]
    b,keep=flow(earlier,current,a)
    d=b-a
    speed=np.linalg.norm(d,axis=1)
    keep &= (speed>=.55)&(speed<=35.)&(b[:,1]>=.46*h)&(b[:,1]<h)&(b[:,0]>=0)&(b[:,0]<w)
    keep &= in_background(b,boxes_current)
    d,b=d[keep],b[keep]
    side=np.where(b[:,0]<.5*w,-1,1)
    order=np.lexsort((b[:,1],b[:,0]))
    estimate=intersection(b[order],d[order],side[order],w,h,6.,2)
    if np.isfinite(estimate).all():
        # A forward camera implies expansion for background points below the focus.
        cosine=((b-estimate[:2])*d).sum(1)
        if np.mean(cosine>0)<.75:
            return MISS.copy()
    return estimate


def measure(frames,boxes,load,cut):
    data={}
    for t,ix in frames.items():
        if t>cut:
            break
        gray=load(t)
        h,w=gray.shape
        l=lines(gray,boxes[ix])
        f=MISS.copy()
        if t>=3 and t-3 in frames:
            before=load(t-3)
            f=focus(before,gray,boxes[frames[t-3]],boxes[ix])
        data[t]=np.r_[w,h,l,f]
    return data


def classify(boxes,info):
    w,h,lx,ly,_,fx,fy,_=info
    out=np.zeros((len(AXES),len(boxes)),dtype=np.int8)
    if not np.isfinite(info).all() or abs(lx-fx)>.06*w or abs(ly-fy)>.10*h:
        return out
    vx,vy=.5*(lx+fx),.5*(ly+fy)
    foot=boxes[:,3]
    margin=max(2.,.5*abs(lx-fx))
    mid=.5*w
    for i,(x,y) in enumerate(((mid,vy),(lx,ly),(vx,vy),(w-vx,vy))):
        axis=mid+(x-mid)*(h-foot)/(h-y)
        eligible=foot>max(ly,vy)
        pos=boxes[:,0]>axis+margin
        neg=boxes[:,2]<axis-margin
        out[i]=np.where(eligible,pos.astype(np.int8)-neg.astype(np.int8),0)
    return out


def sensor(video):
    guard=run.gaze.generation_guard()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    start=perf_counter()
    md=run.gaze.subset_metadata('KITTI-V2',video)
    bank=md['videos'][video]
    obs=np.asarray(bank['observations'])
    boxes=np.array([l.split(',')[2:6] for l in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    boxes*=.5
    path=Path(bank['image_root'])
    frames=run.gaze.by_frame(obs)
    assets={}
    @lru_cache(maxsize=8)
    def load(t):
        f=path/f'{t:06d}.png'
        raw=f.read_bytes()
        assets[str(f)]=sha256(raw).hexdigest()
        gray=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        return cv2.resize(gray,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    data=measure(frames,boxes,load,int(obs[-1,0]))
    half=(int(obs[0,0])+int(obs[-1,0]))//2
    before=measure(frames,boxes,load,half)
    for k,v in before.items():
        np.testing.assert_array_equal(data[k],v)
    signs=np.zeros((len(AXES),len(obs)),dtype=np.int8)
    for f,ix in frames.items():
        signs[:,ix]=classify(boxes[ix],data[f])
    based=np.stack(list(data.values()))
    scope=dict(line_valid=int(np.isfinite(based[:,2]).sum()),flow_valid=int(np.isfinite(based[:,5]).sum()),
               frames=len(data),accepted=int(np.count_nonzero((np.abs(based[:,2]-based[:,5])<=.06*based[:,0])&
                                                               (np.abs(based[:,3]-based[:,6])<=.10*based[:,1]))),
               known=dict(zip(AXES,np.count_nonzero(signs,axis=1).tolist(),strict=True)),
               side_agree=int(((signs[0]!=0)&(signs[2]==signs[0])).sum()),
               opposite=int(((signs[0]!=0)&(signs[2]==-signs[0])).sum()))
    root=OUT/'sensor'/video
    root.mkdir(parents=True,exist_ok=True)
    payload=root/'axis.npz'
    np.savez_compressed(payload,observations=obs,values=based,frame=list(data),signs=signs)
    pin=root/'sealed.json'
    assert not guard
    write(pin,dict(data=pinned(payload),assets=assets,coverage=scope,prefix=True,
                   wall=perf_counter()-start,GT_open_attempts=0))
    print('AXIS SENSOR',video,scope,flush=True)
    return video,pinned(pin)


def mask_locked(obs,nq,paid,peers):
    events=defaultdict(list)
    for t,q,k,_,_ in paid:
        events[k,q].append(t)
    for row in peers:
        for q,_,_ in row['probabilities']:
            events[row['track'],q].append(row['t'])
    result=np.zeros((nq,len(obs)),bool)
    age=visible_age(obs)
    tracks=defaultdict(list)
    for i,(_,k) in enumerate(obs):
        tracks[int(k)].append(i)
    for (k,q),ts in events.items():
        cols=tracks[k]
        f=obs[cols,0]
        times=np.sort(ts)
        i=np.searchsorted(times,f,side='right')-1
        known=times[np.maximum(i,0)]
        result[q,cols]=(i>=0)&(f-known<10)&(known>=f-age[cols])
    return result


def edit(base,protect,types,routes,sides,moving):
    out={arm:base.copy() for arm in AXES}
    for q,(kind,want,siblings,stationary,pure) in routes.items():
        free=(types==kind)&~protect[q]
        permitted=free & (~moving if stationary else True)
        group=np.ones(len(types),bool) if pure else (base[siblings].all(0) if siblings else np.zeros(len(types),bool))
        for arm,axis in zip(AXES,sides,strict=True):
            out[arm][q]=(base[q]&~(free&(axis==-want)))|(permitted&group&(axis==want))
    for mask in out.values():
        np.testing.assert_array_equal(base[protect],mask[protect])
    return out


def contract():
    spots=np.array([[31,77],[75,79],[35,77],[16,92],[33,96],[72,100],
                    [95,110],[18,107],[83,94],[95,106],[81,92],[24,96]],dtype=float)
    vp=np.array([55,43])
    side=np.sign(spots[:,0]-55)
    got=intersection(spots,spots-vp,side,110,100,.01,1)
    np.testing.assert_allclose(got[:2],vp,atol=1e-10)
    loc=classify(np.array([[30,50,40,85],[47,50,52,60],[67,50,71,80]],float),
                 np.array([100,100,52,40,0,54,41,0]))
    assert all(z[0]==-1 and z[2]==1 for z in loc)
    failed=classify(np.ones((2,4)),np.array([100,100,52,40,0,80,60,0]))
    assert not failed.any()
    obs=np.array([[1,1],[2,1],[4,1],[12,1],[13,1]])
    locked=mask_locked(obs,1,[(1,0,1,'CROP',.9)],[])
    np.testing.assert_array_equal(locked[0],[1,1,0,0,0])
    frame=np.array([[True,False,True]])
    result=edit(frame,np.array([[True,False,False]]),np.array([1,1,2]),
                {0:(1,1,[],False,True)},np.tile([-1,1,-1],(4,1)),np.zeros(3,bool))
    assert result['CONSENSUS'].all()
    print('PASS held-out line intersection, bounded consensus, joined prefix locks and typed edits',flush=True)


def prepare():
    guard=run.gaze.generation_guard()
    contract()
    anchors=formal.OUT/'before_GT.json'
    prior=read(anchors)
    registry=crossed.OUT/'registration.json'
    ledger=crossed.PREVIOUS/'evidence_all.json'
    evidence=read(ledger)
    assert len(prior['units'])==len(evidence['units'])==148 and not prior['GT_open_attempts']
    anchors={verified(arm)['key']:arm for arm in prior['units'].items()}
    vids=sorted({key.split('/')[1] for key in anchors if key.startswith('C2/')})
    with ProcessPoolExecutor(4) as pool:
        sensors=dict(pool.map(sensor,vids))
    assert not guard and len(sensors)==4
    write(OUT/'plan.json',dict(anchors=anchors,sensors=sensors,registry=pinned(registry),evidence=pinned(ledger),
                               protocol=sha(PROTOCOL),GT_open_attempts=0))


def side_routes(texts):
    compound = formal.compound.clauses(texts)
    routes = {q: (kind, side, siblings, still, False)
              for q, (kind, side, siblings, still, _) in compound.items()}
    routes.update({q: (kind, side, [], False, True)
                   for q, (kind, side) in enumerate(formal.typed.scope(texts)) if kind})
    return routes


def geometry_unit(item):
    guard=run.gaze.generation_guard()
    start=perf_counter()
    key,refs,plan=item
    old=verified(refs)
    assert old['key']==key and not old['GT_open_attempts']
    d,v=key.split('/')
    tasks={a:old['tasks'][a] for a in ('BASE','ACTIVE_HOLD')}
    root=OUT/'predictions'/key
    if d not in ('C2','C5'):
        tasks.update({a:tasks['ACTIVE_HOLD'] for a in ARMS})
        assert not guard
        return run.official.seal(root,dict(key=key,tasks=tasks,audit=dict(reused_active=True)))
    unit=verified(plan['registry'])['units'][key]
    _,source,slots=run.addresses(unit)
    _,_,_,_,md,obs,_,margin=run.archive.bank(source['unit'])
    anchor=run.official.fair.source_mask(tasks['ACTIVE_HOLD'],old['pins']['ACTIVE_HOLD'],md)
    native=run.official.fair.source_mask(old['tasks']['ACTIVE_ROOT'],old['pins']['ACTIVE_ROOT'],md)
    tape=crossed.PREVIOUS/'evidence'/key/'sealed.json'
    evidence=verified(plan['evidence'])
    proof=verified((str(tape),evidence['units'][str(tape)]))
    payload=tape.with_name('scores.npz')
    assert sha(payload)==proof['scores']
    with np.load(payload,allow_pickle=False) as data:
        book,paid,peers=formal.pilot.make_book(slots['ACTIVE'],data['ACTIVE'],data['ACTIVE_frontier'],unit['pin']['case'],md)
    again,prob=formal.held(obs,margin,native,paid,peers,'KITTI-V2')
    np.testing.assert_array_equal(again,anchor)
    protect=mask_locked(obs,len(anchor),paid,peers)
    routes=side_routes([q['query_text'] for q in md['episodes']])
    bank=md['videos'][v]
    _,types,moving,_=formal.compound.witnesses(v,bank,obs)
    j=verified(plan['sensors'][v])
    f,h=j['data']
    assert sha(Path(f))==h and j['prefix'] and not j['GT_open_attempts']
    with np.load(f,allow_pickle=False) as z:
        assert np.array_equal(z['observations'],obs)
        sides=z['signs']
    result=edit(anchor,protect,types,routes,sides,moving)
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    before=obs[:,0]<=cut
    frozen=mask_locked(obs[before],len(anchor),[r for r in paid if r[0]<=cut],[r for r in peers if r['t']<=cut])
    np.testing.assert_array_equal(protect[:,before],frozen)
    first=edit(anchor[:,before],frozen,types[before],routes,sides[:,before],moving[before])
    for arm,m in first.items():
        np.testing.assert_array_equal(m,result[arm][:,before])
    priority=run.controls.wide_order(anchor,margin,prob,obs)
    score=priority+(1+max(map(len,run.gaze.by_frame(obs).values())))*result['CONSENSUS']
    result['CONSENSUS_AT_ACTIVE']=run.controls.project(score,anchor,protect,obs)
    result['ACTIVE_AT_CONSENSUS']=run.controls.project(priority,result['CONSENSUS'],protect,obs)
    card=dict(unit=dict(case=unit['pin']['case']),baseline_sha=old['pins']['BASE'])
    seen=[]
    for a in ARMS:
        mask=result[a]
        np.testing.assert_array_equal(mask[protect],anchor[protect])
        identical=next((k for k in seen if np.array_equal(mask,result[k])),None)
        if np.array_equal(mask,anchor):
            tasks[a]=tasks['ACTIVE_HOLD']
        elif identical is not None:
            tasks[a]=tasks[identical]
        else:
            tasks[a]=run.official.compact.save_mask(root/a,md,mask.ravel(),card,a,tasks['BASE'])
        seen.append(a)
    assert len(book)==unit['pin']['calls'] and not guard
    return run.official.seal(root,dict(key=key,tasks=tasks,source=refs[1],
                                     audit=dict(q=len(routes),pure=sum(bool(q[0]) for q in formal.typed.scope([e['query_text'] for e in md['episodes']])),protected=int(protect.sum()),
                                                rows={a:int((m!=anchor).sum()) for a,m in result.items()},
                                                sensor=j['coverage'],prefix=True,seconds=perf_counter()-start)))


def generate():
    guard=run.gaze.generation_guard()
    start=perf_counter()
    plan_path=OUT/'plan.json'
    plan=read(plan_path)
    assert plan['protocol']==sha(PROTOCOL) and not plan['GT_open_attempts']
    jobs=[(k,v,plan) for k,v in plan['anchors'].items()]
    with ProcessPoolExecutor(14) as pool:
        units=dict(pool.map(geometry_unit,jobs))
    assert len(units)==148 and not guard
    write(OUT/'before_GT.json',dict(units=units,plan=sha(plan_path),sources=dict(map(pinned,(plan_path,PROTOCOL))),
                                    totals=dict(n_queries=3506,calls=14038,tokens=2422554,GPU_calls=0),
                                    seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


@lru_cache(maxsize=4)
def strict_expressions(video):
    episodes = run.gaze.subset_metadata('KITTI-V2', video)['episodes']
    routes = side_routes([row['query_text'] for row in episodes])
    return {episodes[q]['expression_id'] for q in routes}


def strict_slices(tasks, queries):
    tagged = {
        video: {expression: tags + (['strict_side'] if expression in strict_expressions(video) else [])
                for expression, tags in episodes.items()}
        for video, episodes in queries.items()
    }
    return run.official.context.slices(tasks, tagged)


def attribution(master):
    from scripts.a800_face_proxy_risk import truth

    by_video = {}
    for pin in master['units'].items():
        unit = verified(pin)
        direction, video = unit['key'].split('/')
        if direction not in ('C2', 'C5'):
            continue
        assert not unit['GT_open_attempts']
        md = run.gaze.subset_metadata('KITTI-V2', video)
        labels = truth(md, 'KITTI-V2', video)
        masks = {arm: run.official.fair.source_mask(unit['tasks'][arm], unit['pins'][arm], md)
                 for arm in ('ACTIVE_HOLD', *ARMS)}
        active = masks['ACTIVE_HOLD']
        changes = {}
        for arm in ARMS:
            add, remove = masks[arm] & ~active, active & ~masks[arm]
            values = [int(mask.sum()) for mask in (add & labels, remove & labels, add & ~labels, remove & ~labels)]
            assert sum(values) == unit['audit']['rows'][arm]
            changes[arm] = values
        by_video[unit['key']] = changes
    return by_video


def evaluate():
    path=OUT/'before_GT.json'
    master=read(path)
    assert master['plan']==sha(OUT/'plan.json') and not master['GT_open_attempts']
    order=[verified(v)['key'] for v in read(previous.OUT/'before_GT.json')['units'].items()]
    compare=(('CONSENSUS','ACTIVE_HOLD'),('CONSENSUS','IMAGE'),('CONSENSUS','MIRROR'),
             ('CONSENSUS_AT_ACTIVE','ACTIVE_HOLD'),('CONSENSUS','ACTIVE_AT_CONSENSUS'))
    run_report=run.official.evaluate(OUT,methods=ARMS,expected_units=148,comparisons=compare,
                                     unit_order=order,slice_report=strict_slices,aggregate_existing=(OUT/'official_receipts.json').exists())
    metrics=run_report['metrics']['native']
    baseline=read(PUBLIC/(formal.NAME+'.json'))['scores']['metrics']['native']
    assert all(metrics[d][a]['HOTA']==baseline[d][a]['HOTA'] for d in metrics for a in ('BASE','ACTIVE_HOLD'))
    pcheck={}
    for d in ('C2','C5'):
        m=metrics[d]
        pcheck[d]=dict(native=m['CONSENSUS']['HOTA']>=max(m['IMAGE']['HOTA'],m['ACTIVE_HOLD']['HOTA'])+.15,
                       fixed=m['CONSENSUS_AT_ACTIVE']['HOTA']>m['ACTIVE_HOLD']['HOTA'] and
                       m['CONSENSUS']['HOTA']>m['ACTIVE_AT_CONSENSUS']['HOTA'])
    macro={a:float(np.mean([z[a]['HOTA'] for z in metrics.values()])) for a in ('BASE','ACTIVE_HOLD',*ARMS)}
    pins=read(OUT/'plan.json')['sensors']
    coverage={v:verified(ref)['coverage'] for v,ref in pins.items()}
    assessment_path=OUT/'assessment.json'
    if assessment_path.exists() and (OUT/'official_receipts.json').exists():
        original = read(assessment_path)['report']
        if original['official'].get('total_tasks') is not None:
            run_report['initial_evaluation'] = {field: original[field] for field in ('official','eval_seconds')}
        elif 'initial_evaluation' in original:
            run_report['initial_evaluation'] = original['initial_evaluation']
    doc=dict(macro=macro,gates=pcheck,coverage=coverage,edits_vs_active=attribution(master),report=run_report)
    write(OUT/'assessment.json',doc)
    axes=('BASE','ACTIVE_HOLD',*ARMS)
    receipt=read(OUT/'official_receipts.json')
    lines=['# 道路消失方向与 KITTI 左右判断',
           '两向 KITTI 使用四个完整物理视频。六向 148 单元和 3,506 表达完成官方汇总。'
           '新增教师和 GPU 调用均为 0，生成 GT 打开 0。',
           table(['方向',*axes],[[d,*[z[a]['HOTA'] for a in axes]] for d,z in metrics.items()]
                 +[['六向宏',*[macro[a] for a in axes]]]),
           table(['视频','帧','斜线有效','背景流有效','两者同意','传统侧与新轴相反'],
                 [[v,*[c[k] for k in ('frames','line_valid','flow_valid','accepted','opposite')]] for v,c in coverage.items()]),
           f'官评精确复算误差 0.0，新增独立官评 {len(receipt["files"])} 套。半段因果重放通过。'
           f' [预登记]({PROTOCOL.name}) · [全部指标与收据]({NAME}.json)']
    (OUT/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
    print('AXIS RESULT',macro,pcheck,coverage,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('contract','prepare','generate','evaluate'))
    globals()[parser.parse_args().step]()
