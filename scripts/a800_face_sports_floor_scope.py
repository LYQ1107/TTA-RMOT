"""Read an independently measured playing surface without changing fixed MOT."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from flex_uda.active.query_entailment import SPORTS, describe
from scripts import a800_face_sports_role_readout as sports
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_crossfit import protected_projection

NAME = 'face_sports_floor_scope_20261202'
OUT = sports.OUT.with_name(NAME)
REPORT = sports.REPORT.with_name(NAME)
gaze,read,write,sha = sports.gaze,sports.read,sports.write,sports.sha
MODELS = ('INSTANT','HISTORY','RECURSIVE','HISTORY_AT_PARENT','PARENT_AT_HISTORY')
TARGET = 'SportsMOT'


def playing_surface(image, boxes):
    h,w=image.shape[:2]
    xyz=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    l=xyz[:,:,0].astype(np.float32)
    avg=cv2.boxFilter(l,-1,(5,5))
    dev=np.maximum(0,cv2.boxFilter(l*l,-1,(5,5))-avg*avg)
    seeds=np.zeros((h,w),bool)
    seeds[int(.43*h):int(.9*h),int(.2*w):int(.8*w)]=True
    for x0,y0,x1,y1 in boxes.astype(int):
        seeds[max(y0-2,0):min(y1+3,h),max(x0-2,0):min(x1+3,w)]=False
    seeds &= dev<=np.quantile(dev[seeds],.65) if seeds.any() else False
    if seeds.sum()<.04*h*w:
        return None
    ab=xyz[:,:,1:].astype(np.float32)
    index=(xyz[:,:,1]//12).astype(int)*22+xyz[:,:,2]//12
    counts=np.bincount(index[seeds],minlength=484)
    modes=np.argsort(-counts,kind='stable')[:3]
    area=np.zeros((h,w),bool)
    for k in modes[counts[modes]>=counts[modes[0]]*.18]:
        selected=seeds & (index==k)
        center=np.median(ab[selected],axis=0)
        level=float(np.median(l[selected]))
        # A broad luminance allowance keeps field lines and modest shadows connected.
        area |= (((ab-center)**2).sum(2)<=16**2) & (np.abs(l-level)<=65)
    noise=max(36.,4*float(np.quantile(dev[seeds],.9)))
    area &= dev<=noise
    mask=cv2.morphologyEx(area.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    overlap=np.bincount(labels[seeds],minlength=n)
    overlap[0]=0
    root=int(np.argmax(overlap))
    size=stats[root,cv2.CC_STAT_AREA]
    if root==0 or not .12*h*w<=size<=.88*h*w:
        return None
    region=(labels==root).astype(np.uint8)
    return cv2.distanceTransform(region,cv2.DIST_L2,3)-cv2.distanceTransform(1-region,cv2.DIST_L2,3)


def foot_votes(distance, boxes):
    h,w=distance.shape
    result=np.zeros(len(boxes),np.int8)
    for i,(x0,y0,x1,y1) in enumerate(boxes):
        width,height=x1-x0,y1-y0
        xc=(x0+x1)/2
        dx=max(2,width*.45)
        dy=max(2,height*.08)
        if not 0<=xc<w or not 0<=y1<h:
            continue
        roi=distance[max(0,int(y1-dy)):min(h,int(y1+dy)+1),max(0,int(xc-dx)):min(w,int(xc+dx)+1)]
        far=max(3.,.35*width)
        if (roi>=far).mean()>=.75:
            result[i]=1
        elif (roi<=-far).mean()>=.75:
            result[i]=-1
    return result


def measure(image, boxes, full_size):
    factor=np.array([image.shape[1]/full_size[0],image.shape[0]/full_size[1]]*2)
    coords=boxes*factor
    surface=playing_surface(image,coords)
    return (np.zeros(len(boxes),np.int8) if surface is None else foot_votes(surface,coords)),surface is not None


def scope(queries):
    tagged=[describe(q['query_text']) for q in queries]
    return [i for i,t in enumerate(tagged) if t and 'player' in t], [
        i for i,t in enumerate(tagged) if t is not None and t-SPORTS=={'player'}]


def apply(obs,base,fixed,source,visual,events,eligible,generic):
    result={k:base.copy() for k in MODELS[:3]}
    altered=np.zeros_like(base,dtype=np.int8)
    history={}
    witnessed={-1:set(),1:set()}
    posterior={-1:[2.,2.],1:[2.,2.]}
    stats=Counter()
    for f,ix in gaze.by_frame(obs).items():
        tr=obs[ix,1]
        raw=visual[ix]
        previous=history
        history={}
        streak=[]
        for k,value in zip(tr,raw,strict=True):
            last,side,count=previous.get(k,(None,0,0))
            age=count+1 if last==f-1 and side==value and value else int(value!=0)
            history[k]=(f,value,age)
            streak.append(value if age>=5 else 0)
        persistent=np.array(streak)
        ready={k:len(witnessed[k])>=4 and posterior[k][0]/sum(posterior[k])>=.70 for k in (-1,1)}
        informed=np.where(np.isin(persistent,[k for k,v in ready.items() if v]),persistent,0)
        stats.update(raw_outer=int((raw==-1).sum()),raw_inner=int((raw==1).sum()),
                     stable_outer=int((persistent==-1).sum()),stable_inner=int((persistent==1).sum()),
                     calibrated_outer=int((informed==-1).sum()),calibrated_inner=int((informed==1).sum()))
        altered[np.ix_(eligible,ix)]=persistent
        for a,sign in zip(MODELS,(raw,persistent,informed)):
            for q in eligible:
                dst=result[a][q,ix]
                free=~fixed[q,ix]
                dst[free & (sign==-1)]=False
                if q in generic and base[q,ix].any():
                    dst[free & (sign==1)]=True
                result[a][q,ix]=dst
        votes=dict(zip(tr,raw,strict=True))
        for q,k,p in events.get(f,()):
            tag=votes.get(k,0)
            if q not in generic or not tag or k in witnessed[tag]:
                continue
            p_good=p if tag==1 else 1-p
            posterior[tag][0]+=p_good
            posterior[tag][1]+=1-p_good
            witnessed[tag].add(k)
    parent=operational_order(source,base,obs)
    proposed=result['HISTORY']
    preference=operational_order(source,altered!=-1,obs)
    preferred=operational_order(preference,proposed,obs)
    assert np.array_equal(protected_projection(obs,preferred,proposed,fixed),proposed)
    result['HISTORY_AT_PARENT']=protected_projection(obs,preferred,base,fixed)
    result['PARENT_AT_HISTORY']=protected_projection(obs,parent,proposed,fixed)
    return result,stats,{t:dict(tracks=len(witnessed[t]),agreement=posterior[t][0]/sum(posterior[t])) for t in (-1,1)}


def contract():
    canvas=np.zeros((126,224,3),np.uint8)
    canvas[:45]=[10,25,180]
    canvas[45:]=[25,155,20]
    box=np.array([[50.,63.,67.,88.],[65.,15.,80.,25.]])
    signs,valid=measure(canvas,box,(224,126))
    assert valid
    np.testing.assert_array_equal(signs,[1,-1])
    obs=np.array([[f,k] for f in range(1,8) for k in (1,2)])
    nz=np.ones((1,len(obs)),bool)
    fixed=np.zeros_like(nz)
    fixed[0,-1]=1
    signs=np.tile(signs,7)
    arms,_,_=apply(obs,nz,fixed,nz.astype(float),signs,{},[0],[0])
    assert arms['HISTORY'][0,7] and not arms['HISTORY'][0,9] and arms['HISTORY'][0,-1]
    assert arms['RECURSIVE'].all()
    prefix=apply(obs[:10],nz[:,:10],fixed[:,:10],nz[:,:10],signs[:10],{},[0],[0])[0]
    assert all(np.array_equal(value[:,:10],prefix[k]) for k,value in arms.items())
    print('PASS observed playfield, five-frame history, abstention, protection and count exchange',flush=True)


def collect(video):
    start=perf_counter()
    guard=gaze.generation_guard()
    cv2.setNumThreads(1)
    md=gaze.subset_metadata(TARGET,video)
    bank=md['videos'][video]
    obs=np.asarray(bank['observations'])
    boxes=np.array([x.split(',')[2:6] for x in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    root=Path(bank['image_root'])
    dst=OUT/'observations'/video
    marker=dst/'sealed.json'
    if marker.exists():
        value=read(marker)
        assert not value['GT_open_attempts'] and sha(dst/'floor.npz')==value['data']
        return video,sha(marker)
    dst.mkdir(parents=True,exist_ok=True)
    signs=np.zeros(len(obs),np.int8)
    fcount=0
    for f,ix in gaze.by_frame(obs).items():
        path=root/f'{f:06d}.jpg'
        im=cv2.imread(str(path),cv2.IMREAD_REDUCED_COLOR_2)
        assert im is not None,path
        h,w=im.shape[:2]
        img=cv2.resize(im,(224,round(224*h/w)),interpolation=cv2.INTER_AREA)
        signs[ix],success=measure(img,boxes[ix],(bank['width'],bank['height']))
        fcount+=success
    file=dst/'floor.npz'
    np.savez_compressed(file,obs=obs,signs=signs)
    assert not guard
    write(marker,dict(data=sha(file),success_colors=fcount,frames=len(np.unique(obs[:,0])),
        inner=int((signs==1).sum()),outer=int((signs==-1).sum()),seconds=perf_counter()-start,GT_open_attempts=0))
    return video,sha(marker)


def observations():
    guard=gaze.generation_guard()
    with ProcessPoolExecutor(10) as pool:
        pins=dict(pool.map(collect,sorted(gaze.metadata(TARGET)['videos'])))
    assert len(pins)==45 and not guard
    write(OUT/'observations.json',dict(units=pins,GT_open_attempts=0))


def one(item):
    guard=gaze.generation_guard()
    t,provider,scene=item
    d,v=t['pair'],t['video']
    x=OUT/'units'/d/v
    x.mkdir(parents=True,exist_ok=True)
    pin=x/'sealed.json'
    if pin.exists():
        row=read(pin)
        assert not row['GT_open_attempts'] and row['parent_sha']==provider and row['scene_sha']==scene
        return str(x),sha(pin)
    md=gaze.subset_metadata(TARGET,v)
    obs=np.asarray(md['videos'][v]['observations'])
    s=sports.context.swap.INDEPENDENT/'units'/d/v/'sealed.json'
    assert sha(s)==provider
    parent=read(s)
    assert not parent['GT_open_attempts'] and parent['task']==t
    old=gaze.mask_from_seal(Path(t['folder']),md)
    loaded=OUT/'observations'/v/'sealed.json'
    f=loaded.with_name('floor.npz')
    assert sha(loaded)==scene and sha(f)==read(loaded)['data']
    with np.load(f) as z:
        np.testing.assert_array_equal(z['obs'],obs)
        floor=z['signs']
    ledger=Path(parent['book'])
    assert sha(ledger)==parent['answers_sha']
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    events=defaultdict(list)
    calls=defaultdict(list)
    for r in read(ledger):
        q,tr,when,p=ids[r['query_id']],r['track_id'],r['frame_id'],r['probability']
        assert max(r['causal_frames'])<=when
        events[when].append((q,tr,p))
        calls[q,tr].append((when,p))
    fixed=sports.direct_cells(obs,len(ids),calls)
    src=sports.native_scores(d,v,md)
    eligible,generic=scope(md['episodes'])
    values,usage,trust=apply(obs,old,fixed,src,floor,events,eligible,generic)
    before=obs[:,0]<=(obs[:,0].min()+obs[:,0].max())//2
    prefix=apply(obs[before],old[:,before],fixed[:,before],src[:,before],floor[before],events,eligible,generic)[0]
    arms={}
    for key,pred in values.items():
        np.testing.assert_array_equal(prefix[key],pred[:,before])
        np.testing.assert_array_equal(pred[fixed],old[fixed])
        added,dropped=int((pred&~old).sum()),int((~pred&old).sum())
        if added+dropped:
            destination=x/key
            gaze.seal_mask(destination,md,pred.ravel(),target=TARGET,model=gaze.PAIRS[d][0],
                           method=key,GT_open_attempts=len(guard))
            gaze.verify_predictions(destination)
            task=dict(pair=d,video=v,method=key,folder=str(destination))
        else:
            task=None
        arms[key]=dict(task=task,added=added,dropped=dropped)
    assert not guard
    write(pin,dict(parent=dict(t,method='PARENT'),parent_sha=provider,scene_sha=scene,arms=arms,
                   scope=[md['episodes'][i]['expression_id'] for i in eligible],
                   generic=[md['episodes'][i]['expression_id'] for i in generic],usage=usage,trust=trust,GT_open_attempts=0))
    return str(x),sha(pin)


def generate():
    guard=gaze.generation_guard()
    base=sports.context.swap.INDEPENDENT/'before_GT.json'
    s=read(base)
    scene=OUT/'observations.json'
    z=read(scene)
    assert not s['GT_open_attempts'] and not z['GT_open_attempts']
    jobs=[]
    for t in s['tasks']:
        if t['pair'] not in sports.SPORTS:
            continue
        root=base.parent/'units'/t['pair']/t['video']
        jobs.append((t,s['units'][str(root)],z['units'][t['video']]))
    with ProcessPoolExecutor(10) as pool:
        result=dict(pool.map(one,jobs))
    assert len(result)==90 and not guard
    work=[k['task'] for r in result for k in read(Path(r)/'sealed.json')['arms'].values() if k['task']]
    write(OUT/'before_GT.json',dict(units=result,tasks=work,source=sha(base),scene=sha(scene),GT_open_attempts=0))
    print(len(work),'changed sets submitted for TrackEval',flush=True)


def evaluate(*, out=OUT, destination=REPORT, modes=MODELS, primary='HISTORY',
             at_parent='HISTORY_AT_PARENT', title='SportsMOT 比赛场地与因果名单'):
    path=out/'before_GT.json'
    sealed=read(path)
    assert not sealed['GT_open_attempts']
    completion=gaze.official_part(path,out/'official.json')['official']
    methods=defaultdict(lambda:defaultdict(list))
    rows=defaultdict(list)
    for p,h in sealed['units'].items():
        receipt=Path(p)/'sealed.json'
        assert sha(receipt)==h
        r=read(receipt)
        d=r['parent']['pair']
        rows[d].append(r)
        methods[d]['PARENT'].append(r['parent'])
        for arm,a in r['arms'].items():
            methods[d][arm].append(a['task'] or r['parent'])
    metrics={}
    table_rows=[]
    decision={}
    for d,arms in sorted(methods.items()):
        values,weighted={},{}
        for name,tasks in arms.items():
            metrics_now,by_video,error=sports.result(tasks)
            assert len(tasks)==45 and error==0
            values[name]=metrics_now
            sums=defaultdict(lambda:np.zeros((2,19)))
            for v,w in by_video.items():
                sums[sports.recording(v)]+=w
            weighted[name]=np.stack([sums[k] for k in sorted(sums)])
        n=len(weighted['PARENT'])
        draw=np.random.RandomState(0).randint(n,size=(2000,n))
        ref=sports.hota(weighted['PARENT'][draw].sum(1))
        signed={}
        for name in ('PARENT',*modes):
            score=values[name]
            ci=np.quantile(sports.hota(weighted[name][draw].sum(1))-ref,[.025,.975]).tolist()
            diff=score['HOTA']-values['PARENT']['HOTA']
            signed[name]=ci
            table_rows.append([d,name,score['HOTA'],diff,*[score[k] for k in ('DetA','AssA','IDF1','TP50','FP50')],
                              f'[{ci[0]:+.4f}, {ci[1]:+.4f}]',
                              sum(r['arms'].get(name,{}).get('added',0) for r in rows[d]),
                              sum(r['arms'].get(name,{}).get('dropped',0) for r in rows[d])])
        decision[d]=(values[primary]['HOTA']-values['PARENT']['HOTA']>=.5 and signed[primary][0]>0 and
                     values[at_parent]['HOTA']>=values['PARENT']['HOTA'])
        metrics[d]=dict(full=values,interval=signed,eligible=sum(len(r['scope']) for r in rows[d]),
                        generic=sum(len(r['generic']) for r in rows[d]),clusters=n)
    acquisition=read(out/'observations.json')
    support={}
    for v,h in acquisition['units'].items():
        p=out/'observations'/v/'sealed.json'
        assert sha(p)==h
        support[v]=read(p)
    report=f'# {title}\n\n'
    report+=sports.table(['方向','读出','HOTA','相对原 F25','DetA','AssA','IDF1','TP50','FP50','配对 95% CI','增行','减行'],table_rows)
    report+='\n\n'+sports.table(['方向','解析球员表达','泛称','原录像聚类'],
                 [[d,a['eligible'],a['generic'],a['clusters']] for d,a in metrics.items()])
    report+=f"\n\n晋级门槛{'通过' if all(decision.values()) else '未通过'}。全部 90 个方向–剪辑。固定候选、原付费流和直接答复保护。生成 GT 打开、新教师和 GPU 都为零。实测口径为已有回答流上的替代读出。 [事前登记]({destination.name}_PROTOCOL.md)\n"
    destination.with_suffix('.md').write_text(report,encoding='utf-8')
    write(destination.with_suffix('.json'),dict(metrics=metrics,phase=decision,official=completion,source=sha(path),
        units=rows,pixels=support,new_teacher=0,new_GPU=0,GT_open_attempts=0))
    print(decision,[(r[:4]) for r in table_rows],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','observations','generate','evaluate'))
    globals()[p.parse_args().phase]()
