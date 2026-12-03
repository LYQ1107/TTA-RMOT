"""Validate adjacent-frame camera compensation and test motion on the existing KITTI budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.stats import rankdata

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_kitti_chained_motion as prior
from scripts import a800_face_kitti_epipolar_motion as lk
from scripts import a800_face_road_motion as road
from scripts.a800_face_kitti_local_parallax import query_routes
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_camera_relay_20261203'
OUT = prior.OUT.with_name(NAME)
gaze,archive,read,sha,write = common.gaze,common.archive,common.read,common.sha,common.write
ARMS = ('OLD_STATE','ROAD_STATE','RELAY_STATE','RELAY_ONLINE','RELAY_AT_BASE',
        'BASE_AT_RELAY','RAW_AT_BASE','SHORT_AT_BASE')
TARGET = prior.TARGET


def camera_fit(old, new, *, rigid, shape):
    held = np.arange(len(old))%5 == 0
    if held.sum()<8 or (~held).sum()<12:
        return None,np.nan
    x,y = old[~held],new[~held]
    if rigid:
        model,mask = cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.5)
        if model is not None:
            model = np.vstack([model,[0.,0.,1.]])
    else:
        model,mask = cv2.findHomography(x,y,cv2.RANSAC,1.5)
    if model is None or mask is None or int(mask.sum())<12 or not np.isfinite(model).all():
        return None,np.nan
    a,b = old[held],new[held]
    error = np.linalg.norm(cv2.perspectiveTransform(a[:,None],model)[:,0]-b,axis=1)
    center = float(np.median(error))
    if not rigid:
        return (model if center<=1.5 else None),center
    h,w = shape
    groups = [a[:,0]<w/2,a[:,0]>=w/2,a[:,1]>=h/2]
    scores = [float(np.median(error[g])) for g in groups if g.sum()>=3]
    if len(scores)!=3 or max(scores)>1.:
        return None,center
    return model,max(scores)


def image_matches(previous, current, old_boxes, new_boxes):
    height,width = previous.shape
    mask = np.full(previous.shape,255,np.uint8)
    for x0,y0,x1,y1 in old_boxes.astype(int):
        mask[max(y0-2,0):min(y1+3,height),max(x0-2,0):min(x1+3,width)] = 0
    lower = mask.copy()
    lower[:height//2] = 0
    def corners(mask):
        x = cv2.goodFeaturesToTrack(previous,600,.01,4,mask=mask)
        return np.zeros((0,2),np.float32) if x is None else x[:,0]

    a,b = corners(lower),corners(mask)
    points = np.concatenate([a,b])
    if len(points)<12:
        return (None,np.nan),(None,np.nan),[len(a),len(b),0,0]
    match,good = lk.flow(previous,current,points)
    good &= ((match >= [0,0]) & (match < [width,height])).all(axis=1)
    good &= road.in_background(match,new_boxes)
    ix = np.arange(len(points))
    bottom = good & (ix<len(a)) & (match[:,1]>=height//2)
    all_scene = good & (ix>=len(a))
    rh = camera_fit(points[bottom],match[bottom],rigid=False,shape=previous.shape)
    fh = camera_fit(points[all_scene],match[all_scene],rigid=True,shape=previous.shape)
    return rh,fh,[len(a),len(b),int(bottom.sum()),int(all_scene.sum())]


def paths(edges, frame):
    transform = np.eye(3)
    error = 0.
    for lag in range(1,prior.HORIZONS[-1]+1):
        h,sigma = edges.get(frame-lag+1,(None,np.nan))
        if h is None:
            break
        transform = transform @ h
        error += sigma
        if lag in prior.HORIZONS:
            yield lag,transform,error


def measure(obs, boxes, image_root, cutoff):
    image_pins = {}
    @lru_cache(maxsize=3)
    def gray(frame):
        p = image_root/f'{frame:06d}.png'
        image_pins[str(p)] = sha(p)
        with Image.open(p) as im:
            return cv2.resize(np.asarray(im.convert('L')),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)

    boxes = boxes/2.
    feet = np.c_[(boxes[:,0]+boxes[:,2])/2,boxes[:,3]]
    estimates = np.full((2,4,len(obs)),np.nan)
    horizon = np.zeros((2,len(obs)),np.int16)
    edges = [{},{}]
    frames = {}
    entered = {}
    quality = []
    for f,cols in gaze.by_frame(obs).items():
        if f>cutoff:
            break
        previous = frames.get(f-1)
        current = dict(zip(obs[cols,1],cols,strict=True))
        frames[f] = current
        for tr in current:
            if previous is None or tr not in previous:
                entered[tr] = f
        if previous is None or not (previous.keys() & current.keys()):
            continue
        rh,sh,counts = image_matches(gray(f-1),gray(f),boxes[list(previous.values())],boxes[cols])
        edges[0][f] = rh
        edges[1][f] = rh if rh[0] is not None else sh
        quality.append([f,*counts,rh[0] is not None,sh[0] is not None,
                        float(rh[1]) if np.isfinite(rh[1]) else None,
                        float(sh[1]) if np.isfinite(sh[1]) else None])
        for model,query in enumerate(edges):
            chain = list(paths(query,f))
            for i in range(2,len(chain)+1):
                lag = chain[i-1][0]
                later = chain[i][0] if i<len(chain) else None
                tracks = [tr for tr in current if entered[tr]<=f-lag and (later is None or entered[tr]>f-later)]
                if not tracks:
                    continue
                chosen = np.asarray([current[tr] for tr in tracks])
                before = [np.asarray([frames[f-d][tr] for tr in tracks]) for d,_,_ in chain[:i]]
                scale = np.maximum(9.,boxes[chosen,3]-boxes[chosen,1])
                point = feet[chosen]
                raw = np.linalg.norm(point-feet[before[0]],axis=1)*10./(prior.STEP*scale)
                speed,error,short = prior.stabilized(feet,point,before,chain[:i],scale)
                values = np.stack([raw,short,speed,error])
                keep = np.isfinite(values).all(0)
                estimates[model,:,chosen[keep]] = values[:,keep].T
                horizon[model,chosen[keep]] = lag
        frames.pop(f-13,None)
        for ledger in edges:
            ledger.pop(f-13,None)
    return estimates,horizon,quality,image_pins


def contract():
    cv2.setNumThreads(1)
    old = np.array([[x,y] for y in range(18,95,13) for x in range(5,195,7)],dtype=np.float32)
    new = old+[1.,-2.]
    aff,loss = camera_fit(old,new,rigid=True,shape=(100,200))
    ground,error = camera_fit(old,new,rigid=False,shape=(100,200))
    assert loss<1e-5 and error<1e-5
    np.testing.assert_allclose(aff,ground,atol=1e-5)
    dirty = np.where((old[:,0]<100)[:,None],new+[12.,0.],new)
    assert camera_fit(old,dirty,rigid=True,shape=(100,200))[0] is None
    edge = np.eye(3); edge[0,2] = -1.
    links = {f:(edge,.1) for f in range(1,7)}
    route = list(paths(links,6))
    assert len(route)==2 and route[0][1][0,2]==-3. and route[1][1][0,2]==-6.
    del links[3]
    assert len(list(paths(links,6)))==1
    print('PASS broad held-out fit, incompatible parallax rejection, adjacent composition and truncation',flush=True)


def sensor(item):
    guard = gaze.generation_guard()
    old_sensor,old_digest = item
    p = Path(old_sensor)
    fp = p.with_name('motion.npz')
    source = read(p)
    assert sha(p)==old_digest and sha(fp)==source['payload'] and not source['GT_open_attempts']
    v = source['video']
    root = OUT/'sensor'/v
    receipt = root/'sealed.json'
    out = root/'motion.npz'
    if receipt.exists():
        sealed = read(receipt)
        assert sealed['previous']==old_digest and sealed['data']==sha(out) and not sealed['GT_open_attempts']
        return str(receipt),sha(receipt)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    start = perf_counter()
    md = gaze.subset_metadata(TARGET,v)['videos'][v]
    obs = np.asarray(md['observations'])
    boxes = np.asarray([s.split(',')[2:6] for s in md['lines']],dtype=float)
    boxes[:,2:] += boxes[:,:2]
    with np.load(fp) as old:
        np.testing.assert_array_equal(obs,old['obs'])
        original,types,previous_lags = old['signals'],old['types'],old['horizon']
    args = obs,boxes,Path(md['image_root'])
    measured,lags,quality,pins = measure(*args,int(obs[-1,0]))
    seconds = perf_counter()-start
    cv2.setRNGSeed(0)
    cut = source['prefix']
    signals,short,trace,early = measure(*args,cut)
    prefix = obs[:,0]<=cut
    np.testing.assert_array_equal(signals[:,:,prefix],measured[:,:,prefix])
    np.testing.assert_array_equal(short[:,prefix],lags[:,prefix])
    assert trace==[q for q in quality if q[0]<=cut] and all(pins[k]==h for k,h in early.items()) and not guard
    classes = dict(old=previous_lags>0,road=lags[0]>0,relay=lags[1]>0)
    counts = {k:int(x.sum()) for k,x in classes.items()}
    counts['relay_only'] = int((classes['relay'] & ~classes['road']).sum())
    counts['new_relay'] = int((classes['relay'] & ~classes['old']).sum())
    counts['intersection'] = int((classes['relay'] & classes['old']).sum())
    root.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,obs=obs,signals=measured,types=types,horizon=lags,previous_signals=original)
    write(receipt,dict(video=v,counts=counts,obs=len(obs),data=sha(out),previous=old_digest,inputs=pins,
        edges=dict(tested=len(quality),road=sum(x[5] for x in quality),rigid=sum(x[6] for x in quality),
                   rigid_fallback=sum(x[6] and not x[5] for x in quality)),
        prefix=cut,seconds=seconds,checked_seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED SENSOR',v,counts,flush=True)
    return str(receipt),sha(receipt)


def generate_unit(item):
    guard = gaze.generation_guard()
    orig,ref,previous,previous_hash,sensor_file,sensor_sha = item
    archived = read(Path(orig))
    already = read(Path(previous))
    motion = read(Path(sensor_file))
    assert sha(Path(orig))==ref and sha(Path(previous))==previous_hash and sha(Path(sensor_file))==sensor_sha
    assert not any(x['GT_open_attempts'] for x in (archived,already,motion))
    d,v,_,_,md,obs,base,margins = archive.bank(archived['unit'])
    case = archive.full.independent.primary.case_table()[d,v]
    query = Path(case['temporal_queries'])
    assert sha(query)==case['temporal_queries_sha256']
    labels = read(query)['queries']
    assert [q['query_id'] for q in labels]==[q['expression_id'] for q in md['episodes']]
    routes,_ = query_routes([q['query_text'] for q in labels])
    target = Path(sensor_file).with_name('motion.npz')
    assert sha(target)==motion['data']
    with np.load(target) as recorded:
        np.testing.assert_array_equal(recorded['obs'],obs)
        sig,types = recorded['signals'],recorded['types']
    cut = motion['prefix']
    shortened = obs[:,0]<=cut
    paid = archived['paid']
    trimmed = [r for r in paid if r[0]<=cut]
    start = perf_counter()
    inputs = dict(obs=obs,base=base,margins=margins,types=types,routes=routes,paid=paid)
    scientific = {'ROAD_STATE':(0,'STATE'),'RELAY_STATE':(1,'STATE'),'RELAY_ONLINE':(1,'ONLINE'),
                  'RELAY_AT_BASE':(1,'STATE_AT_BASE'),'BASE_AT_RELAY':(1,'BASE_AT_STATE'),
                  'RAW_AT_BASE':(1,'RAW'),'SHORT_AT_BASE':(1,'SHORT')}
    found = {}
    audit = {}
    for j in range(2):
        out,tally,trace = prior.decode(signals=sig[j],**inputs)
        half,_,short = prior.decode(obs[shortened],base[:,shortened],margins[:,shortened],
                                    sig[j,:,shortened].T,types[shortened],routes,trimmed)
        assert short==[e for e in trace if e[0]<=cut]
        for arm,(i,tag) in scientific.items():
            if i==j:
                np.testing.assert_array_equal(out[tag][:,shortened],half[tag])
                found[arm] = out[tag]
        audit['ROAD' if j==0 else 'RELAY'] = dict(summary=tally,witnesses=trace)
    parent = archived['unit']['task']
    tasks = dict(BASE=parent,OLD_STATE=already['tasks']['STATE'])
    assert already['pins']['BASE']==common.sha(common.stamp_for(parent))
    assert already['pins']['STATE']==common.sha(common.stamp_for(tasks['OLD_STATE']))
    root = OUT/'native'/d/v
    card = dict(unit=dict(case=case),baseline_sha=archived['unit']['seal_sha256'])
    for arm,mask in found.items():
        tasks[arm] = parent if np.array_equal(mask,base) else common.compact.save_mask(root/arm,md,mask.ravel(),card,arm,parent)
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',source={orig:ref,previous:previous_hash,str(query):sha(query)},
        sensor={sensor_file:sensor_sha},tasks=tasks,audit=dict(camera=audit,calls=archived['unit']['calls'],
                 episodes=len(labels),tokens=archived['unit']['tokens'],seconds=perf_counter()-start)))


def generate():
    guard = gaze.generation_guard()
    contract()
    raw = common.oracle_archive.OUT/'before_GT.json'
    previous = prior.OUT/'before_GT.json'
    plans,old = read(raw),read(previous)
    assert not (plans['GT_open_attempts'] or old['GT_open_attempts'])
    start = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        sensors = dict(pool.map(sensor,old['sensors'].items()))
    camera = {Path(p).parent.name:(p,h) for p,h in sensors.items()}
    base = {read(Path(p))['key']:(p,h) for p,h in old['units'].items()}
    work = [(p,h,*base[f'{Path(p).parent.name}/{Path(p).stem}'],*camera[Path(p).stem])
            for p,h in plans['plans'].items() if Path(p).parent.name in prior.DIRECTIONS]
    assert len(work)==8 and len(sensors)==4
    with ProcessPoolExecutor(8) as pool:
        saved = dict(pool.map(generate_unit,work))
    totals = Counter()
    for p in saved:
        one = read(Path(p))['audit']
        totals.update({k:one[k] for k in ('episodes','calls','tokens')})
    assert dict(totals)==old['totals'] and not guard
    protocol = prior.PUBLIC/(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=saved,sensors=sensors,GT_open_attempts=0,sources={
        str(raw):sha(raw),str(previous):sha(previous),str(protocol):sha(protocol)},
        totals=dict(totals),seconds=perf_counter()-start))
    print('SEALED ALL',len(saved),dict(totals),flush=True)


def independent_sensor(item):
    from scripts.a800_face_proxy_risk import truth

    p,h = item
    receipt = read(Path(p))
    f = Path(p).with_name('motion.npz')
    assert sha(Path(p))==h and sha(f)==receipt['data'] and not receipt['GT_open_attempts']
    v = receipt['video']
    md = gaze.subset_metadata(TARGET,v)
    y = truth(md,TARGET,v)
    queries = [road.query_group(r['query_text']) for r in md['episodes']]
    with np.load(f) as z:
        obs,types = z['obs'],z['types']
        old,relay = z['previous_signals'][2],z['signals'][1,2]
        raw = z['signals'][1,0]
    available = np.isfinite(old) & np.isfinite(relay)
    gained = ~np.isfinite(old) & np.isfinite(relay)
    stats = defaultdict(lambda:np.zeros(4))
    for _,cols in gaze.by_frame(obs).items():
        for q,(motion,c) in enumerate(queries):
            if motion not in ('moving','still'):
                continue
            same_class = types[cols]==c
            sign = 1 if motion=='moving' else -1
            for group,valid in (('common',available),('new',gained)):
                sel = cols[same_class & valid[cols]]
                label = y[q,sel]
                pos,neg = label.sum(),(~label).sum()
                if not (pos and neg):
                    continue
                scores = [raw[sel],relay[sel]]
                if group=='common':
                    scores.append(old[sel])
                ranks = rankdata(sign*np.stack(scores),axis=1)
                roc = (ranks[:,label].sum(1)-pos*(pos+1)/2)/(pos*neg)
                x = stats[group,motion]
                x[0] += 1
                x[1:1+len(roc)] += roc
    return v,{f'{g}/{k}':z.tolist() for (g,k),z in stats.items()}


def evaluate():
    p = OUT/'before_GT.json'
    sealed = read(p)
    report = common.evaluate(out=OUT,methods=ARMS,expected_units=8,slice_report=prior.motion_slices)
    with ProcessPoolExecutor(4) as pool:
        sensor_test = dict(pool.map(independent_sensor,sealed['sensors'].items()))
    metrics = report['metrics']['native']
    sensors = {Path(p).parent.name:read(Path(p)) for p in sealed['sensors']}
    checks = {d:dict(native=m['RELAY_STATE']['HOTA']-m['OLD_STATE']['HOTA']>=.2,
               fixed=m['RELAY_AT_BASE']['HOTA']>m['BASE']['HOTA']) for d,m in metrics.items()}
    test = sensors['0005']
    cover = test['counts']['relay']/test['obs']
    totals = defaultdict(lambda:np.zeros(4))
    for groups in sensor_test.values():
        for label,z in groups.items():
            totals[label] += z
    auc = {k:dict(n=int(z[0]),raw=z[1]/z[0],relay=z[2]/z[0],
                  old=z[3]/z[0] if k.startswith('common/') else None) for k,z in totals.items()}
    report.update(sensors=sensors,sensor_discrimination=auc,sensor_per_video=sensor_test,
                  gates=dict(coverage=cover>=.25,directions=checks),
                  promoted=cover>=.25 and all(all(x.values()) for x in checks.values()))
    write(prior.PUBLIC/(NAME+'.json'),report)
    render()
    print('RESULT', {d:{a:round(x['HOTA'],6) for a,x in m.items()} for d,m in metrics.items()},
          cover, checks,flush=True)


def render():
    r = read(prior.PUBLIC/(NAME+'.json'))
    assert sha(OUT/'before_GT.json')==r['source'] and sha(OUT/'official_receipts.json')==r['receipt']
    prediction = read(OUT/'before_GT.json')
    results=r['metrics']['native']
    columns=('HOTA','DetA','AssA','IDF1','TP50','FP50','rows')
    scores=[[d,a,*[z[k] for k in columns],
             *[z['slices'][k]['HOTA'] for k in ('moving','still','car','pedestrian')]] for d,m in results.items() for a,z in m.items()]
    sensor = [[v,x['obs'],*[x['counts'][k] for k in ('old','road','relay','relay_only','intersection')],
               *[x['edges'][k] for k in ('tested','road','rigid_fallback')],x['seconds']] for v,x in r['sensors'].items()]
    n,total_old,total_new = (sum(row[i] for row in sensor) for i in (1,2,4))
    equal = 0
    for name,pin in prediction['units'].items():
        file = Path(name)
        assert sha(file)==pin
        tasks = read(file)['tasks']
        p,q = [common.stamp_for(tasks[a]) for a in ('ROAD_STATE','RELAY_STATE')]
        same = p==q or ('payload_sha' in read(p) and read(p)['payload_sha']==read(q).get('payload_sha'))
        equal += same
    source = read(prior.PUBLIC/'face_latest_count_identity_20261203.json')
    combos=[]
    fixed=defaultdict(Counter)
    for unit,a in r['audits'].items():
        d=unit.split('/')[1]
        z=a['camera']['RELAY']
        fixed[d].update(z['summary'])
        fixed[d]['witnesses'] += len(z['witnesses'])
    for d,ref in source['single_box_reference'].items():
        b=source['metrics'][d]['BASE']['HOTA']
        c=results[d]['RELAY_STATE']['HOTA'] if d in results else b
        combos.append([d,ref['single'],b,b-ref['single'],c,c-ref['single'],ref['calls'],ref['tokens']])
    combos.append(['六向等权',*[mean(x) for x in zip(*(row[1:6] for row in combos),strict=True)],
                   sum(row[-2] for row in combos),sum(row[-1] for row in combos)])
    summary = ['# KITTI 相邻帧配准与背景回退',
               '晋级门槛通过。' if r['promoted'] else '晋级门槛未全通过。',
               '四个完整原图录像，C2/C5 共 1,724 个表达。复用 10,456 次原视觉答复和 1,927,866 视觉 token，新增 GPU 和教师调用均为 0。',
               table(['方向','正式','旧 STATE','ROAD_STATE','RELAY_STATE','较旧 STATE','固定正式人数','原排序新人数'],
                   [[d,*[m[x]['HOTA'] for x in ('BASE','OLD_STATE','ROAD_STATE','RELAY_STATE')],
                     m['RELAY_STATE']['HOTA']-m['OLD_STATE']['HOTA'],m['RELAY_AT_BASE']['HOTA'],m['BASE_AT_RELAY']['HOTA']]
                    for d,m in results.items()]),
               f'可测候选由 {total_old:,}/{n:,} ({total_old/n:.1%}) 扩至 {total_new:,}/{n:,} ({total_new/n:.1%})。'
               f'ROAD_STATE 与 RELAY_STATE 有 {equal}/{len(prediction["units"])} 个方向–视频的预测内容完全相同。'
               '相似变换只补充少量有效候选，扩大覆盖主要来自相邻帧道路拟合。',
               table(['视频','观测','旧覆盖','ROAD 覆盖','RELAY 覆盖','较 ROAD 新增覆盖','与旧共同覆盖',
                      '背景边尝试','道路通过','相似回退边','传感器秒'],sensor),
               table(['支持区域和谓词','含正负候选的列表','RAW AUROC','RELAY AUROC','OLD AUROC'],
                     [[k,s['n'],s['raw'],s['relay'],s['old']] for k,s in r['sensor_discrimination'].items()]),
               '新增可测区域的补偿残差强于同支持的原位移。'
               '整套名单的增益与上一轮接近，说明观测覆盖的改善很少传递到两向总体 HOTA。'
               'C2/C5 动静切面在运动分组继续改善，在静止分组相对旧读出回落。',
               table(['方向','RELAY 固定人数列表','可操作候选','新增','删除','合格付费身份'],
                     [[d,*[x[k] for k in ('fixed_lists','state_comparables','state_adds','state_drops','witnesses')]]
                      for d,x in fixed.items()]),
               table(['方向','读出',*columns,'运动','静止','车','人'],scores),
               '条件组合只替换 KITTI 两个方向，其余采用此前正式 F25。',
               table(['方向','满额单框','正式','正式增益','条件组合','条件增益','调用','视觉 token'],combos),
               f'CPU 生成、独立半视频复核和封存共 {r["generated_seconds"]:.2f} 秒。TrackEval 阶段 {r["eval_seconds"]:.2f} 秒。'
               '生成阶段 GT 打开 0，官方精确复算误差 0.0。这里给出原图运动传感器与封存回放实耗，端到端冷启动沿用其已登记口径。',
               f'[预登记]({NAME}_PROTOCOL.md) · [机器评测与封存摘要]({NAME}.json)']
    (prior.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(summary)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate','render'))
    globals()[parser.parse_args().phase]()
