"""Place a verified physical motion channel in the fixed-clock source prior."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.stats import rankdata

from scripts import a800_face_kitti_projected_foot as foot
from scripts import a800_face_kitti_reply_scope as fixed
from scripts import a800_face_road_motion as road
from scripts.a800_face_observable_clock import blocks
from scripts.a800_face_kitti_tracker_type import typed_candidates

NAME = 'face_kitti_numeric_motion_20261203'
OUT = fixed.OUT.with_name(NAME)
gaze, joint, read, write, sha = fixed.gaze, fixed.joint, fixed.read, fixed.write, fixed.sha
REPORT = joint.primary.PUBLIC / NAME
ARMS = ('RAW_FIXED','COMP_FIXED','RAW_RECURSIVE','COMP_RECURSIVE')
COUNTS = ('AT_RETAIN','AT_P')
LAGS = (1,2,3,4,5,6)


def measure(obs, boxes, root, finish):
    """Measure both reference frames on the same support using visible observations."""
    @lru_cache(maxsize=10)
    def gray(t):
        with Image.open(root/f'{t:06d}.png') as image:
            return cv2.resize(np.asarray(image.convert('L')),None,fx=.5,fy=.5,
                              interpolation=cv2.INTER_AREA),image.size

    _,_,entered = blocks(obs)
    points = foot.feet(boxes)
    diagonal = np.maximum(1.,np.linalg.norm(boxes[:,2:]-boxes[:,:2],axis=1))
    frames = {f:{int(obs[i,1]):i for i in cols} for f,cols in gaze.by_frame(obs).items() if f<=finish}
    speeds = np.full((2,len(LAGS),len(obs)),np.nan)
    for f, current in frames.items():
        for i,lag in enumerate(LAGS):
            old = frames.get(f-lag)
            if not old:
                continue
            tracks = [k for k,j in current.items() if k in old and f-entered[j]>=lag]
            if not tracks:
                continue
            earlier,_ = gray(f-lag)
            latest,size = gray(f)
            matrix,_ = road.reference(earlier,latest,boxes[list(old.values())]/2,
                                      boxes[list(current.values())]/2,True)
            if matrix is None:
                continue
            past_ids = np.array([old[k] for k in tracks])
            now_ids = np.array([current[k] for k in tracks])
            initial = points[past_ids]
            homogeneous = np.column_stack((initial/2,np.ones(len(past_ids)))) @ matrix.T
            finite = abs(homogeneous[:,2])>1e-12
            adjusted = np.full_like(initial,np.nan)
            adjusted[finite] = 2*homogeneous[finite,:2]/homogeneous[finite,2,None]
            supported = np.all((initial>=0)&(initial<np.array(size))&
                               (adjusted>=0)&(adjusted<np.array(size)),axis=1)
            now_ids = now_ids[supported]
            target = points[now_ids]
            for kind, origin in enumerate((initial,adjusted)):
                speeds[kind,i,now_ids] = np.linalg.norm(target-origin[supported],axis=1)/(diagonal[now_ids]*lag)
    shared = np.isfinite(speeds[0])
    np.testing.assert_array_equal(shared,np.isfinite(speeds[1]))
    median = np.ma.median(np.ma.masked_invalid(speeds),axis=1).filled(np.nan)
    return median,shared.sum(axis=0),shared[2:].any(axis=0)


def ranks(obs, types, speed, has_long):
    out = np.zeros_like(speed)
    for cols in gaze.by_frame(obs).values():
        for category in (1,2):
            eligible = cols[(types[cols]==category)&np.isfinite(speed[:,cols]).all(axis=0)]
            if len(eligible)<2:
                continue
            percentiles = 2*(rankdata(speed[:,eligible],axis=1)-1)/(len(eligible)-1)-1
            out[:,eligible] = percentiles*np.where(has_long[eligible],1.,.5)
    return out


def sensor_unit(row):
    guard = gaze.generation_guard()
    start = perf_counter()
    c = row['unit']['case']
    v = c['evaluated_video']
    md = gaze.subset_metadata('KITTI-V2',v)['videos'][v]
    obs = np.asarray(md['observations'])
    types,_ = typed_candidates(md)
    boxes = np.array([r.split(',')[2:6] for r in md['lines']],dtype=float)
    boxes[:,2:] += boxes[:,:2]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    cutoff = int((obs[:,0].min()+obs[:,0].max())//2)
    path = OUT/'sensor'/v
    path.mkdir(exist_ok=True,parents=True)
    seal = path/'sealed.json'
    bank = path/'references.npz'
    if seal.exists():
        old = read(seal)
        assert not old['GT_open_attempts'] and sha(bank)==old['data']
        return str(path),sha(seal)
    full = measure(obs,boxes,Path(md['image_root']),int(obs[:,0].max()))
    cv2.setRNGSeed(0)
    prefix = measure(obs,boxes,Path(md['image_root']),cutoff)
    view = obs[:,0]<=cutoff
    for a,b in zip(full,prefix,strict=True):
        np.testing.assert_array_equal(a[...,view],b[...,view])
    speed,support,long = full
    normalized = ranks(obs,types,speed,long)
    np.testing.assert_array_equal(normalized[:,view],ranks(obs[view],types[view],speed[:,view],long[view]))
    assert not guard
    np.savez_compressed(bank,obs=obs,normalized=normalized,speeds=speed,support=support,long=long,types=types)
    result = dict(data=sha(bank),observations=len(obs),observed=int((support>0).sum()),
                  long=int(long.sum()),short=int(((support>0)&~long).sum()),ranked=int(np.any(normalized!=0,axis=0).sum()),
                  prefix=cutoff,GT_open_attempts=0,seconds=perf_counter()-start)
    write(seal,result)
    print(v,result,flush=True)
    return str(path),sha(seal)


def sensor():
    guard = gaze.generation_guard()
    rows = [r for r in joint.fixed.registration() if r['unit']['case']['pair']=='C2']
    assert len(rows)==4
    start = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        items = dict(pool.map(sensor_unit,rows))
    assert not guard
    write(OUT/'sensor_before_GT.json',dict(units=items,seconds=perf_counter()-start,GT_open_attempts=0,
          protocol=sha(REPORT.with_name(NAME+'_PROTOCOL.md'))))


class BrierMemory:
    """Sufficient statistics with exact subtraction for the current physical track."""
    def __init__(self):
        self.total = np.zeros((4,2))
        self.by_track = defaultdict(lambda:np.zeros((4,2)))
        self.seen = set()

    def weight(self, tracks):
        local = np.stack([self.total-self.by_track[k] for k in tracks],axis=1)
        numerator,precision = local[...,0],local[...,1]
        return np.clip((.5+numerator)/(1.+precision),0.,1.)

    def observe(self,q,track,group,base,tilted,reply):
        name = q,track
        if name in self.seen:
            return False
        self.seen.add(name)
        delta = tilted-base
        sufficient = np.array([delta*(reply-base),delta**2])
        self.total[group] += sufficient
        self.by_track[track][group] += sufficient
        return True


def mixed_margin(base, shift, weight):
    """Stable log-odds of the convex probability mixture."""
    add = np.broadcast_to(shift,base.shape)
    q = np.broadcast_to(weight,base.shape)
    result = base.astype(float,copy=True)
    full = (q==1)&(add!=0)
    result[full] += add[full]
    partial = (q>0)&(q<1)&(add!=0)
    original, tilted, w = base[partial],base[partial]+add[partial],q[partial]
    old,new = np.log1p(-w),np.log(w)
    pos = np.logaddexp(old-np.logaddexp(0,-original),new-np.logaddexp(0,-tilted))
    neg = np.logaddexp(old-np.logaddexp(0,original),new-np.logaddexp(0,tilted))
    result[partial] = pos-neg
    return result


def contract():
    original = np.array([[1.,-2.,300.,-300.,.1]])
    shifted = np.array([[1.5,2.,-2.,2.,0.]])
    weights = np.array([[0.,1.,.3,.6,.5]])
    mixed = mixed_margin(original,shifted,weights)
    np.testing.assert_allclose(expit(mixed),
                               expit(original)*(1-weights)+expit(original+shifted)*weights)
    np.testing.assert_array_equal(mixed[0,[0,4]],original[0,[0,4]])
    assert np.isfinite(mixed).all()
    prior = BrierMemory()
    assert prior.observe(1,7,0,.1,.8,1.)
    assert not prior.observe(1,7,0,.1,.8,0.)
    np.testing.assert_array_equal(prior.weight([7])[:,0],[.5]*4)
    np.testing.assert_allclose(prior.weight([8])[0,0],(.5+.7*.9)/(1+.7**2))
    data = np.array([[1.,2.,8.,4.],[3.,1.,2.,8.]])
    obs = np.array([[0,2],[0,3],[0,4],[1,4]])
    np.testing.assert_array_equal(ranks(obs,np.array([1,1,2,1]),data,np.array([True,False,True,True])),
                                  [[-1,.5,0,0],[1,-.5,0,0]])
    print('PASS stable mixture, exact track exclusion, first support and matched rank',flush=True)


class NumericClock(fixed.FixedAddressClock):
    def __init__(self, *args, sensors, **kwargs):
        super().__init__(*args, **kwargs)
        self.sensors = sensors
        policy = self.arm.removeprefix('FULL_')
        assert policy in ARMS
        self.kind = int(policy.startswith('COMP'))
        self.recursive = policy.endswith('RECURSIVE')
        self.history = BrierMemory()
        self.direction = np.array([1 if g=='moving' else -1 if g=='still' else 0 for g in self.groups])
        self.groups_for_fit = 2*(self.direction<0)+np.maximum(self.category-1,0)

    def step(self, frame, tracks, boxes, features, valid, margin, ask):
        ids, normalized = self.sensors[frame]
        np.testing.assert_array_equal(tracks,ids)
        nudge = (2*self.direction[:,None]*normalized[self.kind][None,:] *
                 (self.category[:,None]==self.types[frame]))
        enabled = nudge!=0
        if self.recursive:
            weights = self.history.weight(tracks)[self.groups_for_fit]
            adjusted = mixed_margin(margin,nudge,weights).astype(margin.dtype)
        else:
            weights = np.ones_like(margin)
            adjusted = (margin+nudge).astype(margin.dtype)
        self.forecast = enabled,margin,nudge,adjusted,weights
        self.allocation_audit.update(shifted_cells=int(np.count_nonzero(adjusted!=margin)),
                                     candidate_cells=int(enabled.sum()))
        return super().step(frame,tracks,boxes,features,valid,adjusted,ask)

    def local_evidence(self, frame, tracks, q, k, y):
        active, margin, nudge, used, weights = self.forecast
        take = active[q,k]
        for i,j,reply in zip(q[take],k[take],y[take],strict=True):
            raw = float(expit(np.float64(margin[i,j])))
            geom = float(expit(np.float64(margin[i,j])+nudge[i,j]))
            influence = float(expit(np.float64(used[i,j])))
            group = int(self.groups_for_fit[i])
            learned = self.history.observe(int(i),int(tracks[j]),group,raw,geom,reply)
            if learned:
                name = f'group_{group}_'
                self.allocation_audit.update({name+'n':1,name+'weight':float(weights[i,j]),
                     name+'original_error':float((raw-reply)**2),name+'active_error':float((influence-reply)**2),
                     name+'full_error':float((geom-reply)**2)})
        return super().local_evidence(frame,tracks,q,k,y)


def verified_sensors(v,obs,setup):
    p = OUT/'sensor'/v
    source = OUT/'sensor_before_GT.json'
    master = read(source)
    receipt = read(p/'sealed.json')
    assert master['units'][str(p)]==sha(p/'sealed.json') and not receipt['GT_open_attempts']
    data = p/'references.npz'
    assert receipt['data']==sha(data)
    with np.load(data) as z:
        np.testing.assert_array_equal(z['obs'],obs)
        channels,types = z['normalized'],z['types']
    out = {}
    for f,indices in gaze.by_frame(obs).items():
        np.testing.assert_array_equal(types[indices],setup['types'][f])
        out[f] = obs[indices,1],channels[:,indices]
    return out,receipt


def unit(job):
    arm,row,source_pin = job
    guard = gaze.generation_guard()
    start = perf_counter()
    c = row['unit']['case']
    d,v = c['pair'],c['evaluated_video']
    base,md,obs,setup,ledger,src,old,_ = fixed.books(row,source_pin)
    setup['sensors'],sensor_stamp = verified_sensors(v,obs,setup)
    root = OUT/'units'/d/v/arm
    root.mkdir(exist_ok=True,parents=True)
    pin = root/'sealed.json'
    if pin.exists():
        r = read(pin)
        assert r['source']==source_pin and r['sensor']==sensor_stamp['data'] and not r['GT_open_attempts']
        for t in r['tasks']:
            gaze.verify_predictions(Path(t['folder']))
        assert not guard
        return str(root),sha(pin)
    physical = fixed.parent.OUT/'projected'/d/v/'RETAIN_at_P'
    targets = dict(P=old,RETAIN=base['tasks'][0],RETAIN_AT_P=dict(base['tasks'][0],folder=str(physical),method='RETAIN_AT_P'))
    count_donor = {k:gaze.mask_from_seal(Path(t['folder']),md) for k,t in targets.items() if k!='RETAIN_AT_P'}
    altered,raw,fresh,stats,audit = joint.replay(row,root,setup,journal=ledger,arm='FULL_'+arm,ranker=NumericClock)
    assert not fresh and stats['actual_calls']==len(ledger)
    end = sensor_stamp['prefix']
    cut_mask = obs[:,0]<=end
    preview,prefix_order,fresh,_,_ = joint.replay(
        row,root,setup,journal=ledger,cutoff=end,arm='FULL_'+arm,ranker=NumericClock)
    assert not fresh
    np.testing.assert_array_equal(altered[:,cut_mask],preview)
    np.testing.assert_array_equal(raw[:,cut_mask],prefix_order[:,cut_mask])
    order = fixed.operational_order(raw,altered,obs)
    np.testing.assert_array_equal(fixed.project_framewise(order,altered,obs),altered)
    output = {arm:altered}
    for name,donor in count_donor.items():
        aligned = fixed.project_framewise(order,donor,obs)
        for indices in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(aligned[:,indices].sum(axis=1),donor[:,indices].sum(axis=1))
        output[f'{arm}_AT_{name}'] = aligned
    assert not guard
    tasks = []
    for method,mask in output.items():
        path = root/method
        gaze.seal_mask(path,md,mask.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],method=method,GT_open_attempts=0)
        gaze.verify_predictions(path)
        tasks.append(dict(folder=str(path),pair=d,video=v,method=method))
    write(pin,dict(tasks=tasks,source=source_pin,sensor=sensor_stamp['data'],
                   GT_open_attempts=len(guard),calls=len(ledger),stats=stats,
                   audit=audit,controls={k:dict(t,method=k) for k,t in targets.items()},
                   native_difference=int(np.count_nonzero(altered!=count_donor['RETAIN'])),
                   seconds=perf_counter()-start))
    print(d,v,arm,'touched',audit['shifted_cells'],'changes',int(np.count_nonzero(altered!=count_donor['RETAIN'])),
          round(perf_counter()-start,1),flush=True)
    return str(root),sha(pin)


def replay():
    guard = gaze.generation_guard()
    assert len(read(OUT/'sensor_before_GT.json')['units'])==4
    source = fixed.parent.OUT/'before_GT.json'
    parent = read(source)
    jobs = []
    for row in joint.fixed.registration():
        c = row['unit']['case']
        p = fixed.parent.OUT/'units'/c['pair']/c['evaluated_video']/fixed.parent.ARM
        jobs.extend((arm,row,parent['units'][str(p)]) for arm in ARMS)
    jobs.sort(key=lambda item:-item[1]['calls'])
    start = perf_counter()
    with ProcessPoolExecutor(32) as pool:
        pins = dict(pool.map(unit,jobs))
    tasks = [t for p in pins for t in read(Path(p)/'sealed.json')['tasks']]
    assert len(pins)==32 and len(tasks)==96 and not guard
    write(OUT/'predictions_before_eval.json',dict(units=pins,tasks=tasks,source=sha(source),
          sensor=sha(OUT/'sensor_before_GT.json'),seconds=perf_counter()-start,GT_open_attempts=0))


def membership_audit(master):
    from scripts.a800_face_proxy_risk import truth

    inputs = fixed.parent.OUT/'before_GT.json'
    archived = read(inputs)
    assert sha(inputs)==master['source']
    unit_totals, ceilings = {}, {}
    for inp in joint.fixed.registration():
        c = inp['unit']['case']
        d,v = c['pair'],c['evaluated_video']
        source = fixed.parent.OUT/'units'/d/v/fixed.parent.ARM
        original,md,obs,setup,_,_,_,_ = fixed.books(inp,archived['units'][str(source)])
        sensors,_ = verified_sensors(v,obs,setup)
        parent = gaze.mask_from_seal(Path(original['tasks'][0]['folder']),md)
        y = truth(md,c['target'],v)
        pairs = gaze.by_frame(obs)
        q_motion = np.isin(setup['groups'],('moving','still'))
        q_groups = {'motion':q_motion,'other':~q_motion}
        allowed = np.zeros_like(parent)
        for f, cols in pairs.items():
            allowed[:,cols] = (q_motion[:,None] & (np.array(setup['category'])[:,None]==setup['types'][f]) &
                                (sensors[f][1][1]!=0))
        ceilings[f'{d}/{v}'] = sum(int(np.minimum((allowed[:,ix]&~parent[:,ix]&y[:,ix]).sum(1),
                                                (allowed[:,ix]&parent[:,ix]&~y[:,ix]).sum(1)).sum())
                                   for ix in pairs.values())
        for arm in ARMS:
            p = OUT/'units'/d/v/arm
            assert sha(p/'sealed.json')==master['units'][str(p)]
            task = next(t for t in read(p/'sealed.json')['tasks'] if t['method']==arm+'_AT_RETAIN')
            mask = gaze.mask_from_seal(Path(task['folder']),md)
            delta = {}
            for name,take in q_groups.items():
                new, lost = mask[take]&~parent[take],parent[take]&~mask[take]
                real = y[take]
                support = allowed[take]
                delta[name] = dict(added=int(new.sum()),removed=int(lost.sum()),added_true=int((new&real).sum()),
                                   removed_true=int((lost&real).sum()),
                                   outside_sensor=int(((new|lost)&~support).sum()))
            unit_totals[f'{d}/{v}/{arm}'] = delta
    return unit_totals,ceilings


def motion_only_hota(groups):
    """Combine sealed official sequences with the perturbation confined to motion queries."""
    import csv
    from scripts.analyze_pf_video_uncertainty import HOTA, unpack

    selector = set()
    for row in joint.fixed.registration():
        c = row['unit']['case']
        qfile = Path(c['temporal_queries'])
        assert sha(qfile)==c['temporal_queries_sha256']
        selector.update(c['evaluated_video']+'+'+q['query_id'] for q in read(qfile)['queries']
                        if road.query_group(q['query_text'])[0] in ('moving','still'))
    metric = HOTA({'PRINT_CONFIG':False})
    results = {}
    for d,methods in groups.items():
        for suffix in ('','_AT_RETAIN','_AT_P'):
            base_key = 'RETAIN_AT_P' if suffix=='_AT_P' else 'RETAIN'
            group = {}
            for alternate,key in ((False,base_key),(True,'COMP_RECURSIVE'+suffix)):
                for t in methods[key]:
                    detail = Path(t['folder'])/'results/pedestrian_detailed.csv'
                    with detail.open() as f:
                        for r in csv.DictReader(f):
                            s = r['seq']
                            if s!='COMBINED' and (s in selector)==alternate:
                                assert s not in group
                                group[s] = unpack(r,metric)
            assert len(group)==862
            results[d,suffix or 'native'] = float(metric.combine_sequences(group)['HOTA'].mean()*100)
    return results


def summarize():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_kitti_nomination_slices import complete_statistics
    from scripts.a800_face_measurement_tables import table

    p = OUT/'predictions_before_eval.json'
    master = read(p)
    bank = OUT/'sensor_before_GT.json'
    assert master['sensor']==sha(bank) and not master['GT_open_attempts']
    values, by_video, detail, measured = defaultdict(dict),{}, {}, defaultdict(Counter)
    groups = defaultdict(lambda:defaultdict(list))
    for path,digest in master['units'].items():
        permit = Path(path)/'sealed.json'
        assert sha(permit)==digest
        unit = read(permit)
        d,v,arm = Path(path).parts[-3:]
        assert not unit['GT_open_attempts']
        detail[f'{d}/{v}/{arm}'] = dict(path=str(permit),sha=digest,seconds=unit['seconds'],
                                       calls=unit['calls'],native_difference=unit['native_difference'])
        measured[d,arm].update(unit['audit'])
        for task in unit['tasks']:
            groups[d][task['method']].append(task)
        if arm==ARMS[0]:
            for name,t in unit['controls'].items():
                gaze.verify_predictions(Path(t['folder']))
                groups[d][name].append(t)
    eval_record = OUT/'official_summary.json'
    if eval_record.exists():
        archived = read(eval_record)
        assert archived['predictions']==sha(p)
        official = archived['official']
    else:
        official = evaluate_many(master['tasks'],max_workers=20,use_cache=False)
        write(eval_record,dict(predictions=sha(p),official=official))
    slices,proofs = complete_statistics([t for ms in groups.values() for jobs in ms.values() for t in jobs])
    names = ('P','RETAIN','RETAIN_AT_P',*(f'{a}_{b}' if b else a for a in ARMS for b in ('',*COUNTS)))
    rows, judge = [], {}
    for d,arms in sorted(groups.items()):
        for a in names:
            jobs = arms[a]
            assert len({x['video'] for x in jobs})==4
            score,_,error = result(jobs)
            assert error==0 and abs(score['HOTA']-slices[d,'ALL'][a]['HOTA'])<1e-9
            values[d][a] = score
            by_video[f'{d}/{a}'] = {t['video']:result([t])[0]['HOTA'] for t in jobs}
            rows.append([d,a,*[score[k] for k in ('HOTA','DetA','AssA','IDF1','rows')]])
        h = lambda a: values[d][a]['HOTA']
        judge[d] = {label:h(a)>max(h(old),h(raw)) for label,a,old,raw in (
            ('native','COMP_RECURSIVE','RETAIN','RAW_RECURSIVE'),
            ('at_retain','COMP_RECURSIVE_AT_RETAIN','RETAIN','RAW_RECURSIVE_AT_RETAIN'),
            ('at_p','COMP_RECURSIVE_AT_P','RETAIN_AT_P','RAW_RECURSIVE_AT_P'))}
    sensors = {Path(k).name:read(Path(k)/'sealed.json') for k in read(bank)['units']}
    checks = []
    for (d,arm),c in sorted(measured.items()):
        for group,key in enumerate(('moving/car','moving/pedestrian','still/car','still/pedestrian')):
            m = f'group_{group}_'
            count = c[m+'n']
            scores = [c[m+k]/count if count else None for k in
                      ('weight','original_error','full_error','active_error')]
            checks.append([d,arm,key,count,*scores])
    passed = all(all(part.values()) for part in judge.values())
    doc = '# KITTI 数值运动观测与跨轨留出校准\n\n'
    doc += f"晋级条件{'全部满足' if passed else '未全部满足'}。固定原有 10,456 次答复，新增 GPU 与教师为 0。四个录像的传感器与每臂回放均验证了半视频前缀。96 套新预测先封存，生成 GT 打开 0，官方复算误差 0.0。\n\n"
    doc += table(['方向','方法','HOTA','DetA','AssA','IDF1','行数'],rows)
    doc += '\n\n'+table(['视频','全候选','几何可见','只获短间隔','获长间隔','产生非零排序分','几何 CPU 秒'],
                             [[v,*[s[k] for k in ('observations','observed','short','long','ranked','seconds')]]
                              for v,s in sorted(sensors.items())])
    doc += '\n\n'+table(['方向','方法','分组','首答数','平均权重','源 Brier','全校正 Brier','所用 Brier'],checks)
    main = ('RETAIN','RAW_RECURSIVE_AT_RETAIN','COMP_FIXED_AT_RETAIN','COMP_RECURSIVE_AT_RETAIN')
    doc += '\n\n'+table(['方向','固定人数切面','表达数',*main],
                             [[d,g,s['RETAIN']['expressions'],*[s[k]['HOTA'] for k in main]]
                              for (d,g),s in sorted(slices.items()) if g!='ALL'])
    membership,headroom = membership_audit(master)
    group_rows = defaultdict(Counter)
    for key, data in membership.items():
        d,_,arm = key.split('/')
        for name,counts in data.items():
            group_rows[d,arm,name].update(counts)
    doc += '\n\n'+table(['方向','臂','查询','加入行','移除行','真加入','真移除','数值直接支持范围外的变动'],
                             [[d,a,g,*[n[k] for k in ('added','removed','added_true','removed_true','outside_sensor')]]
                              for (d,a,g),n in sorted(group_rows.items())])
    doc += '\n\n名单行归因固定 RETAIN 人数。数值直接支持定义为同类、动静表达且补偿秩非零。'
    doc += '机器记录另外给出该支持范围内的理想真值替换容量，只作离线逐帧匹配诊断。'
    scoped = motion_only_hota(groups)
    doc += '\n\n'+table(['方向','人数','仅动静序列使用新读出 HOTA'],
                             [[d,k,s] for (d,k),s in sorted(scoped.items())])
    doc += '\n\n此补充统计按既有文本中的动静查询选整条序列，再精确合并两组已经官评的序列。用于定量归因跨表述传播，不参与本轮晋级。'
    doc += f"\n\n传感器提取的并行 CPU 墙钟 {read(bank)['seconds']:.3f} 秒，四臂和前缀验证的并行回放墙钟 {master['seconds']:.3f} 秒。回放从封存的冻结分数、视觉特征和原问题开始。KITTI 只有四个物理录像，机器记录提供单视频点估计。\n\n"
    doc += f'[预登记]({NAME}_PROTOCOL.md) · [机器记录]({NAME}.json)\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(metrics=values,by_video=by_video,
          slices={f'{d}/{g}':s for (d,g),s in slices.items()},per_arm=detail,official=official,
          checks=checks,sensor=sensors,official_detail_hashes=proofs,passed=passed,gates=judge,
          membership=membership,same_count_row_headroom=headroom,
          motion_only={f'{d}/{k}':s for (d,k),s in scoped.items()},
          before_eval=sha(p),GT_open_attempts=0,teacher_calls=0,GPU_calls=0,
          runtime=dict(geometry=read(bank)['seconds'],replay=master['seconds'])))
    print(judge,[(d,{k:round(v[k]['HOTA'],6) for k in names}) for d,v in values.items()],flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','sensor','replay','summarize'))
    globals()[p.parse_args().phase]()
