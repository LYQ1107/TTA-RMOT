"""Follow exclusive foreground into current overlap and test referring rank ownership."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_dance_outfit_posterior as outfit
from scripts.a800_face_kitti_epipolar_motion import flow
from scripts.a800_face_measurement_tables import table

NAME = 'face_dance_occlusion_ownership_20261203'
OUT = outfit.OUT.with_name(NAME)
PUBLIC = common.PUBLIC
order = outfit.order
gaze, read, sha, write = outfit.gaze, outfit.read, outfit.sha, outfit.write
ARMS = ('VELOCITY', 'BACKGROUND', 'DIRECT', 'CHAIN')
COMPARISONS = order.COMPARISONS


def box_iou(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    area = lambda x: np.maximum(x[:, 2:] - x[:, :2], 0).prod(axis=1)
    overlap = np.maximum(hi-lo, 0).prod(axis=2)
    return overlap / np.maximum(area(a)[:, None] + area(b)[None, :] - overlap, 1e-12)


def geometry(meta, video):
    bank = meta['videos'][video]
    raw = np.array([line.split(',')[:6] for line in bank['lines']], float)
    obs = np.array(bank['observations'])
    np.testing.assert_array_equal(raw[:, :2], obs)
    boxes = raw[:, 2:6]
    boxes[:, 2:] += boxes[:, :2]
    return obs, boxes


def opportunities(obs, boxes, limit):
    frames, current_runs, last = {}, {}, None
    for time, ix in gaze.by_frame(obs).items():
        if time > limit:
            break
        ix = ix[np.argsort(obs[ix, 1], kind='stable')]
        tracks = obs[ix, 1]
        pre = current_runs if last == time-1 else {}
        current_runs = {k: pre.get(k, time) for k in tracks}
        scores = box_iou(boxes[ix], boxes[ix])
        np.fill_diagonal(scores, -1)
        rival = scores.argmax(axis=1)
        for j, k in enumerate(rival):
            if k <= j or rival[k] != j or scores[j, k] < .25:
                continue
            ii, jj = tracks[[j, k]]
            anchor, predecessor = None, None
            oldest = max(current_runs[ii]+2, current_runs[jj]+2, time-16)
            for start in range(time-3, oldest-1, -1):
                index, isolation = frames[start]
                if max(isolation[ii], isolation[jj]) <= .10:
                    earlier = frames[start-2][0]
                    anchor, predecessor = [index[ii], index[jj]], [earlier[ii], earlier[jj]]
                    break
            yield dict(time=int(time), current=ix[[j, k]].tolist(), anchor=anchor, predecessor=predecessor,
                       overlap=float(scores[j,k]))
        frames[time] = ({int(k):int(i) for k,i in zip(tracks,ix,strict=True)},
                        dict(zip(tracks,scores.max(1),strict=True)))
        if last is not None and last-18 in frames:
            del frames[last-18]
        last = time


def region_mask(shape, box):
    width, height = shape[1], shape[0]
    x1,y1,x2,y2 = np.clip(np.floor(box).astype(int),0,[width,height,width,height])
    m = np.zeros(shape,np.uint8)
    m[y1:y2,x1:x2] = 255
    return m


def points(gray, box, neighbors, background):
    delta = .5 if background else -.15
    extent = box[2:]-box[:2]
    region = box + delta*np.r_[-extent,extent]
    m = region_mask(gray.shape, region)
    for other in neighbors:
        m[region_mask(gray.shape,other)>0] = 0
    peaks = cv2.goodFeaturesToTrack(gray,24,.01,4,mask=m)
    return np.empty((0,2),np.float32) if peaks is None else peaks[:,0]


def projected_box(box, features, images, *, seed=0):
    if len(features)<6:
        return None, 0
    original = features
    for left,right in zip(images,images[1:]):
        following, valid = flow(left,right,features)
        valid &= (following >= 0).all(axis=1) & (following < np.array(right.shape[::-1])).all(axis=1)
        original, features = original[valid], following[valid]
        if len(features)<6:
            return None, len(features)
    cv2.setRNGSeed(seed)
    warp, inliers = cv2.estimateAffinePartial2D(original,features,method=cv2.RANSAC,ransacReprojThreshold=2.)
    if warp is None or int(inliers.sum())<max(6,.6*len(original)):
        return None, len(original)
    angle = np.degrees(np.arctan2(warp[1,0],warp[0,0]))
    scale = np.linalg.norm(warp[:,0])
    if abs(angle)>45 or not .65<=scale<=1.55:
        return None, len(original)
    corners = np.array([[x,y,1.] for x in box[[0,2]] for y in box[[1,3]]]) @ warp.T
    return np.r_[corners.min(0),corners.max(0)], int(inliers.sum())


def assign(predictions, boxes):
    if any(p is None for p in predictions):
        return None, None
    iou = box_iou(np.asarray(predictions), boxes)
    delta = iou[[0,1],[1,0]]-iou.diagonal()
    score = float(delta.mean())
    decision = 1 if score>=.10 and delta.min()>=.05 else -1 if score<=-.10 and delta.max()<=-.05 else 0
    return decision, score


def measure(obs, full_boxes, image_root, cutoff):
    cv2.setNumThreads(1)
    access = {}
    @lru_cache(maxsize=20)
    def gray(frame):
        assert frame <= cutoff
        path = image_root/f'{frame:06d}.png'
        b = path.read_bytes()
        access[str(path)] = sha256(b).hexdigest()
        with Image.open(BytesIO(b)) as handle:
            a = np.asarray(handle.convert('L'))
        return cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    boxes = full_boxes*.5
    frames = gaze.by_frame(obs)
    records = []
    for event in opportunities(obs,boxes,cutoff):
        current, anchor = event['current'],event['anchor']
        if anchor is None:
            records.append(event)
            continue
        older = event['predecessor']
        t0,t1 = int(obs[anchor[0],0]), event['time']
        tmid = (t0+t1)//2
        old, middle, new = [gray(f) for f in (t0,tmid,t1)]
        fset,bgset = [],[]
        for idx in anchor:
            others = frames[t0][frames[t0]!=idx]
            fg = points(old,boxes[idx],boxes[others],False)
            bg = points(old,boxes[idx],boxes[frames[t0]],True)
            count = min(len(fg),len(bg))
            fset.append(fg[:count])
            bgset.append(bg[:count])
        motion = boxes[anchor]-boxes[older]
        delta = (motion[:,:2]+motion[:,2:])*(t1-t0)/4
        predictions = {'VELOCITY':boxes[anchor]+np.tile(delta,(1,2))}
        quality = {}
        for arm,x,images in (('BACKGROUND',bgset,(old,middle,new)),('DIRECT',fset,(old,new)),('CHAIN',fset,(old,middle,new))):
            pred, n = zip(*(projected_box(boxes[idx],key,images) for idx,key in zip(anchor,x,strict=True)),strict=True)
            predictions[arm]=pred
            quality[arm]=list(n)
        event['assignments'] = {arm:list(assign(z,boxes[current])) for arm,z in predictions.items()}
        event['quality'] = quality
        records.append(event)
    return records,access


def contract():
    cv2.setNumThreads(1)
    box = np.array([[0.,0,10,10],[6.,0,16,10]])
    assert assign(box,box)[0]==-1 and assign(box[::-1],box)[0]==1
    assert assign([box[0],box[0]],box)==(0,0.)
    assert assign([None,box[0]],box)==(None,None)
    obs = np.array([[f,tr] for f in range(1,8) for tr in (2,5)])
    separated = np.array([[0,0,10,10],[16,0,26,10]],float)
    boxes = np.concatenate([separated]*5+[box]*2)
    events = list(opportunities(obs,boxes,7))
    assert [j['anchor'] for j in events]==[[4,5],[6,7]]
    assert list(opportunities(obs,boxes,6))==events[:1]
    without = np.ones(len(obs),bool)
    without[7] = False
    assert all(e['anchor'] is None for e in opportunities(obs[without], boxes[without], 7))
    rng = np.random.RandomState(27)
    a = cv2.GaussianBlur(rng.randint(0,255,(256,256),dtype=np.uint8),(7,7),2.)
    delta = np.array([3,2],dtype=np.float32)
    b = cv2.warpAffine(a,np.column_stack((np.eye(2),delta)),(256,256),borderMode=cv2.BORDER_REFLECT)
    samples = np.array([[x,y] for x in (96,110,125) for y in (96,110,125)],np.float32)
    moved,inliers = projected_box(np.array([90.,90,130,130]),samples,(a,b))
    assert inliers>=6
    np.testing.assert_allclose(moved,[93,92,133,132],atol=.05)
    print('PASS symmetric assignments, neutral tie, causal gap reset, and physical pixel translation',flush=True)


def sensor_unit(video):
    guard = gaze.generation_guard()
    md = gaze.subset_metadata('Dance',video)
    obs,boxes = geometry(md,video)
    root = Path(md['videos'][video]['image_root'])
    dest = OUT/'sensor'/(video+'.json')
    bank_sha = sha256(obs.tobytes()+boxes.tobytes()).hexdigest()
    if dest.exists():
        use = read(dest)
        assert use['bank']==bank_sha and not use['GT_open_attempts']
        return video,str(dest),sha(dest)
    stop = (int(obs[0,0])+int(obs[-1,0]))//2
    start = perf_counter()
    events, frames = measure(obs,boxes,root,int(obs[-1,0]))
    seconds = perf_counter()-start
    first, pinned = measure(obs,boxes,root,stop)
    assert first==[record for record in events if record['time']<=stop]
    assert all(frames[path]==pin for path,pin in pinned.items())
    assert not guard
    write(dest,dict(video=video,bank=bank_sha,events=events,image_files=frames,prefix_last_frame=stop,
                    sensor_seconds=seconds,GT_open_attempts=0))
    print('SENSOR',video,len(events),sum(z['anchor'] is not None for z in events),f'{seconds:.2f}s',flush=True)
    return video,str(dest),sha(dest)


def adjust(source, obs, events, answers):
    result = {arm:source.copy() for arm in ARMS}
    pre = {}
    positions = sorted(answers.items())
    idx = 0
    edits = dict.fromkeys(ARMS,0)
    for row in events:
        f = row['time']
        while idx<len(positions) and positions[idx][0]<=f:
            time, batch = positions[idx]
            for q,tr,_,_ in batch:
                pre[q,tr] = time
            idx+=1
        if row['anchor'] is None:
            continue
        i,j = row['current']
        a,b = row['anchor']
        ti,tj = obs[[i,j],1]
        start = obs[a,0]
        same = (source[:,i]>source[:,j])==(source[:,a]>source[:,b])
        eligible = np.asarray([same[q] and max(pre.get((q,ti),-1),pre.get((q,tj),-1))<=start
                               for q in range(len(source))])
        for arm,(decision,_) in row['assignments'].items():
            if decision!=1:
                continue
            result[arm][eligible,i] = source[eligible,j]
            result[arm][eligible,j] = source[eligible,i]
            edits[arm] += int(eligible.sum())
    return result, edits


def apply_one(item):
    guard = gaze.generation_guard()
    name, digest, sensor, sensor_sha = item
    src = Path(name)
    u = read(src)
    assert sha(src)==digest and not u['GT_open_attempts']
    d,v = [u['old']['P'][k] for k in ('pair','video')]
    case = outfit.independent.primary.case_table()[d,v]
    output = OUT/'native'/d/v
    saved = output/'sealed.json'
    parents = {name:digest,sensor:sensor_sha}
    s = read(Path(sensor))
    assert sha(Path(sensor))==sensor_sha and s['video']==v and not s['GT_open_attempts']
    if saved.exists():
        z=read(saved)
        assert z['source']==parents and not z['GT_open_attempts']
        return str(saved),sha(saved)
    md = gaze.subset_metadata('Dance',v)
    obs,boxes = geometry(md,v)
    assert sha256(obs.tobytes()+boxes.tobytes()).hexdigest()==s['bank']
    actions,cost = order.action_inputs(u,md)
    ranks = src.parent/'rank.npz'
    assert sha(ranks)==u['data']
    roster = {k:gaze.mask_from_seal(Path(u['old'][k]['folder']),md) for k in order.SOURCES}
    refs = {f'{a}_AT_{a}':u['old'][a] for a in order.SOURCES}|u['tasks']
    assert all(order.task_pin(u['tasks'][key])==h for key,h in u['receipts'].items())
    tasks = {f'H100_{key}':val for key,val in refs.items()}
    tasks['BASE']=refs['P_AT_P']
    card = dict(unit=dict(case=case),baseline_sha=sha(common.stamp_for(tasks['BASE'])))
    before = s['prefix_last_frame']
    keep = obs[:,0]<=before
    times = tuple(gaze.by_frame(obs).values())
    audit = {}
    start = perf_counter()
    with np.load(ranks) as archive:
        for x in order.SOURCES:
            score=archive[x]
            updated, audit[x] = adjust(score,obs,s['events'],actions[x])
            earlier, _ = adjust(score[:,keep],obs[keep],[e for e in s['events'] if e['time']<=before],actions[x])
            for arm,new in updated.items():
                np.testing.assert_array_equal(new[:,keep],earlier[arm])
                for a,b in COMPARISONS:
                    if a != x:
                        continue
                    key=f'{a}_AT_{b}'
                    ref=refs[key]
                    old=gaze.mask_from_seal(Path(ref['folder']),md)
                    res=order.order.fair.project_framewise(new,roster[b],obs)
                    np.testing.assert_array_equal(order.order.fair.project_framewise(score,roster[b],obs),old)
                    for cols in times:
                        np.testing.assert_array_equal(old[:,cols].sum(1),res[:,cols].sum(1))
                    label=f'{arm}_{key}'
                    tasks[label] = (ref if np.array_equal(res,old)
                                    else common.compact.save_mask(output/label,md,res.ravel(),card,label,ref))
    assert not guard
    f,h=common.seal(output,dict(key=f'{d}/{v}',source=parents,tasks=tasks,cost=cost,
                                 audit=dict(swaps=audit,seconds=perf_counter()-start)))
    print('SEALED',d,v,flush=True)
    return f,h


def generate():
    contract()
    guard = gaze.generation_guard()
    source, stage = order.order.references(order.slices.PARENT)
    units = {}
    for name,digest in stage['units'].items():
        x = read(Path(name))
        assert sha(Path(name))==digest and not x['GT_open_attempts']
        units[name,digest] = x['old']['P']['video']
    assert len(units)==50 and len(set(units.values()))==25
    start = perf_counter()
    with ProcessPoolExecutor(12,mp_context=get_context('spawn')) as pool:
        sources={v:(p,h) for v,p,h in pool.map(sensor_unit,sorted(set(units.values())))}
        built=dict(pool.map(apply_one,[(*key,*sources[v]) for key,v in sorted(units.items())]))
    master=dict(sources={str(source):sha(source),**dict(sources.values())},
                sensors=dict(sources.values()),units=built, seconds=perf_counter()-start,
                totals=dict(videos=25,units=50,expressions=850,visual_calls=1766),GT_open_attempts=0)
    assert not guard and len(built)==50
    write(OUT/'before_GT.json',master)
    print('SEALED ALL',len(built),flush=True)


def physical_identity(meta, video):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs
    from collections import defaultdict

    obs,boxes = geometry(meta,video)
    frames = gaze.by_frame(obs)
    annotations = defaultdict(dict)
    for q in meta['episodes']:
        for f,instances in load_eval_gt(gt_root('Dance'),video,q['expression_id']).items():
            for k,box in instances:
                rect=tuple(box)
                if k in annotations[f]:
                    assert annotations[f][k]==rect
                annotations[f][k]=rect
    assigned = np.full(len(obs),-1)
    for time, frame in annotations.items():
        if time not in frames:
            continue
        rows=frames[time]
        targets=sorted(frame.items())
        possible=matched_pairs(box_iou(boxes[rows],np.asarray([b for k,b in targets])),list(range(len(rows))))
        for j,k in possible.items():
            assigned[rows[j]]=targets[k][0]
    return assigned


def physical_direction(first, last):
    a={x:i for i,x in enumerate(first) if x>=0}
    b={x:i for i,x in enumerate(last) if x>=0}
    joint = a.keys() & b.keys()
    signs = {1 if a[k]!=b[k] else -1 for k in joint}
    return (signs.pop(),len(joint)) if len(signs)==1 else (0,len(joint))


def physical_results(item):
    filename,pin=item
    sensor = read(Path(filename))
    assert sha(Path(filename))==pin and not sensor['GT_open_attempts']
    v=sensor['video']
    metadata=gaze.subset_metadata('Dance',v)
    ids=physical_identity(metadata,v)
    output={}
    rows=[]
    for z in sensor['events']:
        if z['anchor'] is None:
            continue
        earlier,latest=ids[z['anchor']],ids[z['current']]
        outcome,n=physical_direction(earlier,latest)
        if not outcome:
            continue
        values={arm:pair[0] for arm,pair in z['assignments'].items()}
        rows.append(dict(frame=z['time'],anchor=z['anchor'],current=z['current'],strict=n==2,overlap=z['overlap'],
                         actual=outcome,proposals=values))
    fields=('total','correct','swap','repair','false_swap','abstain')
    for tag in ('ALL','STRICT','COMMON','HEAVY_OVERLAP'):
        group=rows
        if tag=='STRICT':
            group=[z for z in rows if z['strict']]
        elif tag=='COMMON':
            group=[z for z in rows if all(a is not None for a in z['proposals'].values())]
        elif tag=='HEAVY_OVERLAP':
            group=[z for z in rows if z['overlap']>=.5]
        counts = {}
        for arm in ('RETAIN',*ARMS):
            actions = [-1 if arm=='RETAIN' else z['proposals'][arm] for z in group]
            outcomes = [z['actual'] for z in group]
            counts[arm]=np.array([len(group),sum((a or -1)==b for a,b in zip(actions,outcomes,strict=True)),
                                  sum(a==1 for a in actions),sum(a==b==1 for a,b in zip(actions,outcomes,strict=True)),
                                  sum(a==1 and b==-1 for a,b in zip(actions,outcomes,strict=True)),
                                  sum(not a for a in actions)])
        output[tag]=counts
    return v,dict(comparisons=output,examples=len(sensor['events']),visible_anchor=sum(x['anchor'] is not None for x in sensor['events']),
                  sensor_seconds=sensor['sensor_seconds'],image_count=len(sensor['image_files']),
                  assignment_fields=list(fields), events=rows)


def summarize_physical(master):
    with ProcessPoolExecutor(10) as pool:
        clips=dict(pool.map(physical_results,sorted(master['sensors'].items())))
    raw = list(clips.values())
    draw = np.random.RandomState(0).randint(len(raw),size=(2000,len(raw)))
    groups={}
    for tag in ('ALL','STRICT','COMMON','HEAVY_OVERLAP'):
        data=np.array([[z['comparisons'][tag][a] for a in ('RETAIN',*ARMS)] for z in raw])
        stat=data.sum(0)
        values=data[draw].sum(1)
        acc=np.divide(values[:,:,1],values[:,:,0],out=np.full(values.shape[:2],np.nan),where=values[:,:,0]>0)
        summarize={}
        for i,a in enumerate(('RETAIN',*ARMS)):
            out=dict(zip(raw[0]['assignment_fields'],stat[i].tolist(),strict=True))
            diff=acc[:,i]-acc[:,0]
            out['rate']=out['correct']/out['total'] if out['total'] else None
            out['paired_delta_ci_vs_RETAIN']=(np.quantile(diff[np.isfinite(diff)],[.025,.975]).tolist()
                                                if np.isfinite(diff).any() else None)
            summarize[a]=out
        groups[tag]=summarize
    return clips,groups


def evaluate():
    p=OUT/'before_GT.json'
    master=read(p)
    assert len(master['units'])==50 and len(master['sensors'])==25 and not master['GT_open_attempts']
    contrasts=[(f'{a}_{x}_AT_{z}',f'H100_{x}_AT_{z}') for a in ARMS for x,z in COMPARISONS]
    contrasts += [(f'{a}_P_AT_{z}',f'{a}_{z}_AT_{z}') for a in ('H100',*ARMS) for z in order.CONTROLS]
    contrasts += [(f'{a}_P_AT_P',f'{a}_{z}_AT_P') for a in ('H100',*ARMS) for z in order.CONTROLS]
    result=common.evaluate(OUT,methods=(),expected_units=50,comparisons=contrasts)
    clips,physical=summarize_physical(master)
    scores=result['metrics']['native']
    allp=physical['ALL']
    best=allp['CHAIN']['rate']
    physical_pass=(best is not None and best-allp['RETAIN']['rate']>=.02 and best-allp['VELOCITY']['rate']>=.02
                   and best>allp['BACKGROUND']['rate'] and allp['CHAIN']['paired_delta_ci_vs_RETAIN'][0]>0)
    tracking_gate={}
    for d,z in scores.items():
        own=z['CHAIN_P_AT_P']['HOTA']
        tracking_gate[d]=dict(native=own>=z['H100_P_AT_P']['HOTA'],reciprocal=all(
            z[f'CHAIN_P_AT_{a}']['HOTA']>z[f'CHAIN_{a}_AT_{a}']['HOTA'] and
            own>z[f'CHAIN_{a}_AT_P']['HOTA'] for a in order.CONTROLS))
    reports={v:{'sensor_seconds':z['sensor_seconds'],'anchor':z['visible_anchor'],'examples':z['examples'],
                'usable':len(z['events']),'image_count':z['image_count']} for v,z in clips.items()}
    extra=PUBLIC/(NAME+'_PHYSICAL.json')
    write(extra,dict(source=sha(p),physical=physical,clips={v:dict(z,comparisons={g:{a:r.tolist()
          for a,r in vals.items()} for g,vals in z['comparisons'].items()}) for v,z in clips.items()}))
    result.update(physical_gate=physical_pass,tracking_gate=tracking_gate,physical=physical,physical_report=sha(extra),
                  promoted=physical_pass and all(all(g.values()) for g in tracking_gate.values()), sensor=reports)
    write(PUBLIC/(NAME+'.json'),result)
    rows=[[d, a, *[z[a][k] for k in ('HOTA','AssA','DetA','IDF1','rows')]]
          for d,z in scores.items() for a in z if a!='BASE']
    custody=[[tag,a,*[x[k] for k in ('total','rate','swap','repair','false_swap','abstain','paired_delta_ci_vs_RETAIN')]]
             for tag,group in physical.items() for a,x in group.items()]
    report=['# 遮挡前前景的因果身份归属',f'身份传感门槛 {physical_pass}，跟踪门槛 {tracking_gate}。25 个物理视频的前景证据、50 个方向–视频、850 查询先封存后评测。生成 GT 打开次数 0。',
            table(['范围','分支','事件数','归属准确率','提出交换','修复','误修','弃权','对原 ID 的 95% 区间'],custody),
            'HEAVY_OVERLAP 单列当前两候选框 IoU≥.5 的事后切面，不参与晋级。',
            table(['方向','读出与人数','HOTA','AssA','DetA','IDF1','预测行'],rows),
            f'独立官评复算差 0.0。回放墙钟 {result["generated_seconds"]:.2f} 秒，官评 {result["eval_seconds"]:.2f} 秒。教师和 GPU 新增 0。',
            f'[预注册]({NAME}_PROTOCOL.md) · [官方统计]({NAME}.json) · [封存后的身份明细]({NAME}_PHYSICAL.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print('RESULT', physical_pass,tracking_gate, physical['ALL'],
          {d:{a:z[f'{a}_P_AT_P']['HOTA'] for a in ('H100',*ARMS)} for d,z in scores.items()},flush=True)


ORACLES=('PHYSICAL_ORACLE','REFER_ANCHORED_ORACLE','REFER_ALL_ORACLE')


def oracle_unit(item):
    from scripts.a800_face_delayed_oracle import seal_mask
    from scripts.a800_face_stay_switch_analysis import labels

    filename,digest,physical=item
    p=Path(filename)
    assert sha(p)==digest
    u=read(p)
    d,v=u['key'].split('/')
    seal=OUT/'oracle'/d/v/'sealed.json'
    if seal.exists():
        cache=read(seal)
        assert cache['source']==digest and cache['oracle']
        return str(seal),sha(seal)
    assert not u['GT_open_attempts'] and all(sha(Path(g))==h for g,h in u['source'].items())
    f,=[Path(f) for f in u['source'] if Path(f).name=='sealed.json']
    sensor,=[Path(f) for f in u['source'] if Path(f).stem==v]
    src=read(f)
    bank=read(sensor)['events']
    md=gaze.subset_metadata('Dance',v)
    obs,truth=labels(md,'Dance',v)
    ref=u['tasks']['BASE']
    base=gaze.mask_from_seal(Path(ref['folder']),md)
    ranks=f.parent/'rank.npz'
    assert sha(ranks)==src['data'] and sha(common.stamp_for(ref))==u['pins']['BASE']
    actions,_=order.action_inputs(src,md)
    swaps=[dict(time=x['frame'],current=x['current'],anchor=x['anchor'],assignments={'CHAIN':[1,None]})
           for x in physical if x['actual']==1]
    with np.load(ranks) as archive:
        paired,_=adjust(archive['P'],obs,swaps,actions['P'])
    fixed=order.order.fair.project_framewise(paired['CHAIN'],base,obs)
    limited,full=base.copy(),base.copy()
    for pair in bank:
        i,j=pair['current']
        use=(base[:,i]!=base[:,j])&(truth[:,i]!=truth[:,j])
        for roster in (limited,full) if pair['anchor'] is not None else (full,):
            roster[use,i],roster[use,j]=truth[use,i],truth[use,j]
    tasks,edits,pins={'BASE':ref},{},{}
    for arm,roster in zip(ORACLES,(fixed,limited,full),strict=True):
        for ix in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(base[:,ix].sum(1),roster[:,ix].sum(1))
        edits[arm]=dict(added_match=int(np.count_nonzero(roster&~base&truth)),
                        lost_match=int(np.count_nonzero(base&~roster&truth)),
                        exchanged=int(np.count_nonzero(base&~roster)))
        if np.array_equal(base,roster):
            tasks[arm]=ref
        else:
            dst=seal.parent/arm
            seal_mask(dst,md,roster.ravel(),target='Dance',model=gaze.PAIRS[d][0],method=arm,
                      status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(md['episodes']),
                      extra=dict(offline_oracle_uses_GT=True,online_source_sha=digest))
            tasks[arm]=dict(pair=d,video=v,method=arm,folder=str(dst))
        pins[arm]=sha(common.stamp_for(tasks[arm]))
    write(seal,dict(oracle=True,source=digest,key=u['key'],tasks=tasks,pins=pins,edits=edits,
                    offline_gt_files=len(md['episodes'])))
    return str(seal),sha(seal)


def oracle():
    from scripts.a800_face_delayed_oracle import oracle_evaluate
    from scripts.a800_face_deferred_gaze import result

    pre=OUT/'before_GT.json'
    physical=PUBLIC/(NAME+'_PHYSICAL.json')
    primary=read(PUBLIC/(NAME+'.json'))
    assert primary['source']==read(physical)['source']==sha(pre) and primary['physical_report']==sha(physical)
    master=read(pre)
    data=read(physical)['clips']
    assert not master['GT_open_attempts'] and len(master['units'])==50 and len(data)==25
    items=[(path,h,data[read(Path(path))['key'].split('/')[1]]['events']) for path,h in master['units'].items()]
    from collections import defaultdict
    start=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        sealed=dict(pool.map(oracle_unit,items))
    evaluation=OUT/'oracle_before_eval.json'
    write(evaluation,dict(units=sealed,physical=sha(physical),source=sha(pre),ORACLE_GT=True))
    tasks=defaultdict(lambda:defaultdict(list))
    edits=defaultdict(lambda:defaultdict(Counter))
    active=[]
    for path,h in sealed.items():
        assert sha(Path(path))==h
        u=read(Path(path))
        d=u['key'].split('/')[0]
        for arm,task in u['tasks'].items():
            tasks[d][arm].append(task)
            if arm!='BASE':
                assert sha(common.stamp_for(task))==u['pins'][arm]
                edits[d][arm].update(u['edits'][arm])
                if task!=u['tasks']['BASE']:
                    active.append(task)
    print('SEALED ORACLE',len(sealed),len(active),flush=True)
    with ProcessPoolExecutor(20) as pool:
        evaluated=list(pool.map(oracle_evaluate,active))
    receipts={str(Path(p)/'official_completion.json'):sha(Path(p)/'official_completion.json') for p in evaluated}
    metrics={}
    table_rows=[]
    for d,values in tasks.items():
        metrics[d]={}
        for arm,job in values.items():
            measure,_,err=result(job)
            assert err==0.0
            metrics[d][arm]=measure
            x=edits[d][arm]
            table_rows.append([d,arm,measure['HOTA'],measure['HOTA']-metrics[d]['BASE']['HOTA'],
                               measure['AssA'],x['exchanged'],x['added_match'],x['lost_match']])
    path=PUBLIC/(NAME+'_CAPACITY.json')
    write(path,dict(seal=sha(evaluation),source=sha(pre),metrics=metrics,edits=edits,receipts=receipts,
                   wall=perf_counter()-start,oracle=True))
    report=['# 遮挡范围内的物理与指代容量','【ORACLE，仅诊断】封存后使用真值选择候选。保持原 H100 人数且不改 tracker ID。',
            table(['方向','方法','HOTA','HOTA 差','AssA','交换','新增匹配','失去匹配'],table_rows),
            f'全部 50 单元，实际新增官评 {len(receipts)} 份。差值衡量这三种真值介入的实际表现。',
            f'[另行登记]({NAME}_CAPACITY_PROTOCOL.md) · [完整记录]({NAME}_CAPACITY.json)']
    (PUBLIC/(NAME+'_CAPACITY.md')).write_text('\n\n'.join(report)+'\n')
    print('ORACLE RESULT',table_rows,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate','oracle'))
    globals()[parser.parse_args().phase]()
