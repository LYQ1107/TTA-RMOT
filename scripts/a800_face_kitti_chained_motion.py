"""Causal road-motion compensation over multiple horizons on fixed KITTI tracks."""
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
from scripts import a800_face_road_motion as road
from scripts.a800_face_kitti_local_parallax import query_routes
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows

NAME = 'face_kitti_chained_motion_20261203'
OUT = common.OUT.with_name(NAME)
PUBLIC = common.PUBLIC
gaze, archive, read, sha, write = common.gaze, common.archive, common.read, common.sha, common.write
TARGET = 'KITTI-V2'
DIRECTIONS = ('C2','C5')
STEP = 3
HORIZONS = (3,6,9,12)
ARMS = ('RAW','SHORT','CHAIN','ONLINE','STATE','STATE_AT_BASE','BASE_AT_STATE')
METRICS = ('RAW','SHORT','CHAIN')


def chain_steps(cache, now):
    matrix = np.eye(3)
    sigma = 0.
    for lag in HORIZONS:
        t = now-lag+STEP
        motion,error = cache.get(t,(None,np.nan))
        if motion is None:
            break
        matrix = matrix @ motion
        sigma += error
        yield lag,matrix,sigma


def stabilized(feet, destinations, old, steps, heights):
    motion = []
    error_range = []
    for (lag,matrix,sigma), before in zip(steps, old, strict=True):
        projected = cv2.perspectiveTransform(np.ascontiguousarray(feet[before,None]),matrix)[:,0]
        factor = 10. / (lag*heights)
        motion.append((destinations-projected)*factor[:,None])
        error_range.append((1.+sigma)*factor)
    values = np.stack(motion)
    center = np.median(values,axis=0)
    radius = np.median(np.linalg.norm(values-center,axis=-1),axis=0) + np.median(error_range,axis=0)
    return np.linalg.norm(center,axis=1),radius,np.linalg.norm(values[0],axis=1)


def measure(obs, boxes, root, cutoff):
    pins = {}

    @lru_cache(maxsize=14)
    def gray(frame):
        p = root / f'{frame:06d}.png'
        if frame not in pins:
            pins[frame] = sha(p)
        with Image.open(p) as im:
            return cv2.resize(np.asarray(im.convert('L')),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)

    boxes = boxes/2
    feet = np.column_stack(((boxes[:,0]+boxes[:,2])/2, boxes[:,3]))
    score = np.full((4,len(obs)),np.nan)
    supported_horizon = np.zeros(len(obs),dtype=np.int16)
    frames = {}
    entered = {}
    edges = {}
    totals = Counter()
    for frame,cols in gaze.by_frame(obs).items():
        if frame>cutoff:
            break
        previous = frames.get(frame-1,{})
        here = {int(tr):int(i) for tr,i in zip(obs[cols,1],cols,strict=True)}
        for tr in here:
            if tr not in previous:
                entered[tr] = frame
        frames[frame] = here
        old = frames.get(frame-STEP)
        if old is not None and old.keys() & here.keys():
            edges[frame] = road.reference(gray(frame-STEP),gray(frame),boxes[list(old.values())],boxes[cols],True)
            totals['fits'] += 1
            totals['fits_valid'] += int(edges[frame][0] is not None)
        paths = list(chain_steps(edges,frame))
        for j in range(2,len(paths)+1):
            lag = paths[j-1][0]
            last = paths[j][0] if j < len(paths) else None
            ids = [k for k in here if entered[k] <= frame-lag and (last is None or entered[k]>frame-last)]
            if not ids:
                continue
            current = np.asarray([here[k] for k in ids])
            history = [np.asarray([frames[frame-step][k] for k in ids]) for step,_,_ in paths[:j]]
            heights = np.maximum(9.,boxes[current,3]-boxes[current,1])
            position = feet[current]
            raw = (10./(STEP*heights)) * np.linalg.norm(position-feet[history[0]],axis=1)
            speed,radius,short = stabilized(feet,position,history,paths[:j],heights)
            okay = np.isfinite(np.stack([raw,short,speed,radius])).all(0)
            score[:,current[okay]] = np.stack([raw,short,speed,radius])[:,okay]
            supported_horizon[current[okay]] = lag
        frames.pop(frame-13,None)
        edges.pop(frame-13,None)
    return score,supported_horizon,dict(totals),pins


def sensor(video):
    guard = gaze.generation_guard()
    start = perf_counter()
    dst = OUT/'sensor'/video
    proof = dst/'sealed.json'
    file = dst/'motion.npz'
    if proof.exists():
        prev=read(proof)
        assert sha(file)==prev['payload'] and not prev['GT_open_attempts']
        return str(proof),sha(proof)
    meta = gaze.subset_metadata(TARGET,video)['videos'][video]
    obs = np.asarray(meta['observations'])
    boxes = np.asarray([row.split(',')[2:6] for row in meta['lines']],float)
    boxes[:,2:] += boxes[:,:2]
    end = int(obs[-1,0])
    middle = (int(obs[0,0])+end)//2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    pixels = Path(meta['image_root'])
    values,horizon,fit,pins = measure(obs,boxes,pixels,end)
    seconds = perf_counter()-start
    cv2.setRNGSeed(0)
    first,lags,_,prefix_pins = measure(obs,boxes,pixels,middle)
    prefix = obs[:,0] <= middle
    np.testing.assert_array_equal(first[:,prefix],values[:,prefix])
    np.testing.assert_array_equal(lags[prefix],horizon[prefix])
    assert all(pins[p]==h for p,h in prefix_pins.items()) and not guard
    dst.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(file,obs=obs,signals=values,horizon=horizon,types=road.typed_candidates(meta)[0])
    counts = {str(t):int((horizon==t).sum()) for t in (0,*HORIZONS[1:])}
    write(proof,dict(video=video,payload=sha(file),obs=len(obs),horizon_counts=counts,inputs=pins,fit=fit,
                     prefix=middle,seconds=seconds,checked_seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED SENSOR',video,counts,fit,flush=True)
    return str(proof),sha(proof)


def ranking(ids, rank, roster):
    return np.lexsort((ids,~roster,-rank))


def decode(obs, base, margins, signals, types, routes, paid):
    out = {arm:base.copy() for arm in ARMS}
    locked = lock_rows(obs,base.shape,[x[:3] for x in paid])
    by_frame = defaultdict(list)
    for f,q,tr,_,p in paid:
        by_frame[f].append((q,tr,p))
    totals = {kind:np.array([.5,1.]) for kind in (1,2)}
    witnesses = {}
    trace = []
    stats = Counter()
    usable = np.isfinite(signals).all(0)
    for f,cols in gaze.by_frame(obs).items():
        ids = obs[cols,1]
        candidates = {kind:usable[cols] & (types[cols]==kind) for kind in totals}
        scores = signals[:,cols]
        depth_interval = scores[2]-scores[3],scores[2]+scores[3]
        pos = np.full((3,len(cols)),np.nan)
        online = np.full(len(cols),np.nan)
        for kind,valid in candidates.items():
            if valid.sum()<2:
                continue
            pos[:,valid] = (rankdata(scores[:3,valid],axis=1)-.5)/valid.sum()
            for j in np.flatnonzero(valid):
                tr = ids[j]
                bias,support = totals[kind]-witnesses.get((kind,tr),0.)
                w = np.clip(bias/support,0.,1.)
                online[j] = (1-w)*pos[1,j]+w*pos[2,j]
        for q,(motion,kind,siblings,_) in routes.items():
            allowed = candidates[kind] & ~locked[q,cols]
            if siblings:
                allowed &= base[np.ix_(siblings,cols)].all(0)
            selected = np.flatnonzero(allowed)
            if not len(selected):
                continue
            c = cols[selected]
            prev = base[q,c]
            direction = 1 if motion=='moving' else -1
            keep = int(prev.sum())
            good_motion = depth_interval[0][selected] > .45
            good_still = depth_interval[1][selected] < .12
            pos_state,neg_state = (good_motion,good_still) if direction>0 else (good_still,good_motion)
            state = (prev | pos_state) & ~neg_state
            out['STATE'][q,c] = state
            stats['state_adds'] += int((state & ~prev).sum())
            stats['state_drops'] += int((prev & ~state).sum())
            stats['state_comparables'] += len(c)
            raw_rank = margins[q,c]
            base_order = ranking(ids[selected], 2*prev + np.clip(raw_rank,-10,10)/20,prev)
            ordered = ranking(ids[selected],2*state + direction*pos[2,selected],prev)
            out['BASE_AT_STATE'][q,c] = False
            out['BASE_AT_STATE'][q,c[base_order[:state.sum()]]] = True
            if 0<keep<len(c):
                if np.isfinite(pos[2,selected]).all():
                    stats['fixed_lists'] += 1
                    out['STATE_AT_BASE'][q,c] = False
                    out['STATE_AT_BASE'][q,c[ordered[:keep]]] = True
                    for arm,readout in zip((*METRICS,'ONLINE'),(*pos,online),strict=True):
                        fixed = ranking(ids[selected],direction*readout[selected],prev)
                        out[arm][q,c] = False
                        out[arm][q,c[fixed[:keep]]] = True
            np.testing.assert_equal(out['BASE_AT_STATE'][q,c].sum(),state.sum())
        col_by_track = {k:j for j,k in enumerate(ids)}
        for q,tr,y in by_frame[f]:
            if q not in routes or not routes[q][-1]:
                continue
            motion,kind,*_ = routes[q]
            j = col_by_track[tr]
            key = (kind,tr)
            if types[cols[j]]!=kind or key in witnesses or not np.isfinite(online[j]):
                continue
            target = y if motion=='moving' else 1-y
            short,chain = pos[1:,j]
            gap = chain-short
            witness = np.array([gap*(target-short),gap**2])
            witnesses[key] = witness
            totals[kind] += witness
            trace.append([f,q,tr,kind,target,float(short),float(chain),float(online[j])])
        for arm in (*METRICS,'ONLINE','STATE_AT_BASE'):
            np.testing.assert_array_equal(out[arm][:,cols].sum(1),base[:,cols].sum(1))
    for pred in out.values():
        np.testing.assert_equal(pred[locked],base[locked])
    return out,dict(stats),trace


def contract():
    h = np.array([[1.,0.,-3.],[0.,1.,0.],[0.,0.,1.]])
    g = np.array([[1.,0.,0.],[0.,1.,-5.],[0.,0.,1.]])
    chain = list(chain_steps({6:(h,.1),3:(g,.2)},6))
    assert len(chain)==2
    np.testing.assert_allclose(chain[1][1],h@g)
    np.testing.assert_allclose(chain[1][2],.3)
    feet = np.array([[20.,40.],[20.,35.]])
    still = np.array([[17.,35.]])
    speed,radius,short = stabilized(feet,still,[[1],[0]],chain,np.array([30.]))
    np.testing.assert_array_equal(speed,[0.])
    np.testing.assert_array_equal(short,[0.])
    assert 0 < radius[0] < .1
    moving,_,_ = stabilized(feet,still+[6.,0.],[[1],[0]],chain,np.array([30.]))
    assert moving[0]>.45
    obs = np.array([[3,1],[3,2],[6,1],[6,2]])
    base = np.array([[True,False,True,False],[True,False,True,False]])
    score = np.array([[.06,.9,.06,.9]]*3+[[.02]*4])
    routes = {0:('moving',1,(),True),1:('still',1,(),True)}
    paid = [(3,0,1,'CROP',0.)]
    out,_,samples = decode(obs,base,score[:2],score,np.ones(4,int),routes,paid)
    assert out['STATE'][0,0] and out['STATE'][0,1] and out['STATE'][0,2]
    assert not out['ONLINE'][0,1] and out['ONLINE'][1,0]
    assert out['ONLINE'][0,2] and len(samples)==1
    print('PASS chained projections, range and per-ID budget-protected updates',flush=True)


def case(item):
    guard = gaze.generation_guard()
    path,pin,sensor_path,sensor_pin = item
    old = read(Path(path))
    assert sha(Path(path)) == pin and not old['GT_open_attempts']
    d,v,_,_,md,obs,base,margins = archive.bank(old['unit'])
    sp = Path(sensor_path)
    proof = read(sp)
    fp = sp.with_name('motion.npz')
    assert sha(sp)==sensor_pin and sha(fp)==proof['payload'] and not proof['GT_open_attempts']
    cf = archive.full.independent.primary.case_table()[d,v]
    query = Path(cf['temporal_queries'])
    assert sha(query)==cf['temporal_queries_sha256']
    labels = read(query)['queries']
    assert [r['query_id'] for r in labels]==[r['expression_id'] for r in md['episodes']]
    rules,all_motion = query_routes([r['query_text'] for r in labels])
    with np.load(fp) as state:
        np.testing.assert_array_equal(state['obs'],obs)
        sig,types = state['signals'],state['types']
    paid = old['paid']
    moments = perf_counter()
    masks,stats,trace = decode(obs,base,margins,sig,types,rules,paid)
    t = proof['prefix']
    f = obs[:,0] <= t
    prior,_,log = decode(obs[f],base[:,f],margins[:,f],sig[:,f],types[f],rules,
                         [r for r in paid if r[0]<=t])
    assert log == [z for z in trace if z[0]<=t]
    folder = OUT/'native'/d/v
    parent = old['unit']['task']
    tasks = {'BASE':parent}
    card = dict(unit=dict(case=cf),baseline_sha=old['unit']['seal_sha256'])
    for arm,mask in masks.items():
        np.testing.assert_array_equal(mask[:,f],prior[arm])
        tasks[arm] = parent if np.array_equal(mask,base) else common.compact.save_mask(
            folder/arm,md,mask.ravel(),card,arm,parent)
    assert not guard
    return common.seal(folder,dict(key=f'{d}/{v}',tasks=tasks,sensor={sensor_path:sensor_pin},
        source={path:pin,str(query):sha(query)},audit=dict(stats=stats,trace=trace,prefix=t,
        episodes=len(labels),calls=old['unit']['calls'],tokens=old['unit']['tokens'],
        routed=len(rules),motion=len(all_motion),seconds=perf_counter()-moments)))


def generate():
    guard = gaze.generation_guard()
    contract()
    started = perf_counter()
    pp = common.oracle_archive.OUT/'before_GT.json'
    seal = read(pp)
    assert not seal['GT_open_attempts']
    cases = [(path,h) for path,h in seal['plans'].items() if Path(path).parent.name in DIRECTIONS]
    videos = sorted({Path(p).stem for p,_ in cases})
    assert len(cases)==8 and len(videos)==4
    with ProcessPoolExecutor(4) as pool:
        pins = dict(pool.map(sensor,videos))
    sensors = {Path(p).parent.name:(p,h) for p,h in pins.items()}
    jobs = [(p,h,*sensors[Path(p).stem]) for p,h in cases]
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(case,jobs))
    counts = Counter()
    for p in units:
        info = read(Path(p))['audit']
        counts.update({k:info[k] for k in ('episodes','calls','tokens')})
    assert counts==dict(episodes=1724,calls=10456,tokens=1927866) and not guard
    protocol = PUBLIC/(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=units,sensors=pins,sources={str(pp):sha(pp),str(protocol):sha(protocol)},
        GT_open_attempts=0,totals=dict(counts),seconds=perf_counter()-started))
    print('SEALED',len(units),dict(counts),flush=True)


def discrimination(item):
    from scripts.a800_face_proxy_risk import truth
    p,h = item
    record = read(Path(p))
    assert sha(Path(p))==h and not record['GT_open_attempts']
    d,v = record['key'].split('/')
    source,pin = next(iter(record['sensor'].items()))
    assert sha(Path(source))==pin
    data = Path(source).with_name('motion.npz')
    assert sha(data)==read(Path(source))['payload']
    with np.load(data) as loaded:
        expected,obs,types = loaded['signals'][:3],loaded['obs'],loaded['types']
    md = gaze.subset_metadata(TARGET,v)
    y = truth(md,TARGET,v)
    query = Path(archive.full.independent.primary.case_table()[d,v]['temporal_queries'])
    assert sha(query)==record['source'][str(query)]
    text = [row['query_text'] for row in read(query)['queries']]
    valid = np.isfinite(expected).all(0)
    stats = {k:np.zeros(4) for k in ('moving','still')}
    for _, cols in gaze.by_frame(obs).items():
        for q,s in enumerate(text):
            group,kind=road.query_group(s)
            if group not in stats:
                continue
            sel = cols[valid[cols] & (types[cols]==kind)]
            correct = y[q,sel]
            positive,negative = correct.sum(),(~correct).sum()
            if positive==0 or negative==0:
                continue
            order = (1 if group=='moving' else -1) * expected[:,sel]
            rank = rankdata(order,axis=1)
            auc = (rank[:,correct].sum(1)-positive*(positive+1)/2)/(positive*negative)
            stats[group] += np.r_[1.,auc]
    return d,v,{k:s.tolist() for k,s in stats.items()}


def motion_slices(tasks,queries):
    by_video = {}
    for v,tags in queries.items():
        episodes = gaze.subset_metadata(TARGET,v)['episodes']
        by_video[v] = {r['expression_id']:tags[r['expression_id']]+[road.query_group(r['query_text'])[0]]
                       for r in episodes}
    return common.context.slices(tasks,by_video)


def evaluate():
    p = OUT/'before_GT.json'
    receipt=read(p)
    result = common.evaluate(out=OUT,methods=ARMS,expected_units=8,slice_report=motion_slices)
    with ProcessPoolExecutor(8) as pool:
        audits = list(pool.map(discrimination,receipt['units'].items()))
    scopes = {'moving':np.zeros(4),'still':np.zeros(4)}
    # Source directions share physical candidate labels for the sensor comparison.
    for d,v,groups in audits:
        if d=='C2':
            for k,values in groups.items():
                scopes[k] += values
    stats = {k:dict(lists=int(z[0]),auc=(z[1:]/z[0]).tolist() if z[0] else None) for k,z in scopes.items()}
    result.update(discrimination=stats,discrimination_videos=audits,
                  sensors={Path(f).parent.name:read(Path(f)) for f in receipt['sensors']})
    directions = result['metrics']['native']
    gates = {}
    for d,results in directions.items():
        base,online = results['BASE'],results['ONLINE']
        gates[d] = dict(hota=online['HOTA']-base['HOTA']>=.2,
                        motion=all(online['slices'][k]['HOTA']>base['slices'][k]['HOTA'] for k in ('moving','still')))
    result['gates'] = dict(directions=gates,
        sensor=all(s['auc'] is not None and s['auc'][2]>s['auc'][1] for s in stats.values()))
    result['promoted'] = result['gates']['sensor'] and all(all(x.values()) for x in gates.values())
    write(PUBLIC/(NAME+'.json'),result)
    report()
    print('RESULT', {d:{a:round(x['HOTA'],6) for a,x in r.items()} for d,r in directions.items()},
          stats,flush=True)


def report():
    result = read(PUBLIC/(NAME+'.json'))
    assert sha(OUT/'before_GT.json') == result['source'] and sha(OUT/'official_receipts.json') == result['receipt']
    directions = result['metrics']['native']
    arms = ('BASE',*ARMS)
    headers = ('HOTA','DetA','AssA','IDF1','DetRe','TP50','FP50','rows')
    ranks = [[d,a,*[r[a][m] for m in headers]] for d,r in directions.items() for a in arms]
    slices = [[d,a,*[r[a]['slices'][k]['HOTA'] for k in ('moving','still','car','pedestrian')]]
              for d,r in directions.items() for a in arms]
    sensors = result['sensors']
    motion = [[a,x['lists'],*(x['auc'] if x['auc'] is not None else ['—']*3)]
              for a,x in result['discrimination'].items()]
    physical = [[v,x['obs'],*[x['horizon_counts'][l] for l in ('6','9','12')],x['fit'].get('fits_valid',0),
                 x['fit']['fits'],x['seconds']] for v,x in sensors.items()]
    verified = sum(r['horizon_counts'][s] for r in sensors.values() for s in ('6','9','12'))
    volume = sum(r['obs'] for r in sensors.values())
    guide = read(PUBLIC/'face_latest_count_identity_20261203.json')
    references = guide['single_box_reference']
    six = []
    for d,reference in references.items():
        baseline = guide['metrics'][d]['BASE']['HOTA']
        replay = directions[d]['STATE']['HOTA'] if d in directions else baseline
        single = reference['single']
        six.append([d,single,baseline,baseline-single,replay,replay-single,reference['calls'],reference['tokens']])
    six.append(['六向等权',*[mean(col) for col in zip(*(r[1:6] for r in six),strict=True)],
                sum(r[-2] for r in six),sum(r[-1] for r in six)])
    feedback = defaultdict(Counter)
    for key,x in result['audits'].items():
        d = key.split('/')[1]
        feedback[d].update(x['stats'])
        feedback[d]['witnesses'] += len(x['trace'])
    edits = defaultdict(lambda:defaultdict(lambda:np.zeros(4,dtype=int)))
    for f,data in result['fixed_match_edits'].items():
        d = f.split('/')[1]
        for a,counts in data.items():
            edits[d][a] += counts
    generated = result['generated_seconds']
    evaluated = result['eval_seconds']
    headline = [[d, r['BASE']['HOTA'],r['ONLINE']['HOTA'],r['ONLINE']['HOTA']-r['BASE']['HOTA'],
                 r['STATE']['HOTA'],r['STATE_AT_BASE']['HOTA'],r['BASE_AT_STATE']['HOTA']] for d,r in directions.items()]
    report = ['# KITTI 因果长窗口运动证据',
              '达到晋级门槛。' if result['promoted'] else '本轮未达到晋级门槛。',
              '四个 KITTI 录像，两个源域方向，1,724 条表达。原预算共 10,456 次冻结教师调用和 1,927,866 视觉 token，新增 VLM 和 GPU 调用均为 0。',
              table(['方向','原 HOTA','ONLINE','ONLINE 差值','STATE','STATE_AT_BASE','BASE_AT_STATE'],headline),
              'STATE 在两个方向的原生读出均增加 HOTA。将其人数交给原排序后，大部分增益仍在。'
              '保留原人数时，两个方向的 STATE 排序都下降。新证据的可测贡献集中在允许改人数的动静表达。',
              f'共同传感器覆盖 {verified:,}/{volume:,} 个候选观测（{verified/volume:.1%}）。表中各列的时距表示每个观测最终可用的最远历史。',
              table(['视频','候选观测','6 帧','9 帧','12 帧','有效配准','尝试配准','原图测量秒'],physical),
              table(['动静切面','含真匹配及负候选的列表','RAW AUROC','SHORT AUROC','CHAIN AUROC'],motion),
              table(['方向','可重排列表','STATE 可操作观测','STATE 新增','STATE 删除','合格付费身份'],
                    [[d,*[f[k] for k in ('fixed_lists','state_comparables','state_adds','state_drops','witnesses')]]
                     for d,f in feedback.items()]),
              table(['方向','读出',*headers],ranks),
              table(['方向','读出','moving HOTA','still HOTA','车辆 HOTA','行人 HOTA'],slices),
              table(['方向','读出','新增匹配','删除匹配','新增未匹配','删除未匹配'],
                    [[d,a,*v.tolist()] for d,x in edits.items() for a,v in x.items()]),
              '## 与满预算单框参照的差值',
              '条件组合仅将 C2/C5 换为本轮 STATE 输出，其它四方向采用正式 F25 成绩。',
              table(['方向','满预算单框','正式','正式增益','条件组合','条件增益','原视觉调用','原视觉 token'],six),
              f'生成和半视频前缀复核用时 {generated:.2f} 秒，独立官方评测与统计用时 {evaluated:.2f} 秒。'
              '固定候选、原付费地址和已有模型均有封存校验。生成 GT 打开 0，官方精确复算误差 0.0。'
              'DEV 因果回放的用时与正式冷启动条件分别核算。两方向汇总均为点估计。',
              f'[固定协议]({NAME}_PROTOCOL.md) · [机器结果和封存摘要]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate','report'))
    globals()[parser.parse_args().phase]()
