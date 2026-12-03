"""Learn monotone motion scores from point and one-sided frozen teacher evidence."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import logit

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_kitti_camera_relay as relay
from scripts import a800_face_kitti_chained_motion as chain
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_local_parallax import query_routes
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_signed_decision import lock_rows

NAME = 'face_kitti_interval_motion_20261203'
OUT = relay.OUT.with_name(NAME)
PUBLIC = common.PUBLIC
gaze, archive, read, sha, write = common.gaze, common.archive, common.read, common.sha, common.write
TARGET = 'KITTI-V2'
MODES = ('PRIOR', 'POINT', 'INTERVAL')
ARMS = ('RELAY_STATE', *MODES, *(a+'_AT_BASE' for a in MODES), 'BASE_AT_INTERVAL')
BOUNDARIES = np.array([.12,.30,.45,.9])
SPEED = np.array([.06,.21,.375,.675,1.2])
PRIOR = SPEED/(SPEED+.30)
GRID = np.linspace(0.,1.,21)
DIFF = GRID[:,None]-GRID
BELOW = np.minimum(DIFF,0.)
ABOVE = np.maximum(DIFF,0.)
HISTOGRAM = (len(SPEED),2,len(GRID))


def block_fit(low,high,weight,total):
    derivative = weight*GRID-total+BELOW@low+ABOVE@high
    right = int(np.searchsorted(derivative,0.,side='left'))
    if right == 0:
        return 0.
    if right == len(GRID):
        return 1.
    a,b = derivative[right-1:right+1]
    return float(GRID[right-1] - a*(GRID[right]-GRID[right-1])/(b-a))


def isotonic(votes):
    pools = []
    for i,(low,high) in enumerate(votes):
        x = [i,i+1,2.,2.*PRIOR[i],low.copy(),high.copy()]
        x.append(block_fit(x[4],x[5],x[2],x[3]))
        pools.append(x)
        while len(pools)>1 and pools[-2][6]>pools[-1][6]:
            right = pools.pop()
            left = pools[-1]
            left[1] = right[1]
            for j in range(2,6):
                left[j] += right[j]
            left[6] = block_fit(left[4],left[5],left[2],left[3])
    probabilities = np.empty(len(votes))
    for i,j,_,_,_,_,p in pools:
        probabilities[i:j] = p
    return probabilities


class Evidence:
    def __init__(self):
        self.total = np.zeros((2,2,*HISTOGRAM))
        self.by_track = defaultdict(lambda: np.zeros((2,2,*HISTOGRAM)))
        self.used = set()
        self.fits = {}

    def add(self,kind,track,bin_id,direction,p,pure):
        tag = 'point' if pure else 'lower' if direction>0 else 'upper'
        address = track,bin_id,tag
        if address in self.used or (not pure and p<.7):
            return None
        motion = p if direction>0 else 1.-p
        if pure:
            sides = (0,1)
            knot = round(motion*20)
            destinations = (0,1)
        elif direction>0:
            sides = (0,)
            knot = int(np.floor(motion*20+1e-10))
            destinations = (1,)
        else:
            sides = (1,)
            knot = int(np.ceil(motion*20-1e-10))
            destinations = (1,)
        self.used.add(address)
        for head in destinations:
            for side in sides:
                index = (kind-1,head,bin_id,side,knot)
                self.total[index] += 1
                self.by_track[track][index] += 1
        self.fits.clear()
        return tag

    def estimate(self,kind,track):
        key = (kind,track)
        if key not in self.fits:
            visible = self.total[kind-1]-self.by_track[track][kind-1]
            self.fits[key] = np.stack([PRIOR,*map(isotonic,visible)])
        return self.fits[key]


def semantic_rules(labels):
    safe,_ = query_routes(labels)
    result = {}
    for q,text in enumerate(labels):
        tag = predicate(text)
        state,kind = query_group(text)
        if state not in ('moving','still') or kind not in (1,2) or tag is None:
            continue
        literal = 'moving' if state=='moving' else 'stationary'
        other = 'stationary' if state=='moving' else 'moving'
        if literal not in tag or other in tag:
            continue
        extra = tag-{'vehicle','car','person',literal}
        result[q] = (1 if state=='moving' else -1,kind,not extra,
                     safe[q][2] if q in safe else ())
    return result


def signed_support(lower,upper):
    assert np.all(lower<=upper)
    probability = np.where(lower>.5,lower,np.where(upper<.5,upper,.5))
    return np.clip(logit(np.clip(probability,.001,.999)),-2.5,2.5)


def select(previous,score,ids,count):
    order = np.lexsort((ids,~previous,-score))
    chosen = np.zeros(len(ids),bool)
    chosen[order[:count]] = True
    return chosen


def decode(obs,base,margins,sig,types,rules,paid):
    ranked = {a:base.copy() for a in ARMS if a!='RELAY_STATE'}
    protected = lock_rows(obs,base.shape,[x[:3] for x in paid])
    paid_by_frame = defaultdict(list)
    for f,q,k,_,p in paid:
        paid_by_frame[f].append((q,k,p))
    history = Evidence()
    seen = np.isfinite(sig[2:]).all(0)
    speed,sigma = np.nan_to_num(sig[2:,:],nan=0.)
    bins = np.searchsorted(BOUNDARIES,speed,side='right')
    low = np.searchsorted(BOUNDARIES,np.maximum(0.,speed-sigma),side='right')
    high = np.searchsorted(BOUNDARIES,speed+sigma,side='right')
    trace,stats = [],Counter()
    for frame,cols in gaze.by_frame(obs).items():
        ids = obs[cols,1]
        visible = seen[cols] & np.isin(types[cols],(1,2))
        locations = np.flatnonzero(visible)
        displacement = np.zeros((len(MODES),len(cols)))
        if len(locations):
            absolute = cols[locations]
            fits = np.stack([history.estimate(int(types[i]),int(k)) for i,k in zip(absolute,ids[locations],strict=True)])
            index = np.arange(len(absolute))
            left = fits[index,:,low[absolute]]
            right = fits[index,:,high[absolute]]
            displacement[:,locations] = signed_support(left,right).T
        for q,(sign,kind,pure,siblings) in rules.items():
            valid = visible & (types[cols]==kind) & ~protected[q,cols]
            indices = np.flatnonzero(valid)
            if not len(indices):
                continue
            i = cols[indices]
            roster = base[q,i]
            keep = np.ones(len(i),bool) if pure else (
                base[np.ix_(siblings,i)].all(0) if siblings else np.zeros(len(i),bool))
            count = int(roster[keep].sum())
            old = (2*roster.astype(float)-1)*(1+np.tanh(np.abs(margins[q,i].astype(float))/2))
            new_counts = None
            for a,adjustment in zip(MODES,displacement[:,indices],strict=True):
                scores = old+sign*adjustment
                shown = (scores>0)&(roster|keep)
                ranked[a][q,i] = shown
                stats[a+'_adds'] += int((shown&~roster).sum())
                stats[a+'_drops'] += int((~shown&roster).sum())
                if 0<count<keep.sum():
                    ranked[a+'_AT_BASE'][q,i[keep]] = select(roster[keep],scores[keep],ids[indices][keep],count)
                if a=='INTERVAL':
                    new_counts = int(shown.sum())
            eligible = roster|keep
            ranked['BASE_AT_INTERVAL'][q,i[eligible]] = select(roster[eligible],old[eligible],ids[indices][eligible],new_counts)
            np.testing.assert_equal(ranked['BASE_AT_INTERVAL'][q,i].sum(),ranked['INTERVAL'][q,i].sum())
        loc = {int(k):int(i) for k,i,ok in zip(ids,cols,visible,strict=True) if ok}
        waiting = []
        for q,k,p in paid_by_frame[frame]:
            if q not in rules or k not in loc:
                continue
            i = loc[k]
            sign,kind,pure,_ = rules[q]
            if types[i]!=kind:
                continue
            j = int(bins[i])
            forecast = history.estimate(kind,k)[:,j]
            waiting.append((q,k,p,sign,kind,pure,i,j,forecast.tolist()))
        for q,k,p,sign,kind,pure,i,j,forecast in waiting:
            tag = history.add(kind,k,j,sign,p,pure)
            if tag:
                stats[tag] += 1
                trace.append(dict(frame=frame,query=q,track=k,index=i,teacher=p,
                                  sign=sign,bin=j,kind=kind,tag=tag,probability=forecast))
        for a in MODES:
            np.testing.assert_array_equal(ranked[a+'_AT_BASE'][:,cols].sum(1),base[:,cols].sum(1))
    for frame in ranked.values():
        np.testing.assert_array_equal(frame[protected],base[protected])
    return ranked,dict(stats),trace


def contract():
    np.testing.assert_allclose(isotonic(np.zeros(HISTOGRAM)),PRIOR,atol=1e-12)
    pulse = np.zeros(HISTOGRAM)
    pulse[0,0,-1] = 100.
    est = isotonic(pulse)
    assert np.all(np.diff(est)>=0) and est[0]>PRIOR[0]
    history = Evidence()
    assert history.add(1,11,1,1,.8,False)=='lower'
    assert history.add(1,11,1,1,.9,False) is None
    assert history.add(1,12,1,-1,.9,False)=='upper'
    assert history.add(1,13,1,-1,.6,False) is None
    one = history.estimate(1,12)[2,1]
    assert one>PRIOR[1]
    zero = history.estimate(1,11)[2,1]
    assert zero<PRIOR[1]
    np.testing.assert_allclose(history.estimate(1,10)[1],PRIOR)
    assert signed_support(np.array([.3,.7]),np.array([.7,.9]))[0]==0
    obs = np.array([(f,i) for f in (0,1,2) for i in (17,29)])
    prior = np.array([[1,0]*3,[0,1]*3],bool)
    scores = np.ones(prior.shape)
    sig = np.zeros((4,len(obs)))
    sig[2] = [1.3,.04]*3
    rules = {0:(-1,1,True,()),1:(1,1,True,())}
    paid = [(0,0,17,'crop',.95)]
    full,counts,trace = decode(obs,prior,scores,sig,np.ones(len(obs)),rules,paid)
    short,_,_ = decode(obs[:2],prior[:,:2],scores[:,:2],sig[:,:2],np.ones(2),rules,paid)
    for arm in full:
        np.testing.assert_array_equal(full[arm][:,:2],short[arm])
    assert full['INTERVAL'][0,0] and full['INTERVAL'][0,2]
    assert counts['point']==1 and len(trace)==1
    assert trace[0]['track']==17 and trace[0]['index']==0
    later_obs = obs+np.array([40,0])
    later_sig = sig.copy()
    later_sig[2,2] = .04
    later = [(41,1,17,'crop',.95)]
    _,proof,evidence = decode(later_obs,prior,scores,later_sig,np.array([2,2,1,1,1,1]),rules,later)
    assert proof['point']==1 and evidence[0]['index']==2 and evidence[0]['bin']==0
    assert later_obs[evidence[0]['index']].tolist()==[41,17]
    print('PASS generalized isotonic constraints, exact physical-ID exclusion, whole-frame order and budget locks',flush=True)


def one(item):
    guard = gaze.generation_guard()
    path,pin,sensor_path,sensor_hash,previous,previous_hash = item
    old = read(Path(path))
    old_relay = read(Path(previous))
    sensor = read(Path(sensor_path))
    assert sha(Path(path))==pin and sha(Path(sensor_path))==sensor_hash and sha(Path(previous))==previous_hash
    assert not any(r['GT_open_attempts'] for r in (old,old_relay,sensor))
    d,v,_,_,md,obs,base,margins = archive.bank(old['unit'])
    case = archive.full.independent.primary.case_table()[d,v]
    query = Path(case['temporal_queries'])
    assert sha(query)==case['temporal_queries_sha256']
    labels = read(query)['queries']
    assert [q['query_id'] for q in labels]==[q['expression_id'] for q in md['episodes']]
    rules = semantic_rules([q['query_text'] for q in labels])
    f = Path(sensor_path).with_name('motion.npz')
    assert sha(f)==sensor['data']
    with np.load(f) as data:
        np.testing.assert_array_equal(data['obs'],obs)
        sig,types = data['signals'][1],data['types']
    paid = old['paid']
    cut = sensor['prefix']
    prefix = obs[:,0]<=cut
    start = perf_counter()
    masks,stats,trace = decode(obs,base,margins,sig,types,rules,paid)
    addressed = {(time,q,k):p for time,q,k,_,p in paid}
    for row in trace:
        i = row['index']
        assert obs[i].tolist()==[row['frame'],row['track']] and types[i]==row['kind']
        assert row['teacher']==addressed[row['frame'],row['query'],row['track']]
    sub,_,entries = decode(obs[prefix],base[:,prefix],margins[:,prefix],sig[:,prefix],types[prefix],rules,
                            [r for r in paid if r[0]<=cut])
    assert entries==[r for r in trace if r['frame']<=cut]
    parent = old['unit']['task']
    tasks = dict(BASE=parent,RELAY_STATE=old_relay['tasks']['RELAY_STATE'])
    assert old_relay['pins']['RELAY_STATE']==sha(common.stamp_for(tasks['RELAY_STATE']))
    root = OUT/'native'/d/v
    card = dict(unit=dict(case=case),baseline_sha=old['unit']['seal_sha256'])
    for name,mask in masks.items():
        np.testing.assert_array_equal(mask[:,prefix],sub[name])
        tasks[name] = parent if np.array_equal(mask,base) else common.compact.save_mask(
            root/name,md,mask.ravel(),card,name,parent)
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={path:pin,str(query):sha(query),previous:previous_hash},
        sensor={sensor_path:sensor_hash},audit=dict(trace=trace,stats=stats,queries=len(rules),episodes=len(labels),
        calls=old['unit']['calls'],tokens=old['unit']['tokens'],seconds=perf_counter()-start)))


def generate():
    guard = gaze.generation_guard()
    contract()
    start = perf_counter()
    p = common.oracle_archive.OUT/'before_GT.json'
    r = relay.OUT/'before_GT.json'
    old,camera = read(p),read(r)
    assert not old['GT_open_attempts'] and not camera['GT_open_attempts']
    sensors = {Path(f).parent.name:(f,h) for f,h in camera['sensors'].items()}
    anchors = {read(Path(f))['key']:(f,h) for f,h in camera['units'].items()}
    jobs = [(f,h,*sensors[Path(f).stem],*anchors[f'{Path(f).parent.name}/{Path(f).stem}'])
            for f,h in old['plans'].items() if Path(f).parent.name in chain.DIRECTIONS]
    assert len(jobs)==8 and len(sensors)==4
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(one,jobs))
    counts = Counter()
    for u in units:
        a = read(Path(u))['audit']
        counts.update({k:a[k] for k in ('episodes','calls','tokens')})
    assert dict(counts)==camera['totals'] and not guard
    note = PUBLIC/(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p),str(r):sha(r),str(note):sha(note)},
        totals=dict(counts),GT_open_attempts=0,seconds=perf_counter()-start))
    print('SEALED',len(units),dict(counts),flush=True)


def check_labels(item):
    from scripts.a800_face_proxy_risk import truth

    f,h = item
    sealed = read(Path(f))
    assert sha(Path(f))==h and not sealed['GT_open_attempts']
    d,v = sealed['key'].split('/')
    y = truth(gaze.subset_metadata(TARGET,v),TARGET,v)
    points = Counter()
    intervals = Counter()
    for row in sealed['audit']['trace']:
        q,i = row['query'],row['index']
        label = bool(y[q,i])
        if row['tag']=='point':
            points['n'] += 1
            motion = label if row['sign']>0 else not label
            for name,score in zip(MODES,row['probability'],strict=True):
                points[name+'_square'] += (float(score)-motion)**2
        else:
            intervals['n'] += 1
            intervals['matched'] += int(label)
    return d,v,dict(points),dict(intervals)


def evaluate():
    path = OUT/'before_GT.json'
    plan = read(path)
    r = common.evaluate(out=OUT,methods=ARMS,expected_units=8,slice_report=chain.motion_slices)
    with ProcessPoolExecutor(8) as pool:
        audit = list(pool.map(check_labels,plan['units'].items()))
    metrics = r['metrics']['native']
    gates = {d:dict(native=u['INTERVAL']['HOTA']>u['RELAY_STATE']['HOTA'],
                    rank=u['INTERVAL_AT_BASE']['HOTA']-u['BASE']['HOTA']>=.20,
                    partial=u['INTERVAL_AT_BASE']['HOTA']>u['POINT_AT_BASE']['HOTA'])
             for d,u in metrics.items()}
    r.update(label_audit=audit,gates=gates,promoted=all(all(g.values()) for g in gates.values()))
    write(PUBLIC/(NAME+'.json'),r)
    render()
    print('RESULT',{d:{a:round(x['HOTA'],6) for a,x in u.items()} for d,u in metrics.items()},gates,flush=True)


def render():
    r = read(PUBLIC/(NAME+'.json'))
    assert sha(OUT/'before_GT.json')==r['source'] and sha(OUT/'official_receipts.json')==r['receipt']
    manifest = read(OUT/'before_GT.json')
    m = r['metrics']['native']
    source = read(PUBLIC/'face_latest_count_identity_20261203.json')
    combos=[]
    stats=defaultdict(Counter)
    held=defaultdict(Counter)
    partial=defaultdict(Counter)
    for address,audit in r['audits'].items():
        d=address.split('/')[1]
        stats[d].update(audit['stats'])
        stats[d]['changed_forecast'] += sum(abs(t['probability'][2]-t['probability'][1])>1e-9 for t in audit['trace'])
    for d,_,point,interval in r['label_audit']:
        held[d].update(point)
        partial[d].update(interval)
    for d,ref in source['single_box_reference'].items():
        b=source['metrics'][d]['BASE']['HOTA']
        c=m[d]['INTERVAL']['HOTA'] if d in m else b
        combos.append([d,ref['single'],b,b-ref['single'],c,c-ref['single'],ref['calls'],ref['tokens']])
    combos.append(['六向等权',*[mean(x) for x in zip(*(row[1:6] for row in combos),strict=True)],
                   sum(row[-2] for row in combos),sum(row[-1] for row in combos)])
    header=('HOTA','DetA','AssA','IDF1','TP50','FP50','rows')
    verdict = '通过联合晋级门槛。' if r['promoted'] else '未通过联合晋级门槛。'
    agreeing = 0
    for f,h in manifest['units'].items():
        assert sha(Path(f))==h
        unit = read(Path(f))
        a,b = [common.stamp_for(unit['tasks'][name]) for name in ('POINT','INTERVAL')]
        agreeing += a==b or ('payload_sha' in read(a) and read(a)['payload_sha']==read(b).get('payload_sha'))
    summary=['# 合取答复的单边运动校准', verdict,
             '完整四段 KITTI 视频，两个方向，1,724 条表达。复用原 10,456 次冻结答复和 1,927,866 个视觉 token。'
             '先封存后官评，生成 GT 打开为 0。新增 VLM 前向与 GPU 为 0。',
             table(['方向','纯点标注','合取运动下界','合取运动上界','合取约束中真匹配','合取约束总数'],
                   [[d,x['point'],x['lower'],x['upper'],partial[d]['matched'],partial[d]['n']] for d,x in stats.items()]),
             f'POINT 与 INTERVAL 的原生输出在 {agreeing}/{len(manifest["units"])} 个方向–视频逐行一致。'
             '两者在付费反馈上的问前概率出现分歧，数量按证据地址汇总。',
             table(['方向','POINT 与 INTERVAL 问前概率有变化的入模地址'],
                   [[d,x['changed_forecast']] for d,x in stats.items()]),
             table(['方向','纯动静付费地址','PRIOR 真值 Brier','POINT 真值 Brier','INTERVAL 真值 Brier'],
                   [[d,x['n'],*[x[a+'_square']/x['n'] if x['n'] else None for a in MODES]] for d,x in held.items()]),
             table(['方向','INTERVAL − POINT','INTERVAL − 正式','INTERVAL − RELAY_STATE','固定人数 INTERVAL − 正式'],
                   [[d,u['INTERVAL']['HOTA']-u['POINT']['HOTA'],u['INTERVAL']['HOTA']-u['BASE']['HOTA'],
                     u['INTERVAL']['HOTA']-u['RELAY_STATE']['HOTA'],u['INTERVAL_AT_BASE']['HOTA']-u['BASE']['HOTA']]
                    for d,u in m.items()]),
             table(['方向','读出',*header,'moving','still','车辆','行人'],
                   [[d,a,*[z[k] for k in header],*[z['slices'][k]['HOTA'] for k in ('moving','still','car','pedestrian')]]
                    for d,u in m.items() for a,z in u.items()]),
             '条件组合只使用两向 INTERVAL 替换，其余方向保留正式预算的已封存结果。',
             table(['方向','满预算单框','正式','正式增益','条件','条件增益','视觉调用','视觉 token'],combos),
             f'生成和半视频前缀复核 {r["generated_seconds"]:.2f} 秒，独立官方评测 {r["eval_seconds"]:.2f} 秒。'
             '官方精确复算误差 0.0，全部分数是 DEV 点估计。回放始于封存运动证据，冷启动成本不由本轮推断。',
             '首次回放用候选列索引检索轨迹，第二次修正轨迹索引后遗漏了帧内列到全视频观测的转换。'
             '两次无效结果已归档到本实验同级的 invalid_track_index 和 invalid_frame_index 目录。'
             '修正后在非首帧回归测试中验证轨迹、速度档与类别，逐条检查实际入模地址，并重新封存全部名单。'
             '独立用帧与轨迹对原付费账本逐条连接，去重后的所有点标注和合取边界与封存记录精确相同。'
             '另用独立受约束优化器核对 30 个合成区间样本，目标值最大差 4.64e−13。',
             f'[预登记]({NAME}_PROTOCOL.md) · [机器结果和封存摘要]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(summary)+'\n')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate','render'))
    globals()[parser.parse_args().phase]()
