"""Remove shared causal score innovations using leave-one-track-out controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from scripts import a800_face_entry_budget as clock
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_kitti_crossfit import protected_projection
from scripts.a800_face_latest_count_identity import PUBLIC
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_paired_live import recording
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_stream25_report import hota

NAME = 'face_cohort_drift_20261203'
OUT = clock.OUT.with_name(NAME)
gaze, read, sha, write = clock.gaze, clock.read, clock.sha, clock.write
STREAMS = ('LOCAL', 'COHORT', 'ADAPT')
MODES = (*STREAMS, 'ADAPT_AT_BASE', 'BASE_AT_ADAPT')


def cohort_delta(delta, eligible):
    """Exact exclusion for reference medians and directional agreement."""
    indices = np.flatnonzero(eligible)
    n = len(indices)
    z = np.zeros_like(delta)
    valid = np.zeros_like(delta, dtype=bool)
    if n < 5:
        return z, valid
    pool = delta[:, indices]
    order = np.argsort(pool, axis=1, kind='stable')
    rank = np.argsort(order, axis=1)
    sorted_pool = np.take_along_axis(pool, order, axis=1)
    k = n - 1
    low, high = (k-1)//2, k//2
    lo = np.take_along_axis(sorted_pool, low + (rank <= low), axis=1)
    hi = np.take_along_axis(sorted_pool, high + (rank <= high), axis=1)
    median = .5 * (lo + hi)
    upward = pool > 0
    downward = pool < 0
    votes = np.where(median > 0, upward.sum(1,keepdims=True)-upward,
                     downward.sum(1,keepdims=True)-downward)
    valid[:, indices] = (abs(median)>=.05) & (4*votes>=3*k)
    z[:, indices] = np.where(valid[:, indices],median,0)
    return z, valid


def geometry(after, before):
    wh = np.maximum(before[:, 2:4], 1)
    center = after[:, :2]+after[:,2:4]/2-before[:, :2]-wh/2
    shift = center-np.median(center,axis=0)
    ratio = after[:,2:4].prod(1)/wh.prod(1)
    return ((abs(shift)<=.25*wh).all(1) & (ratio>=2/3) & (ratio<=1.5))


def route(obs, boxes, score, roster, paid, protected):
    output = {name: roster.copy() for name in STREAMS}
    prob = expit(score.astype(np.float64))
    rank = score.copy()
    previous = {}
    last_frame = None
    stats = Counter()
    fit = np.zeros((2,2), float)
    member = defaultdict(lambda:np.zeros((2,2)))
    seen = set()
    forecasts = []
    events = defaultdict(list)
    for f,q,tr,_,p in paid:
        events[f].append((q,tr,p))
    for f, ix in sorted(gaze.by_frame(obs).items()):
        tracks = obs[ix,1]
        present = dict(zip(tracks,ix,strict=True))
        if last_frame != f-1:
            previous = {}
        last_frame = f
        continued = [int(tr) for tr in tracks if tr in previous]
        before, now = [np.array([lookup[tr] for tr in continued],int) for lookup in (previous,present)]
        previous = present
        if not len(now):
            continue

        eligible = geometry(boxes[now],boxes[before])
        drift = score[:,now]-score[:,before]
        shared, supported = cohort_delta(drift,eligible)
        raw = prob[:, now]
        local = np.where(eligible, expit(score[:,now].astype(np.float64)-.5*drift),raw)
        common = expit(score[:,now].astype(np.float64)-.5*shared)
        increment = common-raw
        states = np.stack([fit-member[tr] for tr in continued],axis=0)
        down, up = np.clip((.5+states[:,:,0])/(1+states[:,:,1]),0.,1.).T
        dynamic = raw+np.where(increment>=0,up,down)*increment
        old = roster[:,now]
        can_flip = ((raw>=.5)==old) & ~protected[:,now]
        for arm, positions in zip(STREAMS,(local,common,dynamic),strict=True):
            moved = can_flip & ((positions>=.5)!=old)
            output[arm][:,now] = old ^ moved
            stats[arm+'_edits'] += int(moved.sum())
        stats['eligible_rows'] += int(eligible.sum()) * len(roster)
        stats['cohort_rows'] += int(supported.sum())
        corrected = can_flip & (dynamic != raw)
        rank[:,now] = np.where(corrected,logit(np.clip(dynamic,1e-12,1-1e-12)),score[:,now])

        # All forecasts are formed before reading any current answer.
        active = {tr:i for i,tr in enumerate(continued)}
        for q,tr,y in events[f]:
            j = active.get(tr)
            if j is None or not supported[q,j] or (q,tr) in seen:
                continue
            seen.add((q,tr))
            basis = float(increment[q,j])
            p0 = float(raw[q,j])
            z = np.array([basis*(y-p0),basis*basis])
            group = int(basis>=0)
            fit[group] += z
            member[tr][group] += z
            forecasts.append([int(f),int(q),int(tr),float(y),p0,float(common[q,j]),float(dynamic[q,j])])
    for value in output.values():
        np.testing.assert_array_equal(value[protected],roster[protected])
    output['ADAPT_AT_BASE'] = protected_projection(obs,operational_order(rank,output['ADAPT'],obs),roster,protected)
    output['BASE_AT_ADAPT'] = protected_projection(obs,operational_order(score,roster,obs),output['ADAPT'],protected)
    return output, forecasts, dict(stats)


def contract():
    data = np.array([[5.,-.4,-.3,-.2,-.1,-.05],[-.9,.2,.25,.3,.32,.4]])
    shared, known = cohort_delta(data,np.ones(6,bool))
    for q in range(2):
        np.testing.assert_allclose(shared[q],[np.median(np.delete(data[q],i)) for i in range(6)])
    assert known.all()
    x = np.column_stack([np.arange(6)*4,np.zeros(6),np.full(6,18),np.full(6,29)])
    assert geometry(x+np.array([3,2,0,0]),x).all()
    obs = np.array([(f,tr) for f in range(6) for tr in range(6)])
    boxes = np.tile(x,(6,1))
    score = np.tile(np.repeat(np.array([-1.,-.8,-.5,.2,.4,.47]),6),(2,1))
    parent = score>=0
    paid = [(2,0,1,'CROP',0.),(3,1,3,'CROP',1.),(4,0,1,'CROP',1.)]
    locked = lock_rows(obs,parent.shape,paid)
    out, fore, _ = route(obs,boxes,score,parent,paid,locked)
    c = obs[:,0]<=3
    prefix, mini, _ = route(obs[c],boxes[c],score[:,c],parent[:,c],paid[:2],locked[:,c])
    assert all(np.array_equal(z[:,c],prefix[k]) for k,z in out.items())
    assert [r for r in fore if r[0]<=3] == mini
    for i in gaze.by_frame(obs).values():
        np.testing.assert_array_equal(out['ADAPT_AT_BASE'][:,i].sum(1),parent[:,i].sum(1))
        np.testing.assert_array_equal(out['BASE_AT_ADAPT'][:,i].sum(1),out['ADAPT'][:,i].sum(1))
    print('PASS physical cohort, exact leave-one-out median, pre-reply prefix and count projection',flush=True)


def unit(item):
    guard = gaze.generation_guard()
    f,h = item
    file = Path(f)
    assert sha(file)==h
    plan = read(file)
    assert not plan['GT_open_attempts']
    d,v,_,target,md,obs,base,score = clock.bank(plan['unit'])
    boxes = np.asarray([row.split(',')[2:6] for row in md['videos'][v]['lines']],float)
    paid = plan['paid']
    protected = lock_rows(obs,base.shape,paid)
    path = OUT/d/v
    pin = path/'sealed.json'
    if pin.is_file():
        reuse = read(pin)
        assert not reuse['GT_open_attempts'] and reuse['source']==h
        return str(pin),sha(pin)
    start = perf_counter()
    outputs, forecasts, stats = route(obs,boxes,score,base,paid,protected)
    cut = obs[:,0]<=plan['cut']
    original = [r for r in paid if r[0]<=plan['cut']]
    short, brief, _ = route(obs[cut],boxes[cut],score[:,cut],base[:,cut],original,
                            lock_rows(obs[cut],base[:,cut].shape,original))
    assert [r for r in forecasts if r[0]<=plan['cut']]==brief
    reference = dict(plan['unit']['task'],method='BASE')
    already = [(reference,base)]
    tasks, new, edits = {'BASE':reference},[],{}
    for arm,pred in outputs.items():
        np.testing.assert_array_equal(pred[:,cut],short[arm])
        np.testing.assert_array_equal(pred[protected],base[protected])
        edits[arm] = [int((pred&~base).sum()),int((base&~pred).sum())]
        alias = next((a for a,x in already if np.array_equal(x,pred)),None)
        if alias is None:
            task = clock.full.publish_prediction(path/arm,md,pred,d,arm)
            already.append((task,pred))
            new.append(arm)
        else:
            task = dict(alias,method=arm)
        tasks[arm] = task
    assert not guard
    pins = {t['folder']:sha(Path(t['folder'])/'predictions_seal.json') for t in tasks.values()}
    write(pin,dict(tasks=tasks,new=new,pins=pins,source=h,episodes=plan['unit']['episodes'],
                   calls=plan['unit']['calls'],tokens=plan['unit']['tokens'],forecast=forecasts,
                   interventions=edits,stats=stats,wall=perf_counter()-start,GT_open_attempts=0))
    return str(pin),sha(pin)


def generate():
    guard = gaze.generation_guard()
    contract()
    source = clock.OUT/'before_GT.json'
    s = read(source)
    assert len(s['plans'])==148 and not s['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in s['source'].items())
    assert all(sha(Path(p))==h for p,h in s['margin_hashes'].items())
    begin = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(unit,s['plans'].items()))
    assert not guard and len(units)==148
    write(OUT/'before_GT.json',dict(source=sha(source),units=units,wall=perf_counter()-begin,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def paired_macro(groups):
    """Use shared resamples for the two sources that see the same target scenes."""
    rng = np.random.RandomState(0)
    effects = []
    for target in ('Dance','KITTI-V2','SportsMOT'):
        keys = [d for d,(_,domain) in gaze.PAIRS.items() if domain == target]
        assert len(keys)==2
        names = sorted(groups[keys[0]])
        assert names == sorted(groups[keys[1]])
        draw = (np.tile(np.arange(len(names)),(2000,1)) if target == 'KITTI-V2'
                else rng.randint(len(names),size=(2000,len(names))))
        for d in keys:
            a,b = (np.stack([groups[d][v][arm] for v in names]) for arm in ('ADAPT','BASE'))
            effects.append(hota(a[draw].sum(1))-hota(b[draw].sum(1)))
    return np.quantile(np.stack(effects).mean(0),[.025,.975]).tolist()


def changes(u):
    from scripts.a800_face_proxy_risk import truth

    task = u['tasks']['BASE']
    d,v = task['pair'],task['video']
    domain = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(domain,v)
    y = truth(md,domain,v)
    root = task['folder']
    base = gaze.mask_from_seal(Path(root),md)
    known = {root: [0,0,0,0]}
    outcome = {}
    for arm,t in u['tasks'].items():
        key = t['folder']
        if key not in known:
            mask = gaze.mask_from_seal(Path(key),md)
            add,drop = mask&~base,base&~mask
            known[key] = [int(x.sum()) for x in (add&y,add&~y,drop&y,drop&~y)]
        outcome[arm] = known[key]
    return d,outcome


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    seal = OUT/'before_GT.json'
    source = clock.OUT/'before_GT.json'
    master = read(seal)
    assert not master['GT_open_attempts'] and master['source'] == sha(source)
    units, tasks = [], []
    for p,h in master['units'].items():
        pin = Path(p)
        assert sha(pin)==h
        u = read(pin)
        assert not u['GT_open_attempts']
        for folder,sig in u['pins'].items():
            assert sha(Path(folder)/'predictions_seal.json') == sig
        tasks.extend(u['tasks'][k] for k in u['new'])
        units.append(u)
    assert len(units)==148 and sum(u['episodes'] for u in units)==3506 and sum(u['calls'] for u in units)==14038
    official=dict(total_tasks=0,cache_hits=0)
    if tasks:
        official = evaluate_many(tasks,max_workers=20,use_cache=False)
        assert official['evaluated_tasks']==len(tasks) and not official['cache_hits']
    pins = {}
    for t in tasks:
        dest = Path(t['folder'])
        f = dest/'official_completion.json'
        z = read(f)
        assert z['status']=='PASS' and z['prediction_seal_sha256']==sha(dest/'predictions_seal.json')
        assert z['detailed_sha256']==sha(dest/'results/pedestrian_detailed.csv')
        pins[str(f)]=sha(f)
    write(OUT/'official_receipts.json',dict(source=sha(seal),receipts=pins))
    with ProcessPoolExecutor(8) as pool:
        counts = list(pool.map(changes,units))
    arms = ('BASE',*MODES)
    values, detail, relevance, table_changes, reference = {}, [], [], [], []
    clusters = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:np.zeros((2,19)))))
    parent = read(PUBLIC/'face_latest_count_identity_20261203.json')
    singles = {d:r['single'] for d,r in parent['single_box_reference'].items()}
    for d,(_,target) in gaze.PAIRS.items():
        subset = [u for u in units if u['tasks']['BASE']['pair']==d]
        vals = {}
        for a in arms:
            scores,films,error = result([u['tasks'][a] for u in subset])
            assert error==0 and len(films)==len(subset)
            for v,x in films.items():
                clusters[d][recording(v) if target=='SportsMOT' else v][a] += x
            vals[a] = scores
            detail.append([d,a,*[scores[k] for k in ('HOTA','DetA','AssA','IDF1','DetRe','IDSW','rows')]])
            c = np.sum([x[a] for dd,x in counts if dd==d],axis=0)
            table_changes.append([d,a,*map(int,c)])
        assert abs(vals['BASE']['HOTA']-parent['metrics'][d]['BASE']['HOTA'])<1e-9
        events = np.asarray([r[3:] for u in subset for r in u['forecast']],float).reshape(-1,4)
        losses = np.square(events[:,1:]-events[:,:1]).mean(0).tolist() if len(events) else [None]*3
        coverage = Counter()
        for u in subset:
            coverage.update(u['stats'])
        relevance.append([d,coverage['eligible_rows'],coverage['cohort_rows'],len(events),*losses])
        target_stats = {a:clock.intervals(clusters[d],b,a,target=='KITTI-V2') for a,b in (
                ('BASE','ADAPT'),('LOCAL','ADAPT'),('COHORT','ADAPT'))}
        target_stats['rank_at_base'] = clock.intervals(clusters[d],'ADAPT_AT_BASE','BASE',target=='KITTI-V2')
        target_stats['rank_at_adapt'] = clock.intervals(clusters[d],'ADAPT','BASE_AT_ADAPT',target=='KITTI-V2')
        calls = sum(u['calls'] for u in subset)
        tokens = sum(u['tokens'] for u in subset)
        values[d] = dict(metrics=vals,paired=target_stats,coverage=dict(coverage),forecasts=len(events),
                        Brier=losses,calls=calls,tokens=tokens)
        reference.append([d,singles[d],vals['BASE']['HOTA'],vals['ADAPT']['HOTA'],
                          vals['ADAPT']['HOTA']-singles[d],calls,tokens])
    macro = {arm:mean(x['metrics'][arm]['HOTA'] for x in values.values()) for arm in arms}
    gain = macro['ADAPT']-macro['BASE']
    rank = macro['ADAPT_AT_BASE']-macro['BASE']
    conf = paired_macro(clusters)
    win = int(sum(v['paired']['BASE']['delta']>0 for v in values.values()))
    promoted = bool(win>=4 and gain>=.30 and conf[0]>0 and rank>0 and
                    macro['ADAPT']>max(macro['LOCAL'],macro['COHORT']))
    report = PUBLIC/NAME
    write(report.with_suffix('.json'),dict(results=values,macro=macro,macro_95=conf,official=official,
           positive_directions=win,rank_at_base=rank,promotion=promoted,source=sha(seal),
           official_receipts=sha(OUT/'official_receipts.json'),edits=table_changes,GT_open_attempts=0,
           new_teacher=0,new_GPU=0))
    report.with_suffix('.md').write_text('\n\n'.join((
        '# 六方向同帧共模漂移的因果校正',
        f'148 个方向–视频，3,506 条表达，沿用 14,038 次冻结教师答复。{len(pins)} 套新预测通过独立 TrackEval。'
        '生成 GT 打开为 0，无新冻模前向。全部前缀与完整因果输出逐行一致，官评精确聚合误差为 0。',
        f'ADAPT 较原方案六向平均 {gain:+.6f} HOTA，保持父人数后的排序差 {rank:+.6f}。'
        f'正增益方向 {win}/6，宏 95% 区间 [{conf[0]:+.6f}, {conf[1]:+.6f}]。晋级门槛为 {promoted}。',
        table(['方向','历史满额单框','正式 BASE','ADAPT','ADAPT 减满额单框','原调用数','原视觉 token'],reference),
        table(['读出','宏 HOTA'],list(macro.items())),
        table(['方向','读出','HOTA','DetA','AssA','IDF1','DetRe','IDSW','行数'],detail),
        table(['方向','对照','HOTA 差','95% 区间'],[[d,a,x['delta'],x['ci95']] for d,r in values.items()
                                                for a,x in r['paired'].items()]),
        table(['方向','几何稳定行','共模合格行','先于答复的预报数','源 Brier','共模 Brier','闭式融合 Brier'],
              relevance),
        table(['方向','方案','新增匹配','新增误选','删去匹配','删去误选'],table_changes),
        f'生成墙钟 {master["wall"]:.3f} 秒，从已封存特征及问答起算。'
        '区间以目标域为层，SportsMOT 以原录像聚类，两源方向共用重采样，KITTI 保持四段点估计。'
        '实际原图端到端时长仍使用已有同卡试验。正式方案的更改需要通过晋级和后续同视觉输入对照。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print(macro,gain,conf,promoted,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[ap.parse_args().phase]()
