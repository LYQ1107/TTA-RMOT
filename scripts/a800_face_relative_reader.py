"""Decode sealed teacher judgments with causal dual-axis ranks and track memory."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

if __package__:
    from . import a800_face_query_fanout as fan
else:
    import a800_face_query_fanout as fan

NAME = 'face_relative_reader_20261204'
OUT = Path('/dev/shm') / NAME
METHODS = ('ABS','REL_POINT','REL_REPEAT','ABS_REPEAT','RECURSIVE','REL_AT_ABS_QUERY','REL_AT_ABS_FRAME')
HORIZONS = (1,3,10)
REPEATS = ('REL_REPEAT','ABS_REPEAT','RECURSIVE')
GRID = np.asarray([0,.25,.50,.75,1.])
run, gaze, formal = fan.run, fan.gaze, fan.formal
read, write, sha, verified, pin = fan.read, fan.write, fan.sha, fan.verified, fan.pin


def axes(sample):
    """Compute percentile support independently in the two observed marginals."""
    by_query, by_track = defaultdict(list), defaultdict(list)
    for cell,p in sample.items():
        by_query[cell[0]].append((cell,p))
        by_track[cell[1]].append((cell,p))
    ranks = []
    for groups,n in ((by_query,2),(by_track,4)):
        balance = {}
        for group in groups.values():
            if len(group) < n:
                continue
            ids, probabilities = zip(*group)
            rank = (rankdata(probabilities)-1)/(len(group)-1)
            balance.update(zip(ids,rank,strict=True))
        ranks.append(balance)
    return {k:(float(min(ranks[0][k],ranks[1][k])),True)
            if k in ranks[0] and k in ranks[1] else (.5,False) for k in sample}


class Feedback:
    """Use only arrived feedback and exclude the evaluated physical track."""

    def __init__(self,fps):
        self.fps = fps
        self.pending = {}
        self.loss = np.zeros(len(GRID))
        self.count = 0
        self.track = {}
        self.used = Counter()

    def forget(self,visible,t):
        self.pending = {cell:x for cell,x in self.pending.items()
                        if cell[1] in visible and t-x[0]<=2*self.fps}

    def predict(self,cell,p,r):
        known,loss = self.track.get(cell[1],(0,0.))
        votes = self.count-known
        other = len(self.track)-int(cell[1] in self.track)
        step = 4 if votes<8 or other<3 else len(GRID)-1-int(np.argmin((self.loss-loss)[::-1]))
        self.used[str(GRID[step])] += 1
        return float((1-GRID[step])*p+GRID[step]*r)

    def observe(self,cell,t,p,target):
        previous = self.pending.get(cell)
        if previous is not None:
            earlier,raw,relative = previous
            separation = t-earlier
            if separation<self.fps/4:
                return
            if separation<=2*self.fps:
                loss = np.square((1-GRID)*raw+GRID*relative-target)
                seen, local = self.track.get(cell[1],(0,0.))
                self.track[cell[1]] = (seen+1,local+loss)
                self.count += 1
                self.loss += loss
        self.pending[cell] = (t,p,target)


def remembered(state, cell, score, threshold, t, fps):
    if score<.5:
        state.pop(cell,None)
        return
    if score<threshold:
        return
    first,last,accepted = state.get(cell,(t,t,False))
    if not accepted and t-first>2*fps:
        first = t
    state[cell] = (first,t,accepted or t-first>=fps/4)


def replenish(selection, method, ranked, desired, absolute):
    preferred = [(cell,i) for cell,i in ranked if method=='frame' or cell[0]==method]
    fallback = [(cell,i) for cell,i in absolute if method=='frame' or cell[0]==method]
    picked = set()
    for cell,i in (*preferred,*fallback):
        if len(picked)==desired:
            break
        if cell not in picked:
            selection[cell[0],i] = True
            picked.add(cell)
    assert len(picked)==desired


def replay(obs,raw,ty,initial,book,fps):
    masks = {a:initial.copy() for a in METHODS}
    coverage = {h:np.zeros_like(initial) for h in HORIZONS}
    rank_memory, last_seen, absolute = {}, {}, {}
    repeat = {arm:{} for arm in REPEATS}
    feedback = Feedback(fps)
    previous = None
    for t,cols in gaze.by_frame(obs).items():
        where = {int(obs[i,1]):int(i) for i in cols}
        if previous != t-1:
            for history in (*repeat.values(),rank_memory,last_seen,absolute,feedback.pending):
                history.clear()
        previous = t
        feedback.forget(where,t)
        rank_memory = {c:x for c,x in rank_memory.items() if c[1] in where and t-x[0]<fps}
        last_seen = {c:f for c,f in last_seen.items() if c[1] in where and t-f<10*fps}
        absolute = {c:f for c,f in absolute.items() if c[1] in where and t-f<fps}
        for arm in repeat:
            repeat[arm] = {c:r for c,r in repeat[arm].items() if c[1] in where and t-r[1]<3*fps}
        sample = book.get(t,{})
        percentiles = axes(sample)
        pending = []
        for cell,p in sample.items():
            q,k = cell
            col = where[k]
            r,supported = percentiles[cell]
            if supported:
                pending.append((cell,p,r))
                rank_memory[cell] = (t,r)
            fused = feedback.predict(cell,p,r)
            last_seen[cell] = t
            if p>=.90:
                masks['ABS'][q,col] = True
                absolute[cell] = t
            else:
                absolute.pop(cell,None)
            if r>=.75:
                masks['REL_POINT'][q,col] = True
            remembered(repeat['REL_REPEAT'],cell,r,.75,t,fps)
            remembered(repeat['ABS_REPEAT'],cell,p,.90,t,fps)
            remembered(repeat['RECURSIVE'],cell,fused,.75,t,fps)
        for (q,k),stamp in absolute.items():
            if stamp==t:
                continue
            j = where[k]
            pool = cols[ty[cols]==ty[j]]
            values = raw[q,pool]
            better = int(((values>raw[q,j])|((values==raw[q,j])&(obs[pool,1]<k))).sum())
            if better < (len(pool)+1)//2:
                masks['ABS'][q,j] = True
        for a,state in repeat.items():
            for (q,k),(_,_,confirmed) in state.items():
                if confirmed:
                    masks[a][q,where[k]] = True
        for (q,k),stamp in last_seen.items():
            col = where[k]
            for h in HORIZONS:
                if t-stamp<h*fps:
                    coverage[h][q,col] = True
        added = masks['ABS'][:,cols] & ~initial[:,cols]
        counts = added.sum(axis=1)
        if counts.any():
            choices = [(c,where[c[1]]) for c,(f,r) in rank_memory.items() if r>.5 and not initial[c[0],where[c[1]]]]
            choices.sort(key=lambda a:(-rank_memory[a[0]][1],-rank_memory[a[0]][0],*a[0]))
            fallback = [((int(q),int(obs[cols[i],1])),int(cols[i])) for q,i in zip(*np.nonzero(added))]
            for q in np.flatnonzero(counts):
                replenish(masks['REL_AT_ABS_QUERY'],int(q),choices,int(counts[q]),fallback)
            replenish(masks['REL_AT_ABS_FRAME'],'frame',choices,int(counts.sum()),fallback)
            np.testing.assert_array_equal(masks['REL_AT_ABS_QUERY'][:,cols].sum(1),
                                          masks['ABS'][:,cols].sum(1))
            assert masks['ABS'][:,cols].sum()==masks['REL_AT_ABS_FRAME'][:,cols].sum()
        for cell,p,r in pending:
            feedback.observe(cell,t,p,r)
    return masks,coverage,dict(pairs=feedback.count,tracks=len(feedback.track),weights=feedback.used)


def contract():
    x = {(i,k):float(i*(5-k)) for i in range(5) for k in range(1,4)}
    a = axes(x)
    assert a[4,1]==(1,True) and a[0,1]==(0,True)
    assert axes({(0,1):.92})=={(0,1):(.5,False)}
    assert axes({k:1. for k in x})[4,1]==(.5,True)
    obs = np.asarray([[i,k] for i in (1,2,3,4,6) for k in range(1,4)])
    raw = np.tile([[3.,2.,1.]],(5,5))
    ty = np.ones(len(obs),int)
    base = np.zeros_like(raw,bool)
    book = {1:{k:p/30 for k,p in x.items()},3:{k:p/30 for k,p in x.items()},
            4:{**{k:p/30 for k,p in x.items()},(4,1):.01}}
    result,scope,_ = replay(obs,raw,ty,base,book,8)
    assert result['REL_POINT'][4,0] and not result['REL_REPEAT'][4,0]
    assert result['REL_REPEAT'][4,6] and not result['REL_REPEAT'][4,-3:].any()
    assert not result['REL_REPEAT'][4,9] and not scope[10][:,-3:].any()
    assert all((result[k]>=base).all() for k in METHODS)
    # Earlier feedback can set a weight for another track, with the current track excluded.
    fb = Feedback(4)
    for k in range(1,5):
        for t in (0,1,2,3):
            fb.observe((0,k),t,.90,.25)
    assert fb.count==12 and fb.predict((0,1),.9,.25)==.25
    print('PASS midrank ties, dual axes, temporal confirmation, contrary rank, reset and exclusion',flush=True)


def events_of(receipt,rows,*,focus=False):
    data = verified(receipt['rows'])
    schedule = verified(receipt['plan'])['jobs']
    book = defaultdict(lambda:defaultdict(list))
    for r,z,s in zip(rows,data,schedule,strict=True):
        assert r['slot']==z['slot']==s['slot']
        allowed = {tuple(x) for x in s['arms']['FOCUS']} if focus else None
        for j,q,p in z['prob']:
            if allowed is None or (j,q) in allowed:
                book[r['frame']][q,int(r['tracks'][j])].append(float(p))
    return {t:{cell:float(np.mean(p)) for cell,p in votes.items()} for t,votes in book.items()}


def unit(job):
    key, answer, prior = job
    guard = gaze.generation_guard()
    start = perf_counter()
    receipt = verified(answer)
    s = verified(receipt['plan'])
    old = verified(prior)
    assert s['key']==old['key']==key
    d,v,target,md,obs,raw,ty,qt,rows = fan.task_inputs(s['evidence'])
    base = run.official.fair.source_mask(old['tasks']['K4'],old['pins']['K4'],md)
    book = events_of(receipt,rows)
    fps = fan.multi.archive.FPS[target]
    if key in ('C1/dancetrack0004','C2/0005','C3/v_00HRwkvvjtQ_c001'):
        focus,_,_ = replay(obs,raw,ty,base,events_of(receipt,rows,focus=True),fps)
        ref = run.official.fair.source_mask(old['tasks']['FOCUS'],old['pins']['FOCUS'],md)
        np.testing.assert_array_equal(focus['ABS'],ref)
    result,support,feedback = replay(obs,raw,ty,base,book,fps)
    split = int((obs[0,0]+obs[-1,0])//2)
    kept = obs[:,0]<=split
    retest,caps,_ = replay(obs[kept],raw[:,kept],ty[kept],base[:,kept],{t:e for t,e in book.items() if t<=split},fps)
    for arm,mask in result.items():
        np.testing.assert_array_equal(mask[:,kept],retest[arm])
        assert (mask>=base).all()
    for h,a in support.items():
        np.testing.assert_array_equal(a[:,kept],caps[h])
    tasks = {'BASE':old['tasks']['K4'],'OLD_FOCUS':old['tasks']['FOCUS']}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['K4'])
    dest = OUT/'tracking'/'masks'/key
    for a,mask in result.items():
        tasks[a] = (tasks['BASE'] if np.array_equal(mask,base) else
                    run.official.compact.save_mask(dest/a,md,mask.ravel(),card,a,tasks['BASE']))
    dest.mkdir(parents=True,exist_ok=True)
    scope = dest/'support.npz'
    np.savez_compressed(scope,shape=base.shape,**{f's{h}':np.packbits(a.ravel()) for h,a in support.items()})
    assert not guard
    return run.official.seal(dest,dict(key=key,tasks=tasks,bank=answer,scope=pin(scope),audit=dict(
        feedback=feedback,queries=len(md['episodes']),panels=len(rows),seconds=perf_counter()-start)))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    contract()
    p = fan.OUT/'evidence.json'
    past = fan.OUT/'tracking'/'before_GT.json'
    old = {verified(z)['key']:z for z in read(past)['units'].items()}
    ev = read(p)
    assert len(ev['units'])==len(old)==148 and not ev['GT_open_attempts']
    with ProcessPoolExecutor(16) as pool:
        jobs = [(k,u,old[k]) for k,u in ev['units'].items()]
        units = dict(pool.map(unit,jobs))
    new = [verified(source) for source in units.items()]
    n = sum(x['audit']['queries'] for x in new)
    assert n==3506 and len(new)==148 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=units,sources={str(p):sha(p),str(past):sha(past)},
          seconds=perf_counter()-start,totals=dict(videos=148,queries=n,VLM_calls=0),GT_open_attempts=0))
    print('SEALED 148 CAUSAL PREDICTIONS',perf_counter()-start,flush=True)


def support_matches(address):
    from scripts.a800_face_proxy_risk import truth

    p = verified(address)
    d,v = p['key'].split('/')
    target = gaze.PAIRS[d][1]
    meta = gaze.subset_metadata(target,v)
    truth0 = truth(meta,target,v)
    base = run.official.fair.source_mask(p['tasks']['BASE'],p['pins']['BASE'],meta)
    misses = truth0 & ~base
    f,h = p['scope']
    assert sha(Path(f))==h
    with np.load(f) as a:
        assert tuple(a['shape'])==base.shape
        coverage = {seconds:int((np.unpackbits(a[f's{seconds}'],count=misses.size).reshape(misses.shape)&misses).sum())
                    for seconds in HORIZONS}
    return d,int(misses.sum()),coverage,p['audit']['feedback']


def evaluate():
    start = perf_counter()
    stage = OUT/'tracking'
    old = read(formal.previous.OUT/'before_GT.json')
    unit_order = [verified(x)['key'] for x in old['units'].items()]
    comparisons = [(a,'ABS') for a in METHODS if a!='ABS']+[('ABS','BASE'),('RECURSIVE','REL_REPEAT')]
    result = run.official.evaluate(stage,methods=('OLD_FOCUS',*METHODS),expected_units=148,unit_order=unit_order,
                                   comparisons=comparisons)
    native = result['metrics']['native']
    arms = ('BASE','OLD_FOCUS',*METHODS)
    macro = {a:float(np.mean([r[a]['HOTA'] for r in native.values()])) for a in arms}
    assert abs(macro['OLD_FOCUS']-45.596180)<.000001
    delta = {a:macro[a]-macro['ABS'] for a in arms}
    gates = {a:delta[a]>=.25 and all(r[a]['HOTA']>r['ABS']['HOTA'] for r in native.values())
             for a in METHODS if a!='ABS'}
    supports = defaultdict(Counter)
    weights = Counter()
    train = Counter()
    with ProcessPoolExecutor(12) as pool:
        outputs = list(pool.map(support_matches,read(stage/'before_GT.json')['units'].items()))
    for d,n,r,f in outputs:
        supports[d].update(r)
        supports[d]['missed'] += n
        weights.update(f['weights'])
        train.update(pairs=f['pairs'],tracks=f['tracks'],responsive=int(f['pairs']>=8 and f['tracks']>=3))
    totals = Counter()
    for r in supports.values():
        totals.update(r)
    rows = {a:[int(x) for x in np.sum([z[a] for z in result['fixed_match_edits'].values()],axis=0)] for a in arms[1:]}
    elapsed = perf_counter()-start
    machine = dict(official=result,macro=macro,relative_to_absolute=delta,qualifies=gates,
                   rows=rows,causal_coverage=supports,coverage_total=totals,training=train,weights=weights,
                   VLM_calls=0,evaluation_seconds=elapsed,exact_recompute_error=0.)
    write(OUT/'results.json',machine)
    table = fan.multi.table
    lines = ['# 双轴相对排序的因果跟踪读出','',
             '复用 1,634 个真实面板的同一份问答并集，完整评测 148 个方向–视频单元和 3,506 条表达。'
             '冻结模型和视觉预算沿用原封存，新增 VLM 调用 0。先封存，后用官方 TrackEval，复算误差 0.0。','',
             table(['方向',*arms],[[d,*[f"{r[a]['HOTA']:.6f}" for a in arms]] for d,r in native.items()]
                   +[['六向均值',*[f'{macro[a]:.6f}' for a in arms]]]),'',
             table(['方法','相对 ABS HOTA','新增匹配','删除匹配','新增未匹配','删除未匹配'],
                 [[a,f'{delta[a]:+.6f}',*rows[a]] for a in arms[1:]]),'',
             table(['方向','仍漏配','可触及 1 秒','可触及 3 秒','可触及 10 秒'],
                 [[d,r['missed'],*[f'{r[h]:,} ({r[h]/r["missed"]:.2%})' for h in HORIZONS]]
                  for d,r in [*sorted(supports.items()),('合计',totals)]]),'',
             f"有 {train['responsive']} 个单元达到历史复查证据的必要条件。历史配对 {train['pairs']}。"
             f"预测生成 {result['generated_seconds']:.2f} 秒，评测和归因 {elapsed:.2f} 秒。"
             f"进入下一阶段的门槛 {gates}。",'',
             '[预登记](face_relative_reader_20261204_PROTOCOL.md) · [全量指标、区间和封存路径](face_relative_reader_20261204.json)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('OFFICIAL',macro,delta,'coverage',totals,'gates',gates,'feedback',train,weights,flush=True)



def aged_points(obs,book,fps):
    """Forecast each covered cell using only the most recent observed frame."""
    history = {}
    previous = None
    rows = []
    for t,cols in gaze.by_frame(obs).items():
        where = {int(obs[i,1]):int(i) for i in cols}
        if previous != t-1:
            history.clear()
        previous = t
        history = {c:x for c,x in history.items() if c[1] in where and t-x[0]<10*fps}
        p = book.get(t,{})
        rel = axes(p)
        history.update({c:(t,v,*rel[c]) for c,v in p.items()})
        for (q,k),(last,score,relative,dual) in history.items():
            dt = t-last
            group = 0 if dt==0 else (1 if dt<fps else (2 if dt<3*fps else 3))
            rows.append((q,where[k],group,score,relative,int(dual)))
    return np.asarray(rows,float).reshape(-1,6)


def age_unit(address):
    guard = gaze.generation_guard()
    prev = verified(address)
    receipt = verified(prev['bank'])
    s = verified(receipt['plan'])
    d,v,target,md,obs,raw,ty,qt,rows = fan.task_inputs(s['evidence'])
    fps = fan.multi.archive.FPS[target]
    book = events_of(receipt,rows)
    data = aged_points(obs,book,fps)
    q,i = data[:,:2].astype(int).T
    measurements = np.c_[data[:,3:],raw[q,i]]
    codes = np.c_[q,i,data[:,2]].astype(np.int32)
    stop = int((obs[0,0]+obs[-1,0])//2)
    cropped = aged_points(obs[obs[:,0]<=stop],{t:ev for t,ev in book.items() if t<=stop},fps)
    np.testing.assert_array_equal(cropped,data[obs[i,0]<=stop])
    root = OUT/'age'/prev['key']
    root.mkdir(parents=True,exist_ok=True)
    path = root/'locations.npz'
    np.savez_compressed(path,codes=codes,measurements=measurements)
    p = root/'sealed.json'
    assert not guard
    write(p,dict(source=address,locations=pin(path),GT_open_attempts=0))
    return pin(p)


def age_generate():
    guard = gaze.generation_guard()
    u = OUT/'tracking'/'before_GT.json'
    parent = read(u)
    assert len(parent['units'])==148 and not parent['GT_open_attempts']
    with ProcessPoolExecutor(14) as pool:
        receipts = dict(pool.map(age_unit,parent['units'].items()))
    assert not guard
    write(OUT/'age_seal.json',dict(units=receipts,source=pin(u),protocol=sha(OUT/'AGE_PROTOCOL.md'),GT_open_attempts=0))
    print('SEALED AGE FORECASTS',len(receipts),flush=True)


def age_labels(address):
    from scripts.a800_face_proxy_risk import truth

    u = verified(address)
    prev = verified(u['source'])
    d,v = prev['key'].split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    gold = truth(md,target,v)
    base = run.official.fair.source_mask(prev['tasks']['BASE'],prev['pins']['BASE'],md)
    path,h = u['locations']
    assert sha(Path(path))==h and not u['GT_open_attempts']
    with np.load(path) as a:
        q,i,age = a['codes'].T
        x = a['measurements']
    p,r,dual,margin = x.T
    return d,np.c_[age.astype(np.int8),base[q,i],gold[q,i],dual,p,r,.5*(p+r),margin]


def performance(y,score):
    b = y.astype(bool)
    n1 = int(b.sum())
    if n1==0 or n1==len(y):
        return [None,None]
    ranks = rankdata(score)
    auroc = (ranks[b].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))
    order = np.argsort(-score,kind='stable')
    cuts = np.r_[np.flatnonzero(np.diff(score[order]))+1,len(y)]
    tp = np.cumsum(y[order])[cuts-1]
    ap = np.dot(np.diff(np.r_[0,tp])/tp[-1],tp/cuts)
    return [float(auroc),float(ap)]


def age_evaluate():
    p = OUT/'age_seal.json'
    z = read(p)
    assert len(z['units'])==148 and not z['GT_open_attempts']
    raw = defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for d,x in pool.map(age_labels,z['units'].items()):
            raw[d].append(x)
    rows = {d:np.concatenate(v) for d,v in raw.items()}
    rows['ALL'] = np.concatenate(list(rows.values()))
    bins = ('同帧','<1 秒','1–3 秒','3–10 秒')
    result = {}
    for d,x in rows.items():
        g,base,y,dual,p0,r,m,margin = x.T
        section = {}
        for state,state_name in enumerate(('新候选','已选')):
            for group,band in enumerate(bins):
                keep = (g==group)&(base==state)
                lab = y[keep]
                high = p0[keep]>=.90
                section[f'{state_name} {band}'] = dict(n=int(keep.sum()),true=int(lab.sum()),
                    dual=int(dual[keep].sum()),high=int(high.sum()),high_true=int(lab[high].sum()),
                    metrics={a:performance(lab,x0[keep]) for a,x0 in (('POS',p0),('REL',r),('MIX',m),('SOURCE',margin))})
        result[d] = section
    write(OUT/'age_results.json',dict(age=result,source=pin(p),GT_open_attempts=0))
    def fmt(z):
        return ' / '.join(f'{x:.3f}' if x is not None else '—' for x in z)
    data = []
    for d,s in sorted(result.items()):
        for name,r in s.items():
            suffix = ['—','—'] if not r['high'] else [f"{r['high_true']}/{r['high']}",f"{r['high_true']/r['high']:.2%}"]
            data.append([d,name,r['n'],r['true'],r['dual'],
                         *[fmt(r['metrics'][a]) for a in ('POS','REL','MIX','SOURCE')],*suffix])
    cols = ['方向','范围','地址','真匹配','含双轴','教师 AUROC/AP','相对秩','混合','冻结源','旧 p≥.90 真/总','精度']
    lines = ['# 同一视觉得分的因果时间衰减','',
             '相同轨迹连贯观测，最近一次回答的分数向后携带。每个候选–句子–帧只计一次。'
             '本表为后验诊断，模型在线预测和视觉问答均不变。','',
             fan.multi.table(cols,data),'',
             '[预登记](face_relative_reader_20261204_AGE_PROTOCOL.md) · [精确数值](face_relative_reader_20261204_age.json)']
    (OUT/'AGE.md').write_text('\n'.join(lines)+'\n')
    print('AGE RESULTS',result['ALL'],flush=True)



HOLDS = ('AGE1','AGE3','AGE10','AGE10_RANK','SEMANTIC')


def high_rank(obs,raw,ty,q,i,age):
    result = age==0
    check = defaultdict(list)
    for j in np.flatnonzero(~result):
        check[int(obs[i[j],0]),int(q[j]),int(ty[i[j]])].append(int(j))
    now = gaze.by_frame(obs)
    for (t,query,kind),ix in check.items():
        candidates = now[t]
        cols = candidates[ty[candidates]==kind]
        ranked = np.lexsort((obs[cols,1],-raw[query,cols]))
        top = cols[ranked[:(len(cols)+1)//2]]
        result[ix] = np.isin(i[ix],top)
    return result


def hold_unit(address):
    from scripts.a800_face_visibility_return import stable

    guard = gaze.generation_guard()
    u = verified(address)
    old = verified(u['source'])
    receipt = verified(old['bank'])
    s = verified(receipt['plan'])
    d,v,target,md,obs,raw,ty,qt,rows = fan.task_inputs(s['evidence'])
    base = run.official.fair.source_mask(old['tasks']['BASE'],old['pins']['BASE'],md)
    original = run.official.fair.source_mask(old['tasks']['ABS'],old['pins']['ABS'],md)
    path,h = u['locations']
    assert sha(Path(path))==h and not u['GT_open_attempts']
    with np.load(path) as a:
        high = a['measurements'][:,0]>=.90
        q,i,age = a['codes'][high].T
    rank = high_rank(obs,raw,ty,q,i,age)
    stable_text = np.asarray([stable(e['query_text']) for e in md['episodes']],bool)
    check = base.copy()
    use = (age<=1) & rank
    check[q[use],i[use]] = True
    np.testing.assert_array_equal(check,original)
    arms = {'AGE1':age<=1,'AGE3':age<=2,'AGE10':age<=3,'AGE10_RANK':rank,
            'SEMANTIC':(age<=2)|stable_text[q]}
    tasks = {'BASE':old['tasks']['BASE'],'ABS':old['tasks']['ABS']}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['BASE'])
    path = OUT/'hold'/'predictions'/old['key']
    rows = {}
    for a,use in arms.items():
        mask = base.copy()
        mask[q[use],i[use]] = True
        tasks[a] = (tasks['BASE'] if np.array_equal(mask,base) else
                    run.official.compact.save_mask(path/a,md,mask.ravel(),card,a,tasks['BASE']))
        rows[a] = int((mask & ~base).sum())
    assert not guard
    return run.official.seal(path,dict(key=old['key'],tasks=tasks,source=address,
           audit=dict(extra=rows,queries=len(md['episodes']),abs_parity=True)))


def hold_generate():
    guard = gaze.generation_guard()
    start = perf_counter()
    p = OUT/'age_seal.json'
    z = read(p)
    assert len(z['units'])==148 and not z['GT_open_attempts']
    with ProcessPoolExecutor(16) as pool:
        units = dict(pool.map(hold_unit,z['units'].items()))
    assert len(units)==148 and not guard
    write(OUT/'hold'/'before_GT.json',dict(units=units,sources={str(p):sha(p)},seconds=perf_counter()-start,
                                           totals=dict(videos=148,queries=3506,VLM_calls=0),GT_open_attempts=0))
    print('SEALED NEW HOLDS WITH ALL 148 ABS PARITY CHECKS',perf_counter()-start,flush=True)


def hold_evaluate():
    root = OUT/'hold'
    p = root/'before_GT.json'
    assert not read(p)['GT_open_attempts']
    old = read(formal.previous.OUT/'before_GT.json')
    unit_order = [verified(x)['key'] for x in old['units'].items()]
    arms = ('BASE','ABS',*HOLDS)
    comparisons = [(a,'ABS') for a in HOLDS]+[('AGE3','AGE1'),('AGE10','AGE3'),('AGE10','AGE10_RANK')]
    r = run.official.evaluate(root,methods=('ABS',*HOLDS),expected_units=148,unit_order=unit_order,comparisons=comparisons)
    metrics = r['metrics']['native']
    macro = {a:float(np.mean([x[a]['HOTA'] for x in metrics.values()])) for a in arms}
    assert abs(macro['ABS']-45.606774)<.000001
    delta = {a:macro[a]-macro['ABS'] for a in HOLDS}
    gate = {a:delta[a]>=.25 and all(x[a]['HOTA']>x['ABS']['HOTA'] for x in metrics.values()) for a in HOLDS}
    added = {a:[int(x) for x in np.sum([u[a] for u in r['fixed_match_edits'].values()],axis=0)] for a in arms[1:]}
    write(OUT/'hold_results.json',dict(official=r,mean=macro,gain=delta,gate=gate,rows=added,exact_recompute_error=0.))
    table = fan.multi.table
    report = ['# 绝对教师证据的因果持有期限','',
              '完整 148 单元、3,506 个表达。ABS 的 K4 基准加一秒源排名门控对照逐行复现。'
              '扩展预测使用封存的因果地址和不变的 p≥.90。新增教师调用 0。生成 GT 打开 0、官方复算误差 0.0。','',
              table(['方向',*arms],[[d,*[f'{x[a]["HOTA"]:.6f}' for a in arms]] for d,x in metrics.items()]
                    +[['六向均值',*[f'{macro[a]:.6f}' for a in arms]]]),'',
              table(['臂','相对 ABS HOTA','新增匹配','删除匹配','新增未匹配','删除未匹配'],
                    [[a,f'{delta.get(a,0.):+.6f}',*added[a]] for a in arms[1:]]),'',
              f"进入预算交换的门槛 {gate}。预测生成 {r['generated_seconds']:.2f} 秒。评测 {r['eval_seconds']:.2f} 秒。",'',
              '[预登记](face_relative_reader_20261204_HOLD_PROTOCOL.md) · [完整指标](face_relative_reader_20261204_hold.json)']
    (OUT/'HOLD.md').write_text('\n'.join(report)+'\n')
    print('HOLD OFFICIAL',macro,delta,gate,added,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','generate','evaluate','age_generate','age_evaluate','hold_generate','hold_evaluate'))
    globals()[cli.parse_args().stage]()
