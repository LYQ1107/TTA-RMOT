"""Use separate positive and negative visual references outside the observed identity."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from scripts import a800_face_colour_constancy as pixels
from scripts import a800_face_entry_budget as clock
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_query_refresh import protected_projection
from scripts.a800_face_measurement_tables import table

NAME = 'face_contrastive_memory_20261203'
OUT = clock.OUT.with_name(NAME)
full,gaze,read,sha,write = clock.full,clock.gaze,clock.read,clock.sha,clock.write
DECODERS = ('FIXED','RECURSIVE','SHAM')
MODES = (*DECODERS,'RECURSIVE_AT_BASE','BASE_AT_RECURSIVE')


def distance(current, previous):
    visible = np.isfinite(current[:,None]).all(-1) & np.isfinite(previous[None,:]).all(-1)
    s = ((current[:,None]-previous[None,:])**2).sum(-1)*.5
    total = np.where(visible,s,0).sum(-1)
    n = visible.sum(-1)
    return np.divide(total,n,out=np.full(total.shape,np.inf),where=n>0)


def appearance_probability(d, allowed, positive):
    positive_dist = np.where(allowed & positive,d,np.inf).min(1)
    negative_dist = np.where(allowed & ~positive,d,np.inf).min(1)
    measured = np.isfinite(positive_dist) & np.isfinite(negative_dist) & (np.minimum(positive_dist,negative_dist)<=.25)
    result = np.full(len(d),np.nan)
    a,b = positive_dist[measured],negative_dist[measured]
    result[measured] = np.divide(b,a+b,out=np.full(len(a),.5),where=a+b>0)
    return result


def arm_masks(base, prob, adjusted, protected):
    difference = (base & (prob<=.2) & (adjusted<.5)) | (~base & (prob>=.8) & (adjusted>.5))
    return base ^ (difference & ~protected)


def causal_readout(obs, native, roster, rgb, types, entries, fps, *, proposals=None):
    memory = defaultdict(dict)
    questions = defaultdict(list)
    for f,q,k,_,p in entries:
        questions[f].append((q,k,p))
    # The two feedback groups are appearance evidence below and above the source probability.
    feedback = np.zeros((2,2))
    contributions = defaultdict(lambda:np.zeros_like(feedback))
    seen = set()
    valid_rgb = np.isfinite(rgb).all(-1).any(-1)
    probabilities = expit(native)
    colors = np.sqrt(rgb)
    out = {a:roster.copy() for a in DECODERS}
    protected = np.zeros_like(roster)
    order = native.copy()
    record = []
    summary = Counter()
    for f,ix in gaze.by_frame(obs).items():
        track = obs[ix,1]
        kind = types[ix]
        address = {int(k):i for i,k in enumerate(track)}
        acquired = {(q,tr) for q,tr,_ in questions[f]}
        per_track = np.stack([feedback-contributions.get(tr,0.) for tr in track])
        weight = np.clip(per_track[:,:,0]/(1+per_track[:,:,1]),0.,1.)
        rotated = np.arange(len(ix))
        for category in np.unique(kind):
            i = np.flatnonzero(kind==category)
            rotated[i] = np.roll(i,1)
        learn = defaultdict(list)
        for q,group in list(memory.items()):
            for tr,(t,c,p) in list(group.items()):
                if f-t>10*fps:
                    del group[tr]
            if not group:
                del memory[q]
                continue
            last = list(group.items())
            refs = np.array([r[1][1] for r in last])
            signs = np.array([r[1][-1] for r in last],bool)
            if signs.all() or not signs.any():
                continue
            ids = obs[refs,1]
            allowed = (track[:,None]!=ids) & (kind[:,None]==types[refs])
            ordinary = distance(colors[ix],colors[refs])
            normal = appearance_probability(ordinary,allowed,signs)
            sham = appearance_probability(ordinary[rotated],allowed,signs)
            old = probabilities[q,ix]
            diff = normal-old
            local_weight = weight[np.arange(len(track)),(diff>=0).astype(int)]
            mixed = old+local_weight*diff
            fixed = (normal+old)*.5
            masked = np.array([(q,tr) in seen or (q,tr) in acquired for tr in track])
            protected[q,ix] = masked
            summary['finite_unqueried'] += int((np.isfinite(normal)&~masked).sum())
            summary['decisive_unqueried'] += int((((normal>=.8)|(normal<=.2))&~masked).sum())
            if proposals is not None:
                proposals[0,q,ix] = roster[q,ix] & ~masked & (normal<=.2)
                proposals[1,q,ix] = ~roster[q,ix] & ~masked & (normal>=.8)
            for arm,p,adj in zip(DECODERS,(normal,normal,sham),(fixed,mixed,(sham+old)*.5),strict=True):
                out[arm][q,ix] = arm_masks(roster[q,ix],p,adj,masked)
            changed = np.isfinite(mixed) & (local_weight>0) & ~masked
            order[q,ix[changed]] = logit(np.clip(mixed[changed],1e-6,1-1e-6))
            for at,tr,p in questions[f]:
                if at!=q or (q,tr) in seen:
                    continue
                j = address[tr]
                if np.isfinite(normal[j]):
                    learn[tr].append((int(diff[j]>=0),float(diff[j]),p-old[j]))
                    record.append([int(f),q,int(tr),p,float(old[j]),float(normal[j]),float(mixed[j])])
        for q in range(len(roster)):
            protected[q,ix] |= [(q,tr) in seen or (q,tr) in acquired for tr in track]
        for tr,updates in learn.items():
            state = contributions[tr]
            for side,delta,y in updates:
                dw = np.array([delta*y,delta*delta])
                feedback[side] += dw
                state[side] += dw
        for q,tr,p in questions[f]:
            j = ix[address[tr]]
            seen.add((q,tr))
            if valid_rgb[j] and (p<=.1 or p>=.9):
                group = memory[q]
                group.pop(tr,None)
                sign = p>=.9
                group[tr] = (f,j,sign)
                peers = [k for k,v in group.items() if v[2]==sign]
                if len(peers)>4:
                    del group[peers[0]]
                summary['reference_writes'] += 1
    for a in DECODERS:
        np.testing.assert_array_equal(out[a][protected],roster[protected])
    out['RECURSIVE_AT_BASE'] = protected_projection(operational_order(order,out['RECURSIVE'],obs),roster,protected,obs)
    out['BASE_AT_RECURSIVE'] = protected_projection(operational_order(native,roster,obs),out['RECURSIVE'],protected,obs)
    return out,record,dict(summary)


def contract():
    dist = np.array([[.01,.20],[.2,.01],[.5,.7],[0.,0.]])
    p = appearance_probability(dist,np.ones_like(dist,bool),np.array([True,False]))
    np.testing.assert_allclose(p,[.2/.21,.01/.21,np.nan,.5])
    truth = np.array([True,False,True,False])
    output = arm_masks(truth,np.array([.1,.9,.1,.9]),np.array([.4,.6,.4,.6]),np.array([0,0,1,1],bool))
    np.testing.assert_array_equal(output,[False,True,True,False])
    obs = np.asarray([[f,t] for f in range(4) for t in (1,2,3)])
    clr = np.tile(np.eye(3)[:,None,:],(4,1,1))
    raw = np.zeros((1,len(obs)))
    anchor = np.ones(raw.shape,bool)
    book = [(0,0,1,'CROP',.99),(0,0,2,'CROP',.0),(2,0,3,'CROP',.3)]
    big,r,_ = causal_readout(obs,raw,anchor,clr,np.zeros(len(obs),int),book,10)
    cut = obs[:,0]<=2
    small,s,_ = causal_readout(obs[cut],raw[:,cut],anchor[:,cut],clr[cut],np.zeros(cut.sum(),int),book,10)
    for mode in MODES:
        np.testing.assert_array_equal(big[mode][:,cut],small[mode])
    assert [x for x in r if x[0]<=2]==s
    print('PASS signed visual contrast, paid protection and pre-reply prefix',flush=True)


def one(item):
    path,pin = item
    guard = gaze.generation_guard()
    start = perf_counter()
    p = Path(path)
    assert sha(p)==pin
    row = read(p)
    assert not row['GT_open_attempts']
    d,v,_,target,metadata,obs,base,scores = clock.bank(row['unit'])
    colors,_,feature_sha = pixels.read_features(target,v,obs,row['cut'])
    rgb = colors[1]
    types = pixels.typed_candidates(metadata['videos'][v])[0] if target=='KITTI-V2' else np.zeros(len(obs),int)
    checked = obs[:,0]<=row['cut']
    masks,record,stats = causal_readout(obs,scores,base,rgb,types,row['paid'],clock.FPS[target])
    short,other,_ = causal_readout(obs[checked],scores[:,checked],base[:,checked],rgb[checked],types[checked],
                                  [q for q in row['paid'] if q[0]<=row['cut']],clock.FPS[target])
    assert [r for r in record if r[0]<=row['cut']]==other
    root = OUT/d/v
    ref = dict(row['unit']['task'],method='BASE')
    tasks = [ref]
    new = []
    tab = [(ref,base)]
    for arm,value in masks.items():
        np.testing.assert_array_equal(value[:,checked],short[arm])
        identical = next((t for t,mask in tab if np.array_equal(value,mask)),None)
        if identical is None:
            assert not guard
            t = full.publish_prediction(root/arm,metadata,value,d,arm)
            new.append(t)
            tab.append((t,value))
        else:
            t = dict(identical,method=arm)
        tasks.append(t)
    pins = {t['folder']:sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}
    assert not guard and len(tasks)==len(MODES)+1
    stamp = root/'sealed.json'
    write(stamp,dict(direction=d,video=v,tasks=tasks,new=new,pins=pins,plan=pin,pixel=feature_sha,
                     calls=len(row['paid']),episodes=row['unit']['episodes'],tokens=row['unit']['tokens'],
                     stats=stats,forecast=record,seconds=perf_counter()-start,GT_open_attempts=0))
    return str(stamp),sha(stamp)


def generate():
    guard = gaze.generation_guard()
    p = clock.OUT/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts'] and all(sha(Path(f))==h for f,h in z['source'].items())
    assert all(sha(Path(f))==h for f,h in z['margin_hashes'].items())
    with ProcessPoolExecutor(16) as pool:
        units = dict(pool.map(one,z['plans'].items()))
    values = [read(Path(f)) for f in units]
    tasks = [t for u in values for t in u['new']]
    assert len(values)==148 and sum(u['calls'] for u in values)==14038 and sum(u['episodes'] for u in values)==3506
    assert not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,parent=sha(p),GT_open_attempts=0))
    print('SEALED 148 units',len(tasks),'unique upcoming official tasks',flush=True)


def offline_errors(u):
    from scripts.a800_face_proxy_risk import truth

    d,v = u['direction'],u['video']
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    cache = {t['folder']:gaze.mask_from_seal(Path(t['folder']),md) for t in u['tasks'] if t['method']=='BASE'}
    base, = cache.values()
    counts = {}
    for t in u['tasks']:
        k = t['folder']
        if k not in cache:
            cache[k]=gaze.mask_from_seal(Path(k),md)
        m = cache[k]
        add,drop = m&~base,base&~m
        counts[t['method']] = [int(x.sum()) for x in (add&y,add&~y,drop&y,drop&~y)]
    return d,v,counts


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts'] and z['parent']==sha(clock.OUT/'before_GT.json')
    data = []
    for f,h in z['units'].items():
        f = Path(f)
        assert sha(f)==h
        u = read(f)
        assert all(sha(Path(p)/'predictions_seal.json')==pin for p,pin in u['pins'].items())
        data.append(u)
    assert len(data)==148
    pending = z['tasks']
    official = evaluate_many(pending,max_workers=22,use_cache=False) if pending else dict(evaluated_tasks=0,cache_hits=0)
    assert not official['cache_hits'] and official['evaluated_tasks']==len(pending)
    with ProcessPoolExecutor(12) as pool:
        errors = list(pool.map(offline_errors,data))
    results = {}
    detail,behaviors,edit_rows = [],[],[]
    for d,(_,target) in gaze.PAIRS.items():
        group = [u for u in data if u['direction']==d]
        chosen = {a:[t for u in group for t in u['tasks'] if t['method']==a] for a in ('BASE',*MODES)}
        clusters = defaultdict(dict)
        m = {}
        ablations = {}
        for a,refs in chosen.items():
            assert len(refs)==len(group)
            val,bystat,err = full.run.cold.result(refs)
            assert err==0
            for v,k in bystat.items():
                r = clusters[clock.recording(v) if target=='SportsMOT' else v]
                r[a] = r.get(a,0)+k
            m[a]=val
            changes = np.asarray([row[a] for direction,_,row in errors if direction==d]).sum(0)
            edit_rows.append([d,a,*changes.tolist()])
            detail.append([d,a,*[val[k] for k in ('HOTA','AssA','DetA','DetRe','TP50','FP50')]])
        for arm in ('BASE','FIXED','SHAM'):
            ablations[arm] = clock.intervals(clusters,'RECURSIVE',arm,target=='KITTI-V2')
        ablations['rank_at_base'] = clock.intervals(clusters,'RECURSIVE_AT_BASE','BASE',target=='KITTI-V2')
        ablations['rank_at_adapt'] = clock.intervals(clusters,'RECURSIVE','BASE_AT_RECURSIVE',target=='KITTI-V2')
        f = np.asarray([r[3:] for u in group for r in u['forecast']]).reshape(-1,4)
        losses = np.mean((f[:,1:]-f[:,:1])**2,axis=0).tolist() if len(f) else [None]*3
        s = Counter()
        for u in group:
            s.update(u['stats'])
        behaviors.append([d,sum(u['calls'] for u in group),s['reference_writes'],s['finite_unqueried'],
                          s['decisive_unqueried'],len(f),*losses])
        results[d]=dict(metrics=m,paired=ablations,forecasts=len(f),teacher_Brier=losses,coverage=dict(s))
    macro={a:mean(x['metrics'][a]['HOTA'] for x in results.values()) for a in ('BASE',*MODES)}
    wins=sum(min(x['paired'][k]['delta'] for k in ('BASE','FIXED','SHAM'))>0 for x in results.values())
    gain=macro['RECURSIVE']-macro['BASE']
    rank=macro['RECURSIVE_AT_BASE']-macro['BASE']
    passed=gain>=.3 and wins>=4 and rank>0 and macro['RECURSIVE']>max(macro['FIXED'],macro['SHAM'])
    dest = full.run.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(source=sha(p),official=official,results=results,macro=macro,
                                         wins=wins,passed=passed,edits=edit_rows,GT_open_attempts=0))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 双符号视觉记忆的六方向试验',
        f'六方向共 148 个方向–视频、3,506 条表达。固定原 14,038 次教师答复，没有新增教师或 GPU。'
        f'共 740 项派生名单，{len(pending)} 项独立封存后由无缓存官评求值，其余逐行相同。HOTA 精确复算差为 0.0。'
        '每视频预测及预报前缀逐项一致，生成 GT 打开 0。',
        f"RECURSIVE 较当前组合 {gain:+.6f} HOTA，固定原人数的内部排序差 {rank:+.6f}，"
        f"同时高于原方法及两控为 {wins}/6 方向。晋级{'通过' if passed else '未通过'}。",
        table(['方案','宏 HOTA'],list(macro.items())),
        table(['方向','方法','HOTA','AssA','DetA','DetRe','TP50','FP50'],detail),
        table(['方向','已付费','高置信参考写入','触及未问行','出现强区分行','首问预报数','源 Brier','视觉 Brier','递归 Brier'],behaviors),
        table(['方向','方法','新增真','新增误选','去掉真','去掉误选'],edit_rows),
        table(['方向','差项','HOTA 差','95% 视频聚类区间'],[[d,k,v['delta'],v['ci95']] for d,r in results.items()
                                                          for k,v in r['paired'].items()]),
        '预报使用后到的原教师软答评分。固定人数是同冻结连续分、名单投影和直接证据锁定的内部诊断。全部数据为 DEV。',
        f'[登记]({NAME}_PROTOCOL.md) · [上一轮预算覆盖]({clock.NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(macro,'wins',wins,'passed',passed,flush=True)


def audit_forecasts(u):
    from scripts.a800_face_proxy_risk import truth

    d,v = u['direction'],u['video']
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    rec = np.asarray(u['forecast'],dtype=float).reshape(-1,7)
    if not len(rec):
        return d,v,np.zeros((3,13)).tolist()
    obs = {tuple(key):i for i,key in enumerate(md['videos'][v]['observations'])}
    frames,queries,tracks = rec[:,:3].astype(int).T
    cols = [obs[f,k] for f,k in zip(frames,tracks,strict=True)]
    y = truth(md,target,v)[queries,cols]
    teacher,source,visual,recurse = rec[:,3:].T
    choices = np.stack((source,visual,(source+visual)/2,recurse))
    teacher_err = (choices-teacher)**2
    gt_err = (choices-y)**2
    truth_vote = (choices>=.5)==y
    s = []
    for keep in (np.ones(len(y),bool),visual<=.2,visual>=.8):
        s.append([int(keep.sum()),*teacher_err[:,keep].sum(1).tolist(),*gt_err[:,keep].sum(1).tolist(),
                  *truth_vote[:,keep].sum(1).tolist()])
    return d,v,s


def calibration():
    src = OUT/'before_GT.json'
    z = read(src)
    report = read(full.run.PUBLIC/(NAME+'.json'))
    assert not z['GT_open_attempts'] and report['source']==sha(src) and len(z['units'])==148
    subjects = []
    for f,h in z['units'].items():
        assert sha(Path(f))==h
        subjects.append(read(Path(f)))
    with ProcessPoolExecutor(12) as pool:
        audit = list(pool.map(audit_forecasts,subjects))
    rows = []
    for d in gaze.PAIRS:
        affected = np.asarray([r for k,_,r in audit if k==d]).sum(0)
        assert affected[0,0]==report['results'][d]['forecasts']
        for kind, x in zip(('全部','视觉 ≤ .2','视觉 ≥ .8'),affected,strict=True):
            n = int(x[0])
            measures = (x[1:]/n).tolist() if n else [None]*12
            rows.append([d,kind,n,*measures])
    saved = full.run.PUBLIC/(NAME+'_CALIBRATION')
    write(saved.with_suffix('.json'),dict(source=sha(src),ground_truth_offline=True,rows=rows,units=audit))
    saved.with_suffix('.md').write_text('\n\n'.join((
        '# 后到教师答复与固定真匹配的误差',
        '事后核验。只使用先于该次答复输出并已封存的预报，在完全相同的地址分别对照真实教师软答和官方固定候选匹配。'
        '地址由原付费策略选中，且必须能找到正负参考，无法代表所有未问候选。结果用于解释，保留原晋级门槛与预测。',
        table(['方向','范围','样本','源教师 Brier','视觉教师 Brier','等权教师 Brier','递归教师 Brier',
               '源真值 Brier','视觉真值 Brier','等权真值 Brier','递归真值 Brier',
               '源真值准确率','视觉真值准确率','等权真值准确率','递归真值准确率'],rows),
        f'[六方向原试验]({NAME}.md)'
    ))+'\n',encoding='utf-8')
    print('Verified all pre-reply forecasts on the exact recorded candidate labels',flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','evaluate','calibration'))
    globals()[cli.parse_args().phase]()
