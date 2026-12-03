"""Reserve evidenced outfit candidates during the causal Dance ratio selection."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_association_ratio as ratio
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_side_reserve_20261204'
OUT = ratio.OUT.with_name(NAME)
REPORT = ratio.REPORT.with_name(NAME)
PROTOCOL = REPORT.with_name(NAME+'_PROTOCOL.md')
ARMS = ('SIDE_RESERVE','ROSTER_RESERVE')
gaze, read, sha, write = ratio.gaze, ratio.read, ratio.sha, ratio.write
utility, official, label = ratio.previous, ratio.official, ratio.label
CONTROLS, CELLS = utility.CONTROLS, utility.CELLS


def priorities(obs, own, events):
    zero = np.zeros_like(own)
    flags,_ = utility.order.dual.readouts(obs,zero,zero,events)
    measured = flags['RSI_ANY'] & own
    placebo = np.zeros_like(measured)
    direct, last = set(), None
    for frame,ix in gaze.by_frame(obs).items():
        tracks = obs[ix,1]
        ids = {t:j for t,j in zip(tracks,ix,strict=True)}
        direct = {(q,t) for q,t in direct if t in ids} if last==frame-1 else set()
        direct.update((q,t) for q,t,_,_ in events.get(frame,()))
        for q,t in direct:
            measured[q,ids[t]] = False
        for q in np.flatnonzero(measured[:,ix].any(axis=1)):
            keep = ix[own[q,ix]]
            ordered = keep[np.argsort(obs[keep,1])]
            placebo[q,ordered] = np.roll(measured[q,ordered],1)
        np.testing.assert_array_equal(measured[:,ix].sum(1),placebo[:,ix].sum(1))
        last = frame
    return dict(zip(ARMS,(measured,placebo),strict=True))


def contract():
    x = np.random.RandomState(0)
    g,d = 2+x.uniform(0,10,(2,48,5))
    a = 1+x.rand(48,5)*(np.minimum(g,d)-2)
    p = x.rand(48,5)
    prior = np.tile(-np.arange(5),(48,1))
    k = (np.arange(48)%6)[:,None]
    gain = utility.increment(a,g,d,p)
    mask = x.rand(48,5)>.6
    found = utility.ratio_ranks(a,g,d,p,gain,k,prior,priority=mask)
    for j,(a0,g0,d0,p0,gain0,lock) in enumerate(zip(a,g,d,p,gain,mask,strict=True)):
        u = g0+d0-a0
        base = np.sum(a0*a0*((1-p0)/u+p0/(u+1)))
        den = np.sum(u+p0)+k[j,0]
        def objective(pick):
            return lock[pick].sum(),(base+gain0[pick].sum())/(den-p0[pick].sum())
        expected = max(objective(list(ids)) for ids in combinations(range(5),k[j,0]))
        np.testing.assert_allclose(objective(found[j]<k[j,0]),expected,rtol=0,atol=1e-12)
    now = utility.ratio_ranks(a,g,d,p,gain,k,prior)
    empty = utility.ratio_ranks(a,g,d,p,gain,k,prior,priority=np.zeros_like(mask))
    np.testing.assert_array_equal(now,empty)
    obs = np.array([[1,1],[1,4],[2,1],[2,4],[4,1],[4,4]])
    own = np.ones((2,6),dtype=bool)
    seen = {1:[(0,1,.95,np.array([.1,.95]))]}
    pre = priorities(obs,own,seen)
    assert pre['SIDE_RESERVE'][1].tolist()==[True,False,True,False,False,False]
    assert pre['ROSTER_RESERVE'][1].tolist()==[False,True,False,True,False,False]
    assert not pre['SIDE_RESERVE'][0].any()
    print('PASS 48 exact quota-constrained subsets, open equivalence and evidence expiry',flush=True)


def per_source(old,md,obs,cut,native):
    source_file,selected,uniform = utility.read_event_sources(old,md)
    keep = obs[:,0]<=cut
    ranks = {key:{} for key in ARMS}
    report = {}
    with np.load(source_file) as raw:
        for source in utility.order.SOURCES:
            calls = selected if source=='P' else uniform
            early_calls = {t:v for t,v in calls.items() if t<=cut}
            order,soft = utility.order.reorder(obs,raw[source],calls,half_life=1.,return_soft=True)
            pre_order,pre_soft = utility.order.reorder(obs[keep],raw[source][:,keep],early_calls,
                                                       half_life=1.,return_soft=True)
            np.testing.assert_array_equal(order[:,keep],pre_order)
            np.testing.assert_array_equal(soft[:,keep],pre_soft)
            reserved = priorities(obs,native[source],calls)
            before = priorities(obs[keep],native[source][:,keep],early_calls)
            model = utility.causal_ranks(obs,soft,order,native[source],arms=ARMS,reservations=reserved)
            test = utility.causal_ranks(obs[keep],pre_soft,pre_order,native[source][:,keep],arms=ARMS,reservations=before)
            for arm in ARMS:
                np.testing.assert_array_equal(reserved[arm][:,keep],before[arm])
                np.testing.assert_array_equal(model[arm][:,keep],test[arm])
                ranks[arm][source] = model[arm]
            flags,control = (reserved[a] for a in ARMS)
            report[source] = {'reserved':int(flags.sum()),'changed_placebo':int((flags^control).sum())}
    return ranks,report


def generate_one(item):
    guard = gaze.generation_guard()
    f,h = item
    source = Path(f)
    assert sha(source)==h
    old = read(source)
    assert not old['GT_open_attempts']
    d,v = old['key'].split('/')
    unit = OUT/'units'/d/v
    if (f0:=unit/'sealed.json').exists():
        saved = read(f0)
        assert saved['source']=={f:h} and not saved['GT_open_attempts']
        return str(f0),sha(f0)
    prior,pin = next(iter(old['source'].items()))
    assert sha(Path(prior))==pin
    pinned = read(Path(prior))
    parent = utility.slices.PARENT/d/v/'sealed.json'
    assert sha(parent)==pinned['source'][str(parent)]
    ref = read(parent)
    md = gaze.subset_metadata('Dance',v)
    obs = np.asarray(md['videos'][v]['observations'])
    native = {s:gaze.mask_from_seal(Path(ref['old'][s]['folder']),md) for s in utility.order.SOURCES}
    cut = (int(obs[0,0])+int(obs[-1,0]))//2
    models,report = per_source(ref,md,obs,cut,native)
    tasks = {a:t for a,t in old['tasks'].items()
            if a in ('BASE',*CONTROLS) or a.startswith(('RATIO_','H100_'))}
    for k,t in tasks.items():
        assert sha(official.stamp_for(t))==old['pins'][k]
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['BASE'])
    frames = list(gaze.by_frame(obs).values())
    for arm in ARMS:
        for a,b in CELLS:
            name = label(arm,a,b)
            mask = utility.order.fair.project_framewise(models[arm][a],native[b],obs)
            for ix in frames:
                np.testing.assert_array_equal(mask[:,ix].sum(axis=1),native[b][:,ix].sum(axis=1))
            tasks[name] = official.compact.save_mask(unit/name,md,mask.ravel(),card,name,tasks['BASE'])
    assert not guard
    return official.seal(unit,dict(key=f'{d}/{v}',source={f:h},tasks=tasks,audit=report))


def generate():
    guard = gaze.generation_guard()
    contract()
    f = ratio.OUT/'before_GT.json'
    source = read(f)
    stamped = read(ratio.OUT/'official_receipts.json')
    assert stamped['predictions']==sha(f) and stamped['exact_recompute_error']==0
    assert not source['GT_open_attempts']
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_one,sorted(source['units'].items())))
    assert len(units)==50 and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(x):sha(x) for x in (f,PROTOCOL)},
                  totals=dict(units=50,episodes=850),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def evaluations():
    comparisons = []
    for arm in ARMS:
        own = label(arm,'P','P')
        comparisons.extend([(own,'BASE'),(own,'RATIO_P_AT_P')])
        for k in CONTROLS:
            face = label(arm,'P',k)
            comparisons.extend([(face,k),(face,label(arm,k,k)),(own,label(arm,k,'P')),
                (face,label('RATIO','P',k)),(face,label('H100','P',k)),(own,label('H100',k,'P'))])
    comparisons += [(label(ARMS[0],'P',k),label(ARMS[1],'P',k)) for k in ('P',*CONTROLS)]
    return comparisons


def evaluate():
    methods = tuple(label(a,'P',k) for a in ARMS for k in ('P',*CONTROLS))
    comparisons = evaluations()
    r = official.evaluate(OUT,methods=methods,expected_units=50,comparisons=comparisons)
    outcomes, diffs, rows = {}, [], []
    for d,metrics in r['metrics']['native'].items():
        a = ARMS[0]
        own = label(a,'P','P')
        h = lambda n: metrics[n]['HOTA']
        native = h(own)>=h('BASE')
        strong = all(h(label(a,'P',k))>h(k) for k in CONTROLS)
        reciprocal = all(h(own)>h(label(a,k,'P')) for k in CONTROLS)
        support = all(h(label(a,'P',k))>h(label(b,'P',k)) for k in CONTROLS for b in ('RATIO',ARMS[1]))
        outcomes[d] = dict(native=native,original_control=strong,reciprocal=reciprocal,
                           reservation=support,passed=native and strong and reciprocal and support)
        for a,b in comparisons:
            m,n = metrics[a],metrics[b]
            interval = r['intervals'][d]['intervals'][f'{a}-{b}']
            diffs.append([d,a,b,*[m[k]-n[k] for k in ('HOTA','DetA','AssA')],ci(interval)])
        rows += [[d,k,*[m[x] for x in ('HOTA','DetA','AssA','IDF1','rows')]] for k,m in metrics.items()]
    aggregate = defaultdict(Counter)
    for unit,sources in r['audits'].items():
        for source,n in sources.items():
            aggregate[unit.split('/')[1],source].update(n)
    r['gates'] = outcomes
    write(REPORT.with_suffix('.json'),r)
    sections = ['# Dance 只保留有独立服装证据的原成员',
        f'双向门槛 {outcomes}。全部 50 个方向–视频、850 条表达、700 套新名单。'
        '前缀、人数、付费证据连续性全部通过。先封存后独立 TrackEval，复算误差为 0.0。',
        table(['方向','排序','参照','HOTA 差','DetA 差','AssA 差','95% 视频聚类区间'],diffs),
        table(['方向','方法','HOTA','DetA','AssA','IDF1','行数'],rows),
        table(['方向','源','保留的候选–表达行','同量错配改变的行'],[[d,s,c['reserved'],c['changed_placebo']]
            for (d,s),c in sorted(aggregate.items())]),
        f'CPU 封存 {r["generated_seconds"]:.2f} 秒，官评与候选归因 {r["eval_seconds"]:.2f} 秒。'
        '生成 GT 打开、未来帧、额外教师与 GPU 调用均为 0。从原 F25 已封存输入回放。',
        f'[预登记]({PROTOCOL.name}) · [机器结果]({REPORT.name}.json)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    print(outcomes,[(d,a,b,round(x,4)) for d,a,b,x,_,_,_ in diffs if a.startswith(ARMS[0])],flush=True)


def restored_evidence(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin = item
    p = Path(path)
    assert sha(p)==pin
    current = read(p)
    d,v = current['key'].split('/')
    raw,h = next(iter(current['source'].items()))
    assert sha(Path(raw))==h
    old = read(Path(raw))
    previous_task,checksum = next(iter(old['source'].items()))
    assert sha(Path(previous_task))==checksum
    parent = utility.slices.PARENT/d/v/'sealed.json'
    assert sha(parent)==read(Path(previous_task))['source'][str(parent)]
    md = gaze.subset_metadata('Dance',v)
    obs = np.asarray(md['videos'][v]['observations'])
    _,events,_ = utility.read_event_sources(read(parent),md)
    masks = {k:official.fair.source_mask(current['tasks'][k],current['pins'][k],md)
             for k in ('BASE','RATIO_P_AT_P',*(label(a,'P','P') for a in ARMS))}
    reserved = priorities(obs,masks['BASE'],events)
    y = truth(md,'Dance',v)
    change = {}
    r = masks['RATIO_P_AT_P']
    for arm in ARMS:
        old_anchor = reserved[arm]
        use = masks[label(arm,'P','P')]
        assert (use | ~old_anchor).all()
        restored = old_anchor & ~r
        added, removed = use & ~r,r & ~use
        change[arm] = dict(protected=int(old_anchor.sum()),
            restored_match=int((restored & y).sum()),restored_unmatched=int((restored & ~y).sum()),
            added_match=int((added & y).sum()),removed_match=int((removed & y).sum()),
            added_unmatched=int((added & ~y).sum()),removed_unmatched=int((removed & ~y).sum()))
    return d,v,change


def evidence_audit():
    receipt = OUT/'official_receipts.json'
    manifest = OUT/'before_GT.json'
    result_file = REPORT.with_suffix('.json')
    result = read(result_file)
    assert sha(receipt)==result['receipt'] and sha(manifest)==result['source']
    assert read(receipt)['exact_recompute_error']==0 and not read(manifest)['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        values = list(pool.map(restored_evidence,sorted(read(manifest)['units'].items())))
    total = defaultdict(Counter)
    for d,_,row in values:
        for arm,x in row.items():
            total[d,arm].update(x)
    keys = ('protected','restored_match','restored_unmatched','added_match','removed_match','added_unmatched','removed_unmatched')
    rows = [[d,arm,*[x[k] for k in keys]] for (d,arm),x in sorted(total.items())]
    result['anchor_audit'] = dict(per_video=values,columns=keys,rows=rows)
    write(result_file,result)
    report = REPORT.with_suffix('.md')
    title = '## 保留了哪些行'
    old = report.read_text().split(title)[0]
    summary = table(['方向','方法','保留总数','恢复真保留','恢复未匹配保留','总增真','总删真','总增未匹配','总删未匹配'],rows)
    report.write_text(old+'\n'+title+'\n\n【GT，仅诊断】固定自有人数，比照无保留 RATIO，在所有预测封存后以同一候选匹配计算。\n\n'
                      +summary+'\n',encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','generate','evaluate','evidence_audit'))
    globals()[cli.parse_args().stage]()
