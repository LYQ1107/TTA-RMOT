"""Reassess the Dance fixed-count gap using a causal association increment."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_causal_association_gain as official
from scripts import a800_face_dance_association_slices as slices
from scripts import a800_face_dance_order_evidence as order
from scripts import a800_face_dance_roster_relax as roster
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_dance_association_utility_20261204'
OUT = slices.OUT.with_name(NAME)
REPORT = PUBLIC/NAME
PROTOCOL = REPORT.with_name(NAME+'_PROTOCOL.md')
gaze, read, sha, write = order.gaze, order.read, order.sha, order.write
CONTROLS = order.fair.WITH_SIDE
ARMS = ('EXPECTED','ROTATE')
OWN = [(k,k) for k in order.SOURCES]
SWAPS = [p for k in CONTROLS for p in (('P',k),(k,'P'))]
CELLS = OWN+SWAPS
DECAY = np.exp2(-1/20)


def increment(a,g,d,p):
    u = g+d-a
    return p*(2*a+1)/(u+1) - (1-p)*a*a/(u*(u+1))


def ratio_ranks(a, g, d, p, gain, k, prior_order, priority=None):
    u = g+d-a
    numerator = (a*a*((1-p)/u+p/(u+1))).sum(axis=1,keepdims=True)
    denominator = (u+p).sum(axis=1,keepdims=True)+k
    value = np.zeros_like(numerator)
    for _ in range(20):
        keys = (-prior_order,-p,-(gain+value*p))
        if priority is not None:
            keys += (-priority.astype(np.int8),)
        ranked = np.argsort(np.lexsort(keys,axis=1),axis=1)
        chosen = ranked<k
        current = (numerator+(chosen*gain).sum(axis=1,keepdims=True))/(denominator-(chosen*p).sum(axis=1,keepdims=True))
        if np.max(np.abs(current-value))<=1e-12:
            return ranked
        value = current
    raise RuntimeError('fractional roster ranking did not converge in 20 iterations')


def causal_ranks(obs, soft, prior_order, own, *, arms=ARMS, reservations=None):
    """Keep per-query sufficient statistics on the model's own decisions."""
    reservations = {} if reservations is None else reservations
    order = {arm: np.empty_like(prior_order) for arm in arms}
    states = {arm: None for arm in arms}
    previous, last = {}, None
    for frame, ix in gaze.by_frame(obs).items():
        ids = obs[ix,1]
        # Use ID order for the sham, without relying on input row ordering.
        paired = [(j,previous[t]) for j in np.argsort(ids) if (t:=ids[j]) in previous] if last==frame-1 else []
        curr, past = map(np.asarray,zip(*paired)) if paired else ([],[])
        p = soft[:,ix]
        k = own[:,ix].sum(axis=1,keepdims=True)
        for arm in arms:
            history = np.zeros((3,*p.shape),dtype=np.float64)
            if paired:
                history[:,:,curr] = states[arm][:,:,past]*DECAY
            ranked = history
            if arm=='ROTATE' and len(paired)>1:
                ranked = history.copy()
                ranked[:,:,curr] = history[:,:,np.roll(curr,1)]
            a,g,d = ranked
            a,g,d = a+1,g+2,d+2
            gain = increment(a,g,d,p)
            if arm=='RATIO' or arm in reservations:
                priority = reservations[arm][:,ix] if arm in reservations else None
                rank = ratio_ranks(a,g,d,p,gain,k,prior_order[:,ix],priority=priority)
            else:
                rank = np.argsort(np.lexsort((-prior_order[:,ix],-p,-gain),axis=1),axis=1)
            order[arm][:,ix] = -rank
            chosen = rank<k
            history[0] += p*chosen
            history[1] += p
            history[2] += chosen
            states[arm] = history
        previous = {t:j for j,t in enumerate(ids)}
        last = frame
    return order


def contract():
    a,g,d = 2.5,4.,6.
    u = g+d-a
    for p in (0.,.2,.5,.8,1.):
        after_yes = (a+1)**2/(u+1)-a*a/(u+1)
        after_no = a*a/(u+1)-a*a/u
        np.testing.assert_allclose(increment(a,g,d,p),p*after_yes+(1-p)*after_no)
    obs = np.array([[1,1],[1,2],[2,1],[2,2],[4,1],[4,2]])
    soft = np.array([[.95,.05,.53,.56,.53,.56],[.01,.96,.6,.58,.6,.58]])
    prior = np.array([[0,-1,-1,0,-1,0],[-1,0,0,-1,0,-1]])
    own = prior>=0
    r = causal_ranks(obs,soft,prior,own)
    cut = causal_ranks(obs[:4],soft[:,:4],prior[:,:4],own[:,:4])
    for arm in ARMS:
        np.testing.assert_array_equal(cut[arm],r[arm][:,:4])
        np.testing.assert_array_equal(r[arm][:,4:],prior[:,4:])
    assert r['EXPECTED'][0,2]>r['EXPECTED'][0,3]
    assert r['ROTATE'][0,2]<r['ROTATE'][0,3]
    print('PASS association increment, past-state contrast and causal expiry',flush=True)


def read_event_sources(old,md):
    control,primary = (Path(p) for p in old['source'])
    assert sha(control)==old['control'] and sha(primary)==old['primary']
    records = [read(p) for p in (control,primary)]
    for src,r in zip((control,primary),records,strict=True):
        assert not r['GT_open_attempts']
        assert all(sha(src.parent/k)==v for k,v in r['files'].items())
    qids = {r['expression_id']:j for j,r in enumerate(md['episodes'])}
    primary_events = order.dual.evidence(read(primary.parent/'dual_actions.json'),read(primary.parent/'dual_batches.json'),qids)
    act = read(control.parent/'answers.json')
    uniform = [dict(a['request'],probability=a['answer']['yes_probability'],key=a['answer']['request_id'],
                    causal_frames=a['causal_frames'],cache_hit=False) for a in act]
    control_events = order.dual.evidence(uniform,read(control.parent/'batches.json'),qids)
    return control.parent/'sorting.npz', primary_events, control_events


def probabilities(old,md,obs,cut,rosters,*,arms=ARMS):
    source_file, primary_events, control_events = read_event_sources(old,md)
    all_ranks = {arm:{} for arm in ('OPEN',*arms)}
    with np.load(source_file) as raw:
        for source in order.SOURCES:
            native = rosters[source]
            events = primary_events if source=='P' else control_events
            orig,soft = order.reorder(obs,raw[source],events,half_life=1.,return_soft=True)
            prefix = obs[:,0]<=cut
            earlier,p = order.reorder(obs[prefix],raw[source][:,prefix],
                {f:v for f,v in events.items() if f<=cut},half_life=1.,return_soft=True)
            np.testing.assert_array_equal(orig[:,prefix],earlier)
            np.testing.assert_array_equal(soft[:,prefix],p)
            r = causal_ranks(obs,soft,orig,native,arms=arms)
            short = causal_ranks(obs[prefix],p,earlier,native[:,prefix],arms=arms)
            for arm,values in r.items():
                np.testing.assert_array_equal(values[:,prefix],short[arm])
                all_ranks[arm][source] = values
            all_ranks['OPEN'][source] = orig
    return all_ranks


def label(arm,a,b):
    return f'{arm}_{a}_AT_{b}'


def generate_one(item):
    guard = gaze.generation_guard()
    f,h,old_open,oh = item
    src, old_open = Path(f),Path(old_open)
    assert sha(src)==h and sha(old_open)==oh
    old, opened = read(src),read(old_open)
    assert opened['source']=={f:h} and not old['GT_open_attempts'] and not opened['GT_open_attempts']
    d,v = (old['old']['P'][k] for k in ('pair','video'))
    root = OUT/'units'/d/v
    if (seal:=root/'sealed.json').exists():
        prev = read(seal)
        assert prev['source']=={f:h,str(old_open):oh} and not prev['GT_open_attempts']
        return str(seal),sha(seal)
    md = gaze.subset_metadata('Dance',v)
    obs = np.asarray(md['videos'][v]['observations'])
    rosters = {s:gaze.mask_from_seal(Path(old['old'][s]['folder']),md) for s in order.SOURCES}
    cut = (int(obs[0,0])+int(obs[-1,0]))//2
    values = probabilities(old,md,obs,cut,rosters)
    tasks = {'BASE':old['old']['P'],**{k:old['old'][k] for k in CONTROLS}}
    for a,b in SWAPS:
        tasks[label('H100',a,b)] = old['tasks'][f'{a}_AT_{b}']
    packed = official.compact
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),
                baseline_sha=sha(official.stamp_for(tasks['BASE'])))
    frames = list(gaze.by_frame(obs).values())
    edits = {}
    for arm in ('OPEN',*ARMS):
        for a,b in CELLS:
            name = label(arm,a,b)
            mask = order.fair.project_framewise(values[arm][a],rosters[b],obs)
            for ix in frames:
                np.testing.assert_array_equal(mask[:,ix].sum(axis=1),rosters[b][:,ix].sum(axis=1))
            if arm=='OPEN':
                task = opened['tasks'][name]
                assert sha(official.stamp_for(task))==opened['seals'][name]
                np.testing.assert_array_equal(mask,gaze.mask_from_seal(Path(task['folder']),md))
                tasks[name] = task
            else:
                tasks[name] = packed.save_mask(root/name,md,mask.ravel(),card,name,tasks['BASE'])
            edits[name] = int((mask!=rosters[b]).sum())
    assert not guard
    return official.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={f:h,str(old_open):oh},audit=dict(edits=edits)))


def generate():
    guard = gaze.generation_guard()
    contract()
    f, old = order.references(slices.PARENT)
    op, opened = order.references(roster.OUT)
    refs = {tuple(Path(p).parts[-3:-1]):(p,h) for p,h in opened['units'].items()}
    inputs = [(p,h,*refs[tuple(Path(p).parts[-3:-1])]) for p,h in old['units'].items()]
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_one,inputs))
    assert len(units)==50 and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p) for p in (f,op,PROTOCOL)},
        totals=dict(units=50,episodes=850),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def pair_tests():
    tests = []
    for k in CONTROLS:
        for arm in ('EXPECTED','ROTATE','OPEN'):
            tests.extend([(label(arm,'P',k),label(arm,k,k)),(label(arm,'P','P'),label(arm,k,'P'))])
        for b in ('H100','OPEN','ROTATE'):
            tests.append((label('EXPECTED','P',k),label(b,'P',k)))
    tests.extend((label(a,'P','P'),'BASE') for a in ('EXPECTED','ROTATE','OPEN'))
    return tests


def interrupted(item):
    from scripts.a800_face_proxy_risk import truth

    p,h = item
    f = Path(p)
    assert sha(f)==h
    u = read(f)
    d,v = u['key'].split('/')
    md = gaze.subset_metadata('Dance',v)
    bank = md['videos'][v]
    boxes = np.array([line.split(',')[2:6] for line in bank['lines']],dtype=float)
    _,before = slices.geometry(np.asarray(bank['observations']),boxes)
    adjacent = before>=0
    y = truth(md,'Dance',v)
    joined = y[:,adjacent] & y[:,before[adjacent]]
    out = {}
    for k in CONTROLS:
        names = [label(arm,'P',k) for arm in ('H100','OPEN',*ARMS)] + [label('EXPECTED',k,k)]
        for name in names:
            selected = official.fair.source_mask(u['tasks'][name],u['pins'][name],md)
            lost = selected[:,before[adjacent]] & ~selected[:,adjacent] & joined
            out[name] = dict(adjacent=int(joined.sum()),breaks=int(lost.sum()))
    return d,v,out


def evaluate():
    methods = tuple(label(arm,'P',k) for arm in ('OPEN',*ARMS) for k in CONTROLS)
    tests = pair_tests()
    r = official.evaluate(OUT,methods=methods,expected_units=50,comparisons=tests)
    bydir = r['metrics']['native']
    checks = {}
    for d,grades in bydir.items():
        h = lambda m: grades[m]['HOTA']
        native = h(label('EXPECTED','P','P')) >= h('BASE')
        fair = all(h(label('EXPECTED','P',k)) > h(label('EXPECTED',k,k)) and
                   h(label('EXPECTED','P','P')) > h(label('EXPECTED',k,'P')) for k in CONTROLS)
        history = all(h(label('EXPECTED','P',k)) > h(label(arm,'P',k)) for k in CONTROLS for arm in ('OPEN','ROTATE'))
        checks[d] = dict(native=native,fair=fair,history=history,passed=native and fair and history)
    sealed = OUT/'before_GT.json'
    master = read(sealed)
    proof = read(OUT/'official_receipts.json')
    assert proof['predictions']==sha(sealed) and proof['exact_recompute_error']==0
    with ProcessPoolExecutor(12) as workers:
        raw = list(workers.map(interrupted,sorted(master['units'].items())))
    interrupted_by_dir = defaultdict(Counter)
    for d,v,rows in raw:
        for name,counts in rows.items():
            interrupted_by_dir[d,name].update(counts)
    r.update(gates=checks,interruption_by_video=raw)
    write(REPORT.with_suffix('.json'),r)
    near = []
    for d,grades in bydir.items():
        for a,b in tests:
            x,y = grades[a],grades[b]
            band = r['intervals'][d]['intervals'][f'{a}-{b}']
            near.append([d,a,b,x['HOTA']-y['HOTA'],x['DetA']-y['DetA'],x['AssA']-y['AssA'],ci(band)])
    rows = [[d,k,*[v[f] for f in ('HOTA','DetA','AssA','DetRe','IDF1','rows')]] for d,m in bydir.items() for k,v in m.items()]
    heading = [
        '# Dance 因果关联效用与同人数官评',
        f'共同晋级 {all(g["passed"] for g in checks.values())}。分方向门槛 {checks}。',
        '两方向共 50 个 DEV 单元与 850 个表达。新名单 700 份，复用已核对的一秒排序与同提示强对照。'
        '维持所有视觉费用、原 F25 候选框和 ID。预测全部在独立 TrackEval 之前封存。复算误差为 0.0。',
        table(['方向','方法','HOTA','DetA','AssA','DetRe','IDF1','行数'],rows),
        table(['方向','方法','对照','HOTA 差','DetA 差','AssA 差','95% 视频聚类区间'],near),
        '相邻真匹配上的选择中断仅在封存后计数。相同物理 ID 必须相邻两帧均能一对一匹配。',
        table(['方向','方法','相邻真匹配对','中断'],[[d,k,v['adjacent'],v['breaks']] for (d,k),v in sorted(interrupted_by_dir.items())]),
        f'CPU 封存 {r["generated_seconds"]:.2f} 秒、官评与候选归因 {r["eval_seconds"]:.2f} 秒。'
        '新增教师、GPU 和生成 GT 打开均为 0。从封存问答起算。',
        f'[预登记]({PROTOCOL.name}) · [机器表]({REPORT.name}.json)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(heading)+'\n',encoding='utf-8')
    print(checks,[(d,a,b,round(delta,4),round(ass,4)) for d,a,b,delta,_,ass,_ in near if a.startswith('EXPECTED')],flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().stage]()
