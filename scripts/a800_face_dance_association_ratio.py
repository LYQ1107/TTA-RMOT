"""Test a joint detection and association proxy with previous Dance evidence."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_association_utility as previous
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_association_ratio_20261204'
OUT = previous.OUT.with_name(NAME)
REPORT = previous.REPORT.with_name(NAME)
PROTOCOL = REPORT.with_name(NAME+'_PROTOCOL.md')
CONTROLS = previous.CONTROLS
CELLS = previous.CELLS
gaze, read, sha, write = previous.gaze, previous.read, previous.sha, previous.write
official, label = previous.official, previous.label


def contract():
    random = np.random.RandomState(0)
    sizes = random.uniform(0,10,size=(2,80,5))
    g,d = 2+sizes
    a = 1+random.rand(80,5)*(np.minimum(g,d)-2)
    p = random.rand(80,5)
    prior = np.tile(-np.arange(5),(80,1))
    k = np.arange(80)[:,None]%6
    gain = previous.increment(a,g,d,p)
    got = previous.ratio_ranks(a,g,d,p,gain,k,prior)
    for j,(a0,g0,d0,p0,gain0) in enumerate(zip(a,g,d,p,gain,strict=True)):
        u = g0+d0-a0
        base = np.sum(a0*a0*((1-p0)/u+p0/(u+1)))
        den = np.sum(u+p0)+k[j,0]
        def objective(keep):
            return (base+gain0[keep].sum())/(den-p0[keep].sum())
        exact = max(objective(list(ids)) for ids in combinations(range(5),k[j,0]))
        np.testing.assert_allclose(objective(got[j]<k[j,0]),exact,rtol=0,atol=1e-12)
    print('PASS 80 tiny exact subset problems, spanning 0 to 5 selections',flush=True)


def generate_one(item):
    guard = gaze.generation_guard()
    f,h = item
    src = Path(f)
    assert sha(src)==h
    archive = read(src)
    assert not archive['GT_open_attempts']
    d,v = archive['key'].split('/')
    root = OUT/'units'/d/v
    if (marker:=root/'sealed.json').exists():
        x = read(marker)
        assert x['source']=={f:h} and not x['GT_open_attempts']
        return str(marker),sha(marker)
    for path,pin in archive['source'].items():
        assert sha(Path(path))==pin
    old = read(previous.slices.PARENT/d/v/'sealed.json')
    assert not old['GT_open_attempts']
    md = gaze.subset_metadata('Dance',v)
    obs = np.asarray(md['videos'][v]['observations'])
    rosters = {s:gaze.mask_from_seal(Path(old['old'][s]['folder']),md) for s in previous.order.SOURCES}
    cut = (int(obs[0,0])+int(obs[-1,0]))//2
    values = previous.probabilities(old,md,obs,cut,rosters,arms=('RATIO',))['RATIO']
    tasks = {k:t for k,t in archive['tasks'].items() if not k.startswith('ROTATE_')}
    for k,t in tasks.items():
        assert sha(official.stamp_for(t))==archive['pins'][k]
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=archive['pins']['BASE'])
    frames = list(gaze.by_frame(obs).values())
    for a,b in CELLS:
        name = label('RATIO',a,b)
        mask = previous.order.fair.project_framewise(values[a],rosters[b],obs)
        for ix in frames:
            np.testing.assert_array_equal(mask[:,ix].sum(axis=1),rosters[b][:,ix].sum(axis=1))
        tasks[name] = official.compact.save_mask(root/name,md,mask.ravel(),card,name,tasks['BASE'])
    assert not guard
    return official.seal(root,dict(key=archive['key'],source={f:h},tasks=tasks,audit={}))


def generate():
    guard = gaze.generation_guard()
    contract()
    source = previous.OUT/'before_GT.json'
    raw = read(source)
    official_receipt = read(previous.OUT/'official_receipts.json')
    assert official_receipt['predictions']==sha(source) and official_receipt['exact_recompute_error']==0
    assert not raw['GT_open_attempts']
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_one, list(raw['units'].items())))
    assert len(units)==50 and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p) for p in (source,PROTOCOL)},
         totals=dict(units=50,episodes=850),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def compare():
    raw = label('RATIO','P','P')
    pairs = [(raw,'BASE'),(raw,'EXPECTED_P_AT_P'),(raw,'OPEN_P_AT_P')]
    for k in CONTROLS:
        dest = label('RATIO','P',k)
        pairs.extend([(dest,k),(dest,label('RATIO',k,k)),(raw,label('RATIO',k,'P')),
            (raw,label('H100',k,'P')),(dest,label('EXPECTED','P',k)),(dest,label('OPEN','P',k))])
    return pairs


def evaluate():
    tests = compare()
    r = official.evaluate(OUT,methods=tuple(label('RATIO','P',k) for k in ('P',*CONTROLS)),
                          expected_units=50,comparisons=tests)
    heading, rows, checks = [], [], {}
    p = label('RATIO','P','P')
    for d,grades in r['metrics']['native'].items():
        h = lambda key: grades[key]['HOTA']
        native = h(p)>=h('BASE')
        symmetric = all(h(label('RATIO','P',k))>h(label('RATIO',k,k)) and h(p)>h(label('RATIO',k,'P'))
                        for k in CONTROLS)
        strong = all(h(label('RATIO','P',k))>h(k) and h(p)>h(label('H100',k,'P')) for k in CONTROLS)
        checks[d] = dict(native=native,symmetric=symmetric,strong=strong,passed=native and symmetric and strong)
        for a,b in tests:
            interval = r['intervals'][d]['intervals'][f'{a}-{b}']
            heading.append([d,a,b,h(a)-h(b),*[grades[a][k]-grades[b][k] for k in ('DetA','AssA')],ci(interval)])
        rows.extend([d,k,*[v[f] for f in ('HOTA','DetA','AssA','DetRe','IDF1','rows')]] for k,v in grades.items())
    r['gates'] = checks
    write(REPORT.with_suffix('.json'),r)
    sections = ['# Dance 因果检测与关联比值的官方验证',
        f'逐方向门槛 {checks}。两方向共 50 个 DEV 单元与 850 个表达。',
        table(['方向','方法','对照','HOTA 差','DetA 差','AssA 差','95% 视频聚类区间'],heading),
        table(['方向','方法','HOTA','DetA','AssA','DetRe','IDF1','行数'],rows),
        f'新增 350 套预测的半视频前缀与逐帧人数一致。先封存再独立 TrackEval，复算误差为 0.0。'
        f'封存 CPU {r["generated_seconds"]:.2f} 秒，评测与归因 {r["eval_seconds"]:.2f} 秒。'
        '新增教师、模型训练、GPU 与生成 GT 打开次数均为 0。',
        f'[预登记]({PROTOCOL.name}) · [机器结果]({REPORT.name}.json)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    print(checks,[(d,a,b,round(x,4)) for d,a,b,x,_,_,_ in heading],flush=True)


def evidence_audit_unit(item):
    from scripts.a800_face_proxy_risk import truth

    f,h = item
    marker = Path(f)
    assert sha(marker)==h
    unit = read(marker)
    d,v = unit['key'].split('/')
    path,pin = next(iter(unit['source'].items()))
    assert sha(Path(path))==pin
    prior = read(Path(path))
    h100 = previous.slices.PARENT/d/v/'sealed.json'
    assert sha(h100)==prior['source'][str(h100)]
    initial = read(h100)
    dual = Path(initial['source'][1])
    assert sha(dual)==initial['primary']
    md = gaze.subset_metadata('Dance',v)
    obs = np.asarray(md['videos'][v]['observations'])
    qids = {r['expression_id']:j for j,r in enumerate(md['episodes'])}
    events = previous.order.dual.evidence(read(dual.parent/'dual_actions.json'),
              read(dual.parent/'dual_batches.json'),qids)
    matched = truth(md,'Dance',v)
    category = np.zeros(matched.shape,dtype=np.uint8)
    direct, shared, last = set(), set(), None
    for frame,ix in gaze.by_frame(obs).items():
        ids = {t:j for t,j in zip(obs[ix,1],ix,strict=True)}
        direct = {(q,t) for q,t in direct if t in ids} if last==frame-1 else set()
        shared = shared & ids.keys() if last==frame-1 else set()
        answered = events.get(frame,())
        shared.update(t for _,t,_,p in answered if p is not None)
        for t in shared:
            category[:,ids[t]] = 1
        for q,t in direct:
            category[q,ids[t]] = 2
        for q,t,_,_ in answered:
            category[q,ids[t]] = 3
            direct.add((q,t))
        last = frame
    masks = {k:official.fair.source_mask(unit['tasks'][k],unit['pins'][k],md)
             for k in ('RATIO_P_AT_P','BASE','EXPECTED_P_AT_P')}
    new = masks['RATIO_P_AT_P']
    out = {}
    for ref in ('BASE','EXPECTED_P_AT_P'):
        old = masks[ref]
        add,remove = new & ~old,old & ~new
        out[ref] = [[int((v0 & (category==i)).sum()) for v0 in (add&matched,remove&matched,add&~matched,remove&~matched)]
                    for i in range(4)]
    return d,v,out


def evidence_audit():
    f = REPORT.with_suffix('.json')
    result = read(f)
    before = OUT/'before_GT.json'
    receipt = read(OUT/'official_receipts.json')
    assert receipt['predictions']==sha(before)==result['source'] and receipt['exact_recompute_error']==0
    with ProcessPoolExecutor(12) as workers:
        per_video = list(workers.map(evidence_audit_unit,sorted(read(before)['units'].items())))
    counts = defaultdict(Counter)
    labels = ['无当前连续段证据','仅轨迹共享视野','同轨同句历史答复','当帧直接问答']
    for d,v,rows in per_video:
        for ref,groups in rows.items():
            for t,values in zip(labels,groups,strict=True):
                counts[d,ref,t].update(dict(enumerate(values)))
    rows = [[*k,*[n[i] for i in range(4)]] for k,n in sorted(counts.items())]
    result['answer_support_audit'] = dict(codes=labels,per_video=per_video,rows=rows)
    write(f,result)
    report = REPORT.with_suffix('.md')
    header = '## 改动来自哪些付费证据'
    text = report.read_text().split(header)[0]
    summary = table(['方向','参照','因果证据','增加真','删去真','增加未匹配','删去未匹配'],rows)
    report.write_text(text+'\n'+header+'\n\n【GT，仅诊断】固定候选的一对一匹配在预测封存之后计数。\n\n'
                      +summary+'\n',encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','generate','evaluate','evidence_audit'))
    globals()[cli.parse_args().stage]()
