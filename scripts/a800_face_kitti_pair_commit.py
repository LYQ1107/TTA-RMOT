"""Test a bounded, fixed-roster commitment to paid causal KITTI pair evidence."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logit

from scripts import a800_face_kitti_pair_clock as pair
from scripts.a800_face_kitti_family_nuisance import single_video
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_pair_commit_20261204'
OUT = pair.OUT.with_name(NAME)
REPORT = pair.REPORT.with_name(NAME)
PROTOCOL = REPORT.with_name(NAME+'_PROTOCOL.md')
ARMS = ('ABS10', 'REL_NOW', 'REL10')
read, write, sha, gaze = pair.read, pair.write, pair.sha, pair.gaze


def accepted(proposal, relative):
    tracks = (proposal['inc'], proposal['out'])
    probs = (proposal['qwen_inside'], proposal['qwen_outside'])
    if probs[0] == probs[1]:
        return None
    low, high = sorted(range(2), key=probs.__getitem__)
    if relative:
        odds = logit(np.clip(probs, 1e-6, 1-1e-6))
        allow = probs[high] >= .5 and odds[high]-odds[low] >= np.log(3)
    else:
        allow = probs[high] >= .8 and probs[low] <= .2
    return (tracks[high], tracks[low]) if allow else None


def replay(obs, base, sides, events, paid, diagnostics=None):
    streams = {a: defaultdict(list) for a in ARMS}
    for row in events:
        for arm in ARMS:
            tracks = accepted(row, relative=arm != 'ABS10')
            if tracks is not None:
                streams[arm][row['frame']].append((row['query'], *tracks, row['half']))
    questions = defaultdict(set)
    for frame, q, track in paid:
        questions[frame].add((q, track))
    result = {arm: base.copy() for arm in ARMS}
    audit = {arm: Counter() for arm in ARMS}
    active = {arm: [] for arm in ARMS}
    previous = None
    for f, cols in gaze.by_frame(obs).items():
        if previous != f-1:
            active = {arm: [] for arm in ARMS}
        pos = dict(zip(map(int, obs[cols,1]), cols, strict=True))
        at = dict(zip(map(int, obs[cols,1]), sides[f], strict=True))
        for arm in ARMS:
            horizon = 0 if arm == 'REL_NOW' else 10
            keep = [(t, q, win, lose, half) for t, q, win, lose, half in active[arm]
                    if f-t <= horizon and at.get(win) == at.get(lose) == half
                    and (q,win) not in questions[f] and (q,lose) not in questions[f]]
            keep.extend((f, *row) for row in streams[arm].get(f, ()))
            active[arm] = keep
            used = set()
            for t,q,win,lose,_ in sorted(keep, key=lambda x:(-x[0], x[1], x[2], x[3])):
                winner, loser = pos[win], pos[lose]
                if diagnostics is not None:
                    state = ('both' if base[q,loser] else 'winner_only') if base[q,winner] else (
                            'loser_only' if base[q,loser] else 'neither')
                    diagnostics[arm]['observed_'+state if t==f else 'later_'+state] += 1
                if base[q,winner] or not base[q,loser] or (q,win) in used or (q,lose) in used:
                    continue
                result[arm][q,winner] = True
                result[arm][q,loser] = False
                used.update(((q,win),(q,lose)))
                audit[arm][int(f-t)] += 1
        previous = f
    return result, {a: dict(c) for a,c in audit.items()}


def contract():
    obs = np.array([[f,t] for f in [0,1,2,3,5] for t in (5,9)])
    base = np.array([[True,False]*5])
    event = dict(frame=0,query=0,inc=5,out=9,half=1,qwen_inside=.6,qwen_outside=.9)
    sides = {f: [1,1] for f in (0,1,2,3,5)}
    paid = [(0,0,5),(0,0,9),(2,0,5)]
    out,audit = replay(obs,base,sides,[event],paid)
    assert audit == {'ABS10':{},'REL_NOW':{0:1},'REL10':{0:1,1:1}}
    assert not out['REL10'][0,0] and out['REL10'][0,3] and out['REL10'][0,4]
    short,_ = replay(obs[:4],base[:,:4],sides,[event],paid[:2])
    assert all(np.array_equal(v[:,:4],short[a]) for a,v in out.items())
    _,crossing = replay(obs,base,sides | {1: [1,0]},[event],paid)
    assert crossing['REL10'] == {0:1}
    print('PASS relative odds, fixed roster, lapse on newer evidence, side continuity and prefix',flush=True)


def read_unit(item):
    file,h = item
    ref = Path(file)
    assert sha(ref) == h
    parent = read(ref)
    assert not parent['GT_open_attempts']
    key = parent['key']
    d,v = key.split('/')
    md = gaze.subset_metadata(pair.TARGET,v)
    obs = np.asarray(md['videos'][v]['observations'])
    base = pair.official.fair.source_mask(parent['tasks']['PAIR'],parent['pins']['PAIR'],md)
    paid_file = ref.with_name('paid_seal.json')
    assert sha(paid_file) == parent['source'][str(paid_file)]
    paid_seal = read(paid_file)
    assert not paid_seal['GT_open_attempts']
    for name,pin in paid_seal['files'].items():
        assert sha(ref.with_name(name)) == pin
    answers = pair.balanced.packed_read(ref.with_name('answers.json.gz'))
    events = pair.balanced.packed_read(ref.with_name('proposals.json.gz'))
    query_index = {q['expression_id']:j for j,q in enumerate(md['episodes'])}
    paid = [(r['frame_id'], query_index[r['query_id']], r['track_id']) for r in answers]
    probs = dict(zip(paid, (r['probability'] for r in answers), strict=True))
    for e in events:
        assert probs[e['frame'],e['query'],e['inc']] == e['qwen_inside']
        assert probs[e['frame'],e['query'],e['out']] == e['qwen_outside']
    plan_file = pair.OUT/'plan.json'
    assert sha(plan_file) == paid_seal['plan']
    row = read(plan_file)['cases'][key]['input']
    sides = pair.balanced.setup_sides(row,md,obs,{})['sides']
    return parent, md, obs, base, sides, events, paid, paid_file


def unit(item):
    guard = gaze.generation_guard()
    file,h = item
    parent,md,obs,base,sides,events,paid,paid_file = read_unit(item)
    key = parent['key']
    d,v = key.split('/')
    result,edits = replay(obs,base,sides,events,paid)
    cutoff = (int(obs[0,0])+int(obs[-1,0]))//2
    mask = obs[:,0]<=cutoff
    pre,_ = replay(obs[mask],base[:,mask],sides,[e for e in events if e['frame']<=cutoff],
                   [r for r in paid if r[0]<=cutoff])
    root = OUT/'units'/key
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=parent['pins']['PAIR'])
    tasks = dict(BASE=parent['tasks']['PAIR'],FORMAL=parent['tasks']['BASE'])
    for arm,bits in result.items():
        np.testing.assert_array_equal(pre[arm],bits[:,mask])
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(bits[:,cols].sum(1),base[:,cols].sum(1))
        tasks[arm] = pair.compact.save_mask(root/arm,md,bits.ravel(),card,arm,tasks['BASE'])
    assert not guard
    return pair.official.seal(root,dict(key=key,source={file:h,str(paid_file):sha(paid_file)},
               tasks=tasks,audit=dict(events=len(events),paid=len(paid),edits=edits)))


def commitment_diagnostic(item):
    guard = gaze.generation_guard()
    f,pin = item
    assert sha(Path(f)) == pin
    current = read(Path(f))
    source = next((p,h) for p,h in current['source'].items() if Path(p).name=='sealed.json')
    _,md,obs,base,sides,events,paid,_ = read_unit(source)
    diagnostics = {a: Counter() for a in ARMS}
    result,_ = replay(obs,base,sides,events,paid,diagnostics=diagnostics)
    for arm,bits in result.items():
        sealed = pair.official.fair.source_mask(current['tasks'][arm],current['pins'][arm],md)
        np.testing.assert_array_equal(bits,sealed)
    assert not guard
    return current['key'],{a:dict(n) for a,n in diagnostics.items()}


def diagnose():
    f = REPORT.with_suffix('.json')
    r = read(f)
    manifest = OUT/'before_GT.json'
    assert sha(manifest) == r['source']
    with ProcessPoolExecutor(8) as workers:
        details = dict(workers.map(commitment_diagnostic,sorted(read(manifest)['units'].items())))
    aggregate = defaultdict(Counter)
    for key,groups in details.items():
        for arm,counts in groups.items():
            aggregate[key.split('/')[0],arm].update(counts)
    columns = [t+'_'+s for t in ('observed','later') for s in ('winner_only','both','neither','loser_only')]
    rows = [[d,a,*[c[n] for n in columns]] for (d,a),c in sorted(aggregate.items())]
    r['commitment_opportunities'] = dict(columns=columns, rows=rows, by_video=details)
    write(f,r)
    title = '## 已获支持的配对为何没有换位'
    report = REPORT.with_suffix('.md')
    text = report.read_text().split(title)[0]
    explanation = table(['方向','方法','当帧仅保留胜者','当帧二者均保留','当帧二者均排除','当帧仅保留负方',
                         '后续仅保留胜者','后续二者均保留','后续二者均排除','后续仅保留负方'], rows)
    report.write_text(text+'\n'+title+'\n\n'+explanation+'\n',encoding='utf-8')
    print(rows,flush=True)


def retained_pair_truth(item):
    from scripts.a800_face_proxy_risk import truth

    f,pin = item
    assert sha(Path(f)) == pin
    u = read(Path(f))
    source = next((p,h) for p,h in u['source'].items() if Path(p).name=='sealed.json')
    _,md,obs,base,_,events,_,_ = read_unit(source)
    y = truth(md,pair.TARGET,u['key'].split('/')[1])
    pos = {tuple(o):i for i,o in enumerate(obs)}
    counts = Counter()
    for e in events:
        ranked = accepted(e,relative=True)
        if ranked is None:
            continue
        q = e['query']
        winner,loser = (pos[e['frame'],t] for t in ranked)
        if base[q,winner] and base[q,loser]:
            counts[f'{int(y[q,winner])}{int(y[q,loser])}'] += 1
    return u['key'],dict(counts)


def oracle_diagnose():
    f = REPORT.with_suffix('.json')
    r = read(f)
    manifest = OUT/'before_GT.json'
    receipt = read(OUT/'official_receipts.json')
    assert not r['GT_open_attempts'] and r['source']==sha(manifest)==receipt['predictions']
    assert receipt['exact_recompute_error'] == 0
    with ProcessPoolExecutor(8) as workers:
        counts = dict(workers.map(retained_pair_truth, sorted(read(manifest)['units'].items())))
    total = defaultdict(Counter)
    for key,n in counts.items():
        total[key.split('/')[0]].update(n)
    rows = [[d,*[n[k] for k in ('11','10','01','00')]] for d,n in sorted(total.items())]
    r['retained_pair_oracle'] = dict(columns=['both_gt','only_winner_gt','only_loser_gt','neither_gt'],
                                     rows=rows,by_video=counts)
    write(f,r)
    report = REPORT.with_suffix('.md')
    title = '## 两人都保留的离线标签构成'
    old = report.read_text().split(title)[0]
    report.write_text(old+'\n'+title+'\n\n【GT，仅诊断】在封存后按官方 IoU0.5 一对一候选真值计数。\n\n'+
        table(['方向','都是真候选','仅较高者为真','仅较低者为真','均不是真候选'],rows)+'\n',encoding='utf-8')
    print('ORACLE',rows,flush=True)


def generate():
    contract()
    start = perf_counter()
    guard = gaze.generation_guard()
    source = pair.OUT/'before_GT.json'
    m = read(source)
    assert not m['GT_open_attempts'] and len(m['units']) == 8
    with ProcessPoolExecutor(8) as workers:
        units = dict(workers.map(unit, sorted(m['units'].items())))
    assert len(units) == 8 and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p) for p in (source,PROTOCOL)},
          totals=dict(units=8,episodes=1724),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def evaluate():
    r = pair.official.evaluate(OUT,methods=ARMS,expected_units=8)
    units = sorted(read(OUT/'before_GT.json')['units'].items())
    with ProcessPoolExecutor(8) as workers:
        by_video = dict(workers.map(single_video,units))
    r['by_video'] = by_video
    directions = r['metrics']['native']
    gates = {}
    rows = []
    for d,m in directions.items():
        h = m['REL10']['HOTA']
        gates[d] = (h-m['BASE']['HOTA'] >= .15 and h > max(m['REL_NOW']['HOTA'],m['ABS10']['HOTA'])
                    and m['REL10']['AssA'] >= m['BASE']['AssA'])
        rows.extend([d,arm,x['HOTA'],x['HOTA']-m['BASE']['HOTA'],*[x[k] for k in
                ('DetA','AssA','DetRe','IDF1','TP50','FP50','rows')]] for arm,x in m.items())
    r['gates'] = gates
    write(REPORT.with_suffix('.json'),r)
    body = ['# KITTI 既有付费证据的固定人数配对承诺',
        f'晋级 {gates}。8 单元，1,724 条表达。全部预测先封存再官评，复算误差 0.0。生成 GT 打开、未来帧、GPU 与新增教师调用均为零。',
        table(['方向','方法','HOTA','较 BASE','DetA','AssA','DetRe','IDF1','TP50','FP50','行数'],rows),
        table(['单元',*next(iter(by_video.values()))],[[k,*v.values()] for k,v in by_video.items()]),
        table(['单元','验证臂','当帧换位','后续换位'],
          [[u,a,e.get('0',0),sum(v for j,v in e.items() if int(j)>0)]
           for u,x in r['audits'].items() for a,e in x['edits'].items()]),
        f'CPU 封存 {r["generated_seconds"]:.2f} 秒，组级官评与归因 {r["eval_seconds"]:.2f} 秒。'
        'BASE 为上一轮原生 PAIR，FORMAL 为当前正式名单。使用 4 个 KITTI DEV 物理视频的点估计。',
        f'[预登记]({PROTOCOL.name}) · [机器结果]({REPORT.name}.json)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    print(gates,[(r[0],r[1],r[2]) for r in rows],flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','evaluate','diagnose','oracle_diagnose'))
    globals()[cli.parse_args().phase]()
