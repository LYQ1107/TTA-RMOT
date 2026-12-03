"""Matched-count attribution of current, short-lived and permanent paid locks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_covisible_order as prior
from scripts.a800_face_kitti_paraphrase_pool import frame_ranks, pick
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_lock_age_20261203'
OUT = prior.OUT.with_name(NAME)
REPORT = prior.REPORT.with_name(NAME)
common,read,write,sha,compact = prior.common,prior.read,prior.write,prior.sha,prior.compact
gaze,fair = prior.gaze,prior.fair
MODES = ('UNION','LIVE10','FRAME')
PAIRS = ('MAIN_AT_POOL','POOL_AT_MAIN')
ARMS = ('POOL',*(a+'__'+p for a in MODES for p in PAIRS))
SOURCE = prior.OUT/'before_GT.json'


def locks(obs, shape, permanent, tapes):
    events = defaultdict(set)
    for tape in tapes.values():
        for f,q,track,_ in tape:
            events[f].add((q,track))
    _, ids = np.unique(obs[:,1],return_inverse=True)
    slots = ids.max()+1
    expiry = np.full((shape[0],slots),-1,int)
    last = np.full(slots,-2,int)
    current,live = np.zeros(shape,bool),np.zeros(shape,bool)
    for f,ix in gaze.by_frame(obs).items():
        code = ids[ix]
        restart = code[last[code]!=f-1]
        expiry[:,restart] = -1
        place = {int(obs[i,1]):i for i in ix}
        for q,t in events.get(f,()):
            j = place[t]
            current[q,j] = True
            expiry[q,ids[j]] = f+10
        live[:,ix] = expiry[:,code]>=f
        last[code] = f
    assert not (live & ~permanent).any() and not (current & ~live).any()
    return {'UNION':permanent,'LIVE10':live,'FRAME':current}


def decode(obs,types,raw,base,policy):
    result = {age+'__'+p:base[p.split('_AT_')[1]].copy() for age in MODES for p in PAIRS}
    for cols in gaze.by_frame(obs).values():
        for kind in (1,2):
            ix = cols[types[cols]==kind]
            if not len(ix):
                continue
            for a,b in (('MAIN','POOL'),('POOL','MAIN')):
                ranks = 2.*base[a][:,ix]+frame_ranks(raw[a][:,ix])
                slots, own = base[b][:,ix],base[a][:,ix]
                for name,mask in policy.items():
                    old = mask[:,ix]
                    filled = pick(ranks,slots,old)
                    np.testing.assert_array_equal(filled.sum(1),slots.sum(1))
                    np.testing.assert_array_equal(filled[old],slots[old])
                    np.testing.assert_array_equal(pick(ranks,own,old),own)
                    result[f'{name}__{a}_AT_{b}'][:,ix] = filled
    return result


def contract():
    obs = np.array([[f,t] for f in (1,2,4,5,15,16) for t in (11,12)])
    base = np.ones((1,len(obs)),bool)
    tape = {'MAIN':[(1,0,11,.8),(4,0,12,.4),(5,0,12,.7),(15,0,12,.3)],
            'POOL':[(4,0,11,.2)]}
    masks = locks(obs,base.shape,base,tape)
    np.testing.assert_array_equal(masks['FRAME'],[[True,False,False,False,True,True,False,True,False,True,False,False]])
    np.testing.assert_array_equal(masks['LIVE10'],[[True,False,True,False,True,True,True,True,False,True,False,True]])
    print('PASS paid-frame equality, fresh-lock renewal and expiry across gaps',flush=True)


def generate_unit(item):
    guard = gaze.generation_guard()
    t0 = perf_counter()
    f,fp = item
    p = Path(f)
    parent = read(p)
    assert sha(p)==fp and not parent['GT_open_attempts']
    source = next(iter(parent['source'].items()))
    old,d,v,md,obs,types,_,raw,base,lock,tapes = prior.phase_inputs(*source)
    masks = locks(obs,base['MAIN'].shape,lock,tapes)
    outputs = decode(obs,types,raw,base,masks)
    cut = (int(obs[0,0])+int(obs[-1,0]))//2
    early = obs[:,0]<=cut
    trimmed = {k:[r for r in t if r[0]<=cut] for k,t in tapes.items()}
    short_locks = locks(obs[early],(len(base['MAIN']),int(early.sum())),lock[:,early],trimmed)
    for a,b in masks.items():
        np.testing.assert_array_equal(b[:,early],short_locks[a])
    short = decode(obs[early],types[early],{k:r[:,early] for k,r in raw.items()},
                   {k:r[:,early] for k,r in base.items()},short_locks)
    root = OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=fp)
    tasks = {a:parent['tasks'][a] for a in ('BASE','POOL')}
    counts = {k:int(x.sum()) for k,x in masks.items()}
    changed = {}
    for tag,mask in outputs.items():
        np.testing.assert_array_equal(mask[:,early],short[tag])
        _,other = tag.split('__')
        compare = 'NOW__'+other
        saved = fair.source_mask(parent['tasks'][compare],parent['pins'][compare],md)
        n = int((mask!=saved).sum())
        if tag.startswith('UNION'):
            assert n==0
        tasks[tag] = parent['tasks'][compare] if n==0 else compact.save_mask(root/tag,md,mask.ravel(),
                                                                              card,tag,parent['tasks'][compare])
        changed[tag] = n
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={f:fp},
           audit=dict(locks=counts,changed=changed,cost=old['audit']['cost'],seconds=perf_counter()-t0)))


def generate():
    contract()
    guard = gaze.generation_guard()
    clock = perf_counter()
    source = read(SOURCE)
    assert not source['GT_open_attempts'] and len(source['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate_unit,sorted(source['units'].items())))
    assert not guard
    protocol = REPORT.with_name(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p) for p in (SOURCE,protocol)},
          totals=dict(units=8,episodes=1724),seconds=perf_counter()-clock,GT_open_attempts=0))


def capacity(item):
    from scripts.a800_face_proxy_risk import truth

    f,h = item
    p = Path(f)
    u = read(p)
    old_file,digest = next(iter(u['source'].items()))
    assert sha(p)==h and sha(Path(old_file))==digest and not u['GT_open_attempts']
    original = next(iter(read(Path(old_file))['source'].items()))
    _,d,v,md,obs,types,_,_,base,lock,tapes = prior.phase_inputs(*original)
    policy = locks(obs,base['MAIN'].shape,lock,tapes)
    ref = base['POOL']
    labels = truth(md,'KITTI-V2',v)
    tally = Counter()
    for arm,locked in policy.items():
        tag = arm+'__MAIN_AT_POOL'
        proposal = fair.source_mask(u['tasks'][tag],u['pins'][tag],md)
        for ix in gaze.by_frame(obs).values():
            for k in (1,2):
                j = ix[types[ix]==k]
                y,z,m = labels[:,j],ref[:,j],locked[:,j]
                tally[arm+'_cap'] += int(((y&z&m).sum(1)+np.minimum((y&~m).sum(1),(z&~m).sum(1))).sum())
        tally[arm+'_main'] = int((proposal&labels).sum())
    tally['pool'] = int((ref&labels).sum())
    return u['key'],dict(tally)


def report():
    r = common.evaluate(OUT,methods=ARMS,expected_units=8)
    manifest = OUT/'before_GT.json'
    with ProcessPoolExecutor(8) as pool:
        capacity_by_video = dict(pool.map(capacity,read(manifest)['units'].items()))
    rows,paired,support,gates = [],[],[],{}
    for d,arms in r['metrics']['native'].items():
        h = {name:a['HOTA'] for name,a in arms.items()}
        all_slots = Counter()
        for name,c in capacity_by_video.items():
            if name.startswith(d+'/'):
                all_slots.update(c)
        for a,m in arms.items():
            rows.append([d,a,*[m[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50','rows')]])
        for mode in MODES:
            f,b = h[mode+'__MAIN_AT_POOL'],h[mode+'__POOL_AT_MAIN']
            delta = f-h['UNION__MAIN_AT_POOL']
            paired.append([d,mode,f,delta,f-h['POOL'],h['BASE']-b])
            support.append([d,mode,all_slots[mode+'_cap'],all_slots[mode+'_cap']-all_slots['UNION_cap'],
                            all_slots[mode+'_main'],all_slots[mode+'_main']-all_slots['UNION_main'],all_slots['pool']])
            if mode=='LIVE10':
                gates[d] = delta>0 and f>h['POOL'] and h['BASE']>b
    r.update(comparisons=paired,capacities=capacity_by_video,gates=gates)
    write(REPORT.with_suffix('.json'),r)
    doc = [
        '# KITTI 固定名额的付费保护时效',
        '两个方向全部 1,724 条表达和四录像。双方同用每种保护方案，全部当前付费候选始终保持人数方原选择。'
        '永久保护逐位复现之前的 NOW 双向结果。所有臂先封存再官评，HOTA 复算误差 0.0。',
        f'LIVE10 两向联合晋级 {all(gates.values())}。',
        table(['方向','保护','主配 pooled HOTA','相对永久保护','同 pooled 人数主差','同正式人数主差'],paired),
        table(['方向','实验臂','HOTA','DetA','AssA','IDF1','TP50','FP50','行数'],rows),
        '【ORACLE，仅诊断】下表为保持同类别人数后固定候选 IoU .5 的理论命中上界与实际命中。',
        table(['方向','保护','真匹配上界','上界较永久保护增量','实际命中','命中较永久保护增量','pooled 命中'],support),
        f"生成 {r['generated_seconds']:.2f} 秒，独立官评及归因 {r['eval_seconds']:.2f} 秒。"
        '零新教师、GPU 或生成 GT，四段 DEV 录像仅给点估计。',
        f'[预登记]({NAME}_PROTOCOL.md) · [解锁前的约束分解]({prior.NAME}.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print(gates,paired,support,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('contract','generate','report'))
    globals()[parser.parse_args().phase]()
