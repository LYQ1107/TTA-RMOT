"""Evaluate fixed-count two-sided changes from sealed wide query answers."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_packed_clock_full as clock
from scripts import a800_face_wide_query_live as live
from scripts.a800_face_measurement_tables import table

NAME = 'face_wide_query_pair_20261204'
OUT = live.OUT.with_name(NAME)
PUBLIC = clock.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
read,write,sha = clock.read,clock.write,clock.sha
gaze,archive,official = clock.gaze,clock.archive,clock.official
ARMS = ('HOLD','HOLD_AT_BASE','PAIR_POINT','PAIR_HOLD')
EXPECTED = 10
FULL = False


def pair(obs, original, corrected, margin):
    result = original.copy()
    changes = 0
    for _,ix in gaze.by_frame(obs).items():
        before = original[:,ix]
        now = corrected[:,ix]
        tracks = obs[ix,1]
        add = now & ~before
        remove = before & ~now
        for q in np.flatnonzero(add.any(1) & remove.any(1)):
            incoming = np.flatnonzero(add[q])
            outgoing = np.flatnonzero(remove[q])
            n = min(len(incoming),len(outgoing))
            scores = margin[q,ix]
            a = incoming[np.lexsort((tracks[incoming],-scores[incoming]))[:n]]
            b = outgoing[np.lexsort((tracks[outgoing],scores[outgoing]))[:n]]
            result[q,ix[a]] = True
            result[q,ix[b]] = False
            changes += n
        assert np.array_equal(result[:,ix].sum(1),before.sum(1))
    return result,changes


def contract():
    obs = np.array([[t,k] for t in range(2) for k in (3,4,5)])
    before = np.array([[1,0,0,1,0,0]],bool)
    after = np.array([[0,1,1,1,1,0]],bool)
    scores = np.array([[1,2,2,3,4,5]],float)
    got,n = pair(obs,before,after,scores)
    np.testing.assert_array_equal(got,[[0,1,0,1,0,0]])
    assert n==1
    print('PASS two-sided support, original count, no one-sided edits, deterministic ties',flush=True)


def unit(item):
    guard = gaze.generation_guard()
    f,h = item
    path = Path(f)
    old = read(path)
    assert sha(path)==h and not old['GT_open_attempts']
    d,v = old['key'].split('/')
    proof = live.OUT/'plans'/d/(v+'.json')
    plan = read(proof)
    src,sig = plan['src']
    assert sha(Path(src))==sig
    z = read(Path(src))
    _,_,_,target,md,obs,base,raw = archive.bank(z['unit'])
    proof = live.OUT/'evidence'/d/v/'sealed.json'
    assert old['source']==sha(proof)
    receipt = read(proof)
    assert not receipt['GT_open_attempts']
    evidence = proof.with_name('scores.json')
    assert receipt['plan']==sha(live.OUT/'plans'/d/(v+'.json')) and receipt['scores']==sha(evidence)
    events = read(evidence)
    ttl = archive.FPS[target]
    book = z['paid']
    see = obs[:,0]<=plan['mid']
    hold = clock.shared.replay(obs,raw,base,book,events,ttl=ttl)
    prefix = clock.shared.replay(obs[see],raw[:,see],base[:,see],[p for p in book if p[0]<=plan['mid']],
                                [p for p in events if p['t']<=plan['mid']],ttl=ttl)
    locked = {tuple(x):i for i,x in enumerate(obs)}
    tasks = {k:old['tasks'][k] for k in ('BASE','HOLD','HOLD_AT_BASE')}
    for m in tasks:
        assert sha(official.stamp_for(tasks[m]))==old['pins'][m]
    root = OUT/'predictions'/d/v
    root.mkdir(parents=True,exist_ok=True)
    amounts = {}
    for a in ('POINT','HOLD'):
        mask,swaps = pair(obs,base,hold[a],raw)
        cut,_ = pair(obs[see],base[:,see],prefix[a],raw[:,see])
        np.testing.assert_array_equal(mask[:,see],cut)
        assert all(mask[q,locked[t,k]]==base[q,locked[t,k]] for t,q,k,*_ in book)
        key = 'PAIR_'+a
        entry = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=z['unit']['seal_sha256'])
        tasks[key] = (official.compact.save_mask(root/key,md,mask.ravel(),entry,key,tasks['BASE'])
                      if swaps else tasks['BASE'])
        amounts[key] = swaps
    assert not guard
    return official.seal(root,dict(key=old['key'],tasks=tasks,audit=amounts))


def generate():
    started = perf_counter()
    guard = gaze.generation_guard()
    contract()
    source = live.OUT/'before_GT.json'
    report = read(PUBLIC/(live.NAME+('.json' if FULL else '_PILOT.json')))
    seal = read(source)
    audited = live.OUT/'official_receipts.json'
    evidence = live.OUT/'evidence_seal.json'
    assert sha(evidence)==seal['sources'][str(evidence)] and sha(audited)==report['receipt']
    assert read(audited)['predictions']==report['source']==sha(source)
    assert len(seal['units'])==EXPECTED and not seal['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,seal['units'].items()))
    assert len(units)==EXPECTED and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(source):sha(source),str(PROTOCOL):sha(PROTOCOL)},
                                  totals=seal['totals'],seconds=perf_counter()-started,GT_open_attempts=0))
    print('PAIRED OUTPUTS SEALED',len(units),flush=True)


def evaluate():
    result = official.evaluate(OUT,methods=ARMS,expected_units=EXPECTED,comparisons=[(a,'BASE') for a in ARMS])
    scores = result['metrics']['native']
    deltas = {d:{a:m['HOTA']-r['BASE']['HOTA'] for a,m in r.items()} for d,r in scores.items()}
    edits = defaultdict(Counter)
    outcomes = defaultdict(lambda:defaultdict(Counter))
    for k,counts in result['audits'].items():
        _,d,_ = k.split('/')
        edits[d].update(counts)
        for arm,values in result['fixed_match_edits'][k].items():
            for tag,n in zip(('added_true','removed_true','added_false','removed_false'),values,strict=True):
                outcomes[d][arm][tag] += n
    result.update(delta=deltas,paired_counts=edits,counts=outcomes,new_teacher=0)
    write(PUBLIC/(NAME+'.json'),result)
    rows = [[d,*[r[k]['HOTA'] for k in ('BASE',*ARMS)],deltas[d]['PAIR_HOLD'],
              edits[d]['PAIR_POINT'],edits[d]['PAIR_HOLD']] for d,r in scores.items()]
    outcomes_rows = [[d,a,*[c[k] for k in ('added_true','removed_true','added_false','removed_false')]]
                     for d,r in sorted(outcomes.items()) for a,c in r.items() if a.startswith('PAIR_')]
    lines = ['# 只交换双边都有冻结答复支持的候选',
             f'完整复用 {EXPECTED} 个方向–视频、{result["scope"]["queries"]:,} 条表达的宽查询答复。'
             '所有配对臂保持原人数与原付费候选。'
             'POINT 只用当前帧答复，HOLD 使用之前一秒内仍连续可见的答复。',
             table(['方向','BASE',*ARMS,'PAIR_HOLD 减 BASE','同帧对数','持续对数'],rows),
             table(['方向','方法','新增匹配','删除匹配','新增误选','删除误选'],outcomes_rows),
             '独立 TrackEval 精确复算差 0.0，生成 GT 打开 0 次。没有新增 GPU 和教师。原宽查询先导的判据与保存结果按原协议引用。',
             f'[预登记]({PROTOCOL.name}) · [机器记录]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    print('TWO-SIDED RANKING',deltas,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    parser.add_argument('--full',action='store_true')
    args = parser.parse_args()
    if args.full:
        FULL,EXPECTED = True,148
        PROTOCOL = PUBLIC/(NAME+'_FULL_PROTOCOL.md')
        live.OUT = live.OUT.with_name(live.OUT.name+'_full')
        NAME += '_FULL'
        OUT = OUT.with_name(OUT.name+'_full')
    globals()[args.stage]()
