"""Keep a recent identity on the roster only at a matched, count-locked boundary."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_evidence_order as previous
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_identity_boundary_20261203'
OUT = previous.OUT.with_name(NAME)
full, gaze, read, sha, write = previous.full, previous.gaze, previous.read, previous.sha, previous.write
POOL, RANK, NATIVE = previous.POOL, previous.RANK, previous.ZERO
ARMS = ('HOLD1', 'HOLD2', 'SHAM2')


def neighbors(obs):
    """Predecessor columns in the same visible track, for one and two contiguous frames."""
    links = np.full(len(obs), -1, dtype=np.int32)
    seen = {}
    for i, (f, tr) in enumerate(obs):
        prior = seen.get(int(tr), -1)
        if prior >= 0 and obs[prior, 0] == f-1:
            links[i] = prior
        seen[int(tr)] = i
    return links, np.where(links >= 0, links[np.maximum(links, 0)], -1)


def exchange(anchor, raw, facts, support, locked, obs):
    first, second = neighbors(obs)
    result = {a: anchor.copy() for a in ARMS}
    moved = dict.fromkeys(ARMS, 0)
    for ix in gaze.by_frame(obs).values():
        if len(ix) < 2:
            continue
        active = anchor[:, ix]
        permitted = ~locked[:, ix] & (facts[:, ix] >= 0)
        code = facts[:, ix]*4 + support[:, ix]
        available_one = first[ix] >= 0
        available_two = second[ix] >= 0
        recent = anchor[:, np.maximum(first[ix], 0)]
        older = anchor[:, np.maximum(second[ix], 0)]
        one_in = recent & available_one
        one_out = ~recent & available_one
        two_in = recent & older & available_two
        two_out = ~recent & ~older & available_two
        for tag, past_in, past_out in zip(ARMS, (one_in, two_in, np.roll(two_in, 1, axis=1)&available_two),
                                           (one_out, two_out, np.roll(two_out, 1, axis=1)&available_two), strict=True):
            take = ~active & permitted & past_in
            give = active & permitted & past_out
            for q in np.flatnonzero(take.any(1) & give.any(1)):
                new = np.flatnonzero(take[q])
                old = np.flatnonzero(give[q])
                observable = code[q,new,None] == code[q,old]
                if not observable.any():
                    continue
                difference = abs(raw[q,ix[new],None]-raw[q,ix[old]])
                i, j = np.unravel_index(np.argmin(np.where(observable,difference,np.inf)),observable.shape)
                result[tag][q,ix[new[i]]] = True
                result[tag][q,ix[old[j]]] = False
                moved[tag] += 1
    for x in result.values():
        np.testing.assert_array_equal(x[locked], anchor[locked])
        for ix in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(x[:,ix].sum(1), anchor[:,ix].sum(1))
    return result, moved


def contract():
    obs = np.array([[f,t] for f in (0,1,2,4) for t in (1,2,3)])
    base = np.array([[True, False, False]*2+[False,True,False]+[False,False,True]])
    zeros = np.zeros(base.shape, np.int8)
    locked = np.zeros_like(base)
    tryouts, moves = exchange(base,zeros,zeros,zeros,locked,obs)
    expected = base.copy()
    expected[0,6:9] = [True,False,False]
    np.testing.assert_array_equal(tryouts['HOLD1'], expected)
    np.testing.assert_array_equal(tryouts['HOLD2'], expected)
    assert moves['HOLD2'] == 1 and moves['SHAM2'] == 0
    locked[0,6] = True
    without, _ = exchange(base,zeros,zeros,zeros,locked,obs)
    np.testing.assert_array_equal(without['HOLD2'], base)
    zero_left = zeros.copy()
    zero_left[0,6] = -1
    without, _ = exchange(base,zeros,zero_left,zeros,np.zeros_like(base),obs)
    np.testing.assert_array_equal(without['HOLD2'], base)
    print('PASS contiguous age, exact cardinality, known contradictions and restored prefix', flush=True)


def prepare(args):
    unit, old, registration = args
    guard = gaze.generation_guard()
    start = perf_counter()
    d,v = unit['address']
    root = OUT/d/v
    trace = previous.OUT/d/v/'cues.npz'
    assert sha(trace) == unit['trace'] and not unit['GT_open_attempts']
    with np.load(trace) as z:
        facts, support, protect = (z[k] for k in ('facts','support','protected'))
    previous.persistence.BOOK = 'P'
    md,obs,_,_,_,raw,_,_,_,_,_,digest = previous.persistence.inputs(registration,separate_support=True)
    p = full.independent.OUT/'units'/d/v/'sealed.json'
    original = read(p)
    book = Path(original['book'])
    assert sha(book) == original['answers_sha'] == digest
    ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    paid = previous.fair.paid_mask(read(book),obs,ids)
    assert not (paid&~protect).any()
    prefix = obs[:,0] <= (int(obs[0,0])+int(obs[-1,0]))//2
    tasks = []
    counts = {}
    for label, suffix, locked in ((NATIVE,'',paid), (RANK,'_AT_POOL',protect)):
        ref = Path(unit['references'][label]['folder'])
        assert old[str(ref)] == sha(ref/'predictions_seal.json')
        anchor = gaze.mask_from_seal(ref,md)
        masks, n = exchange(anchor,raw,facts,support,locked,obs)
        clip, _ = exchange(anchor[:,prefix],raw[:,prefix],facts[:,prefix],support[:,prefix],locked[:,prefix],obs[prefix])
        for k,x in masks.items():
            np.testing.assert_array_equal(x[:,prefix],clip[k])
            name = k+suffix
            assert not guard
            tasks.append(full.publish_prediction(root/name,md,x,d,name))
            counts[name] = n[k]
    pins = {}
    for t in tasks:
        f = Path(t['folder'])
        gaze.verify_predictions(f)
        pins[t['folder']] = sha(f/'predictions_seal.json')
    assert not guard
    return dict(unit=unit['address'],refs=unit['references'],tasks=tasks,pins=pins,counts=counts,
                seconds=perf_counter()-start,GT_open_attempts=0)


def source_pins():
    witnesses = previous.read(previous.baseline.OUT/'before_GT.json')
    assert not witnesses['GT_open_attempts'] and all(sha(Path(p))==h for p,h in witnesses['sources'].items())
    return {**witnesses['pins'],**read(previous.compound.OUT/'before_GT.json')['pins']}


def generate():
    guard = gaze.generation_guard()
    contract()
    path = previous.OUT/'before_GT.json'
    record = read(path)
    assert record['parent'] == sha(previous.baseline.OUT/'before_GT.json') and not record['GT_open_attempts']
    original = source_pins()
    by_case = {(r['unit']['case']['pair'],r['unit']['case']['evaluated_video']):r
               for r in previous.persistence.joint.fixed.registration()}
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(prepare,[(u,original,by_case[tuple(u['address'])]) for u in record['units']]))
    tasks = [t for u in units for t in u['tasks']]
    pins = {p:h for u in units for p,h in u['pins'].items()}
    assert len(units) == 8 and len(tasks) == len(pins) == 48 and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,pins=pins,source=sha(path),GT_open_attempts=0))
    print('SEALED 48 count-preserving identity projections',flush=True)


def follow_up(unit):
    from scripts.a800_face_proxy_risk import truth

    d,v = unit['unit']
    md = gaze.subset_metadata('KITTI-V2',v)
    obs = np.asarray(md['videos'][v]['observations'])
    first,_ = neighbors(obs)
    address = np.flatnonzero(first>=0)
    older = first[address]
    y = truth(md,'KITTI-V2',v)
    both = y[:,address]&y[:,older]
    rows = {}
    for t in (*unit['refs'].values(), *unit['tasks']):
        inside = gaze.mask_from_seal(Path(t['folder']),md)
        present,last = inside[:,address],inside[:,older]
        enter,leave = present & ~last,last & ~present
        rows[t['method']] = [int(x.sum()) for x in (enter,leave,leave & both,enter & both,inside & y,~inside & y)]
    return d,v,rows


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    reg = read(p)
    assert reg['source']==sha(previous.OUT/'before_GT.json') and not reg['GT_open_attempts']
    assert all(sha(Path(f)/'predictions_seal.json')==h for f,h in reg['pins'].items())
    known = source_pins()
    for u in reg['units']:
        assert all(sha(Path(t['folder'])/'predictions_seal.json')==known[t['folder']] for t in u['refs'].values())
    official = evaluate_many(reg['tasks'],max_workers=22,use_cache=False)
    assert official['evaluated_tasks']==48 and not official['cache_hits']
    tasks = defaultdict(lambda:defaultdict(list))
    scores = defaultdict(dict)
    for u in reg['units']:
        for item in (*u['refs'].values(),*u['tasks']):
            tasks[item['pair']][item['method']].append(item)
    with ProcessPoolExecutor(8) as pool:
        stats = list(pool.map(follow_up,reg['units']))
    for d, arms in tasks.items():
        for a,group in arms.items():
            result,_,err = full.run.cold.result(group)
            assert err==0 and len(group)==4
            switches = np.asarray([rows[a] for pair,_,rows in stats if d==pair]).sum(0).tolist()
            scores[d][a] = dict(result,switches=switches)
    changes = {}
    for d,s in scores.items():
        changes[d] = {}
        for suf,old in (('',NATIVE),('_AT_POOL',RANK)):
            cand, sham, native = s['HOLD2'+suf],s['SHAM2'+suf],s[old]
            changes[d][old] = [cand['HOTA']-native['HOTA'],cand['AssA']-native['AssA'],cand['HOTA']-sham['HOTA']]
    passed = all(min(row)>0 for d in changes.values() for row in d.values())
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(seal=sha(p),official=official,scores=scores,gate=changes,passed=passed,
                                     case_stats=stats,case_swaps={ '/'.join(u['unit']):u['counts'] for u in reg['units']},
                                     GT_open_attempts=0,prefix_checks=48))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 固定人数的身份连续性',
        '48 份预测先封存再无缓存官评，整集 HOTA 复算误差 0.0。截断因果前缀均逐行一致。'
        '新增 GPU、教师调用、生成 GT 打开均为 0。两向各四视频，均为 DEV。',
        f"晋级门槛{'通过' if passed else '未通过'}。",
        table(['方向','人数来源','HOLD2 HOTA 差','HOLD2 AssA 差','HOLD2 对 SHAM2 HOTA 差'],
              [[d,k,*x] for d,a in changes.items() for k,x in a.items()]),
        table(['方向','方法','HOTA','AssA','DetA','TP50','FP50','可见轨迹入选','可见轨迹退出','双帧真匹配却退出',
               '双帧真匹配后才入选','固定真匹配入选','固定真匹配漏选'],
              [[d,k,*[v[x] for x in ('HOTA','AssA','DetA','TP50','FP50')],*v['switches']]
               for d,a in scores.items() for k,v in a.items()]),
        '相邻两帧均须有同一物理候选，才计入出入边界。真匹配统计来自封存的一对一匹配，TP50 由 TrackEval 独立计算。',
        f"归档生成 {sum(u['seconds'] for u in reg['units']):.3f} 进程秒，独立官评 {official['total_wall_seconds']:.3f} 秒。",
        f'[预登记]({NAME}_PROTOCOL.md) · [原证据排序]({previous.NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(changes,passed,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().phase]()
