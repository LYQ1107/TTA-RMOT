"""Match actual identity swaps and verify coverage of the resulting composition."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import a800_face_compound_composition as prior
from scripts import a800_face_kitti_identity_boundary as hold
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_matched_identity_20261203'
OUT = hold.OUT.with_name(NAME)
full, gaze, read, sha, write = hold.full, hold.gaze, hold.read, hold.sha, hold.write


def placebo(obs, anchor, selected, facts, support, locked, score):
    result = anchor.copy()
    code = 4*facts + support
    edits = 0
    unchanged = 0
    distance = np.zeros(2)
    for ix in gaze.by_frame(obs).values():
        moved = anchor[:,ix] != selected[:,ix]
        for q in np.flatnonzero(moved.any(1)):
            swapped = ix[moved[q]]
            assert len(swapped) == 2
            leaving, = swapped[anchor[q,swapped]]
            entering, = swapped[~anchor[q,swapped]]
            evidence = code[q,entering]
            assert evidence == code[q,leaving] and facts[q,leaving] >= 0
            eligible = ix[~locked[q,ix] & (code[q,ix] == evidence)]
            old = eligible[anchor[q,eligible]]
            new = eligible[~anchor[q,eligible]]
            a, = np.flatnonzero(old == leaving)
            b, = np.flatnonzero(new == entering)
            diff = np.abs(score[q,old,None]-score[q,new])
            gap = diff[a,b]
            if diff.size > 1:
                deviation = np.abs(diff-gap)
                deviation[a,b] = np.inf
                i,j = np.unravel_index(np.argmin(deviation),diff.shape)
            else:
                i,j = a,b
                unchanged += 1
            result[q,old[i]] = False
            result[q,new[j]] = True
            edits += 1
            distance += (gap,diff[i,j])
        np.testing.assert_array_equal(result[:,ix].sum(1),anchor[:,ix].sum(1))
        np.testing.assert_array_equal((result[:,ix]!=anchor[:,ix]).sum(1),moved.sum(1))
    np.testing.assert_array_equal(result[locked],anchor[locked])
    return result,dict(edits=edits,identical=unchanged,total_gap=distance.tolist())


def prepare(job):
    unit, witnesses, registration, archive = job
    guard = gaze.generation_guard()
    d,v = unit['unit']
    prev = hold.previous
    p = prev.OUT/d/v/'cues.npz'
    assert sha(p) == witnesses['trace'] and not witnesses['GT_open_attempts']
    with np.load(p) as z:
        facts,support,union = (z[k] for k in ('facts','support','protected'))
    prev.persistence.BOOK = 'P'
    md,obs,_,_,_,score,_,_,_,_,_,digest = prev.persistence.inputs(registration,separate_support=True)
    source = read(full.independent.OUT/'units'/d/v/'sealed.json')
    book = Path(source['book'])
    assert sha(book) == digest == source['answers_sha'] and not source['GT_open_attempts']
    ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    paid = prev.fair.paid_mask(read(book),obs,ids)
    cut = obs[:,0] <= (int(obs[0,0])+int(obs[-1,0]))//2
    tasks, entries = [], {}
    for stem,suf,locked in ((hold.NATIVE,'',paid),(hold.RANK,'_AT_POOL',union)):
        a = Path(unit['refs'][stem]['folder'])
        ref = next(t for t in unit['tasks'] if t['method']=='HOLD2'+suf)
        b = Path(ref['folder'])
        assert sha(a/'predictions_seal.json') == archive[str(a)] and sha(b/'predictions_seal.json') == unit['pins'][str(b)]
        anchor = gaze.mask_from_seal(a,md)
        result = gaze.mask_from_seal(b,md)
        inputs = (anchor,result,facts,support,locked,score)
        sham,stat = placebo(obs,*inputs)
        short,_ = placebo(obs[cut],*(m[:,cut] for m in inputs))
        np.testing.assert_array_equal(sham[:,cut],short)
        assert not guard and stat['edits']==unit['counts']['HOLD2'+suf]
        arm = 'MATCHED'+suf
        tasks.append(full.publish_prediction(OUT/d/v/arm,md,sham,d,arm))
        entries[arm] = stat
    pins = {}
    for t in tasks:
        path = Path(t['folder'])
        gaze.verify_predictions(path)
        pins[str(path)] = sha(path/'predictions_seal.json')
    assert not guard
    return dict(tasks=tasks,pins=pins,stats=entries,unit=[d,v],GT_open_attempts=0)


def generate():
    guard = gaze.generation_guard()
    p = hold.OUT/'before_GT.json'
    z = read(p)
    w = hold.previous.OUT/'before_GT.json'
    assert z['source'] == sha(w) and not z['GT_open_attempts']
    evidence = {tuple(u['address']):u for u in read(w)['units']}
    base = hold.source_pins()
    by_case = {(r['unit']['case']['pair'],r['unit']['case']['evaluated_video']):r
               for r in hold.previous.persistence.joint.fixed.registration()}
    jobs = [(u,evidence[tuple(u['unit'])],by_case[tuple(u['unit'])],base) for u in z['units']]
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(prepare,jobs))
    selection = prior.OUT/'selection.json'
    benchmark = read(selection)
    assert not benchmark['GT_open_attempts'] and all(sha(Path(f))==h for f,h in benchmark['sources'].items())
    substitution = {}
    for u in z['units']:
        t = next(t for t in u['tasks'] if t['method']=='HOLD2')
        key = t['pair'],t['video']
        substitution[key] = t,u['pins'][t['folder']]
    chosen = []
    for u in benchmark['units']:
        t = u['task']
        key = t['pair'],t['video']
        t,h = substitution.get(key,(t,u['seal_sha256']))
        folder = Path(t['folder'])
        assert sha(folder/'predictions_seal.json')==h
        assert gaze.verify_predictions(folder)['episode_count']==u['episodes']
        chosen.append(dict(u,task=t,seal_sha256=h))
    tasks = [t for u in units for t in u['tasks']]
    pins = {f:h for u in units for f,h in u['pins'].items()}
    assert len(chosen)==148 and sum(u['episodes'] for u in chosen)==3506 and len(substitution)==8
    assert len(tasks)==len(pins)==16 and not guard
    write(OUT/'before_GT.json',dict(tasks=tasks,pins=pins,units=units,composition=chosen,source=sha(p),
                                    original=sha(selection),GT_open_attempts=0))
    print('SEALED 16 matched controls and 148 composition references',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    z = read(p)
    reg = hold.OUT/'before_GT.json'
    assert z['source']==sha(reg) and z['original']==sha(prior.OUT/'selection.json') and not z['GT_open_attempts']
    assert all(sha(Path(f)/'predictions_seal.json')==h for f,h in z['pins'].items())
    assert all(sha(Path(u['task']['folder'])/'predictions_seal.json')==u['seal_sha256'] for u in z['composition'])
    official = evaluate_many(z['tasks'],max_workers=22,use_cache=False)
    assert official['evaluated_tasks']==16 and not official['cache_hits']
    q = full.run.PUBLIC/NAME
    hold_path = full.run.PUBLIC/(hold.NAME+'.json')
    reference = read(hold_path)
    assert reference['seal']==sha(reg) and reference['passed']
    old = read(full.run.PUBLIC/(prior.NAME+'.json'))
    assert old['selection_sha256']==z['original']
    matched = []
    directions = {}
    for d,r in old['directions'].items():
        group=[u for u in z['composition'] if u['task']['pair']==d]
        m,_,err = full.run.cold.result([u['task'] for u in group])
        assert err==0
        delta = m['HOTA']-r['HOTA']
        directions[d] = dict(HOTA=m['HOTA'],delta=delta,single=r['vs_single']+delta,
                             calls=sum(u['calls'] for u in group),tokens=sum(u['tokens'] for u in group))
        if d not in reference['scores']:
            assert delta==0
            continue
        a = reference['scores'][d]
        assert m['HOTA']==a['HOLD2']['HOTA']
        for name,suf in ((hold.NATIVE,''),(hold.RANK,'_AT_POOL')):
            k = 'MATCHED'+suf
            samples = [u for u in z['units'] if u['unit'][0]==d]
            fields = [t for u in samples for t in u['tasks'] if t['method']==k]
            alt,_,err = full.run.cold.result(fields)
            assert len(fields)==4 and err==0
            moves = [u['stats'][k] for u in samples]
            n = sum(x['edits'] for x in moves)
            gaps = np.asarray([x['total_gap'] for x in moves]).sum(0)/n
            c = a['HOLD2'+suf]
            matched.append([d,name,n,sum(x['identical'] for x in moves),*gaps.tolist(),
                            a[name]['HOTA'],c['HOTA'],alt['HOTA'],c['HOTA']-alt['HOTA'],
                            c['HOTA']-a[name]['HOTA'],c['AssA']-a[name]['AssA']])
    passed = all(min(a[-3:])>0 for a in matched)
    assert len(matched)==4
    macro = {k:mean(x[k] for x in directions.values()) for k in ('HOTA','delta','single')}
    write(q.with_suffix('.json'),dict(source=sha(p),GT_open_attempts=0,official=official,comparison=matched,
                                      passed=passed,coverage=[148,3506],directions=directions,macro=macro))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 同交换量的身份保持复核和六方向组合',
        '16 份对照与六向组合先封存。两个规则对相同帧和句子做相同数量的交换。无法构造另一对的事件复用 HOLD2，'
        '单列同对计数。官方评测无缓存，HOTA 聚合复算误差为 0.0。新增教师、GPU 和生成 GT 打开均为 0。',
        f"同交换量复核{'通过' if passed else '未通过'}。",
        table(['方向','人数来源','交换对数','无法错配','HOLD2 分差','对照分差','原版 HOTA','HOLD2 HOTA','同量对照 HOTA',
               '较同量对照','较原版','AssA 较原版'],matched),
        table(['方向','HOTA','较原最佳','较满额单框','调用','视觉 token'],[[d,*x.values()] for d,x in directions.items()]),
        f"全 148 个方向–视频、3,506 条表达，宏 HOTA {macro['HOTA']:.6f}，较原最佳 {macro['delta']:+.6f}，"
        f"较满额单框 {macro['single']:+.6f}。这次只更新两方向的八个单元。完整首档的精度、两向排序、"
        '速度和消融各自判断，全部数据为 DEV。',
        f'[预登记]({NAME}_PROTOCOL.md) · [局部身份验证]({hold.NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(macro,passed,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('generate','evaluate'))
    globals()[cli.parse_args().phase]()
