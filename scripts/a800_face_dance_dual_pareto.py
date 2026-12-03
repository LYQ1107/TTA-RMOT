"""Run paired causal Dance policies at lower budgets."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_dance_dual_readout as dual
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_dual_pareto_20261203'
OUT = dual.OUT.with_name(NAME)
TAGS = tuple(t for t in dual.primary.TAGS if t != 'F25')
ARMS = ('TEXT', 'RSI_ANY')
read, sha, write, gaze = dual.read, dual.sha, dual.write, dual.gaze


def worker(slot):
    guard = gaze.generation_guard()
    dual.parts.configure_worker()
    cases, source = dual.live.harness()
    plan = read(OUT/'admission.json')
    assert plan['source'] == source and not plan['GT_open_attempts']
    start = perf_counter()
    teacher = dual.DualTeacher(OUT/f'worker_{slot}.sqlite')
    pins = {}
    for i in plan['shards'][slot]:
        cycle = i%len(TAGS)
        for j, tag in enumerate(TAGS[cycle:]+TAGS[:cycle]):
            def baseline(unit, _old_budget, root, **kwargs):
                return dual.primary.replay_case(unit, tag, root, **kwargs)
            arms = ARMS if (i+j)%2 == 0 else ARMS[::-1]
            for arm in arms:
                if arm == 'TEXT':
                    path, pin = dual.live.unit(cases[i], teacher, arm, run_root=OUT/tag, replay=baseline)
                else:
                    path, pin = dual.run_dual(cases[i], teacher, tag=tag, run_root=OUT/tag,
                                              methods=('RSI_ANY',), reference=False)
                pins[path] = pin
    teacher.hook.remove()
    proof = teacher.client.backend.seal_frozen()
    assert not guard and proof['frozen_parameters_unchanged'] and not teacher.client.stats['cache_hits']
    write(OUT/f'worker_{slot}.json', dict(units=pins, proof=proof, wall=perf_counter()-start, GT_open_attempts=0))


def collect(seal):
    saved = read(seal)
    assert not saved['GT_open_attempts']
    assert all(sha(Path(p)) == h for p,h in (saved['workers'] | saved['units']).items())
    result = {}
    for p in saved['units']:
        path = Path(p)
        unit = read(path)
        assert not unit['GT_open_attempts']
        assert all(sha(path.parent/k) == h for k,h in unit['files'].items())
        for task in unit.get('tasks', [unit.get('task')]):
            if task['method'] in ARMS:
                tag = path.relative_to(OUT).parts[0] if path.is_relative_to(OUT) else 'F25'
                key = tag,task['pair'],task['video'],task['method']
                gaze.verify_predictions(Path(task['folder']))
                assert key not in result
                result[key] = task,unit
    return result


def seal_equal_pairs(runs):
    exact = {}
    for tag,d,v,a in runs:
        if a != 'TEXT':
            continue
        text,control = runs[tag,d,v,a]
        _,state = runs[tag,d,v,'RSI_ANY']
        h1,h2 = control['files']['actions.json'],state['files']['dual_actions.json']
        assert h1 == h2 and control['calls'] == state['calls']
        assert control['cost']['tokens'] == state['cost']['tokens']
        if tag == 'F25':
            assert all(state['exact'].values())
        else:
            meta = gaze.subset_metadata('Dance',v)
            mask = gaze.mask_from_seal(Path(text['folder']),meta)
            assert dual.mask_digest(mask) == state['direct_digest']
        exact[tag,d,v] = h1
    return exact


def launch():
    dual.contract()
    guard = gaze.generation_guard()
    cases, source = dual.live.harness()
    devices, inventory = dual.parts.admit()
    assert devices
    marker = OUT/'admission.json'
    if not marker.exists():
        load = np.zeros(len(devices))
        shards = [[] for _ in devices]
        for i,u in sorted(enumerate(cases), key=lambda item:-item[1]['case']['logical_budget']):
            slot = load.argmin()
            shards[slot].append(i)
            load[slot] += 30+u['case']['logical_budget']
        write(marker,dict(source=source,inventory=inventory,gpus=devices,shards=shards,GT_open_attempts=0))
    plan = read(marker)
    assert plan['source'] == source and not plan['GT_open_attempts']
    jobs = [(i,g) for i,g in enumerate(plan['gpus']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(g in devices for _,g in jobs)
    t = perf_counter()

    def run(job):
        slot,g = job
        with (OUT/f'worker_{slot}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_dance_dual_pareto','worker',str(slot)],
                           stdout=fd,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    units, workers = {}, {}
    for i in range(len(plan['gpus'])):
        p = OUT/f'worker_{i}.json'
        w = read(p)
        assert not w['GT_open_attempts'] and w['proof']['frozen_parameters_unchanged']
        units.update(w['units'])
        workers[str(p)] = sha(p)
    assert not guard and len(units) == 400
    sealed = OUT/'before_GT.json'
    write(sealed,dict(units=units,workers=workers,gpus=plan['gpus'],admission=sha(marker),
                      wall=perf_counter()-t,GT_open_attempts=0))
    exact = seal_equal_pairs(collect(sealed))
    assert len(exact) == 200 and not guard
    write(OUT/'identical_direct.json',dict(source=sha(sealed),pairs={'/'.join(k):h for k,h in exact.items()}))
    print('SEALED',len(units),'new predictions, direct answers and masks verified',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    source = OUT/'before_GT.json'
    equal = OUT/'identical_direct.json'
    assert read(equal)['source'] == sha(source) and len(read(equal)['pairs']) == 200
    refs = dual.OUT/'before_GT.json'
    official_refs = dual.OUT/'official_receipts.json'
    old = read(official_refs)
    assert old['source'] == sha(refs) and read(source)['admission'] == sha(OUT/'admission.json')
    assert all(sha(Path(p)) == h for p,h in old['receipts'].items())
    new_plan,old_plan = (read(root/'admission.json') for root in (OUT,dual.OUT))
    exact_cards = all(new_plan[k] == old_plan[k] for k in ('gpus','shards','source'))
    assert exact_cards, 'F25 reused wall clock requires matching physical cards per video'
    runs = collect(source)
    tasks = [r for r,_ in runs.values()]
    assert len(tasks) == 400
    official = evaluate_many(tasks,max_workers=16,use_cache=False)
    pins = {}
    for task in tasks:
        dest = Path(task['folder'])
        proof = dest/'official_completion.json'
        entry = read(proof)
        assert entry['status'] == 'PASS' and entry['prediction_seal_sha256'] == sha(dest/'predictions_seal.json')
        assert entry['detailed_sha256'] == sha(dest/'results/pedestrian_detailed.csv')
        pins[str(proof)] = sha(proof)
    write(OUT/'official_receipts.json',dict(source=sha(source),receipts=pins))
    runs.update(collect(refs))
    assert len(runs) == 500 and len(seal_equal_pairs(runs)) == 250
    scores, costs, pairs, gates = {},{},{},{}
    directions = dual.parent.DIRECTIONS
    for d in directions:
        videos = sorted({v for _,k,v,_ in runs if k == d})
        assert len(videos) == 25
        by_clip = defaultdict(dict)
        scores[d], costs[d], pairs[d], gates[d] = {},{},{},{}
        for tag in dual.primary.TAGS:
            scores[d][tag],costs[d][tag] = {},{}
            for arm in ARMS:
                rows = [runs[tag,d,v,arm] for v in videos]
                metrics, values, error = result([r for r,_ in rows])
                assert error == 0. and len(values) == 25
                scores[d][tag][arm] = metrics
                for v,x in values.items():
                    by_clip[v][f'{tag}/{arm}'] = x
                total = Counter()
                for _,u in rows:
                    total.update(u['cost'])
                    total.update(wall=u['wall'])
                total['peak'] = max(u['cost']['peak'] for _,u in rows)
                costs[d][tag][arm] = dict(total)
        for tag in dual.primary.TAGS:
            arm = f'{tag}/RSI_ANY'
            interval = dual.parent.archive.intervals
            pairs[d][tag] = dict(matched=interval(by_clip,arm,f'{tag}/TEXT',False),
                                 vs_F25_TEXT=interval(by_clip,arm,'F25/TEXT',False))
            before, after = scores[d]['F25']['TEXT'], scores[d][tag]['RSI_ANY']
            base, actual = costs[d]['F25']['TEXT'], costs[d][tag]['RSI_ANY']
            gates[d][tag] = dict(HOTA=after['HOTA'] >= before['HOTA'],
                                 DetRe=after['DetRe'] >= before['DetRe']-1.,
                                 visual=actual['tokens'] < base['tokens'], wall=actual['wall'] <= base['wall'])
    eligible = [t for t in TAGS if all(all(gates[d][t].values()) for d in directions)]
    selected = min(eligible,key=lambda t:sum(costs[d][t]['RSI_ANY']['calls'] for d in directions)) if eligible else None
    final = dict(scores=scores,costs=costs,pairs=pairs,gates=gates,selected=selected,official=official,
                 GT_open_attempts=0,recompute_error=0.,new_predictions=400,reused_predictions=100,
                 before_GT=sha(source),direct_proof=sha(equal),F25_receipts=sha(official_refs),
                 official_receipts=sha(OUT/'official_receipts.json'),wall=read(source)['wall'],gpus=read(source)['gpus'],same_video_card_as_F25=exact_cards)
    write(dual.parts.PUBLIC/(NAME+'.json'),final)
    report(final)
    print('RESULT',selected,gates,flush=True)


def report(z):
    metrics = ('HOTA','DetA','DetRe','AssA','IDF1','TP50','FP50','rows')
    fields = ('calls','tokens','side_calls','language','side_language','side_lm_vision','forward','side_forward','wall')
    lines = [
        '# Dance 双读出五档预算',
        'C1 和 C6 各 25 个完整 DEV 录像、425 个表达。'
        + (f'两向均满足较低预算门槛的是 {z["selected"]}。' if z['selected'] else '没有档位同时满足两向低预算门槛。'),
        table(['方向','档位','方案',*metrics],
              [[d,t,a,*[m[k] for k in metrics]] for d,ts in z['scores'].items() for t,x in ts.items() for a,m in x.items()]),
        table(['方向','档位','比较','HOTA 差','95% 录像区间'],
              [[d,t,k,x['delta'],ci(x['ci95'])] for d,ts in z['pairs'].items() for t,r in ts.items() for k,x in r.items()]),
        table(['方向','档位','方案',*fields,'峰值 GiB'],
              [[d,t,a,*[m.get(k,0) for k in fields],m['peak']/1024**3]
               for d,ts in z['costs'].items() for t,x in ts.items() for a,m in x.items()]),
        table(['方向','档位','HOTA 不下降','DetRe 损失 ≤1','少视觉编码','墙钟不增'],
              [[d,t,*['通过' if q else '未过' for q in x.values()]] for d,ts in z['gates'].items() for t,x in ts.items()]),
        '400 套新预测先封存再官评。复用已封存 F25 的 100 套对应臂。'
        '250 个成对录像的原始查询、答复和原输出完全一致。生成 GT 打开、未来帧、跨帧答复缓存和官评复算差均为零。'
        '成对区间以 25 个录像聚类，2,000 次，seed 0。',
        f'GPU {z["gpus"]}，新臂队列墙钟 {z["wall"]:.2f} 秒。'
        '每录像墙钟从封存的前端特征起算，包含同帧旁证的全部语言与解析操作。'
        'F25 取此前逐录像同一张 A800 上已封存的配对墙钟。完整图像到输出的冷启动测速另行比较。',
        f'输出目录 {OUT}。'
    ]
    (dual.parts.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('launch','worker','evaluate'))
    parser.add_argument('slot',type=int,nargs='?')
    args = parser.parse_args()
    if args.phase == 'worker':
        worker(args.slot)
    else:
        globals()[args.phase]()
