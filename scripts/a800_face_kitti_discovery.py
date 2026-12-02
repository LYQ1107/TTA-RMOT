"""Measure a fresh causal discovery policy at the original KITTI clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_joint_clock as joint
from scripts.a800_face_measurement_tables import table

MOTION = os.environ.get('FACE_KITTI_MOTION_NOMINATION')=='1'
NAME = 'face_kitti_motion_nomination_20261202' if MOTION else 'face_kitti_discovery_20261202'
OLD = joint.OUT
OUT = OLD.with_name(NAME)
REPORT = joint.REPORT.with_name(NAME)
gaze, read, write, sha = joint.gaze, joint.read, joint.write, joint.sha
METHOD = 'MOTION_NOMINATION' if MOTION else 'DISCOVERY'
COMPARISONS = ((METHOD,'P'),(METHOD,'STATIC'))


def contract():
    joint.contract()
    valid = np.array([[True, True, True, False]])
    mask = np.array([[True, False, False, False]])
    asked = np.array([[False, False, True, False]])
    np.testing.assert_array_equal(joint.discovery_pool(valid,mask,asked), [[False,True,False,False]])
    assert joint.discovery_pool(valid,mask,valid) is valid
    tie = np.array([[.2, .2, .3, .1], [.1, .3, .2, .2]])
    raw = np.repeat([[1, 2, 3, 0]], 2, axis=0)
    r = joint.discovery_priority(raw,tie)
    np.testing.assert_allclose(r**2, [[.375*.5,.625*.5,.875*.875,.125*.125],
                                     [.375*.125,.625*.875,.875*.5,.125*.5]])
    if MOTION:
        geom={11:.9,12:1.3,13:2.1}
        tracks=[11,12,13]
        valid=np.ones(3,bool)
        known=np.array([False,False,True])
        np.testing.assert_equal(joint.motion_candidate(geom,tracks,valid,known,known,0),1)
        np.testing.assert_equal(joint.motion_candidate(geom,tracks,valid,known,known,2),2)
        np.testing.assert_equal(joint.motion_candidate({},tracks,valid,known,known,1),1)
    print('PASS novel candidate intersection, empty-pool parity, relative ranks and ties',flush=True)


def project():
    guard = gaze.generation_guard()
    past, current = (read(p/'before_GT.json') for p in (OLD, OUT))
    priors = read(OLD/'priors.json')
    assert not any(r['GT_open_attempts'] for r in (past,current,priors))
    jobs = []
    reuse = []
    for row in joint.fixed.registration():
        c = row['unit']['case']
        d,v = c['pair'],c['evaluated_video']
        fresh = OUT/'units'/d/v/METHOD
        control = OLD/'units'/d/v/'STATIC'
        source = OLD/'prior'/d/v
        pins = {METHOD:current['units'][str(fresh)],'STATIC':past['units'][str(control)]}
        source_pin = priors['units'][str(source)]
        s,p = (read(folder/'sealed.json') for folder in (control,source))
        assert sha(control/'sealed.json') == pins['STATIC'] and sha(source/'sealed.json') == source_pin
        value = read(fresh/'sealed.json')
        assert sha(fresh/'sealed.json') == pins[METHOD]
        assert value['calls'] == s['calls'] == row['calls']
        assert value['cost']['tokens'] == s['cost']['tokens'] == value['original_cost']['tokens']
        reuse.extend((s['tasks'][0],p['task']))
        jobs.append((row,pins,source_pin))
    joint.ARMS = (METHOD,'STATIC')
    joint.COMPARISONS = COMPARISONS
    linked = partial(joint.project_unit, live_root={'STATIC':OLD}, prior_root=OLD)
    with ProcessPoolExecutor(4) as pool:
        projected = dict(pool.map(linked,jobs))
    tasks = [t for p in projected for t in read(Path(p)/'sealed.json')['tasks']]
    assert not guard and len(tasks)==32
    write(OUT/'complete_before_GT.json', dict(units={**current['units'],**projected},tasks=[*current['tasks'],*tasks],
          reuse=reuse, live=sha(OUT/'before_GT.json'), static=sha(OLD/'before_GT.json'),
          prior=sha(OLD/'priors.json'),GT_open_attempts=0))


def evaluate():
    path = OUT/'complete_before_GT.json'
    seal = read(path)
    assert not seal['GT_open_attempts']
    assert seal['live']==sha(OUT/'before_GT.json')
    assert seal['static']==sha(OLD/'before_GT.json') and seal['prior']==sha(OLD/'priors.json')
    official = gaze.official_part(path, OUT/'official.json')['official']
    tasks = seal['tasks'] + seal['reuse']
    missing, pins = joint.complete_statistics(tasks)
    runs, scores = defaultdict(lambda:defaultdict(list)), defaultdict(dict)
    for task in tasks:
        runs[task['pair']][task['method']].append(task)
    for d, methods in runs.items():
        for name, units in methods.items():
            metrics, _, error = joint.result(units)
            assert len(units)==4 and error<=1e-9
            assert abs(metrics['HOTA']-missing[d,'ALL'][name]['HOTA'])<=1e-9
            metrics.update({label:missing[d,label][name] for label in ('car','pedestrian','moving','still','side')})
            scores[d][name]=metrics
    source_live = read(OUT/'before_GT.json')
    details = {}
    addresses = defaultdict(lambda: defaultdict(Counter))
    costs = defaultdict(Counter)
    for row in joint.fixed.registration():
        base, _, original, _, _, _ = joint.input_for(row)
        c = row['unit']['case']
        d,v = c['pair'],c['evaluated_video']
        active = OUT/'units'/d/v/METHOD
        control = OLD/'units'/d/v/'STATIC'
        s,p = (read(folder/'sealed.json') for folder in (active,control))
        assert sha(active/'sealed.json') == source_live['units'][str(active)]
        assert sha(active/'actions.json')==s['actions'] and sha(control/'actions.json')==p['actions']
        assert sha(active/'batches.json')==s['batches'] and not s['GT_open_attempts']
        assert not s['teacher']['cache_hits'] and s['teacher']['teacher_weight_sha256']==joint.EXPECTED_WEIGHT_SHA
        audit = joint.address_diagnostic(v,base['task'],{METHOD:read(active/'actions.json'),
                                         'STATIC':read(control/'actions.json'),'P':original})
        details[f'{d}/{v}']=dict(address=audit,new=s,discovery_seal=sha(active/'sealed.json'))
        for arm, counts in audit.items():
            addresses[d][arm].update(counts)
        costs[d].update(s['cost'],seconds=s['seconds'])
    main, comparisons, selected, cost_rows, gates = [], [], [], [], {}
    for d in sorted(scores):
        w = scores[d]
        y = lambda n:w[n]['HOTA']
        for name in ('P','STATIC',METHOD):
            x = w[name]
            main.append([d,name,y(name),x['DetA'],x['AssA'],x['IDF1'],x['rows'],
                         *[x[k]['HOTA'] for k in ('car','pedestrian','moving','still','side')]])
            s = addresses[d][name]
            selected.append([d,name,*[s[k] for k in ('calls','first_ask','repeat_ask','target_seen',
                                      'first_missed','repeat_missed','true_yes','false_yes','oracle_net_rows')]])
        for a,b in COMPARISONS:
            comparisons.append([d,a,b,y(a)-y(b),y(a+'_at_'+b)-y(b),y(a)-y(b+'_at_'+a)])
        hits = addresses[d]
        floor=.25 if MOTION else 1.
        gates[d] = dict(native=y(METHOD)-y('STATIC')>=floor,
                        both_count=y(METHOD+'_at_STATIC')>=y('STATIC') and y(METHOD)>=y('STATIC_at_'+METHOD),
                        discovery=hits[METHOD]['old_missed']>hits['STATIC']['old_missed'])
        if MOTION:
            gates[d]['motion_slice']=w[METHOD]['moving']['HOTA']>w['STATIC']['moving']['HOTA']
        s=costs[d]
        cost_rows.append([d,s['calls'],s['tokens'],s['forward'],s['seconds']])
    passed = all(all(g.values()) for g in gates.values())
    title = 'KITTI 双视极线证据的等预算提名' if MOTION else 'KITTI 未核验候选的真实付费搜索'
    doc = f'# {title}\n\n'
    doc += table(['方向','方法','HOTA','DetA','AssA','IDF1','行数','车辆','行人','运动','静止','方位'],main)
    doc += '\n\n'+table(['方向','方法','对照','原生差','固定对照人数','固定新方法人数'],comparisons)
    doc += '\n\n'+table(['方向','方法','调用','首问','重问','GT 命中','首问命中父漏选','重问命中父漏选',
                           '真 Yes','假 Yes','已问址完美答复净容量'],selected)
    doc += '\n\n'+table(['方向','新调用','同量视觉 token','前向秒','从已存特征起每个视频累计秒'],cost_rows)
    if MOTION:
        count=[[p,len(r['new']['audit']['motion_replacements'])] for p,r in sorted(details.items())]
        doc += '\n\n'+table(['方向和视频','确实替换的地址'],count)
        doc += '\n\n计时从已封存学生特征和图像几何数据起算。原图到封存的墙钟尚未测量。'
    doc += (f"\n\n登记晋级条件{'通过' if passed else '未通过'}。比较覆盖两个方向共八个 DEV 单元。"
            "生成 GT 打开为 0，逐视频实际调用与视觉 token 相同。先封存全部预测，再做 TrackEval 与一对一候选匹配诊断。"
            "两方向的后验反馈使用各自发生的历史答复。新臂累计时长从冻结特征起算。"
            f" [登记]({NAME}_PROTOCOL.md) · [机器文件]({NAME}.json)\n")
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(official=official,official_inputs=pins,metrics=scores,details=details,
          comparisons=comparisons,requests=addresses,cost=costs,gates=gates,passed=passed,GT_open_attempts=0,
          seal=sha(path),exact_reconstruction=True))
    print(main, comparisons, gates, flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','launch','worker','project','evaluate'))
    parser.add_argument('index',type=int,nargs='?')
    a = parser.parse_args()
    joint.OUT, joint.ARMS, joint.MODULE = OUT, (METHOD,), 'scripts.a800_face_kitti_discovery'
    if a.phase in ('launch','worker'):
        fn = getattr(joint,a.phase)
        fn(a.index) if a.phase=='worker' else fn()
    else:
        globals()[a.phase]()
