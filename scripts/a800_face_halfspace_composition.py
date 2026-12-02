"""Audit the native geometry candidate together with the other four sealed directions."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts import a800_face_kitti_typed_halfspace as half
from scripts import a800_face_kitti_halfspace_rank as rank
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts import a800_face_sports_uniform_fair as sports
from scripts.a800_face_measurement_tables import table

NAME = 'face_route1_halfspace_composition_20261203'
OUT = half.OUT.with_name(NAME)
gaze,read,sha,write = full.gaze,full.read,full.sha,full.write


def generate():
    guard = gaze.generation_guard()
    half_seal,sport_seal,independent = [root/'before_GT.json' for root in (half.OUT,sports.OUT,full.independent.OUT)]
    p,s,i = map(read,(half_seal,sport_seal,independent))
    assert not any(z['GT_open_attempts'] for z in (p,s,i))
    addresses = {}
    for u in p['units']:
        task = next(t for t in u['new'] if t['method']=='GEOMETRY')
        f = Path(task['folder'])
        assert sha(f/'predictions_seal.json')==p['pins'][str(f)]
        addresses[task['pair'],task['video']] = (task,u['calls'],u['tokens'])
    for f,h in s['units'].items():
        pin = Path(f)/'sealed.json'
        assert sha(pin)==h
        u = read(pin)
        task = next(t for t in u['reference'] if t['method']=='P')
        assert not u['GT_open_attempts']
        c = u['costs']['P']
        addresses[task['pair'],task['video']] = (task,c['calls'],c['tokens'])
    for f,h in i['units'].items():
        root = Path(f)
        if root.parent.name not in ('C1','C6'):
            continue
        pin = root/'sealed.json'
        assert sha(pin)==h
        u = read(pin)
        assert not u['GT_open_attempts'] and sha(Path(u['book']))==u['answers_sha']
        task = u['task']
        c = full.independent_cost(u,Path(u['book']))
        addresses[task['pair'],task['video']] = (task,u['calls'],c['tokens'])
    expected = {(c['pair'],c['evaluated_video']) for c in gaze.cohort('full')}
    assert set(addresses)==expected and len(expected)==148
    chosen = []
    for _,(task,calls,tokens) in sorted(addresses.items()):
        root = Path(task['folder'])
        gaze.verify_predictions(root)
        q = root/'predictions_seal.json'
        seals = read(q)
        assert not seals['GT_open_attempts']
        chosen.append(dict(task=task,calls=calls,tokens=tokens,episodes=seals['episode_count'],seal_sha256=sha(q)))
    assert sum(r['episodes'] for r in chosen)==3506 and not guard
    write(OUT/'selection.json',dict(units=chosen,GT_open_attempts=0,
                                   sources={str(p):sha(p) for p in (half_seal,sport_seal,independent)}))


def report():
    p = OUT/'selection.json'
    z = read(p)
    assert not z['GT_open_attempts'] and all(sha(Path(p))==h for p,h in z['sources'].items())
    source = read(full.run.PUBLIC/(sports.NAME+'.json'))
    compare = read(full.run.PUBLIC/'face_kitti_typed_halfspace_fair_20261203.json')
    strong_order = read(full.run.PUBLIC/(rank.NAME+'.json'))
    units = defaultdict(list)
    for u in z['units']:
        assert sha(Path(u['task']['folder'])/'predictions_seal.json')==u['seal_sha256']
        units[u['task']['pair']].append(u)
    rows,by = [],{}
    for direction,records in sorted(units.items()):
        orig = source['composition'][direction]
        n,_,error = full.run.cold.result([u['task'] for u in records])
        assert error==0
        h = n['HOTA']
        change = h-orig['HOTA']
        if direction in ('C2','C5'):
            assert h==strong_order['metrics'][direction]['GEOMETRY']==compare['summary'][direction]['main']
        else:
            assert abs(change)<1e-12
        by[direction] = dict(HOTA=h,delta=change,vs_single=orig['vs_single_full']+change,
                             vs_best=orig['vs_full_strongest']+change,metrics=n)
        rows.append([direction,len(records),sum(u['episodes'] for u in records),sum(u['calls'] for u in records),
                     sum(u['tokens'] for u in records),h,change,by[direction]['vs_single'],by[direction]['vs_best']])
    macro = {k:mean(u[k] for u in by.values()) for k in ('HOTA','delta','vs_single','vs_best')}
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(selection_sha256=sha(p),directions=by,macro=macro,coverage=[148,3506],
                                     kit_same_geometry=compare['summary'],kit_strong_order=strong_order['passed']))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 严格单类半空间后的六方向原生组合',
        '核对全部 148 个方向–视频，3,506 个查询和各自预测 SHA。复用各组合已封存的逐视频官方统计，全部方向的 HOTA 聚合复算误差 0.0。'
        'C2/C5 换成同一次真实账本的半空间读出，Dance 和 SportsMOT 使用原封存结果。',
        table(['方向','视频单元','表达','原付费调用','视觉 token','HOTA','相对此前组合','较原满额单框','较原最强满额'],rows),
        f'宏平均 {macro["HOTA"]:.3f}，较此前 {macro["delta"]:+.3f}，较原满额单框 {macro["vs_single"]:+.3f}，'
        f'较原最强满额 {macro["vs_best"]:+.3f}。差值引用原视觉规范下实际付费和训练的控制。',
        'KITTI 对照得到相同几何证据时的差值和同人数诊断另列。此组合未重新计量六方向的完整端到端墙钟。'
        '已有三域冷启动与新的 KITTI 解码耗时按各自独立实测列出。'
        '全部为开发数据。',
        '[给对照同样几何](face_kitti_typed_halfspace_fair_20261203.md) · '
        '[KITTI 解码耗时](face_kitti_typed_halfspace_20261203.md) · '
        '[已完成的三域原图速度](face_pcd_refresh_speed_gate_20261202.md)'
    ))+'\n',encoding='utf-8')
    print(macro,flush=True)


if __name__=='__main__':
    generate()
    report()
