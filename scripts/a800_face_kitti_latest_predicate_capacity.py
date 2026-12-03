"""Measure how much current KITTI query families could improve the six-way score."""
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import a800_face_kitti_vehicle_heading as heading
from scripts import a800_face_kitti_motion_capacity as earlier
from scripts import a800_face_predicate_ceiling as envelope
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_kitti_latest_predicate_capacity_20261203'
gaze, read, write, sha = heading.gaze, heading.read, heading.write, heading.sha
GROUPS = ('HEADING', 'MOTION', 'MOTION_HEADING', 'VISUAL_PREDICATES', 'ALL_KITTI')


def families(text):
    explicit_heading = heading.scope(text) is not None
    _, _, static_motion, covered, _ = earlier.query_families(text)
    return np.array((explicit_heading, static_motion, static_motion or explicit_heading,
                     covered or explicit_heading, True), dtype=bool)


def run():
    full = heading.parent.source.official_parent.OUT / 'comparison_plan.json'
    kit = [r for r in read(full)['rows'] if r['case']['pair'] in ('C2', 'C5')]
    seal = envelope.ROOT / 'oracle_seal.json'
    official = envelope.ROOT / 'official.json'
    assert read(official)['parent'] == sha(seal)
    oracle = {r['video']: r for r in read(seal)['tasks'] if '/oracle/KITTI-V2/' in r['folder']}
    assert len(kit) == 8 and len(oracle) == 4
    stats = {d: np.zeros((len(GROUPS), 3, 2, 19)) for d in ('C2', 'C5')}
    coverage = {d: np.zeros(len(GROUPS), int) for d in stats}
    pins = {}
    for job in kit:
        v, d = (job['case'][k] for k in ('evaluated_video', 'pair'))
        md = gaze.subset_metadata('KITTI-V2', v)
        src = Path(job['formal']['folder'])
        assert sha(src / 'predictions_seal.json') == job['formal_sha']
        a = envelope.matrices(src)
        q = oracle[v]
        p = Path(q['folder'])
        assert sha(p / 'bounds.json') == q['bound'] and sha(p / 'predictions_seal.json') == q['pred']
        b = envelope.matrices(p)
        bounds = read(p / 'bounds.json')
        labels = {v + '+' + e['expression_id']: families(e['query_text']) for e in md['episodes']}
        assert labels.keys() == a.keys() == b.keys() == bounds.keys()
        for key, allowed in labels.items():
            cap = np.asarray(bounds[key]['stats'])
            for x in (a[key], b[key]):
                assert np.all(x[0] <= cap[0] + 1e-6) and np.all(x[1] >= cap[1] - 1e-6)
            select = allowed[:, None, None]
            stats[d][:, 0] += a[key]
            stats[d][:, 1] += np.where(select, b[key], a[key])
            stats[d][:, 2] += np.where(select, cap, a[key])
            coverage[d] += allowed
        pins[f'{d}/{v}'] = dict(formal=sha(src / 'official_completion.json'),
                               ideal=sha(p / 'official_completion.json'), bound=q['bound'])
    base = read(PUBLIC / 'face_latest_count_identity_20261203.json')
    dance = read(PUBLIC / 'face_dance_dual_readout_20261203.json')
    historical = mean(z['single'] for z in base['single_box_reference'].values())
    initial = mean(dance['scores'][d]['RSI_ANY']['HOTA'] if d in ('C1', 'C6') else z['BASE']['HOTA']
                   for d, z in base['metrics'].items())
    required = historical + 15 - initial
    registry = {}
    rows = []
    for i, group in enumerate(GROUPS):
        values = {d: [envelope.hota(x) for x in a[i]] for d, a in stats.items()}
        assert all(abs(v[0] - base['metrics'][d]['BASE']['HOTA']) < 1e-9 for d, v in values.items())
        assert all(v[2] >= v[1] for v in values.values())
        ideal, upper = [initial + sum(v[index] - v[0] for v in values.values()) / 6 for index in (1, 2)]
        registry[group] = dict(directions=values, matched=ideal, upper=upper, count=int(coverage['C2'][i]),
                               gain_bound=upper - historical, remaining=max(0., historical + 15 - upper))
        assert coverage['C2'][i] == coverage['C5'][i]
        rows.append([group, int(coverage['C2'][i]), values['C2'][1], values['C2'][2],
                     values['C5'][1], values['C5'][2], ideal, upper, upper - historical])
    write(PUBLIC / f'{NAME}.json', dict(groups=registry, source=sha(full),
          oracle=sha(seal), official=sha(official), receipts=pins, baseline=initial,
          historical=historical, current_shortfall=required, new_predictions=0, new_GPU=0, new_calls=0))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# 当前六向冲刺的 KITTI 谓词容量',
        f'【ORACLE，仅诊断】将 Dance 两向替换为已封存双读出后的条件六向 HOTA 为 {initial:.6f}。'
        f'相对历史满额单框还需 {required:.6f} HOTA 才达到 +15。以下逐行只允许替换指定的 KITTI 表达。'
        '实际诊断名单沿用固定 MOT 及 ID 的 IoU0.5 一对一匹配，上界另按每个阈值放松选框、关联及误报。',
        table(['KITTI 开放条件', '每方向表达', 'C2 匹配名单', 'C2 上界', 'C5 匹配名单', 'C5 上界',
               '六向匹配名单', '六向上界', '相对历史满额单框上界'], rows),
        'HEADING 为已登记车辆朝向实验能解析的同向／反向句。MOTION 为所有可筛查的明确动静句。'
        'VISUAL_PREDICATES 包含动静、方位和方向。范围有重合，不能把各行独立增量相加。'
        '只读封存后官方统计，未生成预测或发出新教师调用。本表不进入方法优化的在线输入。',
        '[方向观察登记](face_kitti_vehicle_heading_20261203_PROTOCOL.md)',
    )) + '\n')
    print(registry, flush=True)


if __name__ == '__main__':
    run()
