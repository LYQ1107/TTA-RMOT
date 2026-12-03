"""Post-seal oracle bounds for altering queries touched by same-frame pairing."""
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import a800_face_kitti_predicate_pairs as pairing
from scripts import a800_face_predicate_ceiling as envelope

NAME = 'face_kitti_pair_ceiling_20261203'
read, sha, write = pairing.read, pairing.sha, pairing.write


def run():
    schedule = pairing.OUT / 'capacity.json'
    summary = pairing.PUBLIC / f'{pairing.NAME}.json'
    public, planned = read(summary), read(schedule)
    assert not planned['audit']['GT_open_attempts'] and public['schedule_sha'] == sha(schedule)
    comparison_plan, jobs = pairing.heading_plan.paid.jobs()
    assert sha(comparison_plan) == planned['audit']['comparison_plan']
    original = envelope.ROOT / 'oracle_seal.json'
    original_eval = envelope.ROOT / 'official.json'
    seal = read(original)
    assert read(original_eval)['parent'] == sha(original)
    oracle = {q['video']: q for q in seal['tasks'] if '/oracle/KITTI-V2/' in q['folder']}
    values, scope, audit = {}, {}, {}
    for job in jobs:
        c = job['case']
        d, video = c['pair'], c['evaluated_video']
        unit = f'{d}/{video}'
        touched = {video + '+' + row['query'] for row in planned['units'][unit]['pairs']}
        base = Path(job['formal']['folder'])
        assert sha(base / 'predictions_seal.json') == job['formal_sha']
        archived = oracle[video]
        directory = Path(archived['folder'])
        assert sha(directory / 'predictions_seal.json') == archived['pred']
        assert sha(directory / 'bounds.json') == archived['bound']
        b, m, oracle_stats = envelope.matrices(base), envelope.matrices(directory), read(directory / 'bounds.json')
        assert touched <= b.keys() and b.keys() == m.keys() == oracle_stats.keys()
        stats = values.setdefault(d, np.zeros((3, 2, 19)))
        scope[unit] = len(touched)
        for key, data in b.items():
            upper = np.asarray(oracle_stats[key]['stats'])
            assert np.all(data[0] <= upper[0] + 1e-6) and np.all(data[1] >= upper[1] - 1e-6)
            stats[0] += data
            stats[1] += m[key] if key in touched else data
            stats[2] += upper if key in touched else data
        audit[unit] = dict(formal=sha(base / 'official_completion.json'), bound=archived['bound'],
                           oracle=sha(directory / 'official_completion.json'))

    recent = read(pairing.PUBLIC / 'face_latest_count_identity_20261203.json')
    dance = read(pairing.PUBLIC / 'face_dance_dual_readout_20261203.json')
    directional = {d: list(map(envelope.hota, stats)) for d, stats in values.items()}
    expected = {d: row['BASE']['HOTA'] for d, row in recent['metrics'].items()}
    for d, (native, _, _) in directional.items():
        assert abs(native - expected[d]) < 1e-9
    for d in ('C1', 'C6'):
        expected[d] = dance['scores'][d]['RSI_ANY']['HOTA']
    mean0 = mean(expected.values())
    historical = mean(v['single'] for v in recent['single_box_reference'].values())
    upper = mean0 + sum(a[2] - a[0] for a in directional.values()) / 6
    matched = mean0 + sum(a[1] - a[0] for a in directional.values()) / 6
    assert upper >= matched
    write(pairing.PUBLIC / f'{NAME}.json', dict(units=scope, directions=directional, historical=historical,
          original=mean0, matched=matched, upper=upper, gain_bound=upper - historical, paired_plan=sha(schedule),
          oracle=sha(original), evaluation=sha(original_eval), inputs=audit, new_GPU_calls=0, new_teacher_calls=0))
    rows = [[d, sum(n for k, n in scope.items() if k.startswith(d + '/')), *v] for d, v in directional.items()]
    (pairing.PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# 同帧配对的 KITTI 触达上界',
        '【ORACLE，仅诊断】在配对计划封存后，读取既有独立官评数据。'
        '只开放新配对直接触达的表达，给这些表达整个视频的理想跟踪输出，'
        '并提供进一步放松误报及关联的上界。这个假设比真实配对能做到的改动更宽。',
        pairing.table(['方向', '触达表达', '现有 HOTA', '理想匹配名单', '松弛上界'], rows),
        f'现有混合六向均值 {mean0:.6f}。理想名单 {matched:.6f}，松弛上界 {upper:.6f}。'
        f'相对历史满额单框，上界为 {upper - historical:+.6f} HOTA。',
        '这个上界只约束改动限于这些表达的方法。跨表达传播及重做全体提问时钟有更大的可改范围。'
        '未运行新教师和 GPU，未生成新跟踪预测。'
        ' [配对容量](face_kitti_predicate_pairs_20261203.md)',
    )) + '\n', encoding='utf-8')
    print(rows, mean0, matched, upper, upper - historical, flush=True)


if __name__ == '__main__':
    run()
