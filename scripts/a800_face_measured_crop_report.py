"""Score the three frozen geometry arms after verifying the complete prediction seal."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_measured_crop import ARMS, OUT, atomic_json, file_sha, read
from scripts.a800_face_shared_candidate_prefix_report import f1, load, outcome

from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import PAIRS
from scripts.a800_face_spatial_factor import parse

TARGETS = ('Dance', 'KITTI-V2', 'SportsMOT')


def score():
    ledger = read(OUT / 'before_GT.json')
    plan = read(OUT / 'plan.json')
    assert ledger['gt'] == 0 and ledger['plan'] == file_sha(OUT / 'plan.json')
    assert len(ledger['files']) == plan['frames']
    quality, costs, ranking = (defaultdict(Counter) for _ in range(3))
    by_video, motion, pairing, subtypes, subgroup_rank = (defaultdict(Counter) for _ in range(5))
    ids = set()
    for name, sha in sorted(ledger['files'].items()):
        path = Path(name)
        assert file_sha(path) == sha
        for packet in read(path):
            item = packet['item']
            key, target, video, frame, group, tracks = (
                item[k] for k in ('key', 'target', 'video', 't', 'group', 'tracks'))
            assert key not in ids
            ids.add(key)
            truth, queries, index, parents = load(target, video)
            q = queries[item['query']]
            assert truth.offset + frame == item['frame']
            target_tracks = truth.matches(q, frame)
            y = np.isin(tracks, list(target_tracks))
            columns = [index[frame, track] for track in tracks]
            p = {arm: np.array([r['p'] for r in packet['arms'][arm]['rows']]) for arm in ARMS}
            assert all(row.shape == y.shape for row in p.values())
            subtype = parse(item['text'])[1] if group == 'SIDE' else group
            for arm, probs in p.items():
                outcome(subtypes[target, subtype, arm], y, probs)
                outcome(quality[target, 'ALL', arm], y, probs)
                outcome(quality[target, group, arm], y, probs)
                outcome(by_video[target, video, group, arm], y, probs)
                c = costs[target, arm]
                receipt = packet['arms'][arm]['cost']
                keys = ('total', 'geometry', 'wall', 'model', 'prep', 'visual_tokens', 'questions')
                c.update({k: receipt[k] for k in keys})
                c['peak'] = max(c['peak'], receipt['peak'])
            base_ok = (p['CROP'] > .5) == y
            for arm in ('MEASURED', 'SWAP'):
                is_correct = (p[arm] > .5) == y
                pairing[target, group, arm].update(improved=int((~base_ok & is_correct).sum()),
                                                   regressed=int((base_ok & ~is_correct).sum()))
            for direction, parent in parents.items():
                baseline = parent[q, columns]
                count = int(baseline.sum())
                ranking[direction, 'PARENT'].update(lists=1, count=count, tp=int((baseline & y).sum()))
                for arm, probs in p.items():
                    order = np.lexsort((tracks, -probs))[:count]
                    correct = int(y[order].sum())
                    ranking[direction, arm].update(lists=1, count=count, tp=correct)
                    subgroup_rank[direction, subtype, arm].update(count=count, tp=correct)
            if group == 'MOTION':
                for track in tracks:
                    row = packet['measurement'][str(track)]
                    earlier = row['previous']
                    motion[target].update(total=1, prior_frame=int(earlier is not None),
                                          raw_only=int(earlier is not None and row['residual'] is None),
                                          corrected=int(earlier is not None and row['residual'] is not None))
                    if earlier is not None:
                        assert earlier < frame and 0. < row['elapsed'] <= .3
    assert len(ids) == plan['lists']
    seal = file_sha(OUT / 'before_GT.json')
    detail = dict(subtypes=records(subtypes), subgroup_ranking=records(subgroup_rank))
    receipt = report(plan, seal, TARGETS, quality, costs, ranking, by_video, motion, pairing, detail)
    atomic_json(OUT / 'post_seal_metrics.json', receipt)


def records(groups):
    return {'/'.join(k): dict(v) for k, v in sorted(groups.items())}


def report(plan, seal, targets, quality, costs, ranking, by_video, motion, pairing, detail):
    arms = ('CROP', 'MEASURED', 'SWAP')
    gate = {}
    tables = {'quality': [], 'ordering': [], 'cost': [], 'coverage': []}
    for target in targets:
        role = 'SIDE' if target == 'SportsMOT' else 'ALL'
        anchor = quality.get((target, role, 'CROP'))
        if not anchor:
            continue
        a, b, c = (quality[target, role, arm] for arm in arms)
        delta = f1(b) - f1(a)
        against_swap = f1(b) - f1(c)
        ratio = costs[target, 'MEASURED']['total'] / costs[target, 'CROP']['total']
        directions = [p for p, (_, t) in PAIRS.items() if target == t]
        no_rank_loss = all(ranking[p, 'MEASURED']['tp'] >= ranking[p, 'CROP']['tp'] for p in directions)
        gain = .05 if target == 'KITTI-V2' else .02
        gate[target] = dict(delta_F1=delta, delta_F1_swap=against_swap, ratio=ratio,
                            no_rank_loss=no_rank_loss, required_delta=gain,
                            passed=delta >= gain and against_swap > 0 and ratio <= 1.20 and no_rank_loss)
    for (target, group, arm), s in sorted(quality.items()):
        tables['quality'].append([target, group, arm, s['lists'], s['samples'], s['tp'], s['fp'], s['fn'],
                                  f1(s), s['brier']/s['samples']])
    for direction, (_, target) in PAIRS.items():
        key = (direction, 'PARENT')
        if key not in ranking:
            tables['ordering'].append([direction, target, '—', '—', '—', '—', '—'])
            continue
        p = ranking[key]
        tables['ordering'].append([direction, target, p['count'], p['tp'],
                                   *[ranking[direction, arm]['tp'] for arm in arms]])
    for (target, arm), c in sorted(costs.items()):
        tables['cost'].append([target, arm, c['questions'], c['total'], c['geometry'],
                              c['model'], c['visual_tokens'], c['peak']/2**30])
    for target, c in sorted(motion.items()):
        tables['coverage'].append([target, c['total'], c['prior_frame'], c['raw_only'], c['corrected']])
    passed = all(gate[k]['passed'] for k in ('KITTI-V2', 'SportsMOT'))
    n = sum(c['questions'] for c in costs.values())
    lines = [
        '# 相同中央凹裁剪上的因果运动与方位测量',
        f'在 {plan["frames"]} 个开发集帧、{plan["lists"]} 份帧内名单完成 {n:,} 次实际冻结教师判断。'
        f'继续进入长视频计时的门槛{"通过" if passed else "未通过"}。生成阶段 GT 打开次数为 0。',
        table(['目标', '门槛对象', 'MEASURED − CROP F1', 'MEASURED − SWAP F1', '时间比', '同人数无下降', '通过'],
              [[t, 'SIDE' if t == 'SportsMOT' else 'SIDE+MOTION', g['delta_F1'], g['delta_F1_swap'],
                g['ratio'], g['no_rank_loss'], g['passed']] for t, g in gate.items()]),
        '## 逐类别精度',
        table(['目标', '类别', '臂', '列表', '候选', 'TP', 'FP', 'FN', '微平均 F1', 'Brier'], tables['quality']),
        '## 事后拆分方位类型',
        table(['目标／语义类型／臂', '候选', 'TP', 'FP', 'FN', '微平均 F1'],
              [[key, s['samples'], s['tp'], s['fp'], s['fn'], f1(s)]
               for key, s in detail['subtypes'].items()]),
        '这项拆分仅解释结果，门槛仍使用登记的汇总范围。',
        '## 同人数排序',
        table(['方向', '目标', '固定人数合计', '原名单命中', 'CROP 命中', 'MEASURED 命中', 'SWAP 命中'],
              tables['ordering']),
        '## 实际成本与因果覆盖',
        table(['目标', '臂', '真实问答数', '计入读取、裁剪和测量的秒数', '测量秒', '模型秒', '视觉 token', '峰值 GiB'],
              tables['cost']),
        table(['目标', '运动候选', '有更早的框', '仅图像坐标位移', '有背景补偿'], tables['coverage']),
        '在相同实际框像素、当前位置和原问题上，MEASURED 提供本车或本人的真实测量，'
        'SWAP 提供同帧下一位 ID 的测量。运动输入来自至多 0.30 秒前的可见观测。'
        '同人数指标固定每一个方向的原名单人数，仅比较相同候选池内的教师排名。'
        '表中时间合计包含读取、CPU 测量、词元处理和冻结模型前向。各臂同卡交错运行，设备共享，模型加载与前端跟踪另计。'
        '因此这些计时只适用于本次探针。Sports 的额外成本主要来自当前完整 MOT 元数据的重复读取。'
        '这里的指标属于开发集候选探针。长视频在线闭环、全量 HOTA、同机冷启动提速和组件独立贡献仍需各自实验。'
        '[预注册](face_measured_crop_protocol_20261201.md)',
    ]
    if not any(t == 'Dance' for t, _, _ in quality):
        lines.append('Dance 注册样本里没有按这个规则可用的 SIDE 或 MOTION 列表。原单框回退保持可用。')
    (PUBLIC/'face_measured_crop_20261201.md').write_text('\n\n'.join(lines)+'\n')
    receipt = dict(frames=plan['frames'], lists=plan['lists'], questions=n, gt_open_attempts=0, cards=plan['cards'],
                   before_gt_sha256=seal, gate=gate, passed=passed, quality=records(quality), cost=records(costs),
                   ranking=records(ranking), by_video=records(by_video), motion=dict(motion), pairing=records(pairing), **detail)
    atomic_json(PUBLIC/'face_measured_crop_20261201.json', receipt)
    return receipt


if __name__ == '__main__':
    score()
