from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
import json

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT.parent / 'face_third_object_20261204'
FORMAL = ROOT.parent / 'face_causal_roster_tv_20261204'
TRIALS = {
    'AXIS_TEXT_CAP': ('旧双轴文本上限', ROOT),
    'SPLIT_TEXT_CAP': ('三对象实付文本上限', ROOT.parent / 'face_deferred_high_resolution_strict_20261204'),
}
METHODS = ('BASE', 'OLD_FIXED', 'WITHHOLD', 'TARGETED', 'TARGETED_FIXED', 'UNIFORM', 'UNIFORM_FIXED')
METRICS = ('HOTA', 'DetA', 'DetRe', 'AssA', 'IDF1', 'IDSW', 'rows', 'TP50', 'FP50')
DIRS = ('C2', 'C5')
ARMS = ('TARGETED', 'UNIFORM')
KD = 33.81981876959


def read(path):
    return json.loads(path.read_text())


def seal(path):
    return [str(path), sha256(path.read_bytes()).hexdigest()]


def verify(stamp):
    path, digest = stamp
    path = Path(path)
    assert seal(path)[1] == digest, path
    return read(path)


def add_table(headers, rows):
    return ['| ' + ' | '.join(map(str, row)) + ' |'
            for row in (headers, ['---'] * len(headers), *rows)] + ['']


def format_metric(value):
    return f'{value:.6f}' if isinstance(value, float) else str(value)


def summarize(folder, cap):
    final = read(folder / 'RESULT.json')
    result = final['result']
    receipts = read(folder / 'tracking' / 'official_receipts.json')
    assert receipts['exact_recompute_error'] == 0 and result['scope'] == {'videos': 8, 'queries': 1724}
    predictions = verify(final['predictions'])
    assert receipts['predictions'] == final['predictions'][1]
    assert result['GT_open_attempts'] == predictions['GT_open_attempts'] == 0
    assert result['official']['total_tasks'] == result['official']['evaluated_tasks'] == 40
    plan = read(folder / 'plan.json')
    evidence = read(folder / 'evidence.json')
    assert plan['GT_open_attempts'] == evidence['GT_open_attempts'] == 0
    workers = [verify(stamp) for stamp in evidence['workers']]
    assert len(workers) == 8 and all(x['GT_open_attempts'] == x['teacher']['cache_hits'] == 0 for x in workers)
    assert len({x['teacher']['teacher_weight_sha256'] for x in workers}) == 1
    actions = [action for stamp in plan['units'].values() for action in verify(stamp)['actions']]
    cost = plan['counts']
    balance = {'visual': 642 * 256 - cost['visual_left'], 'language': cap - cost['language_left'],
               'answers': 642 * 16 - 510 * 4 + cost['answers']}
    scope = {}
    for direction in DIRS:
        values = [clip for key, clip in final['diagnostics'].items() if key.startswith(direction + '/')]
        scope[direction] = {'quality': {}, 'edges': {}}
        for arm in ARMS:
            summary = {}
            for key in ('at_slot', 'threshold'):
                counts = Counter()
                for clip in values:
                    counts.update(clip['quality'][arm][key])
                summary[key] = dict(counts)
            scope[direction]['quality'][arm] = summary
        for name in values[0]['edges']:
            scope[direction]['edges'][name] = [sum(group) for group in zip(*(clip['edges'][name] for clip in values))]
    assert cost['count'] == len(actions) == 250
    for arm in ARMS:
        actual = evidence['cost'][arm]
        assert (actual['forwards'], actual['visual'], actual['language'], actual['responses']) == (
            len(actions), cost['visual'], cost['language'], cost['answers'])
        assert all(verify(stamp)['GT_open_attempts'] == 0 for stamp in evidence['units'].values())
    return dict(result=final, evidence=evidence, prices=cost, full_tape=balance, scope=scope,
                different=sum(x['targets']['TARGETED'] != x['targets']['UNIFORM'] for x in actions),
                median_oldest=median(x['oldest_age'] for x in actions),
                median_recent=median(x['newest_age'] for x in actions),
                resource=dict(peak_gib=max(x['peak'] for x in workers) / 2**30,
                              weight=workers[0]['teacher']['teacher_weight_sha256'],
                              revision=workers[0]['teacher']['revision']),
                official=seal(folder / 'tracking' / 'official_receipts.json'),
                evidence_path=seal(folder / 'evidence.json'),
                plan_path=seal(folder / 'plan.json'))


def render():
    reference_cost = read(REPLAY / 'plan.json')['cost']
    caps = dict(zip(TRIALS, (reference_cost['old_language'], reference_cost['slot_language'])))
    suites = {key: summarize(folder, caps[key]) for key, (_, folder) in TRIALS.items()}
    formal_source = FORMAL / 'RESULT.json'
    formal = read(formal_source)
    official = formal['macro']['BASE']
    native = formal['result']['metrics']['native']
    projected = {key: mean(suite['result']['result']['metrics']['native'][d]['TARGETED']['HOTA']
                           if d in DIRS else item['BASE']['HOTA'] for d, item in native.items())
                 for key, suite in suites.items()}

    lines = [
        '# 合并半价额度的延后核验',
        '',
        '两个预算臂均未通过预登记的晋级门槛。八张 A800 对 KITTI 两方向的八个完整视频单元、1,724 条表达完成真实拍摄、因果预测封存和官方 TrackEval。'
        '每个预算臂均作同地点候选集合、同价同问句同帧的定向／均匀比较，分别报告相对历史三对象实拍和原共同人数的变化。',
        '',
        '[原预登记](face_deferred_high_resolution_20261204_PROTOCOL.md) · '
        '[实付文本上限修订](face_deferred_high_resolution_20261204_STRICT_PROTOCOL.md)',
        '',
        '## 晋级结果',
        '',
    ]
    gate_rows = []
    for key, suite in suites.items():
        for d in DIRS:
            change = suite['result']['tests'][d]
            h = suite['result']['result']['metrics']['native'][d]['TARGETED']['HOTA']
            gate_rows.append((TRIALS[key][0], d, f'{h:.6f}', *(f'{change[k]:+.6f}' for k in ('old', 'uniform', 'fixed'))))
    lines += add_table(('文本上限', '方向', '定向 HOTA', '较原三对象', '较同费均匀', '固定人数较原锚'),
                       gate_rows)
    lines += [
        '晋级要求两方向原生都超过三对象及同费均匀，至少一方向较三对象增加 0.10 HOTA，'
        '且两个方向固定原共同人数均不退。KITTI 两个方向共用相同的四个原始验证视频，报告点估计。',
        '',
        f'当前正式 148 个方向–视频单元的 F25 为 **{official:.6f} HOTA**。满预算单框为 {KD:.6f}，'
        f'增量 **{official-KD:+.6f}**，距 +15 宏门槛 {KD+15-official:.6f}。'
        f'将本轮两个方向替换进其余四向，只做算术敏感性检查，旧双轴／实付文本两臂分别为 '
        f'{projected["AXIS_TEXT_CAP"]:.6f}／{projected["SPLIT_TEXT_CAP"]:.6f}。该算术同时包含上游条件回放的差值，两臂没有新增完整六向公平性复测。',
        '',
        '## 官方指标',
        '',
        'BASE 为原三对象完整名单，OLD_FIXED 为其共同人数复放，WITHHOLD 为按本轮保留账本去掉延后核验。'
        'WITHHOLD 支付更少，用于描述新核验增量。两种 FIXED 保持每帧每句原共同人数，测量成员排序。',
        '',
    ]
    for key, suite in suites.items():
        lines += [f'### {TRIALS[key][0]}', '']
        table = suite['result']['result']['metrics']['native']
        lines += add_table(('方向', '名单', *METRICS), [
            (d, a, *(format_metric(table[d][a][field]) for field in METRICS))
            for d in DIRS for a in METHODS])
        slices = ('pedestrian', 'car', 'side', 'motion', 'heading')
        lines += add_table(('方向', '定向减同费均匀', *slices), [
            (d, decoded, *(f'{table[d][a]["slices"][name]["HOTA"] - table[d][b]["slices"][name]["HOTA"]:+.6f}'
                           for name in slices))
            for d in DIRS for decoded, a, b in (('原生人数', 'TARGETED', 'UNIFORM'),
                                               ('固定人数', 'TARGETED_FIXED', 'UNIFORM_FIXED'))])
    lines += ['## 机制归因', '']
    quality_rows, edge_rows = [], []
    for key, suite in suites.items():
        for d in DIRS:
            summary = suite['scope'][d]
            for a in ARMS:
                slot, threshold = (Counter(summary['quality'][a][k]) for k in ('at_slot', 'threshold'))
                quality_rows.append((TRIALS[key][0], d, a, slot['queried'], slot['true_match'],
                                     slot['possible_recover'], threshold['recovering_yes'], threshold['correcting_no'],
                                     threshold['yes'] - threshold['affirmative_true'],
                                     f'{slot["brier"] / slot["queried"]:.6f}'))
            for a in ('TARGETED', 'TARGETED_FIXED', 'TARGETED_FIXED_VS_OLD'):
                edge_rows.append((TRIALS[key][0], d, a, *summary['edges'][a]))
    lines += add_table(('文本上限', '方向', '臂', '答复', '当帧匹配', '当帧待恢复', '高信命中待恢复',
                        '高信命中可删误选', '高信误肯定', 'Brier'), quality_rows)
    lines += add_table(('文本上限', '方向', '名单对比', '新增匹配', '删除匹配', '新增未匹配', '删除未匹配'), edge_rows)
    lines += [
        '首两条名单对比都减去同费均匀，第三条减原共同人数。计数来自封存后同一候选的逐帧一对一诊断匹配。'
        '跟踪指标还受时间段内错误持续性和重新匹配影响。',
        '实付文本臂的 C2 仅多发现两个可恢复当帧位置，实际高信恢复与均匀均为 16。C5 高信误肯定 60 次，均匀为 43 次。'
        'C5 相对均匀净增 60 条匹配，同时净增 630 条未匹配预测。单独提高核验分辨率没有解决定向采样下的误肯定传播。',
        '',
        '## 账本、成本和核验',
        '',
        '每个实际拆分槽让出 64 个视觉 token，两张同类别票合价购买一张 128 token 完整双视野。'
        '两个分支逐帧配对实付文本、图像、表达和候选类别。132 个原回退槽及未让出的答复保持。'
        '独立前向核验的额外观测仅用于数值复现，列在实付预测用量之外。历史保留分支复用已封存答复。',
        '',
    ]
    cost_rows, compute_rows = [], []
    for key, suite in suites.items():
        p, trial, full = suite['prices'], suite['evidence'], suite['full_tape']
        cost_rows.append((TRIALS[key][0], p['count'], suite['different'], suite['median_recent'],
                          suite['median_oldest'], p['visual'], p['language'], p['answers'],
                          full['visual'], full['language'], full['answers']))
        for a in ARMS:
            x = trial['cost'][a]
            compute_rows.append((TRIALS[key][0], a, f'{x["wall_forward"]:.3f}', x['audit_responses'],
                                 x['audit_visual'], x['audit_language'], f'{x["audit_seconds"]:.3f}',
                                 f'{trial["parity"][a]:.6f}', f'{trial["wall"]:.3f}',
                                 f'{suite["resource"]["peak_gib"]:.3f}'))
    lines += add_table(('文本上限', '每臂实拍视图', '选择不同 ID', '新票账龄中位帧', '旧票账龄中位帧',
                        '新视觉 token', '新文本 token', '新答复', '全带视觉 token', '全带文本 token', '全带答复'),
                       cost_rows)
    lines += add_table(('文本上限', '臂', '各卡累计前向秒', '额外核验答复', '核验视觉 token', '核验文本 token',
                        '核验秒', '原后缀对独立前向 P99', '两臂流水线实测秒', '单卡峰值 GiB'), compute_rows)
    lines += [
        f'旧双轴全带为 164,352 个视觉和 {reference_cost["old_language"]:,} 个文本 token。'
        f'三对象全带为 164,352 个视觉和 {reference_cost["slot_language"]:,} 个文本 token。'
        '视觉与文本分别比较。上表流水线仅统计新增 A800 实拍、模型加载和独立核验，完整端到端秒数需要独立冷启动。',
        '',
        f'两臂冻结模型 SHA256 为 `{suites["AXIS_TEXT_CAP"]["resource"]["weight"]}`。'
        '首次正式生成遇到待取消的 .5 中性记号与随后合法支付的新证据使用同一地址。修复限定为移除该记号，断言没有覆盖原根或保留的付费答复，然后复用同一份推理输出。'
        '保存首次失败日志、半程前缀逐行核验、独立帧读取记录、八卡收据和预测 SHA。两次生成目标 GT 打开次数均为 0，全部 official 聚合复算误差均为 0.0。',
        '',
        '## 读文献后保留的设计约束',
        '',
        '序贯实验设计把可视观测视为付费测量。这里应先证明高分辨率读数能在真实边界改正名单，再让递归反馈奖励产生独立证据的注视。'
        '此次正对照是同地点同价均匀候选，主要终点继续使用正式 TrackEval 和固定人数排序。'
        ' [The Perceptual Bandwidth Bottleneck](https://arxiv.org/abs/2605.01345)',
        '',
        'Dyn-3D 和 FoundationMotion 分别提供相机运动歧义与显式轨迹观测的参照。我们的单目平面和四帧历史实验已量出支持不足，'
        '后续可在冻结教师和固定候选的范围内，先检验视觉证据的可识别性与稠密性，再考虑在线校准。'
        ' [Dyn-3D](https://arxiv.org/abs/2609.01059) · [FoundationMotion](https://arxiv.org/abs/2512.10927)',
        '',
    ]
    (ROOT / 'REPORT.md').write_text('\n'.join(lines))
    output = {'formal_f25': official, 'formal_sha': seal(formal_source), 'full_kd_single_box': KD,
              'gap_to_15': KD + 15 - official, 'arithmetic_only_macro': projected,
              'reference_cost': reference_cost, 'trials': suites}
    (ROOT / 'PUBLIC.json').write_text(json.dumps(output, ensure_ascii=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    render()
