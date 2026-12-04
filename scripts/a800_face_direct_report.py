"""Summarize confirmed official results and exact per-slot accounting."""
from collections import Counter
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
LEGACY = dict(C1=17.299500, C2=26.932688, C3=57.168844, C4=55.648405,
              C5=29.237512, C6=16.631964)
SINGLE = 33.81981876959
METRICS = ('HOTA', 'DetA', 'DetRe', 'AssA', 'IDF1', 'IDSW', 'rows')
METHODS = ('BASE', 'OLD_POINT', 'OLD_HOLD', 'OLD_FIXED', 'TREE_POINT', 'TREE_HOLD',
           'TREE_FIXED', 'BASE_AT_HOLD')


def read(path):
    return json.loads((ROOT / path).read_text())


def table(head, rows):
    return ['| ' + ' | '.join(map(str, row)) + ' |'
            for row in (head, ['---'] * len(head), *rows)] + ['']


def f(value):
    return f'{value:.6f}' if isinstance(value, float) else str(value)


def render():
    result = read('RESULT.json')
    detail = result['result']
    scores = detail['metrics']['native']
    macro = result['macro']
    plan = read('plan.json')
    tape = read('evidence.json')
    pilot = read('pilot.json')
    perf = read('cost.json')
    support = read('SUPPORT.json')
    assert support['predictions'] == result['predictions']
    receipt = read('tracking/official_receipts.json')
    pred = read('tracking/before_GT.json')
    n = len(receipt['files'])
    for row in (detail, plan, tape, pilot, perf, pred):
        assert row['GT_open_attempts'] == 0
    assert receipt['exact_recompute_error'] == 0
    assert receipt['predictions'] == result['predictions'][1]
    assert detail['scope'] == pred['totals'] == dict(videos=148, queries=3506)
    registrations = {}
    for stage in ('full', 'pilot'):
        for gpu in read(f'{stage}_admission.json')['jobs']:
            path = f'{stage}_{gpu}.json'
            job = read(path)
            assert not job['GT_open_attempts'] and not job['teacher']['cache_hits']
            registrations[path] = job['teacher']['teacher_weight_sha256']
    assert len(set(registrations.values())) == 1
    counts = plan['totals']
    cost = tape['costs']
    assert cost['answers'] == counts['answers'] and cost['language'] == counts['language']
    assert cost['cap'] == counts['cap'] and cost['slots'] == counts['slots']
    rankings = result['diagnostics']
    coverage = Counter()
    for z in rankings.values():
        coverage.update(z['coverage'])

    x = result['criteria']
    passed = '通过' if result['passed'] else '未通过'
    lines = [
        '# 逐候选直接问答的逐槽匹配预算实验', '',
        f'148 个方向–视频和 3,506 条表达的正式 TrackEval 已完成。TREE_HOLD 宏 HOTA '
        f'{macro["TREE_HOLD"]:.6f}，比正式 F25 {macro["BASE"]:.6f} '
        f'{x["delta"]:+.6f}。{passed}预登记晋级门槛。', '',
        '[预登记](face_direct_tree_20261204_PROTOCOL.md) · '
        '[前一轮同图前半层读出](face_early_branch_20261204.md)', '',
        '## 官方 HOTA', '',
    ]
    lines += table(('方向', '满预算单框', *METHODS, 'TREE_HOLD − BASE'), [
        (d, f(LEGACY[d]), *(f(scores[d][a]['HOTA']) for a in METHODS), f'{result["deltas"][d]:+.6f}')
        for d in LEGACY
    ] + [('宏均值', f(SINGLE), *(f(macro[a]) for a in METHODS), f'{x["delta"]:+.6f}')])
    lines += [
        f'HOLD 共有 {x["positive"]}/6 个方向正增益，KITTI 两向最佳差值 {x["kitti"]:+.6f}。'
        f'固定人数的 TREE_FIXED 相对 BASE 与 OLD_FIXED 较强者 {x["fixed"]:+.6f}。'
        f'正式 BASE 相对满预算单框 +{macro["BASE"] - SINGLE:.6f}，距 +15 宏门槛 '
        f'{SINGLE + 15 - macro["BASE"]:.6f}。', '',
        '## 同图、同口径的直接证据', '',
        f'每组 96 个视觉 token，共 {cost["slots"]:,} 个 K4 槽和 {cost["vision"]:,} 个视觉 token。'
        f'原 K4 实际支付 {cost["original"]:,} 条问答和 {cost["cap"]:,} 个语言 token。'
        f'TREE 返回 {cost["answers"]:,} 条问答，使用 {cost["language"]:,} 个语言 token，'
        f'逐槽均在原上限之内。仅对原题使用前缀复用需要 {counts["old_tree"]:,} 个语言 token。'
        f'在整个视频的物理观测和表达上去重之后，新增 {coverage["new"]:,} 个地址，'
        f'包括 {coverage["new_gt"]:,} 个离线匹配目标，其中 {coverage["new_baseline_missed"]:,} '
        '个为正式 F25 的漏选。', '',
        '视觉编码独立于同一候选的文本分支。原主问题和附加问题的字词与原实现相同。'
        '新增问答成组覆盖同一表达在当前四个候选上的答案。'
        '候选仅看到当前周边、历史运动尾迹、自身特写和本条问题的祖先 token。', '',
    ]
    lines += table(('方向', '原地址', '当前地址', '新增', '新增匹配', '新增触及漏选'), [
        (d, *(rankings[d]['coverage'][n] for n in ('archived', 'tree', 'new', 'new_gt', 'new_baseline_missed')))
        for d in LEGACY])
    lines += table(('方向', '名单', '读出', '名单数', '混合名单数', '真假对', 'AUROC', '固定人数命中', '固定人数'), [
        (d, label, a, z['lists'], z['mixed'], z['pairs'], f(z['valid']/z['pairs']) if z['pairs'] else '未定义',
         z['k_hits'], z['k'])
        for d, parts in rankings.items() for label in ('shared', 'extra') for a in ('SOURCE', 'K4', 'TREE')
        for z in [parts.get(f'{label}_{a}')] if z])
    lines += table(('名单', '读出', '名单数', '真假对', '合并 AUROC', '固定人数命中', '固定人数'), [
        (label, a, z['lists'], z['pairs'], f(z['valid']/z['pairs']) if z['pairs'] else '未定义', z['k_hits'], z['k'])
        for label in ('shared', 'extra') for a in ('BASE', 'SOURCE', 'K4', 'TREE')
        for z in [aggregate(rankings, f'{label}_{a}')] if z])
    lines += ['## 密度、召回与误检', '',
              '按固定 IoU≥0.5 一对一候选标签核算，新增或删减名单行。TrackEval 的匹配重分配另由官方指标反映。', '']
    lines += table(('方向', '方法', '新增匹配', '删减匹配', '新增未匹配', '删减未匹配'), [
        (d, a, *(rankings[d][a][m] for m in ('gt_added', 'gt_removed', 'fp_added', 'fp_removed')))
        for d in LEGACY for a in METHODS[1:]])
    z = support['by_domain']
    total = aggregate(z, 'totals')
    new = aggregate(z, 'TREE_new_point')
    strong = aggregate(z, 'TREE_new_point_strong_yes')
    later = aggregate(z, 'TREE_later')
    hold_yes = aggregate(z, 'TREE_later_strong_yes')
    hold_no = aggregate(z, 'TREE_later_strong_no')
    unknown = aggregate(z, 'TREE_new_point_abstention')
    lines += ['## 作用范围与错误来源', '',
        f'排除受保护的原正式付费答复后，新地址触及 {new["reachable_missed"]:,} 个漏选，'
        f'占六向正式漏选 {total["base_missed"]:,} 的 '
        f'{new["reachable_missed"]/total["base_missed"]:.2%}。'
        f'其中 {strong["reachable_missed"]:,} 个得到强 Yes，另有 '
        f'{unknown["reachable_missed"]:,} 个留在中间概率区间。'
        f'一秒传播范围内已有 {later["reachable_missed"]:,} 个可达漏选，'
        f'其中 {hold_yes["reachable_missed"]:,} 个预计在高置信回补中被恢复，'
        f'同时引入 {hold_yes["observations"]-hold_yes["gt"]-hold_yes["reachable_bad"]:,} 个新误选。'
        f'强 No 撤掉 {hold_no["reachable_bad"]:,} 个误选，同时撤掉 '
        f'{hold_no["gt"]-hold_no["reachable_missed"]:,} 个真匹配。'
        f'传播期间 {later["label_change"]:,}/{later["observations"]:,} 个固定标签改变。', '',
        '新增触达和同帧候选排序均有实际信息。有限的可编辑范围、置信区间内的大量真匹配和'
        '对长序列身份一致性的影响，使这些局部改善未达到完整 HOTA 门槛。'
        'SportsMOT 两个方向的增益区间高于零，Dance 两个方向的区间跨零。', '',
        '下一版设计由三项可拆分机制组成。周边先监测专用模型名单的突变，中央凹按实际会改变的'
        '决策选候选并复看。经典序贯检测先区分短暂波动和持续冲突，使观察能够提前或撤销。'
        '双模型反馈只由后来到达的独立付费答复校准复看价值，并从更新量中排除正在判断的轨迹。'
        '保留这轮前缀推理来支付新增核验。最近的视频分割工作使用受训校验器，视频问答的证据搜索工作'
        '可以读取已给定片段。本项目沿用其分离证据触发与纠错承诺的思路，继续限制同一冻结模型、'
        '固定 MOT 与严格的逐帧可用信息。先实测检测事件和相同预算对照，再与本轮整套 TrackEval 对齐。 '
        '[Evidence-Driven Failure Diagnosis and Recovery](https://arxiv.org/abs/2611.38601) '
        '[Active Video Perception](https://arxiv.org/abs/2512.05774)', '']
    lines += table(('方向', '可编辑新增地址', '其中漏选', '强 Yes 回补', '传播可达漏选', '传播时标签改变'), [
        (d, z[d]['TREE_new_point']['observations'], z[d]['TREE_new_point']['reachable_missed'],
         z[d]['TREE_new_point_strong_yes']['reachable_missed'], z[d]['TREE_later']['reachable_missed'],
         z[d]['TREE_later']['label_change']) for d in LEGACY])
    lines += table(('方向', '方法', *METRICS), [
        (d, arm, *(f(scores[d][arm][label]) for label in METRICS)) for d in LEGACY for arm in METHODS])
    lines += table(('方向', '方法', '行人 HOTA', '车辆 HOTA', '方位 HOTA', '动静 HOTA', '朝向 HOTA'), [
        (d, a, *(f(scores[d][a]['slices'][k]['HOTA']) for k in ('pedestrian', 'car', 'side', 'motion', 'heading')))
        for d in ('C2', 'C5') for a in ('BASE', 'OLD_HOLD', 'TREE_POINT', 'TREE_HOLD', 'TREE_FIXED', 'BASE_AT_HOLD')])
    lines += ['## 视频聚类区间', '',
              'Dance 按视频、SportsMOT 按原录像聚类。KITTI 四个视频仅报点估计。', '']
    lines += table(('方向', '聚类数', '配对比较', '95% CI'), [
        (d, block['clusters'], pair, f'[{lo:+.6f}, {hi:+.6f}]') for d, block in detail['intervals'].items()
        for pair, (lo, hi) in block['intervals'].items()])
    lines += ['## 工程核验与成本', '',
        f'六方向配对先导包括 {pilot["costs"]["slots"]} 槽和 {pilot["checks"]["unshared"]["n"]} 个独立比较。'
        f'原历史 {tape["checks"]["archive"]["n"]:,} 条答复 p99 概率差 '
        f'{tape["checks"]["archive"]["p99"]:.6f}，最大 {tape["checks"]["archive"]["max"]:.6f}。'
        f'新旧原生独立前向先导的 p99 为 {pilot["checks"]["unshared"]["p99"]:.6f}，'
        f'最大 {pilot["checks"]["unshared"]["max"]:.6f}。', '',
        f'全量八卡前向秒数合计 {cost["seconds"]:.3f}，调度墙钟 {tape["elapsed"]:.3f} 秒。'
        f'全量实际权重 SHA256 为 `{next(iter(registrations.values()))}`。'
        '全程零缓存命中，生成 GT 打开次数为 0。', '']
    lines += table(('视频', '配对数', '原 K4 秒数', 'TREE 秒数', '原回答', 'TREE 回答', '回答吞吐比'), [
        (key, info['pairs'], f(info['seconds']['K4']), f(info['seconds']['TREE']), info['answers']['K4'],
         info['answers']['TREE'], f(info['ratio'])) for key, info in perf['summary'].items()])
    lines += [
        '配对测速为每卡分别预热、同图轮换次序的教师组件测试。包含 tokenizer、视觉和语言前向，'
        '图像读取与裁剪在共享输入准备阶段。Dance 和 SportsMOT 这两个选定片段只有 1 和 2 对可用槽。'
        '此表报告增加问答密度的吞吐率，无端到端冷启动结论。', '',
        f'{n} 个独立官方 TrackEval 收据，TP 加权聚合逐项复算误差 0.0。'
        '首次写根封存清单时将哈希值误当成路径和哈希的二元组，已修复。'
        '评测与离线匹配加载均已在正式工作区和规范匹配路径上重新运行。'
        '复用全部独立生成的答案，生成未读取 GT。', '',
        f'预测封存 SHA256 `{result["predictions"][1]}`。', '',
    ]
    return '\n'.join(lines)


def aggregate(data, name):
    values = Counter()
    for obj in data.values():
        values.update(obj.get(name, {}))
    return {**dict.fromkeys(('lists', 'pairs', 'k', 'k_hits', 'valid'), 0), **values} if values else {}


def public():
    src = read('RESULT.json')
    src.pop('videos')
    src['result'].pop('audits')
    src['cost'] = read('cost.json')
    src['support'] = read('SUPPORT.json')['by_domain']
    src['inputs'] = read('plan.json')['sources']
    src['evidence_sha256'] = hashlib.sha256((ROOT / 'evidence.json').read_bytes()).hexdigest()
    return src


if __name__ == '__main__':
    (ROOT / 'REPORT.md').write_text(render())
    (ROOT / 'PUBLIC.json').write_text(json.dumps(public(), ensure_ascii=False, indent=2) + '\n')
