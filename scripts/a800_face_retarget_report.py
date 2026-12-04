"""Render the registered paid retargeting comparison and offline reach analysis."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
DIR = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6')
ARMS = ('KEEP', 'RANDOM', 'COVER', 'DEFER')
BASE_SINGLE = dict(zip(DIR, (17.299500, 26.932688, 57.168844, 55.648405, 29.237512, 16.631964)))
MACRO_SINGLE = 33.81981876959
METRICS = ('HOTA', 'DetA', 'DetRe', 'AssA', 'IDF1', 'IDSW', 'rows')


def read(path):
    return json.loads((ROOT / path).read_text())


def f(x):
    return f'{x:.6f}' if isinstance(x, float) else str(x)


def table(head, rows):
    return ['| ' + ' | '.join(map(str, line)) + ' |'
            for line in [head, ['---'] * len(head), *rows]] + ['']


def make():
    rs = read('RESULT.json')
    ora = read('ORACLE.json')
    rx = read('REACH.json')
    pd = read('plan.json')
    ev = read('evidence.json')
    pilot = read('pilot.json')
    pr = read('tracking/before_GT.json')
    paid_receipt = read('tracking/official_receipts.json')
    oracle_receipt = read('oracle/official_receipts.json')
    records = {name: read(Path(path).name) for path, name in [(p, Path(p).name) for p, _ in ev['workers']]}
    assert len(records) == 8
    assert all(not x['GT_open_attempts'] and x['teacher']['cache_hits'] == 0 for x in records.values())
    weights = {z['teacher']['teacher_weight_sha256'] for z in records.values()}
    assert len(weights) == 1
    for x in (rs['result'], ora['result'], pd, ev, pilot, pr):
        assert not x['GT_open_attempts']
    assert pr['totals'] == dict(videos=148, queries=3506)
    assert rx['predictions'] == rs['predictions'] and rx['oracle'] == ora['predictions']
    assert paid_receipt['predictions'] == rs['predictions'][1] and oracle_receipt['predictions'] == ora['predictions'][1]
    assert oracle_receipt['exact_recompute_error'] == paid_receipt['exact_recompute_error'] == 0
    h = rs['result']['metrics']['native']
    hm = rs['macro']
    oh = ora['result']['metrics']['native']
    om = ora['macro']
    reach = rx['stats']
    cond = rs['checks']
    thresholds = [which for which in cond if cond[which]['passed']]
    verdict = '达到晋级门槛' if thresholds else '未达到晋级门槛'
    lines = [
        '# 固定问句和预算的四特写重选', '',
        f'全量 148 个方向–视频 / 3,506 条表达。原四个特写 KEEP 的一秒读出 '
        f'{hm["KEEP_HOLD"]:.6f} HOTA。等价重选 RANDOM、COVER 和因果延迟 DEFER 分别为 '
        f'{hm["RANDOM_HOLD"]:.6f}、{hm["COVER_HOLD"]:.6f}、{hm["DEFER_HOLD"]:.6f}。'
        f'{verdict}。同一问句、冻结权重和同尺寸图像，改变实际看的候选和时刻。', '',
        '[预登记](face_retarget_20261204_PROTOCOL.md) · [固定位置的直接问答](face_direct_tree_20261204.md) · '
        '[表达级序贯分歧诊断](face_sequence_trigger_20261204.md)', '',
        '## 实测官方 HOTA', '',
    ]
    lines += table(('方向', '满预算单框', '正式 F25', *(a + ' HOLD' for a in ARMS),
                    'COVER − KEEP', 'DEFER − KEEP'), [
        (d, f(BASE_SINGLE[d]), f(h[d]['BASE']['HOTA']), *(f(h[d][a + '_HOLD']['HOTA']) for a in ARMS),
         *(f'{cond[a]["by_direction"][d]:+.6f}' for a in ('COVER', 'DEFER'))) for d in DIR
    ] + [('六向宏均值', f(MACRO_SINGLE), f(hm['BASE']), *(f(hm[a + '_HOLD']) for a in ARMS),
          *(f'{cond[a]["keep"]:+.6f}' for a in ('COVER', 'DEFER')))])
    lines += table(('方案', '相对 KEEP', '相对 RANDOM', '优势方向', '优者 KITTI 差值',
                    '固定人数相对 KEEP', '达到'), [
        (a, *(f(cond[a][n]) for n in ('keep', 'random', 'positive', 'kitti', 'fixed')), cond[a]['passed'])
        for a in ('COVER', 'DEFER')])
    lines += table(('方向', *(a + ' FIXED' for a in ARMS), *(a + ' AT_HOLD' for a in ARMS)), [
        (d, *(f(h[d][a + '_' + m]['HOTA']) for m in ('FIXED', 'AT_HOLD') for a in ARMS)) for d in DIR
    ] + [('六向宏均值', *(f(hm[a + '_' + m]) for m in ('FIXED', 'AT_HOLD') for a in ARMS))])
    lines += [
        'FIXED 只交换有已购证据的名单成员，人数严格等于正式名单。AT_HOLD 用正式排名继承对应 HOLD 的人数。'
        '两个对照隔离人数变化和有局部证据时的排名。', '',
        '## 新视野触达与标签变化', '',
    ]
    lines += table(('方向', '方案', '候选地址', '相对 KEEP 新地址', '新可编辑地址',
                    '新可触及漏选', '直接可触及漏选', '原漏选'), [
        (d, a, *(reach[d][a][k] for k in ('purchased', 'unique_vs_keep', 'new_actionable',
                                         'new_actionable_true_missed', 'actionable_true_missed')),
         reach[d]['BASE']['ref_missed']) for d in DIR for a in ARMS])
    lines += table(('方向', '方案', '实拍同句四候选名单', '真假对', '直接 AUROC',
                    '源 AUROC', '固定人数命中', '正式命中', '源命中', '人数'), [
        (d, a, z['complete'], z['pairs'], f(z['wins'] / z['pairs']) if z['pairs'] else '未定义',
         f(z['raw_wins'] / z['pairs']) if z['pairs'] else '未定义',
         z['k_tree'], z['k_base'], z['k_raw'], z['k']) for d in DIR for a in ARMS for z in [reach[d][a]]])
    lines += table(('方向', '方案', '新增匹配', '删减匹配', '新增未匹配', '删减未匹配'), [
        (d, a, *(reach[d][a + '_HOLD'][k] for k in ('gt_add', 'gt_delete', 'fp_add', 'fp_delete')))
        for d in DIR for a in ARMS])
    lines += [
        '新增和删减基于固定候选的离线 IoU 匹配。官方 TrackEval 采用原始评测匹配。', '',
        '## 【ORACLE，仅诊断】同一物理触达范围', '',
        'ORACLE_ASK 只在实拍时刻得到完美二值答复，沿用一秒连续轨迹持有。ORACLE_RANGE 对这一秒范围逐行'
        '读取固定匹配标签，比可部署读出使用的信息更多。这是该实际触达范围的理想标签结果。', '',
    ]
    lines += table(('方向', *(a + ' ASK' for a in ARMS), *(a + ' RANGE' for a in ARMS)), [
        (d, *(f(oh[d][a + '_ORACLE_' + m]['HOTA']) for m in ('ASK', 'RANGE') for a in ARMS)) for d in DIR
    ] + [('六向宏均值', *(f(om[a + '_ORACLE_' + m]) for m in ('ASK', 'RANGE') for a in ARMS))])
    lines += table(('方向', '方案', '远期内可修回的漏选', '远期内可修回的误选', '总漏选', '总误选'), [
        (d, a, z['gt_add'], z['fp_delete'], reach[d]['BASE']['ref_missed'], reach[d]['BASE']['ref_bad'])
        for d in DIR for a in ARMS for z in [reach[d][a + '_ORACLE_RANGE']]])
    lines += ['## 官方分项和配对区间', '']
    lines += table(('方向', '读出', *METRICS), [
        (d, a, *(f(h[d][a][m]) for m in METRICS)) for d in DIR for a in sorted(h[d])])
    lines += table(('方向', '读出', '行人', '车辆', '方位', '动静', '朝向'), [
        (d, a + '_HOLD', *(f(h[d][a + '_HOLD']['slices'][k]['HOTA'])
                          for k in ('pedestrian', 'car', 'side', 'motion', 'heading')))
        for d in ('C2', 'C5') for a in ARMS])
    lines += table(('方向', '聚类数', '比较', '95% CI'), [
        (d, j['clusters'], a, f'[{lo:+.6f}, {hi:+.6f}]') for d, j in rs['result']['intervals'].items()
        for a, (lo, hi) in j['intervals'].items()])
    lines += ['Dance 按视频，SportsMOT 按录像聚类。KITTI 仅四个视频，给点估计。', '',
              '## 预算、实测速度与隔离', '']
    lines += table(('方案', '实际组', '相对原槽改变的特写', '延后组', '视觉 token', '语言 token', '实答',
                    '前向累计秒', '渲染累计秒'), [
        (a, z['views'], pd['totals'][a]['new_crops'], pd['totals'][a]['moved'], z['vision'], z['language'],
         z['answers'], f(z['seconds']), f(z['image_seconds'])) for a, z in ev['costs'].items()])
    lines += [
        f'KEEP 复用原本的 1,634 组实拍及 36,815 个答复，156,864 个视觉 token 和 958,884 个语言 token。'
        f'DEFER 未消费 {1634-pd["totals"]["DEFER"]["slots"]} 笔预算。新三臂使用八张 A800，'
        f'合计调度墙钟 {ev["elapsed"]:.3f} 秒，最大已分配显存 {ev["peak"]/2**30:.3f} GiB。'
        '成本表报告教师采集阶段，端到端冷启动另有约束。', '',
        f'同图独立先导比较 {pilot["parity"]["n"]} 个答复，概率差 p99 {pilot["parity"]["p99"]:.6f}，'
        f'最大 {pilot["parity"]["max"]:.6f}。教师 SHA256 `{next(iter(weights))}`。'
        f'正式 {len(paid_receipt["files"])} 套独立官评收据，ORACLE {len(oracle_receipt["files"])} 套，'
        f'精确聚合误差均为 0.0。预测封存 SHA256 `{rs["predictions"][1]}`。'
        '三臂生成 GT 打开为零，逐视频前缀结果一致。', '',
    ]
    return lines, dict(paid=rs, oracle=ora, reach=rx, acquisition=ev, pilot=pilot, plan=pd)


if __name__ == '__main__':
    report, details = make()
    (ROOT / 'REPORT.md').write_text('\n'.join(report))
    details['reach'].pop('videos')
    details['plan'].pop('counts')
    details['plan'].pop('units')
    details['acquisition'].pop('units')
    details['paid']['result'].pop('audits')
    details['oracle']['result'].pop('audits')
    (ROOT / 'PUBLIC.json').write_text(json.dumps(details, indent=2, ensure_ascii=False) + '\n')
