from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import json

ROOT = Path(__file__).resolve().parent
FORMAL = ROOT.parent / 'face_causal_roster_tv_20261204' / 'RESULT.json'
BASELINE = {'C1': 17.299500, 'C2': 26.932688, 'C3': 57.168844,
            'C4': 55.648405, 'C5': 29.237512, 'C6': 16.631964}
ARMS = ('TARGETED', 'UNIFORM')
VARIANTS = ('SPATIAL', 'CONFIDENCE', 'SHUFFLED')
DIRECTIONS = ('C2', 'C5')


def read(path):
    return json.loads(path.read_text())


def pin(path):
    return str(path), sha256(path.read_bytes()).hexdigest()


def verify(stamp):
    p = Path(stamp[0])
    assert pin(p)[1] == stamp[1], p
    return read(p)


def table(headers, rows):
    return ['| ' + ' | '.join(map(str, x)) + ' |' for x in [headers, ['---'] * len(headers), *rows]] + ['']


def formatted(x):
    return f'{x:.6f}' if isinstance(x, float) else str(x)


def render():
    payload = read(ROOT / 'RESULT.json')
    result = payload['result']
    receipts = read(ROOT/'tracking'/'official_receipts.json')
    prediction = verify(payload['predictions'])
    assert result['scope'] == prediction['totals'] == {'videos': 8, 'queries': 1724}
    assert receipts['exact_recompute_error'] == result['GT_open_attempts'] == prediction['GT_open_attempts'] == 0
    assert receipts['predictions'] == payload['predictions'][1]
    new = read(ROOT / 'evidence.json')
    assert not new['GT_open_attempts']
    conditional = read(ROOT / 'conditional.json')
    assert conditional['source'] == payload['predictions']
    native = result['metrics']['native']
    formal = read(FORMAL)
    known = formal['result']['metrics']['native']
    peak = max(verify(p)['peak'] for p in new['resources']) / 2**30
    logit = read(ROOT / 'logit_audit.json')
    assert logit['max_logit_error'] == logit['max_hidden_error'] == logit['GT_open_attempts'] == 0
    assert len(logit['units']) == 8
    for stamp in logit['units']:
        assert not verify(stamp)['GT_open_attempts']
    times = defaultdict(list)
    boxes = defaultdict(Counter)
    for clip in new['units'].values():
        data = verify(clip)
        d = data['key'].split('/')[0]
        for i, slot in enumerate(data['slots']):
            for arm, m in slot['measured'].items():
                q_yes = sum(x >= .90 for x in m['probability'])
                veto = m['dropped']['SPATIAL']
                control = m['dropped']['CONFIDENCE']
                boxes[d,arm].update(slots=1, multiple_yes=q_yes>=2, any_veto=bool(veto),
                                    choice=0<len(veto)<q_yes, differs=veto!=control)
                if m['density'] is not None:
                    for row in m['density']:
                        boxes[d,arm].update(support=1, marker_first=row[0] >= max(row[1:]))
                if i and 'standard' in m['times']:
                    times[arm].append((m['times']['readout'], m['times']['standard']))
    title = ('通过晋级门槛。' if payload['promote'] else '未通过预登记晋级门槛。')
    lines = [
        '# 一次双视野前向的空间身份核验',
        '',
        title + ' KITTI C2/C5 各四个完整视频，共 1,724 条表达。定向和均匀各重放同样 250 个已有付费时刻及当前 MOT。'
        '所有新决策在独立 GT 评测之前封存。生产路径复用同一次前向，空间读取不增加视觉 token、文本 token 或请求。',
        '',
        '[预登记](face_packed_spatial_witness_20261204_PROTOCOL.md) · '
        '[前轮误报来源](face_deferred_provenance_20261204.md)',
        '',
        '## 晋级与全量坐标',
        '',
    ]
    lines += table(('方向', '被撤高信 Yes', '空间减原定向 HOTA', '空间减等量置信 HOTA', '固定原人数减原定向 HOTA'),
                   [(d, s['rejected'], *(f'{s[k]:+.6f}' for k in ('original', 'confidence', 'fixed')))
                    for d, s in payload['checks'].items()])
    lines += ['正式 F25 六方向口径如下。本实验仅使用 KITTI 的实际严格账本。', '']
    lines += table(('方向', '满预算单框', '正式 F25', '正式差值', '本轮定向两向 HOTA'),
                   [(d, f'{ref:.6f}', f'{known[d]["BASE"]["HOTA"]:.6f}', f'{known[d]["BASE"]["HOTA"]-ref:+.6f}',
                     f'{native[d]["TARGETED_SPATIAL"]["HOTA"]:.6f}' if d in DIRECTIONS else '沿用正式')
                    for d, ref in BASELINE.items()])
    old_macro = formal['macro']['BASE']
    lines += [f'正式六方向宏 F25 **{old_macro:.6f}**，较实际满预算单框 33.819819 为 **+11.350040**，'
              '距 +15 宏门槛 3.649960。完整五档公平对照、三创新消融及新版本冷启动仍按正式协议验收。', '',
              '定向两向原生空间分数都略升，但均低于相同撤销数的置信对照。两向固定原人数还会损失真匹配。', '',
              '## 完整官方结果', '']
    fields = ('HOTA', 'DetA', 'DetRe', 'AssA', 'IDF1', 'IDSW', 'rows', 'TP50', 'FP50')
    lines += table(('方向', '名单', *fields), [
        (d, arm, *(formatted(m[k]) for k in fields))
        for d, methods in native.items() for arm, m in methods.items()])
    slices = ('pedestrian', 'car', 'side', 'motion', 'heading')
    lines += table(('方向', '定向空间减原定向', *slices), [
        (d, arm, *(f'{native[d][arm]["slices"][key]["HOTA"] - native[d]["TARGETED"]["slices"][key]["HOTA"]:+.6f}'
                   for key in slices))
        for d in DIRECTIONS for arm in ('TARGETED_SPATIAL','TARGETED_SPATIAL_FIXED')])
    lines += [
        '## 高置信肯定与区域偏好',
        '',
        '绝对证据是标记框相对同类最强竞争框的注意力密度对数比。修正证据扣除同一幅图其它表达的中位数。'
        '下面仅比较可计算空间证据的高置信肯定，AUROC 越高表示越能找出错肯定。',
        '',
    ]
    lines += table(('方向', '拍摄', '高信原答', '其中错肯定', '置信 AUROC', '绝对空间 AUROC',
                    '修正空间 AUROC', '可用表达', '密度最高为红框'),
                   [(d, arm, m.get('n', 0), m.get('false', 0),
                     *(formatted(x) for x in m.get('auc', ['—']*3)),
                     boxes[d,arm]['support'], boxes[d,arm]['marker_first'])
                    for d in DIRECTIONS for arm in ARMS for m in [payload['calibration'][d].get(arm, {})]])
    lines += table(('方向', '方法', '撤掉的肯定', '撤掉正确', '撤掉错误'),
                   [(d, arm, x['rejected'], x['true_yes'], x['false_yes'])
                    for d, vals in payload['counts'].items() for arm, x in vals.items()])
    lines += [
        '## 同视图有效支持', '',
        '追加事后分层区分跨视图和同视图的错肯定排序。定向 C2 的合并修正 AUROC 为 .641，'
        '比较中同视图的真假高信肯定对只有 15/2,350。定向 C5 的修正 AUROC 为 .593，'
        '同视图上为 .400，原概率为 1.000，两者只覆盖 10 对。候选对可能共享同一帧或轨迹，表中不给独立样本推断。'
        '两方向的空间规则与等量置信分别只在六和三个视图上撤销了不同的表达。', '',
    ]
    lines += table(('方向', '拍摄', '视图', '有至少两条高信肯定', '含撤回', '可选择撤哪个', '实际与置信不同'),
                   [(d, a, *(boxes[d,a][x] for x in ('slots','multiple_yes','any_veto','choice','differs')))
                    for d in DIRECTIONS for a in ARMS])
    lines += table(('方向', '拍摄', '比较范围', '真假肯定对', '置信', '绝对空间', '修正空间'), [
        (d, a, scope, row['pairs'], *(formatted(x) for x in row['auc']))
        for d in DIRECTIONS for a in ARMS for scope,row in conditional['stats'][d][a].items()])
    edit_rows = []
    for d in DIRECTIONS:
        clips = [v for k,v in payload['by_video'].items() if k.startswith(d+'/')]
        for a in ARMS:
            for v in VARIANTS:
                for suffix in ('', '_FIXED'):
                    name=f'{a}_{v}{suffix}'
                    edit_rows.append((d, name, *(sum(x) for x in zip(*(c['edits'][name] for c in clips)))))
    lines += ['## 固定匹配的输出改动', '', '每行相对该组的原严格实付名单。', '']
    lines += table(('方向', '方法', '新增匹配', '删除匹配', '新增未匹配', '删除未匹配'), edit_rows)
    lines += ['## 账本与计算', '']
    lines += table(('观察', '实际视图前向', '答复', '新测视觉 token', '新测文本 token', '同图额外核验前向',
                    '配对核验额外视觉 token', '配对核验额外文本 token', '累计读取秒',
                    '热身后配对秒中位比', '重测 p 差 P99'),
                   [(a, x['forwards'],x['responses'],x['visual'],x['language'],x['paired'], x['extra_visual'],
                     x['extra_language'],f'{x["readout_seconds"]:.3f}',
                     f'{median(y/z for y,z in times[a]):.3f}×',f'{new["p99"][a]:.6f}')
                    for a,x in new['cost'].items()])
    lines += [
        f'八卡墙钟 {new["wall"]:.3f} 秒，单卡峰值 {peak:.3f} GiB。配对核验逐项相等。表内热身后比率只衡量同一组'
        '前向与空间读取，包含实现中的同步和 CPU 读出。完整冷启动速度须独立复测。留存烟测、额外无 hook 核验、权重 SHA、'
        '空间密度和全部封存路径。生成 GT 打开 0，逐视频因果前缀完全一致，官方聚合复算误差 0.0。',
        '',
        f'原始 Yes/No logits 另在八个单元各两组、共 {logit["numbers"]["answers"]} 条答复逐项核验。'
        f'{logit["numbers"]["branches"]} 次独立前向共额外 {logit["numbers"]["visual"]} 视觉、'
        f'{logit["numbers"]["language"]} 文本 token，原始 logits 和输出头输入的最大差均为 0。'
        '首次评测末尾的统计器要求 BASE 别名。补登记 BASE 到已封存的 TARGETED，逐单元断言其余字段及所有预测摘要不变。'
        '直接读取已计算官评分数完成汇总，无需再次执行 GPU 或重新跑 TrackEval。',
        '',
        '近期受控干预表明局部注意力更准并未稳定提升视觉作答。这一风险是本轮加入等量置信、错句及实际追踪对照的理由。'
        ' [定位注意力头](https://openaccess.thecvf.com/content/CVPR2025/papers/Kang_Your_Large_Vision-Language_Model_Only_Needs_A_Few_Attention_Heads_CVPR_2025_paper.pdf) · '
        '[Looking Is Not Grounding](https://arxiv.org/abs/2612.03353)',
        '',
    ]
    (ROOT / 'REPORT.md').write_text('\n'.join(lines))
    (ROOT / 'PUBLIC.json').write_text(json.dumps(dict(result=payload, evidence=new, formal=pin(FORMAL),
        official=pin(ROOT/'tracking'/'official_receipts.json'), logit_audit=pin(ROOT/'logit_audit.json'),
        conditional=conditional, score_support={d:{a:boxes[d,a] for a in ARMS}
        for d in DIRECTIONS}, peak_gib=peak, warm_ratio={a:median(x/y for x,y in times[a]) for a in ARMS}),
        ensure_ascii=False,separators=(',',':'))+'\n')


if __name__ == '__main__':
    render()
