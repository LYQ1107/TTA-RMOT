from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

OUT=Path(__file__).resolve().parent
ARMS=('BASE','EARLY_RAW','EARLY_CORRECTED','EARLY_SHAM','SOURCE','HALF','EVOLVE','EARLY_NATIVE','BASE_AT_EARLY')
COLS=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50')
LEGACY={'C1':17.299500,'C2':26.932688,'C3':57.168844,
        'C4':55.648405,'C5':29.237512,'C6':16.631964}
FULL=33.81981876959


def read(path):
    return json.loads(path.read_text())


def pin(path):
    return str(path),sha256(path.read_bytes()).hexdigest()


def verify(stamp, override=None):
    f=Path(override) if override else Path(stamp[0])
    assert pin(f)[1]==stamp[1],f
    return read(f)


def table(header,rows):
    return ['| '+' | '.join(map(str, row))+' |'
            for row in (header,['---']*len(header),*rows)]+['']


def f(x):
    return f'{x:.6f}' if isinstance(x,float) else str(x)


def render():
    result=read(OUT/'RESULT.json')
    p=result['result']
    scores=p['metrics']['native']
    macros=result['macro']
    tape=read(OUT/'evidence.json')
    pilot=read(OUT/'pilot.json')
    plan=verify(tape['plan'])
    official=read(OUT/'tracking'/'official_receipts.json')
    predictions=verify(result['predictions'])
    assert official['predictions']==result['predictions'][1]
    assert tape['GT_open_attempts']==p['GT_open_attempts']==predictions['GT_open_attempts']==official['exact_recompute_error']==0
    assert p['scope']==predictions['totals']==dict(videos=148,queries=3506) and len(tape['units'])==148
    workers=[verify(x) for x in tape['workers']]
    workers+=[verify(x,OUT/'pilot_receipts'/Path(x[0]).name) for x in pilot['workers']]
    assert len(workers)==16 and not any(x['GT_open_attempts'] or x['teacher']['cache_hits'] for x in workers)
    assert len({w['teacher']['teacher_weight_sha256'] for w in workers})==1
    peak=max(w['size'] for w in workers)/2**30
    charges=Counter()
    for r in tape['cost'].values():
        charges.update(r)
    assert charges['forwards']==1634 and charges['visual']==156864
    assert charges['audit_forwards']==2*charges['forwards']
    counts=defaultdict(Counter)
    ranks=result['diagnostics']
    order=read(OUT/'order_parity.json')
    paired=read(OUT/'paired.json')
    assert paired['GT_open_attempts']==0
    for data in paired['summary'].values():
        assert not verify(data['source'])['GT_open_attempts']
    common={mode:Counter() for mode in ('BASE','K4','LATE_CORRECTED','SOURCE','EARLY_RAW','EARLY_CORRECTED','EARLY_SHAM')}
    for z in ranks.values():
        for mode,v in common.items():
            v.update(z['common_'+mode])
    potential=Counter()
    for d,m in ranks.items():
        potential.update(m['coverage'])
    for fpath,sha0 in predictions['units'].items():
        r=verify((fpath,sha0))
        d=r['key'].split('/')[0]
        for k,x in r['audit']['counts'].items():
            if k=='max_weight':
                counts[d][k]=max(counts[d][k],x)
            else:
                counts[d][k]+=x
    totals=Counter()
    for d,u in counts.items():
        for k,v in u.items():
            if k=='max_weight':
                totals[k]=max(totals[k],v)
            else:
                totals[k]+=v
    checks=result['check']
    lines=[
        '# 共享视觉前缀的前半层身份读出',
        '',
        ('通过' if result['promote'] else '未通过')+'预登记的晋级门槛。全量 148 个方向–视频、3,506 条表达，在 1,634 个原 K4 位置重放同一周边画面与四个特写。'
        '每组编码一次 96 个视觉 token，五条语言分支的实际树节点逐槽计费。四条干预分支只在前半层的指定图块读取方式不同。'
        '对所有槽做独立全长度、无共享的分支复算。预测封存和逐视频因果核验均完成。',
        '',
        '[预登记](face_early_branch_20261204_PROTOCOL.md) · '
        '[上一轮末层及前半层对照](face_crop_ablation_scope_20261204.md)',
        '',
        '## 官方 HOTA 与数量匹配',
        '',
    ]
    lines+=table(('方向','满预算单框','正式增益',*ARMS),[
        (d,f(ref),f'{scores[d]["BASE"]["HOTA"]-ref:+.6f}',*(f(scores[d][a]['HOTA']) for a in ARMS))
        for d,ref in LEGACY.items()]+[('宏均值',f(FULL),f'{macros["BASE"]-FULL:+.6f}',*(f(macros[a]) for a in ARMS))])
    lines+=table(('方向',*(a+' − BASE' for a in ARMS[1:])),[
        (d,*(f'{result["changes"][d][a]:+.6f}' for a in ARMS[1:])) for d in LEGACY
        ]+[('宏均值',*(f'{macros[a]-macros["BASE"]:+.6f}' for a in ARMS[1:]))])
    lines+= [
        'EARLY_RAW 与 EARLY_CORRECTED 分别用前半层图块贡献与扣除中性贡献排序。'
        'EARLY_SHAM 按同槽候选循环错配。SOURCE 沿用冻结分数，HALF 做等权概率融合，EVOLVE 用截至历史时刻的留轨反馈。'
        '这些方法固定原数量。EARLY_NATIVE 可以增删，BASE_AT_EARLY 由原读出继承新数量。',
        '',
        f'原生宏增量 {checks["native"]:+.6f}，{checks["domains"]}/6 正，两向 KITTI 最大增量 {checks["kitti"]:+.6f}。'
        f'固定人数的最好主读出比两项对照中的较强者高 {checks["fixed"]:+.6f}。'
        f'当前正式 F25 仍为 {macros["BASE"]:.6f}，距首档 +15 的宏门槛 {FULL+15-macros["BASE"]:.6f}。',
        '',
        '## 同帧排序与独有覆盖',
        '',
        '同一句与 K4 及上一轮末层比较时保留四份图块和原主表达。每对候选同属一个帧–表达。'
        '配对计数可共享整个视图，不能将其当成独立抽样数量。',
        '',
    ]
    lines+=table(('方向','口径','方法','名单','混合名单','真假候选对','AUROC','固定人数命中','固定人数'),[
        (d,scope,a,q['lists'],q['mixed'],q['pairs'],f(q['hits']/q['pairs']) if q['pairs'] else '未定义',
         q['top'],q['choices'])
        for d,stats in ranks.items() for scope in ('common','all')
        for a in ('BASE','K4','LATE_CORRECTED','SOURCE','EARLY_RAW','EARLY_CORRECTED','EARLY_SHAM')
        for q in [stats.get(f'{scope}_{a}')] if q is not None])
    lines+=table(('方向','本次独立地址','原 K4 独立地址','本次独有','匹配固定候选','触及正式漏选'),[
        (d,*(ranks[d]['coverage'][k] for k in ('new','old','novel','new_matches','new_misses'))) for d in LEGACY])
    lines+=table(('共同主表达','真假对','正确数','AUROC','固定名单内命中','固定名单人数'),[
        (a,c['pairs'],c['hits'],f(c['hits']/c['pairs']),c['top'],c['choices']) for a,c in common.items()])
    lines += [
        '在完全相同的 2,446 个真假候选对上，早期原始图块贡献的排序 AUROC 为 .707，末层校正为 .499，'
        '逐候选 K4 为 .773。相对末层的诊断改善在全量同图范围复现。'
        '同一人数组里原名单命中 1,332，早期原始为 1,254，故不能把 AUROC 提升当作固定人数名单改善。',
        '',
        f'共触及 {potential["new_misses"]:,} 条原正式漏选。'
        '同一句重复支付的历史 K4 答复按物理候选求均值，预算仍计实际前向。',
        '',
        '## 留轨反馈',
        '',
        '反馈只用后到的原共同教师答复。每个句–轨迹最多入统计一次。'
        '做法从同类别累计量中减去当前轨迹，不用当前帧答复影响同帧排序。'
        '未积累正权重时沿用正式名单，没有额外标签和生成 GT。',
        '',
    ]
    lines+=table(('方向','已评分候选','可排序名单','有效后到根','权重为正候选','平均融合权重',
                  '权重 ≤.10','(.10,.25]','>.25','最高权重'),[
        (d,z['cells'],z['lists'],z['root_updates'],z['evolve_positive'],
         f(z['weights']/z['evolve_available']) if z['evolve_available'] else '未定义',
         z['weight_0_to_10'],z['weight_10_to_25'],z['weight_above_25'],f(z['max_weight']))
        for d,z in [*sorted(counts.items()),('合计',totals)]])
    lines += [
        f'共 {totals["root_updates"]} 条后到核验能实际进入留轨统计。'
        f'EVOLVE 相对平权融合宏差 {macros["EVOLVE"]-macros["HALF"]:+.6f}，'
        f'相对正式名单 {macros["EVOLVE"]-macros["BASE"]:+.6f}。'
        '历史反馈能在两种融合之间降低损失，但仍未证明可替代正式名单。',
        '',
        '## TrackEval 全指标', '',
    ]
    lines+=table(('方向','方法',*COLS),[(d,a,*(f(scores[d][a][c]) for c in COLS)) for d in LEGACY for a in ARMS])
    lines+=table(('方向','KITTI 方法','行人 HOTA','车辆 HOTA','方位 HOTA','动静 HOTA','朝向 HOTA'),[
        (d,a,*(f(scores[d][a]['slices'][k]['HOTA']) for k in ('pedestrian','car','side','motion','heading')))
        for d in ('C2','C5') for a in ('BASE','EARLY_CORRECTED','HALF','EVOLVE','EARLY_NATIVE')])
    ci_rows=[]
    for d,row in p['intervals'].items():
        for a,(lo,hi) in row['intervals'].items():
            ci_rows.append((d,row['clusters'],a,f'[{lo:+.6f}, {hi:+.6f}]'))
    lines+=['Dance 与 SportsMOT 按原录像做配对聚类区间。KITTI 两向只有四个物理视频，报告点估计。','']
    lines+=table(('方向','原录像聚类','比较','95% 区间'),ci_rows)
    lines+=['## 实付与技术复算', '']
    lines+=table(('方向','槽位','视觉 token','实付语言 token','旧 K4 文本上限','场景问句','候选分数',
                  '预填秒','后缀秒','独立复算 P99','最大差'), [
        (d,z['forwards'],z['visual'],z['language'],plan['totals'][d]['ceiling'],z['scenes'],z['scores'],
         f'{z["prefill_seconds"]:.3f}',f'{z["suffix_seconds"]:.3f}',f(tape['per_direction'][d]['p99']),
         f(tape['per_direction'][d]['max'])) for d,z in tape['cost'].items()])
    lines += [
        '### 同卡五分支组件时间',
        '',
        '三段使用各自原先选定的固定视频。固定首部、中部、尾部槽，重复槽去重。先热身，两臂同卡交替。'
        '表中不计解码输入图像，不含模型加载、源特征、跟踪闭式适配和最终序列输出。',
        '',
    ]
    lines+=table(('方向与视频','配对数','共享一次视觉预填秒','独立五前向秒','配对中位倍数','最大概率差'),[
        (k,x['size'],f'{x["cache"]:.6f}',f'{x["no_cache"]:.6f}',f'{x["speed"]:.3f}×',f(x['maximum']))
        for k,x in paired['summary'].items()])
    lines += [
        f'另将相同的 44 个旧通路先导场景重新对齐，264 个原票面严格排序候选对中有'
        f' {order["total"]["agree"]:.0f} 个保持同序。'
        f'原 log-odds 分差 ≥log(1.2) 的 {order["total"]["wide"]} 对有'
        f' {order["total"]["agree_wide"]:.0f} 个保持同序。'
        '该比较的旧树与预算缩短后的新树长度不同，单槽长形状数值正控仍在相同问句树上逐项执行。',
        '',
        f'视觉 {charges["visual"]:,} token，文本 {charges["language"]:,} token，'
        f'候选读出 {charges["scores"]:,}。先导八卡墙钟 {pilot["seconds"]:.3f} 秒，其余 {tape["seconds"]:.3f} 秒；'
        f'峰值分配 {peak:.3f} GiB。价外独立数值复算 {charges["audit_forwards"]:,} 次、'
        f'{charges["audit_visual"]:,} 视觉与 {charges["audit_language"]:,} 文本 token，'
        f'其累计评分用时 {charges["audit_seconds"]:.3f} 秒。'
        f'全部槽位对原生及一条轮换干预分支进行了独立复算，概率差 P99 {tape["p99"]:.6f}，最大 {tape["maximum"]:.6f}。',
        '',
        f'本轮组件计时含文本缓存和后缀。两个阶段的墙钟包含独立正控和模型启动。'
        f'官方全量复算误差为 {official["exact_recompute_error"]:.1f}，生成期 GT 打开为 0。'
        f'冻结权重 SHA256 为 `{workers[0]["teacher"]["teacher_weight_sha256"]}`。'
        '尚未对可晋级的同预算闭环重做三域 2× 冷启动门槛及完整消融。',
        '',
        '图块贡献会随可见的其它画面和语言路径变化，缓存复算的数值误差不能用来衡量身份推理质量。'
        '已发表的直接和文本中转通路研究以及最近的条件 KV 复用工作分别支持这两个不同的检验。'
        ' [视觉信息路径](https://arxiv.org/abs/2607.03358) · [条件视觉 KV 复用](https://arxiv.org/abs/2612.01105)',
        '',
    ]
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    public=dict(metrics=scores,macro=macros,changes=result['changes'],check=checks,decision=result['promote'],
         diagnostics=ranks,feedback=counts,feedback_total=totals,intervals=p['intervals'],component=paired,
         order=pin(OUT/'order_parity.json'),
         milestones=dict(scope=p['scope'],wall_first=pilot['seconds'],wall_rest=tape['seconds'],peak_gib=peak,
                         p99=tape['p99'],max=tape['maximum'],cost=tape['cost']),
         evidence=pin(OUT/'evidence.json'),predictions=result['predictions'],official=pin(OUT/'tracking'/'official_receipts.json'))
    (OUT/'PUBLIC.json').write_text(json.dumps(public,ensure_ascii=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    render()
