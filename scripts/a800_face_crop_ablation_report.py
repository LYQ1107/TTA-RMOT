from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json

ROOT=Path(__file__).resolve().parent
HISTORIC={'C1':17.299500,'C2':26.932688,'C3':57.168844,
          'C4':55.648405,'C5':29.237512,'C6':16.631964}
ARMS=('BASE','ATTENTION','RAW','CORRECTED','SHAM','CORRECTED_HOLD','CORRECTED_NATIVE',
      'BASE_AT_CORRECTED')
FIELDS=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50')
TARGET_KD=33.81981876959


def read(path):
    return json.loads(path.read_text())


def pin(path):
    return str(path),sha256(path.read_bytes()).hexdigest()


def verify(stamp, override=None):
    loc=Path(override) if override else Path(stamp[0])
    assert pin(loc)[1]==stamp[1], loc
    return read(loc)


def table(headers, rows):
    return ['| '+' | '.join(map(str, r))+' |'
            for r in (headers,['---']*len(headers),*rows)]+['']


def f(x):
    return f'{x:.6f}' if isinstance(x,float) else str(x)


def render():
    inputfile=ROOT/'evidence.json'
    evidence=read(inputfile)
    pilot=read(ROOT/'pilot.json')
    report=read(ROOT/'RESULT.json')
    result=report['result']
    paths=read(ROOT/'tracking'/'official_receipts.json')
    forecasts=verify(report['predictions'])
    data=verify(evidence['plan'])
    assert paths['predictions']==report['predictions'][1]
    assert evidence['GT_open_attempts']==pilot['GT_open_attempts']==forecasts['GT_open_attempts']==0
    assert result['GT_open_attempts']==paths['exact_recompute_error']==0
    assert result['scope']==forecasts['totals']==dict(videos=148,queries=3506)
    assert len(evidence['units'])==148 and sum(r['forwards'] for r in evidence['costs'].values())==1634
    recoveries=report['mechanism']
    text_path=read(ROOT/'path_result.json')
    path_receipt=verify(text_path['source'])
    assert not path_receipt['GT_open_attempts'] and text_path['scale']==path_receipt['scope']
    addresses=Counter()
    for r in recoveries.values():
        addresses.update(r['addresses'])
    finals=result['metrics']['native']
    deltas=report['delta']
    macro=report['macro']
    workers=[verify(x) for x in evidence['workers']]
    workers += [verify(x,ROOT/'pilot_receipts'/Path(x[0]).name) for x in pilot['workers']]
    assert len(workers)==16
    assert not any(w['GT_open_attempts'] or w['teacher']['cache_hits'] for w in workers)
    assert len({w['teacher']['teacher_weight_sha256'] for w in workers})==1
    peak=max(w['peak'] for w in workers) / 2**30
    cost=Counter()
    for x in evidence['costs'].values():
        cost.update(x)
    assert cost['visual']==156864 and cost['candidate_scores']==165140

    lines=[
        '# 同价场景读出与候选图块干预',
        '',
        ('通过' if report['promote'] else '未通过')+'预登记的晋级门槛。'
        '本次实测覆盖 148 个方向–视频、3,506 条表达及原 K4 付费时钟的 1,634 个槽。'
        '原 K4 的 13,072 个付费候选–表达答复，对应本次 165,140 个候选干预分数。'
        '候选分数由同一问题的四次末层局部计算产生，监督标签或独立教师回复没有随之增加。'
        '全程保留原周边画面和四份中央凹图块，逐槽文件摘要相等。',
        '',
        '[预登记](face_crop_ablation_scope_20261204_PROTOCOL.md) · '
        '[原 K4 对照](face_multifocal_20261204_full.md) · '
        '[上轮注意力核验](face_packed_spatial_witness_20261204.md)',
        '',
        '## 正式协议与本次六方向结果',
        '',
    ]
    lines+=table(('方向','满预算单框','正式 BASE','BASE 减单框',*ARMS[1:]),[
        (d, f(ref), f(finals[d]['BASE']['HOTA']),f'{finals[d]["BASE"]["HOTA"]-ref:+.6f}',
         *(f(finals[d][a]['HOTA']) for a in ARMS[1:])) for d,ref in HISTORIC.items()
    ]+[('六向等权',f(TARGET_KD),f(macro['BASE']),f'{macro["BASE"]-TARGET_KD:+.6f}',
         *(f(macro[a]) for a in ARMS[1:]))])
    lines += table(('方向',*(a+' 减 BASE' for a in ARMS[1:])),
        [(d,*(f'{deltas[d][a]:+.6f}' for a in ARMS[1:])) for d in HISTORIC]
        +[('宏',*(f'{macro[a]-macro["BASE"]:+.6f}' for a in ARMS[1:]))])
    lines+= [
        'ATTENTION、RAW、CORRECTED、SHAM 均使用当前观察，锁定每帧每句的原正式人数。'
        'CORRECTED_HOLD 最长向后保留一秒，物理 ID 必须连续。CORRECTED_NATIVE 可以增减人数。'
        'BASE_AT_CORRECTED 用新人数、原正式名单与冻结源排序作反向数量匹配。',
        '',
        f'全量原生增量 {macro["CORRECTED_NATIVE"]-macro["BASE"]:+.6f}，'
        f'六方向中的正方向 {sum(d["CORRECTED_NATIVE"]>0 for d in deltas.values())}/6。'
        f'固定人数相对原始名单 {macro["CORRECTED"]-macro["BASE"]:+.6f}、'
        f'相对错人对照 {macro["CORRECTED"]-macro["SHAM"]:+.6f}。'
        '本轮不改变正式 F25，待当前版本在约束内通过晋级再复测完整五档、冷启动和统一消融。',
        '',
        '## 独立同帧诊断', '',
    ]
    lines+=table(('方向','覆盖口径','名单','混合名单','方法','真假候选对','候选 AUROC','原子集人数','命中'),[
        (d,k,group[k+'_coverage']['lists'],group[k+'_coverage']['mixed'],a,r['pairs'],
         f(r['correct_pairs']/r['pairs']) if r['pairs'] else '未定义',r['positions'],r['correct_topk'])
        for d,group in recoveries.items()
        for k in ('same_as_k4','all')
        for a in ('BASE','SOURCE','ATTENTION','RAW','CORRECTED','SHAM','K4')
        for r in [group.get(k+'_'+a)]
        if r is not None])
    lines+=table(('方向','原 K4 唯一地址','新方式唯一地址','新模式独有','其中有真匹配','其中原正式漏选'),[
        (d,*(recoveries[d]['addresses'][s] for s in
             ('old','new','new_only','new_only_matches','new_only_base_misses'))) for d in HISTORIC])
    lines += [
        f'新增独有地址 {addresses["new_only"]:,}，其中匹配固定候选 {addresses["new_only_matches"]:,}，'
        f'原正式漏选 {addresses["new_only_base_misses"]:,}。C2/C5 两向共同 K4 名单的'
        '中性校正末层 AUROC 为 .509／.482，逐候选 K4 为 .752／.733。覆盖增长没有补偿身份信号的损失。'
        '原生人数允许的小幅收益不能代表排序改善。', '',
        '地址按同一方向内的表达、帧和物理 ID 去重。独有地址中的原正式漏选只是被观测证据触及，'
        '最终实际恢复以官评和完整固定匹配计算为准。'
        '原 K4 同一候选同一主表达可能也被二次选作补充表达，诊断按物理候选对两次分数取均值。'
        f'全量有 {sum(v["same_as_k4_coverage"]["repeated_k4_answers"] for v in recoveries.values()):,} 条这种重复。',
        '',
        '## 图块直接通路与前半层文本通路', '',
    ]
    path_names=('K4','BASE','LATE','EARLY','EARLY_WRONG')
    path_stats=text_path['stats']
    lines += table(('方向','场景','混合名单','真假候选对',*path_names),[
        (d,z['K4']['slots'],z['K4']['mixed'],z['K4']['pairs'],
         *(f(z[name]['hits']/z[name]['pairs']) if z[name]['pairs'] else '未定义' for name in path_names))
        for d,z in sorted(path_stats.items())])
    summaries={name:Counter() for name in path_names}
    for z in path_stats.values():
        for name in path_names:
            summaries[name].update(z[name])
    lines += table(('方法','真假候选比较','正确数','排序 AUROC','固定原人数','命中'),[(m,z['pairs'],
           z['hits'],f(z['hits']/z['pairs']),z['choices'],z['top']) for m,z in summaries.items()])
    lines += [
        f'{text_path["scale"]} 个场景中的前半层文本干预正确 61/84，'
        '高于末层直接干预的 48/84，低于同图逐候选 K4 的 68/84。'
        '这 84 对共享少量帧与物理轨迹，仅作机制诊断。'
        '它提供了复用已编码画面、在早期文本分支中读取候选证据的依据，'
        '实际关联和成本需通过独立的同价全量实验。'
        f'诊断额外 {path_receipt["cost"]["forwards"]} 次前向，'
        f'{path_receipt["cost"]["visual"]:,} 视觉及 {path_receipt["cost"]["language"]:,} 文本 token，'
        f'墙钟 {path_receipt["wall"]:.3f} 秒。原全量预算未计入这项额外实验。'
        ' [通路预登记](face_crop_ablation_scope_20261204_PATH_PROTOCOL.md)',

            '', '## 完整官方指标与不确定性', '']
    lines+=table(('方向','读出',*FIELDS),[
        (d,a,*(f(finals[d][a][k]) for k in FIELDS)) for d in HISTORIC for a in ARMS])
    public_cis=[]
    for d, row in result['intervals'].items():
        for name,bounds in row['intervals'].items():
            public_cis.append((d,row['clusters'],name,f'[{bounds[0]:+.6f}, {bounds[1]:+.6f}]'))
    if public_cis:
        lines+=['Dance 与 SportsMOT 沿用原评测器的配对原录像聚类，不以逐帧观测作独立样本。KITTI 各四个视频只报点估计。',
                '',*table(('方向','原录像聚类数','对比','95% CI'),public_cis)]
    rrows=[]
    for d in ('C2','C5'):
        for a in ('BASE','CORRECTED','CORRECTED_HOLD','CORRECTED_NATIVE'):
            rrows.append((d,a,*(f(finals[d][a]['slices'][k]['HOTA'])
                      for k in ('pedestrian','car','side','motion','heading'))))
    lines+=table(('方向','方法','行人','车辆','方位','动静','朝向'),rrows)
    lines+=['## 实付预算与复现', '']
    lines+=table(('方向','实拍槽','视觉 token','语言 token','旧语言 token','实问表达','候选干预分数',
                  '准备累计秒','评分累计秒'), [
       (d,z['forwards'],z['visual'],z['language'],data['totals'][d]['old_language'],
        data['totals'][d]['questions'],z['candidate_scores'],f'{z["prepare_seconds"]:.3f}',f'{z["scoring_seconds"]:.3f}')
       for d,z in evidence['costs'].items()])
    lines += [
        f'主路视觉 {cost["visual"]:,}、语言 {cost["language"]:,} token。'
        f'历史 K4 为相同视觉及 976,401 语言 token，本次语言降低 {1-cost["language"]/976401:.2%}。'
        f'16 个片段的先导墙钟 {pilot["seconds"]:.3f} 秒，其余 {evidence["seconds"]:.3f} 秒，'
        f'峰值分配 {peak:.3f} GiB。分段 wall 包含加载、采集及封存，历史前向来自另一轮，不能作为同硬件冷启动验收。',
        '',
        f'冻结权重 SHA256 为 `{workers[0]["teacher"]["teacher_weight_sha256"]}`。'
        f'独立直接 mask 核验 {evidence["audit_count"]} 槽，'
        f'最大概率差 {evidence["prob_error"]:.9f}，价外 {cost["audit_forwards"]} 次前向。'
        '没有新增目标标签、模型或训练。生成目标 GT 打开和冻结教师缓存命中为 0，'
        '全部半程前缀及固定人数约束复现。独立官方聚合复算误差为 0.0。',
        '独立诊断首次把 K4 重复补问误当作不同候选。修正成按同一候选聚合后，复用全部 747 个完成的 TrackEval 任务，'
        '预测没有重新生成，冻结教师答复也没有重跑。',
        '',
        '末层单独阻断检验从图块到答复位置的直接贡献。已进入较早文本状态的图像证据仍在计算内。'
        '因此小影响也可能来自较早的文本中转或多图冗余。'
        ' [视觉信息的直接与中转通路](https://arxiv.org/abs/2607.03358) · '
        '[视觉注意力可信度的异质性](https://arxiv.org/abs/2609.00830)',
        '',
    ]
    (ROOT/'REPORT.md').write_text('\n'.join(lines))
    small=dict(metrics=finals,macro=macro,delta=deltas,mechanism=recoveries,intervals=result['intervals'],
               promote=report['promote'],path=text_path,costs=evidence['costs'],wall=dict(pilot=pilot['seconds'],rest=evidence['seconds']),
               presence=dict(scope=result['scope'],technical_audit=evidence['prob_error'],offline=paths['exact_recompute_error']),
               evidence=pin(inputfile),predictions=report['predictions'],official=pin(ROOT/'tracking'/'official_receipts.json'))
    (ROOT/'PUBLIC.json').write_text(json.dumps(small,ensure_ascii=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    render()
