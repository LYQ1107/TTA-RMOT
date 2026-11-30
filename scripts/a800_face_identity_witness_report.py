"""Report the preregistered pilots, full evidence timeline and KITTI geometry instrument."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np
from flex_uda.a100.evaluation_reuse import metrics
from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_identity_witness import ROOT,cohort,source
from scripts.a800_face_epipolar import ROOT as GEO
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stream25_report import hota,official

A=PUBLIC/'face_identity_witness_report_20261201.md'


def aggregates(tasks):
    detailed={}
    for t in tasks:
        p=Path(t['folder'])
        detail=p/'results/pedestrian_detailed.csv'
        assert file_sha(detail)==read(p/'official_completion.json')['detailed_sha256']
        with detail.open() as handle:
            for r in csv.DictReader(handle):
                if r['seq']=='COMBINED': continue
                assert r['seq'] not in detailed
                detailed[r['seq']]={key:np.array([float(r[f'{key}___{x}']) for x in range(5,100,5)]) for key in
                    ('HOTA_TP','HOTA_FP','HOTA_FN','AssA','AssRe','AssPr','LocA')}
    return float(metrics()[0].combine_sequences(detailed)['HOTA'].mean()*100)


def run():
    data={k:read(PUBLIC/f'face_identity_witness_{k}_20261201.json') for k in ('live','replay')}
    P=data['live']['results']
    R=data['replay']['results']
    pairs=sorted(P)
    costs={}
    checks={}
    candidates=cohort()
    for mode,d in data.items():
        for p in pairs:
            receipts=[read(Path(b['receipt'])) for b in d['videos'] if b['pair']==p]
            for method in ('BASE','LOCAL','BASE_LOCAL','FIXED','WITNESS_AT_BASE','BASE_AT_WITNESS','WITNESS'):
                tasks=sorted([t for s in receipts for t in s['tasks'] if t['method']==method],key=lambda t:t['video'])
                expected=d['results'][p][method]
                repeat=float(hota(np.stack([official([t]) for t in tasks]).sum(0)))
                vendor=aggregates(tasks)
                assert repeat==expected and abs(vendor-expected)<1e-10
                checks[mode+'/'+p+'/'+method]=dict(repeat_error=abs(repeat-expected),vendor_error=abs(vendor-expected),**full_metrics(tasks))
    for p in pairs:
        cost=Counter()
        for c in [x for x in candidates if x['pair']==p]:
            v=c['evaluated_video']
            folder=ROOT/'live'/p/v
            s=read(folder/'sealed.json')
            old=source(c)
            parse=lambda a:[json.loads(line) for line in (a/'answers.jsonl').read_text().splitlines()]
            a,b=parse(folder),parse(old)
            assert len(a)==len(b)==s['calls']==s['new_calls']
            assert [r['frame_id'] for r in a]==[r['frame_id'] for r in b]
            assert file_sha(folder/'answers.jsonl')==s['journal_sha'] and all(not r['cache_hit'] for r in a)
            nb=read(folder/'batches.json')
            assert [k for x in nb for k in x['keys']]==[r['key'] for r in a]
            cost.update(questions=len(a),batches=len(nb),switched=s['switched'],same_keys=len({r['key'] for r in a}&{r['key'] for r in b}),
                live_wall=s['wall_seconds'],teacher_forward=sum(x['batch_forward_sec'] for x in nb),fit_emit=s['stats']['adapt_and_emit_sec'],
                fresh_pairs=s['distinct_pairs'],supported_new=s['witnessed_before_new_answers'])
        costs[p]=dict(cost)
    geo=read(PUBLIC/'face_epipolar_20261201.json')
    hz=read(PUBLIC/'face_paid_coverage_horizon_20261201.json')
    audit=dict(costs=costs,official=checks,max_repeat=max(c['repeat_error'] for c in checks.values()),
               max_vendor=max(c['vendor_error'] for c in checks.values()),checks=len(checks))
    atomic_json(PUBLIC/'face_identity_witness_audit_20261201.json',audit)
    lines=['# 被注视身份、跨身份传播与首次视觉证据',
        '', '新方案在六方向、十二个固定先导单元上完成了固定问答回放和重新注视。按六方向等权，旧方法 38.760，固定问答只换读出 36.514，真实换问加新读出 36.122。同预算最强历史 KD 为 40.505。冻结教师每臂实际预算 2,990 次，回放复用旧答案，真实臂全部重新前向。沿用原强方案作为后续参照。',
        '', '## 先导官方 HOTA',
        '', '|方向|旧强方案|固定问答新读出|新问题旧读出|新问题新读出|单框 KD|双视野 KD|双视野 pooled KD|新方法减旧|新方法减最强 KD|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    rows=[]
    for p in pairs:
        b=P[p]
        vals=[b['PRIOR'],R[p]['WITNESS'],b['BASE'],b['WITNESS'],b['SINGLE'],b['FACE'],b['POOLED'],
              b['WITNESS']-b['PRIOR'],b['WITNESS']-max(b['SINGLE'],b['FACE'],b['POOLED'])]
        rows.append(vals)
        lines.append('|'+p+'|'+'|'.join(f'{x:.3f}' for x in vals)+'|')
    lines.append('|等权均值|'+'|'.join(f'{x:.3f}' for x in np.mean(rows,axis=0))+'|')
    lines+=['','各方向用两个完整视频、官方 19 个阈值、TP 加权。两个视频不能支撑可靠的方向级置信区间。三套 9,352 维、4,800 步 KD 是完整视频历史参照，逐视频匹配教师次数，两种协议可使用历史信息的时点有差别。小样本两臂均为已开发验证集。',
            '', '## 保留人数后换人是否有效','',
            '|方向|旧问答旧输出|旧问答 LOCAL|旧问答 BASE_LOCAL|固定信任|递归信任|新排序配旧人数|旧排序配新人数|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for p,b in R.items():
        lines.append('|'+p+'|'+'|'.join(f'{b[k]:.3f}' for k in ('BASE','LOCAL','BASE_LOCAL','FIXED','WITNESS','WITNESS_AT_BASE','BASE_AT_WITNESS'))+'|')
    lines+=['','KITTI C2 更换人数且保留原排序得 31.927，固定旧人数而更换排序得 25.362。C5 同样是 31.378 与 27.170。两个互不包含当前轨迹的回归组同意，仍会把错误修正推到排序边界。C3 真实新注视配旧读出提高 1.672；C1 同一对比下降 2.186。候选人级核验对不同表达的机会成本需要单独计量。',
        '', '## 全量 148 个单元中，何时出现首次有效证据',
        '', '分母是旧强方案漏选、且官方 MOT 库中实际有匹配的候选观测。按同帧所有候选进行 IoU≥0.5 一对一匹配。第一笔付费问答当帧即算已见；“正确 Yes”指 GT 匹配且教师软回答 ≥0.5。下列五档互斥，百分比因四舍五入有尾差。',
        '', '|方向|漏选观测|该句尚未问过|问过但没问中目标|问中目标却未得到 Yes|正确 Yes 在别的 ID|本 ID 已有正确 Yes|','|---|---:|---:|---:|---:|---:|---:|']
    for p,d in hz['sums'].items():
        ns=[d[k]['base_missed'] for k in hz['stages']]
        lines.append(f'|{p}|{sum(ns):,}|'+'|'.join(f'{100*n/sum(ns):.1f}%' for n in ns)+'|')
    lines+=['','C4 中有 75.1% 的漏选发生在该句第一次获得注视之前；本身份已经被正确肯定的只占 0.6%。C2、C5 中约 39% 的漏选发生在同一句已正确找到其他身份之后。诸方向的样本是视频–表达–候选三元观测，长轨迹贡献更多帧。不能由此断言每个漏选都可以通过多问一次修好。机器表同时记录同预算 pooled KD 在各档实际找回了多少行。',
        '', '## KITTI 四视频的几何反证',
        '', '框内纹理和留出背景的双向光流提供了独立于教师的静态场景检验。四个视频共计 10,822 条候选观测，其中 6,646 条具备足够像素对应，1,658 条超过预先固定的残差尺度。同一几何量供两个方向使用。只对明确停放车辆的 66 条表达试验这一单向删除。',
        '', '|方向|旧 HOTA|几何筛选 HOTA|差值|移除的未匹配行|移除的匹配行|','|---|---:|---:|---:|---:|---:|']
    for p,d in geo['results'].items():
        base,new=d['HOTA']['BASE'],d['HOTA']['VETO']
        lines.append(f"|{p}|{base:.4f}|{new:.4f}|{new-base:+.4f}|{d['counts']['removed_unmatched']:,}|{d['counts']['removed_matched']:,}|")
    lines+=['','两方向各只有一个被实际付费、教师答 Yes 且违反几何约束的样本，两个都未匹配 GT。该样本量不足以从几何反证推断教师整体可靠性。沿极线运动的目标也可能产生小残差。这个计算不进入本轮主方案。',
        '', '## 成本与复现','',
        '|方向|真实调用|本地提案换人|与旧策略相同输入键|新对中有双组同向证据|教师前向秒|适配及发出秒|两单元墙钟秒之和|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for p,d in costs.items():
        lines.append(f"|{p}|{d['questions']}|{d['switched']}|{d['same_keys']}|{d['supported_new']}/{d['fresh_pairs']}|{d['teacher_forward']:.2f}|{d['fit_emit']:.2f}|{d['live_wall']:.2f}|")
    lines+=['','新问题与原问题的时刻和逐视频总费用逐项相同。前几帧的提问变化也可能改变后续选中的表达。“本地提案换人”只统计本批最后一个名额发生的干预。使用共享 A800 与封存的因果特征；此表无法验收原图冷启动 2–5 倍加速。回放和真实臂各有 84 个封存的官方评测单元。按相同公式复算 84 个方向–读出–策略指标，最大差 0.0；与官方 combine_sequences 最大差 '+f"{audit['max_vendor']:.3g}。生成端记录的目标 GT 打开次数均为 0。",
        '', '## 下一轮的科学问题',
        '', '保留原强方案的人数和身份读出。第一笔注视优先给哪条尚未得到证据的表达，需要按两个可观测量来研究：当前画面里有多少相似候选会从该次核验中受益，及一次宽泛查询能否覆盖多个相近表达。人类周边视野形成可疑人群，中央凹对其中一人核验；经典的最大覆盖算法按边际覆盖给有限眼跳排队；递归层只用随后付费的新身份检验语义覆盖是否兑现，并据此收缩下一次传播半径。首先比较同时间、同预算下首次问到正目标的时刻与后续新增误检，两者均须与官方跟踪收益对照。已有全量结果表明，平均轮询也会把 Dance 的预算耗在空表达上。本轮 WITNESS 的信任权重只调节读出，选人依据两个组的预报分歧；三者共同决定下一次提问的检验见后续的真实主动覆盖实验。',
        '', '[预先写定的实验与原始论文](face_identity_witness_protocol_20261201.md) · [真实臂各视频及全部读出](face_identity_witness_live_20261201.json) · [旧问答回放](face_identity_witness_replay_20261201.json) · [全量漏检分层](face_paid_coverage_horizon_20261201.json) · [KITTI 几何数据](face_epipolar_20261201.json) · [官方精度与费用复核](face_identity_witness_audit_20261201.json)']
    A.write_text('\n'.join(lines)+'\n')
    print(A)


if __name__=='__main__':run()

