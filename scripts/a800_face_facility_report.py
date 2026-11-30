"""Combine actual discovery, tracking results and number of changed fixations."""
import json
from pathlib import Path
import numpy as np
from scripts.a800_face_conditional_transfer import PUBLIC,read
from scripts.a800_face_facility_sports import ROOT,ARMS
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_stream25_report import hota,official
from flex_tta.runtime.pf_receipts import atomic_json,file_sha


def main():
    src=PUBLIC/'face_facility_sports_20261201.json'
    data=read(src);report=data['results']
    master=ROOT/'all_sealed_before_GT.json'
    tasks=read(master)['tasks']
    repeats=[];vendors=[]
    lines=['# 在 SportsMOT 上，提早给新表达一次视觉核查是否划算',
        '', '在两个源模型、六个片段、五个不同原视频上实际重新运行三种策略。每批最后一个名额参与竞争，其余名额和最终身份/人数读出均沿用旧强方案。每个方向每臂 129 次真实冻结教师判断，三臂合计 774 次，生成 GT 打开和缓存命中均为 0。全部属于已开发验证集。',
        '', '|范围|方向|原注视|仅本句覆盖|跨句覆盖|递归跨句覆盖|递归减原|原策略发现表达|递归发现表达|递归收到正确 Yes 的表达|最强同预算 KD|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag,title in [('all','六片段'),('original_clips','原两个同源片段'),('other_parents','新增四个原视频')]:
        for p in ('C3','C4'):
            r=report[p+'/'+tag];s=r['HOTA'];paid=r['paid']
            values=[s[k] for k in ('PRIOR',*ARMS)]
            lines.append('|'+title+'|'+p+'|'+'|'.join(f'{x:.3f}' for x in values)+
                f"|{s['RECURSIVE']-s['PRIOR']:+.3f}|{paid['PRIOR']['query_ever_hit']}|{paid['RECURSIVE']['query_ever_hit']}|{paid['RECURSIVE']['query_true_yes']}|{max(s[m] for m in ('POOLED','SINGLE','FACE')):.3f}|")
            selected=[t for t in tasks if t['pair']==p and (tag=='all' or (tag=='original_clips')==data['videos'][p+'/'+t['video']]['legacy_pilot'])]
            for arm in ARMS:
                group=sorted([t for t in selected if t['method']==arm],key=lambda t:t['video'])
                repeat=float(hota(np.stack([official([t]) for t in group]).sum(0)))
                ref=s[arm]
                repeats.append(abs(repeat-ref));vendors.append(abs(aggregates(group)-ref))
                assert repeat==ref and vendors[-1]<1e-10
    lines+=['','发现一条表达指该视频中至少一次实际问到了 GT 匹配候选，“正确 Yes”另外要求软概率 ≥0.5。多个候选仍可满足同一表达。预算从开始真实消耗，一次问答会改变之后的提案。原两片段的提名机会与闭环发现的不同表达数分别报告。三种同预算 9,352 维历史蒸馏参照、逐片段官方充分统计和每一次首次问中的帧号均见机器表。', '',
        '|方向|原策略命中候选 / 预算|递归命中候选 / 预算|递归与固定覆盖同位置同输入|递归减固定覆盖 HOTA|递归减仅本句 HOTA|','|---|---:|---:|---:|---:|---:|']
    for p in ('C3','C4'):
        r=report[p+'/all'];paid=r['paid'];s=r['HOTA']
        n=paid['PRIOR']['questions'];same=r['recursive_facility_identical_keys']
        lines.append(f"|{p}|{paid['PRIOR']['candidate_hits']}/{n}|{paid['RECURSIVE']['candidate_hits']}/{n}|{same}/{n}|{s['RECURSIVE']-s['FACILITY']:+.3f}|{s['RECURSIVE']-s['NO_TRANSFER']:+.3f}|")
    lines+=['','在保留身份排序的前提下，此表把多给表达一次机会、把收益扩展到近义表达、用真实反馈改变下一次选题分别实测。C4 只有 5/129 个问题在递归和固定跨句覆盖之间改变，独立递归贡献尤其需要检查。原先导及扩展集包含重复父视频，六片段汇总不能支撑全域推广。',
        '', '全量 C4 可检索漏选在首问前的占比为 75.1%。按 45 个视频片段做 2,000 次聚类 bootstrap，95% 区间为 [68.1%, 81.3%]；按文件名还原为 13 个原视频后为 [64.4%, 85.1%]。其中 704,965 条首问前漏选，有 520,013 条被完整视频同预算 pooled KD 选中。其可用信息时点较晚，不能把这 520,013 条直接当成在线方法能收回的行数。',
        '', '全部 36 份正式预测先封存再进入官方 TrackEval。18 个逐范围、方向与方法的聚合均逐项复算；同一公式最大误差为 0.0，与官方 combine_sequences 差异最大为 '+f'{max(vendors):.3g}。', '',
        '[实验定义](face_facility_sports_protocol_20261201.md) · [全部机器结果](face_facility_sports_20261201.json) · [固定提问历史上的候选提名](face_expression_facility_shadow_20261201.json) · [全量视频聚类及 pooled 对照](face_coverage_uncertainty_20261201.json) · [三种设计来源、跨身份实验与费用](face_identity_witness_report_20261201.md)']
    result=PUBLIC/'face_facility_sports_report_20261201.md'
    result.write_text('\n'.join(lines)+'\n')
    atomic_json(PUBLIC/'face_facility_sports_reproduction_20261201.json',dict(sha=file_sha(src),seal_sha=file_sha(master),units=len(tasks),
        contrasts=len(repeats),max_repeat_error=max(repeats),max_official_error=max(vendors)))
    print(result)


if __name__=='__main__':main()

