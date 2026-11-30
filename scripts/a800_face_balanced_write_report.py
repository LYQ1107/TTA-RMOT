"""Render the paired DEV experiment without pooling videos by simple arithmetic mean."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.a800_face_balanced_gaze import OUT, PUBLIC, read, file_sha
from scripts.a800_face_balanced_summary import REFERENCES


def render(scope):
    full = scope=='full'
    summary=read(PUBLIC/f'face_balanced_{scope}_summary_20261201.json')
    total=summary['video_cost']
    results=summary['paired']
    costs=lambda p:[(k,r) for k,r in total.items() if k.startswith(p+'/')]
    lines=[f'# 相同表达覆盖下，主动挑人的独立贡献（{"全量" if full else "先导"}）','',
        f'{len(total)} 个方向–视频单元，{sum(u["cost"]["FOCUS"]["queries"] for u in total.values())} 个视频–表达序列，每种策略实际支付 {sum(u["cost"]["FOCUS"]["new_calls"] for u in total.values()):,} 次冻结 Qwen 视觉判断。每个单元的两臂获得相同帧、表达、排序半区和抽样分位。所有预测先封存，生成 GT 打开与教师缓存命中均为 0。','']
    lines+=['|方向|旧递归|均匀 SURVEY|主动 FOCUS|单框 KD|双视野 KD|双视野 pooled|主动减上轮|主动减最强|主动减均匀|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    table=[]
    for p,s in sorted(results.items()):
        h=s['all']['HOTA']
        old,uniform,active=(h[k] for k in ('PREVIOUS','SURVEY_MIXED','FOCUS_MIXED'))
        vals=[old,uniform,active,*(h[k] for k in REFERENCES),active-old,active-h[s['all']['strongest']],active-uniform]
        table.append(vals)
        lines.append('|'+p+'|'+''.join(f'{z:.3f}|' for z in vals))
    lines.append('|六方向等权|'+''.join(f'{z:.3f}|' for z in np.mean(table,axis=0)))
    lines+=['','对照保留 25% 同费用的 9,352 维、4,800 步普通软蒸馏与同视野 pooled。方向内的 HOTA 都按官方 19 个阈值的关联 TP 加权。此表沿用已开发验证集。','',
            '|方向|实际换人 / 调用|两臂各覆盖表达|上轮核查表达|FOCUS 教师前向 s|FOCUS 适配及发出 s|FOCUS 各视频墙钟之和 s|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for p in sorted(results):
        rows=[r for _,r in costs(p)]
        c=[r['cost']['FOCUS'] for r in rows]
        lines.append('|'+p+'|%d / %d|%d|%d|%.1f|%.1f|%.1f|'%(sum(r['changed_tracks'] for r in rows),sum(x['new_calls'] for x in c),sum(x['asked_queries'] for x in c),sum(r['previous_asked'] for r in rows),sum(x['forward_seconds'] for x in c),sum(x['adapt'] for x in c),sum(x['wall'] for x in c)))
    if full:
        lines+=['','|方向|新视频上主动减上轮|新视频上主动减均匀|全部视频主动减均匀 95% CI|','|---|---:|---:|---|']
        for p,r in sorted(results.items()):
            x=r['added']['compared']
            ci=r['all']['compared']['FOCUS_MIXED minus SURVEY_MIXED'].get('CI95')
            ci='点估计' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'
            lines.append(f"|{p}|{x['FOCUS_MIXED minus PREVIOUS']['delta']:+.3f}|{x['FOCUS_MIXED minus SURVEY_MIXED']['delta']:+.3f}|{ci}|")
    else:
        attr=read(PUBLIC/'face_balanced_attribution_20261201.json')
        cm=read(PUBLIC/'face_balanced_countmatch_20261201.json')['results']
        lines+=['','|方向|固定均匀人数时主动排序 Δ|固定主动人数时主动排序 Δ|主动与均匀 TP / FP 差量 @0.50|主动空句 FP|主动真实首问对数|GT Brier，直接→递归|','|---|---:|---:|---|---:|---:|---|']
        for p,s in sorted(results.items()):
            h=s['all']['HOTA']
            af,au=(attr['official_counts'][p+'/'+k]['MIXED'] for k in ('FOCUS','SURVEY'))
            fo=attr['prospective_first_pair'][p+'/FOCUS']
            lines.append(f"|{p}|{cm[p]['FOCUS_AT_SURVEY']-h['SURVEY_MIXED']:+.3f}|{h['FOCUS_MIXED']-cm[p]['SURVEY_AT_FOCUS']:+.3f}|{af['tp']-au['tp']:+d} / {af['fp']-au['fp']:+d}|{af['empty_fp']}|{fo['MIXED']['n']}|{fo['DIRECT']['GT_Brier']:.4f} → {fo['MIXED']['GT_Brier']:.4f}|")
        lines+=['','GT Brier 使用当前帧完整 MOT 候选与官方过滤后真值做 IoU≥0.5 一对一匹配。只有第一次遇见的句子–轨迹对且有完整半区抽样支持进入此项；抽查对象随策略改变。TP、FP 使用官方 TrackEval 在 IoU=0.50 下的匹配与关联处理；两者的单位不同。','',
            '|预设视频|旧 CPU 适配 s|新 CPU 适配 s|回放调用|','|---|---:|---:|---:|']
        for p in ('C1','C2','C3'):
            u=read(PUBLIC/f'face_balanced_timing_{p}_20261201.json')
            t=u['trials']
            lines.append(f"|{p}/{u['video']}|{np.mean([t[i]['adapt_and_emit_sec'] for i in (0,3)]):.3f}|{np.mean([t[i]['adapt_and_emit_sec'] for i in (1,2)]):.3f}|{t[0]['actual_calls']}|")
        lines+=['','以上 ABBA 是相同真实问答的单线程 CPU 回放，六个读出浮点分数完全相同，且逐表达复现原 GPU 预测 SHA。CPU 时间不含 Qwen 视觉推理、原图提取特征与 I/O。真实生成使用共享 A800，教师前向与墙钟另列。每方向仅 2 个先导视频，Sports 两段来自同一原视频。']
    lines+=['','[论文与可证伪的设计推论](face_balanced_gaze_literature_20261201.md) · [先导预注册](face_balanced_gaze_protocol_20261201.md) · [扩大验证定义](face_balanced_validation_20261201.md)',
        f'[逐视频结果及六个输出规则](face_balanced_gaze_{scope}_20261201.json) · [成本和配对差值](face_balanced_{scope}_summary_20261201.json)']
    if not full:
        lines+=['[双向数量匹配及三种 KD 对照](face_balanced_countmatch_20261201.json) · [前瞻概率和官方真/假阳性](face_balanced_attribution_20261201.json)']
    (PUBLIC/f'face_balanced_{scope}_report_20261201.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('scope',choices=['pilot','full'])
    render(a.parse_args().scope)

