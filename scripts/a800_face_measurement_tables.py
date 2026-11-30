"""Build the public tables from post-seal vendor results. No evaluation or model calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

PUBLIC=Path('docs/a100_six_direction_20261122')


def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'---|'*len(head)]+[
        '| '+' | '.join(f'{x:.3f}' if isinstance(x,float) else str(x) for x in row)+' |' for row in rows])


def scores(data,keys):
    out=[]
    for p,d in data.items():
        m=d['metrics']
        h=[m[key]['HOTA'] for key in keys]
        kd=max(m[key]['HOTA'] for key in ('SINGLE','FACE','POOLED'))
        out.append([p,*h,kd,h[-1]-kd])
    return out+[['六方向等权',*[mean(x) for x in zip(*(r[1:] for r in out))]]]


def ci(x):
    return '[%+.3f, %+.3f]'%tuple(x) if x else '点估计'


def scope_doc(data):
    full,pilot=data['full'],data['pilot']
    rows=scores(full,['ORIGINAL/BASE','ORIGINAL/FIXED','ORIGINAL/NEW_RANK_OLD_COUNT','ORIGINAL/OLD_RANK_NEW_COUNT','ORIGINAL/SCOPE'])
    pilot_rows=scores(pilot,['ORIGINAL/BASE','MARKED_FIXED/SCOPE','FOCUS_FIXED/SCOPE','FOCUS_LIVE/BASE','FOCUS_LIVE/SCOPE'])
    d=rows[-1]; pp=pilot_rows[-1]
    sections=['# 一次教师回答的适用范围：全量身份传播与真实焦点复核',
        f'逐个物理身份归还证据后，25% 配额下六方向等权 HOTA 从 {d[1]:.3f} 升至 {d[-3]:.3f}，比同实际调用量最强 KD 低 {-d[-1]:.3f}。KITTI 两个方向获益最大；全量各方向固定采用身份校正的 HOTA 均高于在线学习其权重。三个创新点的独立正贡献尚未同时成立。',
        '## 完整 148 单元与 3,506 个查询序列',
        table(['方向','原方案','固定身份权重','只换排序','只换人数','在线学习身份权重','最强 KD','在线减最强'],rows),
        '原方案的眼跳规则在线生成全部 14,038 个问题，每次先验证问题、轨迹、帧与封存记录完全相同，再读取该回答。148 个单元的五种读出共 740 份掩码全部相同。复用回答新增教师调用为 0，方法实际预算为 14,038。单框 KD、双视野 KD、双视野 pooled KD 均按单元匹配调用数；普通 KD 用 9,352 维和 4,800 步。',
        table(['方向','校正增量及视频聚类 95% CI','DetA','AssA','IDF1','IDSW','有局部证据的预报','每预报对 GT 的 Brier 改善'],[
            [p,f"{v['metrics']['ORIGINAL/SCOPE']['HOTA']-v['metrics']['ORIGINAL/BASE']['HOTA']:+.3f} "+ci(v['CIs'].get('ORIGINAL/SCOPE minus ORIGINAL/BASE')),*[v['metrics']['ORIGINAL/SCOPE'][k] for k in ['DetA','AssA','IDF1','IDSW']],v['costs']['ORIGINAL']['supported'],v['costs']['ORIGINAL']['loss_gain_gt']/max(1,v['costs']['ORIGINAL']['supported'])] for p,v in full.items()]),
        '## 预定 20 单元：换教师的视野与重新选题',
        table(['方向','原方案','标出三人，固定问题','突出一人，固定问题','单人闭环，旧读出','单人闭环，身份读出','最强 KD','闭环减最强'],pilot_rows),
        f'每个视觉臂实际使用 3,204 次冻结教师回答，三个臂共 9,612 次新前向问答，缓存命中与生成阶段 GT 打开均为零。单人提示独立选择问题的 HOTA 为 {pp[-3]:.3f}，原视觉和原读出为 {pp[1]:.3f}。新提示与历史 KD 的输入画面不同，这个对比只匹配费用。',
        table(['方向','同问题改正/改错','教师 Brier 改善/次','更换末问次数','闭环减原方案 95% CI'],[
            [p,f"{z['fixed']}/{z['damaged']}",z['Brier_gain']/z['n'],v['costs']['FOCUS_LIVE']['swaps'],ci(v['CIs'].get('FOCUS_LIVE/SCOPE minus ORIGINAL/BASE'))]
            for p,v in pilot.items() for z in [v['paired_visual']['MARKED_FIXED to FOCUS_FIXED']]]),
        '## 哪些候选发生变化',
        table(['全量对象','新增 GT 匹配','新增无匹配','删去 GT 匹配','删去无匹配'],[
            [k,*[sum(v['audit']['ORIGINAL'][k][j] for v in full.values()) for j in ['added_match','added_other','dropped_match','dropped_other']]]
            for k in ['same_pair','other_query_on_id','uninspected_id']]),
        '后三列按预先固定的一对一 IoU≥0.5 候选标签统计。期望人数的变化可使未被问过的 ID 进出输出；这些行不能归因为对那个 ID 作了新的视觉核查。焦点复核的教师 Brier、后续选题与最终 HOTA 分开统计。',
        '## 设计依据与限制',
        '干扰物感知记忆研究通过目标与备选物的分歧决定何时更新。本次在固定框与 ID 上检验该思路：中央凹核查指定身份，经典充分统计量扣除它在人群中的贡献，再由下一次真实回答校准身份修正、决定下一轮注视。Sports 的付费回答可以更准，但单人聚焦仍可能降低官方 HOTA；局部问答改善不能代替输出评测。[Videnović 等，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Videnovic_A_Distractor-Aware_Memory_for_Visual_Object_Tracking_with_SAM2_CVPR_2025_paper.html)',
        '所有结果均为已开发的官方验证集。官方 HOTA 按检测与关联充分统计合并。Dance 按视频、Sports 按原始视频聚类，2,000 次、seed 0；KITTI 四个视频只报点估计。新组件尚缺独立的三域同机冷启动 2–5 倍速度验证。[完整逐方向数据、成本与区间](face_identity_scope_20261201.json)']
    return sections


def color_doc(data,raw):
    full,pilot=data['full'],data['pilot']
    rows=scores(full,['replay/BASE','replay/FIXED','replay/SHAM','replay/NEW_RANK_OLD_COUNT','replay/OLD_RANK_NEW_COUNT','replay/COLOR'])
    pr=scores(pilot,['replay/BASE','replay/COLOR','live/BASE','live/SHAM','live/COLOR'])
    d=rows[-1]; pp=pr[-1]
    sections=['# 来自真实候选像素的颜色证据：同帧错配对照与闭环注视',
        f'六方向全量同问题比较中，原 HOTA 为 {d[1]:.3f}，从真实候选读取颜色为 {d[-3]:.3f}，同帧错配候选颜色为 {d[3]:.3f}。对最强同调用量 KD 的平均差为 {d[-1]:+.3f}。20 个单元重新实际选题后的 HOTA 为 {pp[-3]:.3f}，该子集的原方案为 {pp[1]:.3f}。',
        '## 全量 148 个方向–视频，预算 25%',
        table(['方向','旧读出','权重固定 0.5','错配身份','只换排序','只换人数','真实颜色+在线校准','最强 KD','真实减最强'],rows),
        table(['方向','真实减错配，95% CI','真实减旧，95% CI','DetA','AssA','IDF1','IDSW'],[
            [p,*[f"{v['metrics']['replay/COLOR']['HOTA']-v['metrics']['replay/'+k]['HOTA']:+.3f} "+ci(v['CIs'].get('replay/COLOR minus replay/'+k)) for k in ['SHAM','BASE']],*[v['metrics']['replay/COLOR'][k] for k in ['DetA','AssA','IDF1','IDSW']]] for p,v in full.items()]),
        '## 如何区分动作、测量与反馈的作用',
        table(['方向','原动作与读出','原动作+颜色','新动作+旧读出','新动作+错配','新动作+真实','最强 KD','新方法减最强'],pr),
        table(['方向','真实闭环的付费回答','替换末问','有颜色的首次预报','真实/错配对教师 Brier 改善','真实/错配对 GT Brier 改善'],[
            [p,v['cost']['live']['fresh'],v['cost']['live']['swaps'],e.get('checked',0),*[' / '.join(f"{e.get(k+'_'+target,0)/max(1,e.get('checked',0)):+.4f}" for k in ['REAL','SHAM']) for target in ['teacher','GT']]]
            for p,v in pilot.items() for e in [v['evidence']['live']]]),
        'Brier 改善用已支付且有独立像素测量的首次（句子，身份）预报，按“旧损失减新损失”计算。GT 标签仅在封存后计算。真实及错配各自用同样的老师和在线 Brier 规则学习。',
        '## 分表达检查新增与删去的候选',
        table(['全量表达类型','序列数','原已匹配','新恢复','丢失','新增无匹配','删去无匹配'],[
            [group,*[sum(v['outcomes']['replay'][group][k] for v in full.values()) for k in ['queries','base_tp','recovered','lost','extra_fp','removed_fp']]]
            for group in ['no_cue','partial','one_region','two_regions','brightness']]),
        '## 三个创新来源及成本',
        '人类视觉实验发现，环境中的相对颜色能影响最初的眼动选择。这里以候选上装、下装及周围像素环的 CIELAB 直方图计算局部颜色优势；用冻结教师下一次付费观测的预测误差，闭式修正该类线索的权重；真实颜色与旧预报的分歧再与 Schur 方差共同决定下次注视。递归表现可由权重固定、错配身份及不改选题三组结果分别检验。[Becker 等，Cognition 2025](https://doi.org/10.1016/j.cognition.2025.106132) · [Swain 与 Ballard](https://www.cs.utexas.edu/~dana/Swain1.pdf)',
        table(['目标域','读取图像帧次','检测框采样次数','CPU 解码和测量总秒数'],[[k,v['exposures'],v['track_samples'],v['wall']] for k,v in raw.items()]),
        '六方向共用 74 段物理视频的像素缓存，各帧仅访问当前或更早的观测。同问题全量复用原有 14,038 次回答。新动作先导独立付费 3,204 次，缓存命中与生成 GT 打开均为零。表中 CPU 秒数逐视频累加。三种强基线匹配付费提问数，新方法的冷启动墙钟需单独计量。对照保留其官方整视频上下文。全部属于开发集，区间沿用视频聚类 2,000 次、seed 0，KITTI 四视频只报点估计。[完整指标、成本、分组与区间](face_chromatic_20261201.json)']
    return sections


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',choices=['identity_scope','chromatic'])
    kind=ap.parse_args().kind
    record=json.loads((PUBLIC/f'face_{kind}_20261201.json').read_text())
    blocks=scope_doc(record['results']) if kind=='identity_scope' else color_doc(record['results'],record['raw_cost'])
    (PUBLIC/f'face_{kind}_report_20261201.md').write_text('\n\n'.join(blocks)+'\n')

