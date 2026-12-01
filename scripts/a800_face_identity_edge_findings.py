"""Relate the three proposed mechanisms to their measured full-stream contributions."""
from pathlib import Path
import numpy as np
from scripts.a800_face_identity_edge import PAIRS,OUT,read,file_sha
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_stream25_report import hota,official
from scripts.a800_face_measurement_tables import table


def main():
    load=lambda name:read(PUBLIC/('face_'+name+'_20261201.json'))
    full=load('identity_edge_full')
    bound=load('identity_edge_full_bound')
    exchange=load('identity_edge_exchange')
    peer=load('query_auditor')
    natural=load('query_witness')
    z=full['means']
    totals=full['totals']
    stages=full['results']
    main=read(OUT/'full_before_eval.json')
    rows=[]
    recompute=[]
    fixed=[]
    for p,v in stages.items():
        h=v['official']
        outcome=h['LEARNED']['HOTA']
        old=h['PARENT']['HOTA']
        same=h['BASE']['HOTA']
        ctrl=max(h['25_'+k]['HOTA'] for k in ('SINGLE','FACE','POOLED'))
        ci=v['paired_intervals'].get('PARENT')
        difference=outcome-old
        rows.append([p,outcome,difference,'仅点估计' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]',
                     outcome-ctrl,outcome-h['100_SINGLE']['HOTA'],same-old,outcome-same,outcome-h['FIXED']['HOTA']])
        fixed.append(outcome-h['FIXED']['HOTA'])
        direct=float(hota(official([t for t in main['tasks'] if t['method']=='LEARNED' and t['pair']==p])))
        recompute.append(abs(direct-outcome))
    coverage=totals['repeat']/totals['complete']
    overlap=sum(x.get('overlap',0) for x in natural['counts'].values())
    auditors=[r for vals in peer['evidence'].values() for r in vals]
    agree=sum(r['teacher_gain']*r['GT_gain']>0 for r in auditors)
    informative=sum(r['teacher_gain']*r['GT_gain']!=0 for r in auditors)
    fresh=sum(c.get('hits',0) for c in peer['counts'].values())
    audit_rows=[]
    for p in PAIRS:
        es=peer['evidence'][p]
        teacher=np.mean([r['teacher_gain'] for r in es]) if es else 0.
        gt=np.mean([r['GT_gain'] for r in es]) if es else 0.
        audit_rows.append([p,len(es),teacher,gt])
    support=max(r[-1] for r in bound['rows'])
    rsi_avg=float(np.mean(fixed))
    doc=['# 同样的 14,038 问应该用来看谁、问哪句话',
         f"六方向、148 个方向–视频、3,506 查询的正式比较：原注视 {z[0]:.3f} HOTA，主动比较 {z[1]:.3f}，差 {z[2]:+.3f}。同样付费帧和调用数下，视觉 token 从 {totals['parent_tokens']:,} 降至 {totals['tokens']:,}，节约 {(1-totals['tokens']/totals['parent_tokens'])*100:.2f}%。改变观察位置有收益，六方向较满费单框与满费双视野仍分别为 {z[4]:+.3f}、{z[5]:+.3f}。第一档 +15～20 与三模块独立正贡献均未达到。",
         table(['方向','主动 HOTA','较原注视','配对 95% CI','较最强同费','较满费单框','只换问答流','同流成员读出','同流学权减固定'],rows),
         'C4 的 45 段来自 13 个原视频，按原视频聚类后仍为正。预定 13 个原视频各取第一段时，C4 为 +1.794，另外追加的 31 段为 +0.947。扩展前的 40 单元同时包含原六向先导，因此两组片段数并非 13+31=45。C1、C3、C6 的全量区间跨零；KITTI 同一批四视频上 C2、C5 均下降。这些视频都曾用于开发。[全量主表、双向 CountMatched 与成本](face_identity_edge_full_20261201.md) · [PCD 单独参照](face_pcd_reference_20261201.md)',
         '## 三个想法分别得到了什么证据',
         '1. **人类视觉启发。** 周边模型先给出名单，中央凹轮流实看最后入选的人及第一个落选的人，离开视野就清除该对证据。完整测量及付费时钟已验证。人类回访实验和有状态中央凹推理提供了为何值得再次观察的依据，本项目中的收益必须由跟踪数据单独证明。[回访视觉实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681066/) · [Min 等，ECCV 2026](https://arxiv.org/abs/2604.21079)',
         f"2. **经典算法。** 关系核选取边界不确定性最大的表达–身份对，同一对的软答或者调整两人顺序，或者允许两人都进、都出。预定 12 单元的两因素回放把新流实际 HOTA 变化拆开：同句只换人的平均边际为 {exchange['means'][5]:+.3f}，替换句子连同其实际观察身份为 {exchange['means'][6]:+.3f}；原流和新流均逐行复现。C3 的两侧等人数比较在三项同费对照上全部为正，C1/C5/C6 都没有三项同时成立。固定全量选题后，即使完美地解释已经观察到的两人，只更改这些成员时相对满费单框的上界在六方向最高也只有 {support:+.3f}。实际增益的重要来源是问答如何改变后续学生。[主动 top-k 排序](https://ieeexplore.ieee.org/document/7852326/) · [换句与换人](face_identity_edge_exchange_20261201.md) · [局部可达上界](face_identity_edge_full_bound_20261201.md)",
         f"3. **递归反馈。** 在下一次回答前锁定旧教师与当前学生的概率，按新图像上的平方损失学习融合。{totals['complete']:,} 对完整比较中只有 {totals['repeat']} 次真实复测（{100*coverage:.2f}%）；同一问答流下，学权较固定半权仅 {rsi_avg:+.4f} HOTA。冻结教师和学生的预测有时确实可借独立观察校正，现有数据仍不足以把整体增益归给 RSI。[Liao 等，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Liao_Can_Large_Vision-Language_Models_Correct_Semantic_Grounding_Errors_By_Themselves_CVPR_2025_paper.html) · [实测归因](face_identity_edge_attribution_20261201.md)",
         '## 下一轮把反馈用于决定问哪句话',
         f"在第一次换题之后，自然发生的共同后继问题只覆盖 {overlap}/148 个单元。于是另做了真实压力测试：在两策略首次买下不同问题之前，用当前画面锁定该批双方均未提问的另一人和表达；见证人一直可见时，在下次付费前固定两支学生的核预测，再用冻结教师给出一个共同观察。实际完成 {len(auditors)}/148 个，缓存命中 {fresh}，其中软答与真值所判的优劣方向有 {agree}/{informative} 个可辨样本一致。此处只检验一步预测；教师系统误差和每视频至多一个样本限制解释。",
         table(['方向','预先锁定并实问','对下一次教师的 Brier 改善','对下一次 GT 的 Brier 改善'],audit_rows),
         '下一个可证伪的设计从一次预算分配入手。周边先提出原选题和名单边界选题；在读答案之前锁定共同见证人。关系核根据一次购买对该见证人的预测改变量估计信息价值。两种选择以已知概率交替购买，由下一次真实观察的 Brier 改善和实际视觉 token 数更新后续选句权重；见证人离场则跳过更新。必须同时检验根本不更新权重的同费策略、额外审计名额挤掉的原问题，以及 GT 诊断中反馈是否同向。该在线分配器尚无全量精度结论。论文对有限标注预算下的主动抽样提供统计动机，这里的教师反馈仍是有噪声的代理。[主动统计推断，ICML 2024](https://proceedings.mlr.press/v235/zrnic24a.html) · [自然重合](face_query_witness_20261201.md) · [预先锁定见证人的真实结果](face_query_auditor_20261201.md)',
         '## 速度、评测和保全',
         f"新主方案在三个指定视频的共享卡适配与输出耗时为 3.26、4.32、2.90 秒，C2 超过 4 秒。复用过封存特征及部分教师批，不能据此宣称原图冷启动 2～5 倍。官方评测都在封存后进行，主方法六方向两种独立 TP 聚合最大 HOTA 差为 {max(recompute):.3g}，三位小数一致。预测生成 GT 打开尝试为零；真实教师历史逐问检查不越过当前帧。原始大文件和本轮收据保留在 data3，NAS 逐文件及归档 SHA 校验见索引。[NAS 与复现入口](face_identity_edge_archives_20261201.md)"]
    (PUBLIC/'face_identity_edge_findings_20261201.md').write_text('\n\n'.join(doc)+'\n')


if __name__=='__main__':
    main()
