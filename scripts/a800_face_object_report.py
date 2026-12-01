"""Report all physical-object/real-query probes and the first-visit causal check."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.a800_face_measurement_tables import table,ci
from scripts.a800_face_object_query import PUBLIC,read


def main():
    def load(name):return read(PUBLIC/f'face_{name}_20261201.json')
    dense=load('object_query');signed=load('object_interaction');stream=load('object_stream')
    error=load('object_frame_audit');visual=load('grounded_reply');rank=load('grounded_rank')['results']['ALL']
    directions=[f'C{i}' for i in range(1,7)]
    ar=dense['results'];br=signed['results'];sr=stream['results'];vr=visual['results']
    def a(p,m):return ar[p+'/ADAPT/'+m]
    def b(p,m,s='all'):return br[p+'/'+m+'/'+s]
    def s(p,m):return sr[p+'/'+m+'/fresh_cross']
    def v(p,m):return vr[p+'/'+m]
    calls=sum(d['calls'] for d in stream['cost'].values())
    n=sum(s(p,'SIGNED')['n'] for p in directions)
    questions=sum(dense['audit'][p+'/ADAPT']['calls'] for p in directions)
    changed=sum(dense['changes'][p]['changed_questions'] for p in directions)
    assert n==9724 and all(abs(a(p,'QUERY')['f1']-b(p,'QUERY')['f1'])<1e-12 for p in directions)
    out=['# 同一身份上的一次核查，能否成为其他表达的证据',
        f'148 个方向–视频、{calls:,} 次原始真实付款，其中 {n:,} 次在已观察身份上首次换句。相对只校正句子，带符号的同人证据在 6/6 方向更接近下一次教师回答，在 2/6 方向更接近真实 GT（C3、C6）。递归混合在 3/6 方向改善 GT Brier。教师可预测性与视觉真实性之间的差距，限制了把教师预测奖励直接用于递归适应。',
        '前一轮完整 148 单元原 VISUAL 为 39.723 HOTA，其同人互斥读出为 39.740。同预算三种普通蒸馏中逐向取强后的均值为 38.581，满预算对应均值 44.925。较新的三个核心物理视频先导为 45.421，等费同输入强对照 44.138，只有 3/6 方向胜出。本报告新增的是证据机制、分配范围与视觉干预测量。六方向单域和整体 +15～+20 的目标仍开放。[上轮完整指标](face_pair_findings_20261201.md)',
        '![真实教师与 GT 的前瞻误差变化](face_object_grounding_20261201.png)',
        '## 三个创新来源与同一条可检验的反馈链',
        '1. **人类视觉与注视。** 人在动态场景中会如何以物体为单位组织注意与工作记忆，是近期行为实验直接检验的问题。我们把眼前物理身份固定，交换真实句子，并在同一句下切换到真实的竞争者。每一问都按实际次数计费。单位发生换位以后还剩多少信息，可以在同一帧配对比较。[对象索引实验，2026](https://pubmed.ncbi.nlm.nih.gov/40892964/)',
        '2. **经典算法与推断。** 句子和身份形成二部图。岭回归把一句话普遍打分偏高与某个身份的特殊证据拆开，贪心 D 最优设计分配观察。再用句子在当前人的名单上的秩相关构造相互作用核，使回答对另一句的影响可以为正、负或零。错置句子或物理 ID 保持预算，分别检验两种对应关系。[成对核岭回归](https://pubmed.ncbi.nlm.nih.gov/29894652/) · [序贯 D 最优设计](https://epubs.siam.org/doi/10.1137/0910022)',
        '3. **递归改进与双模型反馈。** 学生先锁定对尚未揭示的问答的两份预测，冻结教师随后回答，累计适当评分改变下一次两种估计的权重和注视分配。独立 GT 检验追随奖励的方向是否正确。另一组受控实验改变眼前物体所含的结构信息，实测回答对图像的依赖程度。外部核验、视觉证据敏感性研究提供了这两个问题的动机。[Tool Verification，2026](https://arxiv.org/abs/2603.02203) · [VES-RFT，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Hou_VES-RFT_Rewarding_Visual_Evidence_Sensitivity_to_Mitigate_Hallucinations_in_Large_CVPR_2026_paper.html)',
        '## 稠密探针，固定同等付费问题',
        f'198 个物理帧、24 个物理视频，各方向合计 {questions:,} 个逻辑付费问题/策略。问题来自已封存的原单框判断。下表为列表 F1×100。三个设计、五种读出和视频聚类区间见机器表。核对修复后，两份独立程序对每一个共同基线概率完全对齐（容差 1e−12）。',
        table(['方向','付费原答+其余原生','仅句子','共同物体效应','物体 ID 错置','带符号作用','句子错配','带符号+反馈','真实核改对/改错'],[
            [p,*[100*a(p,m)['f1'] for m in ['DIRECT','QUERY','BOTH','ROTATE']],*[100*b(p,m)['f1'] for m in ['SIGNED','SHUFFLE','RSI']],
             f"{b(p,'SIGNED')['fixed']}/{b(p,'SIGNED')['harmed']}"] for p in directions]),
        f'加入统一物体效应后，未问候选 GT Brier 只在 C6 改善。用历史盲审调整设计权重，与固定双向设计相比只改变 {changed} 个问题；该设计的对称性使新权重很少改变实际注视。稠密探针 C4 的仅句校正明显改善 F1，有符号核对 C4 有目标帧的 F1 变化为 {100*b("C4","SIGNED","present")["delta_f1"]:+.2f} 点、空目标帧为 {100*b("C4","SIGNED","empty")["delta_f1"]:+.2f} 点（空组 {b("C4","SIGNED","empty")["lists"]} 个列表）。[三种设计全表](face_object_query_20261201.json) · [相互作用和分组](face_object_interaction_20261201.json)',
        '## 真实付款密度下的跨句首次复核',
        '覆盖分母为该方向所有候选–表达行。同帧触达统计物理人本帧被问过、该句本帧未问的行；历史触达要求该 ID 以前被问过其他句、此句从未直接问过。两者均为潜在覆盖。下表误差差值为新读出减仅句子，负为改善。改对/改错按 0.5 判定，评分按原软概率。',
        table(['方向','实际付款','同帧可达%','历史可达%','首次复核','对教师 ΔBrier','对 GT ΔBrier [区间]','改对/改错','递归对 GT ΔBrier'],[
            [p,c['calls'],100*c['concurrent_other_query']/c['cells'],100*c['earlier_cross_reach']/c['cells'],ss['n'],ss['delta_teacher'],
             f"{ss['delta_gt']:+.4f} {ci(ss.get('ci_gt'))}",f"{ss['fixed']}/{ss['harmed']}",s(p,'RSI')['delta_gt']]
            for p in directions for c in [stream['cost'][p]] for ss in [s(p,'SIGNED')]]),
        '平方损失差可精确拆开。若新旧预报之差为 d，则 GT 的损失变化减教师的损失变化等于 2d(教师软答案−GT)。逐组恒等式已数值核对。“奖励错向”统计更接近教师却更偏离真实标签的首次复核次数；方向内样本由原选题策略决定。',
        table(['方向','GT 与教师得分差的差','奖励错向/首次复核','其中教师硬答错的事件','仅句 GT Brier','真实核 GT Brier','错置核 GT Brier'],[
            [p,d['mismatch'],f"{d['rewarded_harm']}/{d['n']}",stream['posthoc_decomposition'].get(p+'/SIGNED/teacher_wrong',{}).get('n',0),
             s(p,'QUERY')['gt'],s(p,'SIGNED')['gt'],s(p,'SHUFFLE')['gt']] for p in directions for d in [stream['posthoc_decomposition'][p+'/SIGNED/all']]]),
        '[全部分层、逐视频聚类区间与来源](face_object_stream_20261201.json)',
        '## 贵在眼前这个物体的证据有多少',
        f"在 {visual['units']} 个方向–视频选中因果首次换句事件，对同帧两人、同一身份的两条真实句子，各比较实图与按该框均值铺满的图。共 {visual['cost']['logical_questions']:,} 次真实冻结 2B 判断，每问 100 个视觉 token，{visual['cost']['forward_seconds']:.1f} 前向秒，峰值 {visual['cost']['peak_bytes']/2**30:.2f} GiB。均值图仍含中心坐标与平均色。固定对比使用 sigmoid(实图 logit 差减均值图 logit 差)。",
        table(['方向','实例/GT正','原图准确率','均值图准确率','固定对比准确率','对比改对/改错','一正一负对数','原图/对比选人','原信心/视觉敏感度识别教师正确 AUROC'],[
            [p,f"{x['n']}/{x['gt_positive']}",x['acc'],v(p,'MEAN')['acc'],z['acc'],f"{z['fixed']}/{z['harmed']}",x['pairs'],
            ' / '.join('—' if y is None else f'{y:.3f}' for y in [x['rank'],z['rank']]),
            ' / '.join('—' if y is None else f'{y:.3f}' for y in visual['correctness_auc'][p])]
            for p in directions for x,z in [(v(p,'RAW'),v(p,'DIFFERENCE'))]]),
        '原图 501/580 正确（86.38%），均值图 283/580（48.79%），固定对比 316/580（54.48%）。视觉敏感度识别“教师答对”的 AUROC 在六方向都低于教师原始置信度。C4 确有一正一负时选人从 .80 提高到 .90，不能据此把对比分数当成所有候选的绝对存在概率。实验支持保留原始判断，原图和受控干预在不同决策上的作用要分别检验。',
        '跨方向共用视频；同一单元也复用两个人和两句话。这里的候选实例相关，表中为描述性点估计。KITTI 每方向只有四个视频。恒色负控改变了图像分布，分数的改变本身不足以证明模型使用了正确的服饰、角色或运动线索。[视觉干预与成本](face_grounded_reply_20261201.json)',
        f"固定原图输出数量后，{rank['lists']} 组里 {rank['single']} 组正好选 1 人，换序实际改变 {rank['changed']} 组；改对 {rank['fixed']} 个候选、改错 {rank['harmed']} 个，两个候选内的平均 F1 为 {rank['native_f1']:.5f} → {rank['corrected_f1']:.5f}。这一事后对照中，条件选人准确率的变化没有带来总体名单收益。[逐方向等数量回放](face_grounded_rank_20261201.json)",
        '## 修复与影响范围',
        '第一次探针写回对非连续数组 reshape 时写进了副本。逐单元核对付费位置后，修为显式二维索引，加了非连续输入回归测试，重跑生成和封存。未问位置统计不受影响，列表 F1 以修复后目录为准，早期记录保留。',
        'KITTI 的全部 10,822 个物理观测在官方 MOT 行中的帧号比图像索引大 1。复查发现前一轮拥挤和图割的离线标签查询曾直接使用图像索引。改用原始 MOT 行以后，当前流 C2/C5 分别有 371/303 个付费行标签改变。Dance、SportsMOT 两种编号一致。稠密探针已使用官方帧号，历史官方 TrackEval 使用封存的 MOT 行。以下重新计算上一轮受影响的两个诊断。[逐项更正](face_object_frame_audit_20261201.json)',
        table(['诊断','旧','更正后'],[[p+' 高交叠减零交叠 FPR',error['crowding'][p+'/legacy']['fpr_high_minus_zero'],error['crowding'][p+'/official']['fpr_high_minus_zero']] for p in ('C2','C5')]+
             [[m+' 图割试验总体正确率',error['ownership']['legacy/'+m]['accuracy'],error['ownership']['official/'+m]['accuracy']] for m in ('RAW','CUT','CONTROL')]),
        '所有运行均在开发过的官方验证集。大文件路径、哈希与生成阶段 GT 打开次数见各机器表和 NAS 回读收据。[探针注册](face_object_query_design_20261201.md) · [有符号核](face_object_interaction_protocol_20261201.md) · [真实付款协议](face_object_stream_protocol_20261201.md) · [图像干预协议](face_grounded_reply_protocol_20261201.md)']
    (PUBLIC/'face_object_grounding_report_20261201.md').write_text('\n\n'.join(out)+'\n')
    fig,ax=plt.subplots(figsize=(7.2,3.4),layout='constrained')
    y=np.arange(6)
    for dy,k,color,label in [(-.18,'delta_teacher','#4977a2','Next frozen teacher response'),(.18,'delta_gt','#bf702f','Official GT match')]:
        ax.barh(y+dy,[s(p,'SIGNED')[k] for p in directions],height=.32,color=color,label=label)
    ax.axvline(0,color='#333',lw=.8);ax.set_yticks(y,directions);ax.invert_yaxis()
    ax.set_xlabel('Signed cross-query update minus query-only Brier (lower is better)')
    ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=8)
    fig.savefig(PUBLIC/'face_object_grounding_20261201.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()

