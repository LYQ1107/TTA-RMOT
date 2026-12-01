"""Render the official comparison and visual-exchange findings with their separate denominators."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.a800_face_conditional_transfer import PUBLIC,read
from scripts.a800_face_measurement_tables import table


def main():
    actual=read(PUBLIC/'face_delayed_aligned_20261201.json')['results']
    oracle=read(PUBLIC/'face_delayed_full_oracle_20261201.json')['results']
    ex=read(PUBLIC/'face_foveal_exchange_20261201.json')
    counts=read(PUBLIC/'face_paid_pair_count_20261201.json')['results']
    count_average={k:float(np.mean([v['metrics'][k]['HOTA'] for v in counts.values()])) for k in ('VISUAL','PAID_LOCAL','SCENE_FIXED','SCENE_VERIFIED')}
    pairs=list(actual);x=np.arange(len(pairs))
    fig,ax=plt.subplots(1,2,figsize=(10,3.4),layout='constrained',width_ratios=(1.15,1))
    xx=[];oo=[];directions=[];mix=[]
    for i,p in enumerate(pairs):
        a=actual[p];h=a['metrics']['PEER_LEARNED']['HOTA'];q=a['contrasts']['PEER_LEARNED minus VISUAL']
        change=q['delta'];interval=q['CI']
        ax[0].scatter(change,i,c='#206d79',zorder=2,s=33)
        if interval is not None:ax[0].plot(interval,[i,i],color='#206d79',linewidth=1.7)
        ax[0].text(1.78,i,f'{change:+.2f}',va='center',fontsize=9)
        o=oracle[p]['arms']['B0'];b=o['metrics']['VISUAL']['HOTA']
        xx.append(o['GT_corrections']['ID']['metrics']['HOTA']-b);oo.append(o['GT_corrections']['QUERY']['metrics']['HOTA']-b)
        controls=a['controls'];m=max(z for n,z in controls.items() if n.startswith('25/'));f=max(z for n,z in controls.items() if n.startswith('100/'))
        directions.append([p,b,h,change,h-controls['25/SINGLE'],h-m,h-f])
        r=ex['summary'][p+'/ALL/mixed'];mix.append([p,r['n'],r.get('mean_F','—'),r.get('mean_C','—'),r.get('ties_F','—'),r.get('ties_C','—')])
    ax[0].axvline(0,color='#999',lw=.8,ls='--');ax[0].set_xlim(-1.3,2.4);ax[0].set_yticks(x,pairs);ax[0].invert_yaxis()
    ax[0].set(xlabel='HOTA change vs original list',title='Causal cross-person update')
    ax[1].barh(x-.16,xx,height=.30,label='Same person',color='#206d79');ax[1].barh(x+.16,oo,height=.30,label='All people, same query',color='#d69c52')
    ax[1].set_yticks(x,pairs);ax[1].invert_yaxis();ax[1].set(xlabel='HOTA change under GT correction',title='Offline diagnostic, two-second support')
    ax[1].legend(frameon=False,fontsize=8)
    for a in ax:a.spines[['top','right']].set_visible(False)
    fig.savefig(PUBLIC/'face_delayed_findings_20261201.png',dpi=180);plt.close(fig)
    directions.append(['六方向等权',*np.mean([r[1:] for r in directions],0).tolist()])
    a=actual['C6']['contrasts']['PEER_LEARNED minus VISUAL']
    doc=['# 冻结 2B 的一次注视能帮助多少后续判断',
        '全量 148 个方向–视频、3,506 个查询序列、25% 预算下，跨人递归读出取得 39.811 HOTA。它比同一注视策略原读出提高 0.088，比逐方向最强同费 KD 高 1.230，比逐方向最强满费 KD 低 5.114。相同的 14,038 个真实问答在新读出中按原时钟重放。此前在同一批已开发验证集上，原注视配名单反馈已有 39.862。第一档的整体 +15～+20、六向严格领先和三组件独立贡献仍待验证。[旧名单反馈](face_membership_summary_20261201.md)',
        table(['方向','原读出','跨人递归','相对原读出','相对同费单框 KD','相对同费最强','相对满费最强'],directions),
        '![跟踪增量和可触达的理想成员纠错](face_delayed_findings_20261201.png)',
        '左图是可部署读出的固定动作回放，区间按原视频聚类、2,000 次、seed 0。C2/C5 使用四个 KITTI 视频，仅给点估计。右图在封存后读取 GT，修正两秒内可触达位置的所有成员判断；两幅图的纵向对象相同，横轴代表不同实验。',
        '## 观察、推断与递归各发生了什么',
        '1. **观察。** 周边画面用于观察候选和运动，中央凹用于认定具体身份。比较 428 个同句双人锚点、3,204 次冻结教师实问后，按轨迹已连续出现的时长和学生不确定性替换目标，C3 一秒 GT Brier 收益下降 0.106。真实换人再跑十二个单元，六向平均原读出只从 41.399 到 41.472。[真实后续画面](face_delayed_panel_20261201.md) · [等预算真实换人](face_delayed_pilot_20261201.md)',
        '2. **推断。** 依据序贯决策中“观测对最终决定的价值”，分别核对局部概率和实际改变的名单。若只在同句同人两秒内改变成员，即便逐行用 GT 精确纠错，六向 HOTA 平均只提高 0.314。将同句下所有人包括在内，同样的诊断提高 2.931。此观察促成了对未问身份单独做预测的实验。[局部可达范围及全部 GT 剩余误差](face_delayed_full_oracle_20261201.md) · [Frazier 等的知识梯度论文](https://optimallearning.princeton.edu/Papers/FrazierPowellDayanik_KnowledgeGradientSICON.pdf)',
        '3. **递归。** FlexHook 先预测另一名候选的后续情况，冻结 Qwen 后来真实付费的回答用于更新传递系数。原人对另一人的一秒预测在 C1/C3/C4/C6 上改善 GT Brier。全视频对未直接询问者的推广包含 11,222 次真实后续问答校验，修改 530,038 行。C2 恢复 21,582 行正确候选，同时引入 167,117 行误选。C6 的 HOTA 增益为 +0.892，视频区间 [+0.110,+1.748]；C4 的 +0.468 区间含零。概率预测有用的场景与大范围改名单的代价必须分开衡量。[独立跨人预报](face_delayed_peer_20261201.md) · [逐行 GT 归因](face_delayed_edits_20261201.md)',
        '旧递归权重为零时会退回原始 margin 决定。单独测这个回退，六方向损失 1.032 HOTA。改为零权重逐行保留已校正名单后，同人递归仅提高 0.005。整个差异不能归因于递归学习失效。[全量控制及区间](face_delayed_aligned_20261201.md)',
        '## 教师的肯定究竟来自哪里',
        '对同帧同句的两个人只交换高清特写，保留各自的周边红框、因果运动提示和位置文字，用同批原图对照拆分语境与外观。下表只在两人中恰有一个真实匹配时计算，正值支持正确身份。样本来自固定的 428 个双人锚点，正式方法并不获得这些交换画面。',
        table(['方向','恰一人匹配的对数','外观有向效应','语境有向效应','外观同分','语境同分'],mix),
        '四种输入每对实际都付费，一共 1,712 次冻结前向样本。双视野与单图的位置提示分别统计，冻结教师、候选和语义词表保持相同。按三类证据分别计费：3,204 个延迟画面问答、2,990 个真实新注视问答、1,712 个交换输入问答。任何诊断问答都没有被免费加入 14,038 次的正式方法时钟。[本轮新增教师成本](face_delayed_costs_20261201.md) · [分路由、GT 组合、原输入复核与计算成本](face_foveal_exchange_20261201.md)',
        '## 保持相同两次问答，排序能纠正几次',
        '428 个双人锚点中，原名单对 91 对选多、29 对选少。308 对人数已经正确，其中只有 4 对可以靠换人纠正。分别观察两人，实际改对 3 对、改错 1 对；共用 A 的周边场景改对 2 对、改错 3 对；共用 B 的场景改对 3 对、改错 2 对。因此 Sports 的外观在一真一假的对子上能识别人，但在这批被实际选中的机会中，继续只改同人数排序可改的错误很少。120 个数量错误是双人样本统计，仍需在完整在线时钟上验证出现频率。[等预算双人排名的逐方向复核](face_foveal_equal_two_20261201.md)',
        '428 对的同费自然问答回放中，只修正二人人数、保留原排序，实际改对 43 对、改错 20 对；人数和排名都用教师，净改善 28 对。原名单人数 MAE 0.332，直接修正后 0.283。用一秒后两名候选的独立复核学习数量权重，将 MAE 降到 0.315，但净改善只有 7 对，需再购买 724 次后续验证。直接方法只需 856 次自然问答。[按方向的完整成对人数结果](face_pair_count_recheck_20261201.md)',
        f'正式原注视时钟中，六方向可组成 1,291 个不重叠同帧同句双人对。仅在这些付费对内改人数，148 单元官方 HOTA 是 {count_average["PAID_LOCAL"]:.3f}，参照 {count_average["VISUAL"]:.3f}；把上一次同句二人创新用于本帧整句人数为 {count_average["SCENE_FIXED"]:.3f}，加入跨身份付费复核后为 {count_average["SCENE_VERIFIED"]:.3f}。探针和完整视频上的作用范围、证据到达时间与实际任务分母均不同。[正式时钟上的 444 项官方评测](face_paid_pair_count_20261201.md)',
        '后续选题的可检验假设是让周边视觉提出“当前名单多一人或少一人”的竞争解释，中央凹分别核查名单边界的入选者和漏选嫌疑人；由两种人数决定的预期损失减少选择下一次注视。学生先封存对下次真实问答及预计人数改动的预报，收到后检验视觉线索是否能跨视野、跨时间迁移。设计和对照须使用相同端到端时间或更低教师预算。单独的复核收益需要覆盖其实际占掉的问答名额。[Burr 与 Ross 的人类视觉数量实验](https://pubmed.ncbi.nlm.nih.gov/18342507/) · [2026 年主动观察几何及停止实验](https://arxiv.org/abs/2610.19624)',
        '## 文献如何改变本轮实验',
        'Wang 等把“需要看什么”与“证据是否足够”分开，Li 等进一步把每次观察的视野尺度和实际停止时刻作为可检验变量。我们将同句的两次注视绑定到不同身份，在看到第二个人的回答前封存预测。Wan 等用图像区域干预测量冻结模型是否依赖指定对象；这里采用两名真实人的同帧特写交换，排查场景偏置。由此得到的方向差异用独立的官方跟踪指标核验。人类群体视觉研究显示场景统计与个体分辨可以解离，这一观察解释了为何需要分别验证两种效应。[Wang 等，CVPR Findings 2026](https://arxiv.org/abs/2512.05774) · [Li 等，2026](https://arxiv.org/abs/2610.19624) · [Wan 等，ECCV 2024](https://contrastive-region-guidance.github.io/) · [Ariely，2001](https://pubmed.ncbi.nlm.nih.gov/11340926/)',
        '全量结果来自官方验证集上的开发。GT 在在线预测封存后单独打开。当前扩大传播的完整读出尚无独立冷启动速度复测；历史原型的速度不计为此版本的达标证据。']
    (PUBLIC/'face_delayed_findings_20261201.md').write_text('\n\n'.join(doc)+'\n')


if __name__=='__main__':main()
