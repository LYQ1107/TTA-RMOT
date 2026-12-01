"""Render coupled acquisition, propagation and budget evidence on the same 12 units."""
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.a800_face_shared_scene_report import PUBLIC, PAIRS, read, atomic_json
from scripts.a800_face_measurement_tables import table


def main():
    rank=read(PUBLIC/'face_opportunity_counts_20261201.json')
    paired=read(PUBLIC/'face_displaced_results_20261201.json')
    cross=read(PUBLIC/'face_displaced_cross_20261201.json')['results']
    policy=read(PUBLIC/'face_opportunity_20261201.json')
    footprint=read(PUBLIC/'face_fixation_influence_20261201.json')['total']
    by={};rr=[];results=[];cost={a:Counter() for a in ('FIXED','RECURSIVE')}
    for p in PAIRS:
        controls=rank['results'][p]
        strongest=max((k for k in controls if k!='FULL_SINGLE'),key=lambda k:controls[k]['other'])
        effects={}
        for k,g in controls.items():
            quantity=.5*((g['at_own']-g['other'])+(g['own']-g['at_other']))
            order=.5*(g['rank_at_other']+g['rank_at_own'])
            assert abs(quantity+order-g['own']+g['other'])<1e-9
            effects[k]=dict(count=quantity,rank=order,total=order+quantity)
        by[p]=effects
        for a in cost:cost[a].update(policy['results'][p]['arms'][a]['counts'])
        full=effects['FULL_SINGLE'];matched=effects[strongest]
        rr.append([p,strongest,matched['total'],matched['rank'],matched['count'],full['total'],full['rank'],full['count']])
        z=cross[p]['decomposition']['CONFIRMED']
        results.append([p,z[0],z[3],policy['results'][p]['arms']['FIXED']['scores']['CONFIRMED']['HOTA'],
                        policy['results'][p]['arms']['RECURSIVE']['scores']['CONFIRMED']['HOTA'],z[7],z[8]])
    name='face_opportunity_findings_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(count_rank=by,paid_cost={k:dict(v) for k,v in cost.items()},
        paired_mean=paired['mean'],opportunity_mean=policy['means'],influence=footprint))
    fig,axs=plt.subplots(1,2,figsize=(9,4.4),layout='constrained')
    x=np.arange(len(PAIRS)); labels=list(PAIRS)
    panels=[('Changing a single paid fixation','First answer','Later questions',
            [r[-2] for r in results],[r[-1] for r in results]),
            ('25% policy vs 100% single-box KD','Ranking','Count',
            [r[-2] for r in rr],[r[-1] for r in rr])]
    for ax,(title,l1,l2,vals,other) in zip(axs,panels):
        ax.axhline(0,color='#354456',linewidth=.9)
        ax.bar(x-.19,vals,.36,color='#3f748b',label=l1)
        ax.bar(x+.19,other,.36,color='#b65d3c',label=l2)
        ax.set(xticks=x,xticklabels=labels,ylabel='HOTA points',title=title)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
        ax.legend(frameon=False,loc='lower left',fontsize=9)
    fig.savefig(PUBLIC/(name+'.png'),dpi=170);plt.close(fig)
    avg=[float(np.mean([r[j] for r in rr])) for j in range(2,8)]
    lines=['# 一次注视的价值如何传到全视频',
        '在六方向、每方向两视频的同费先导里，考虑被替换问题价值的新递归规则得到 41.146 HOTA。固定价值规则为 40.784，原策略为 41.421，之前允许更积极回访的递归策略为 41.565。每臂逻辑名额均为 2,990。新递归规则只在 380 个有备选批次中换题 106 次，较强同费蒸馏六向均值高 0.642，较 100% 单框蒸馏低 2.042。保留这一版的研究证据，目前缺乏升级到全量消融的精度依据。',
        '## 从回访准确率到整份名单',
        '381 次分歧中，原问题有 378 次涉及该查询从未询问过的身份。拿已有旧答作起点，回访比原问题多净纠正 12 个直接成员判断；若每次都从学生源输出作起点，会得到 +165。用同样的真实回答更新整份当帧名单，始终回访则比保留原问题少判对 90 行。这个差别解释了为什么提高被问对象的判断质量仍可能让整段跟踪退步。[同历史成对实问](face_displaced_results_20261201.md) · [整份名单的响应](face_fixation_influence_20261201.md)',
        '第一问和之后的选题会产生不同后果。换第一问后恢复原算法，C4 下降 2.220，C6 提高 2.217。把首次和后续真实问答交叉回放后，C4 的损失主要来自首问本身。在保留原后续问答时，同句其他身份净损失 3,124 行；C6 的收益主要来自改变后的后续问答，仅更换后续时，其它句子且其它身份净恢复 2,978 行。交叉回放不需要任何新教师回答。图左将两种置换顺序的边际贡献取平均。[四格归因](face_displaced_cross_20261201.md) · [传播位置](face_displaced_scope_20261201.md)',
        '![六方向上首问和后续证据、排序和数量的 HOTA 贡献](face_opportunity_findings_20261201.png)',
        '## 三种思想在同一次选题中接受检验',
        '物理身份的连续性使模型能用周边信息定位先前看过的对象，再把中央凹移回争议对象。经典序贯决策将名额的两个竞争用途放到同一尺度上比较。递归部分只使用已消费的真实回答，更新旧教师与当前学生的预报权重，改变下一次注视。我们的新选题量是下一教师判断翻转旧决策的预测概率，和经典知识梯度对最终决策效用增量的定义有区别。已有主动视频感知工作也强调围绕问题获取证据；视频问答的效果不能直接转用作本任务的证据。[经典知识梯度](https://doi.org/10.1287/ijoc.1080.0314) · [Active Video Perception，CVPR Findings 2026](https://arxiv.org/abs/2512.05774) · [本轮公式与预注册](face_opportunity_protocol_20261201.md)',
        '新增的同状态检验在回答到来前分别模拟 Yes 和 No，对两份名单的差异按 e(1−e) 加权。381 对实际机会中，按这一敏感度选择回访 330 次。实测有 333 对两种选择的当帧净值不等，预测选对 153 对；相对全保留原问题，净损失 68 行，其中两问所指对象净损失 13，其它对象净损失 55。事后能择优的上界为 +524。影响范围在问前可以模拟，影响的好坏仍需要独立证据。没有把这个问前敏感度代理升级为线上方法。[全部方向的敏感度检验](face_fixation_influence_20261201.md)',
        '## 数量和排序分别还差多少',
        '个人回访能否解决当前主要问题，还可用保持一方每帧输出数、交换另一方排序的四格实验来检验。表中对两个次序等权，使数量与排序两项之和精确等于本行的 HOTA 差。按最终 HOTA 逐方向选择最强同费对照仅用于比较，报告保留全部三组对照。C3、C4 是仅有的两个对三种同费对照都具备双向纯排序优势的方向；相对满费单框，C4 的主要缺口为数量 −10.078。[全部四格与双向比较](face_opportunity_counts_20261201.md)',
        table(['方向','最强同费','同费总差','排序','数量','满费单框总差','排序','数量'],rr+[['宏平均','逐方向',*avg]]),
        '下一项有依据的研究问题是：一次核查带来的整句人数变化，在它传播到同句其他身份之前，有没有能预测方向对错的独立证据？可检验的新证据是该句下一次实际付费、未参与先前更新的另一物理身份。应先比较候选更新和保持原更新在该留出对象上的前瞻预报，再对照它们在未问对象上的真实净效用。两个相反假设都必须保留，尤其要验证下一回答与先前回答相关时是否仍有鉴别力。',
        '## 范围与成本',
        f'同历史实问及单次干预共新增 4,296 个物理样本。新规则固定和递归臂分别新增 {cost["FIXED"]["physical_fresh"]:,} 和 {cost["RECURSIVE"]["physical_fresh"]:,} 个物理样本，其余消费的真实回答按相同输入复用。4×交叉、双向等人数和问前模拟均零新增 VLM。混合回放耗时不能代替原图全链路冷启动测速。',
        '这 12 个单元复用已参与开发的目标验证数据，同一目标的两个源模型共用视频；两个 Sports 片段还来自同一个源视频。GT 仅在预测先封存后的独立评测、匹配审计中使用。六方向各两个单元的均值不能同 148 单元结果直接相减。全量 25% 结果仍为 39.173 对原策略 39.723；第一档和独立三创新验收仍待达到。[原 148 单元记录](face_set_findings_20261201.md) · [本次先导所有成本和指标](face_opportunity_20261201.md)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(lines)+'\n')


if __name__=='__main__':main()
