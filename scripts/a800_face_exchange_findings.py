"""Publish the tracking, visual-token and held-out transfer findings together."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.a800_face_measurement_tables import PUBLIC,table


def data(name):
    return json.loads((PUBLIC/(name+'_20261201.json')).read_text())


def run():
    full=data('face_stream_rectangle')
    exchange=data('face_opposed_full_control')
    panel=data('face_opposed_panel_live')
    template=data('face_relational_template')
    token=data('face_sentence_likelihood')
    split=data('face_relational_template_kitti')
    reach=data('face_rectangle_reach')
    directions=list(full['directions'])
    tracking=[]
    scope=[]
    tr=[]
    tok=[]
    for i,p in enumerate(directions):
        z=full['directions'][p]['metrics']
        h=lambda key:z[key]['HOTA']
        tracking.append([p,h('PARENT'),h('ADAPT'),h('ADAPT')-h('PARENT'),
            h('ADAPT')-max(h('25_'+c) for c in ('SINGLE','FACE','POOLED')),
            h('ADAPT')-h('100_SINGLE'),h('ADAPT')-h('100_FACE')])
        cf={r[2]:r for r in template['rows'] if r[:2]==[p,'INDEPENDENT']}
        m,o=cf['MEAN'],cf['OTHER']
        tr.append([p,m[3],m[7],o[7],m[4],o[4],m[10],o[10],o[10]-m[10]])
        s={r[1]:r for r in token['rows'] if r[0]==p}
        y,a=s['YES'],s['ADAPT']
        tok.append([p,y[5],a[5],y[8],a[8],a[8]-y[8]])
        c=next(r for r in template['coverage'] if r[0]==p)
        rr=next(r for r in reach['rows'] if r[0]==p)
        assert c[2]==rr[2]
        scope.append([p,c[2],rr[3],c[3]])
    name='face_exchange_and_witness_findings_20261201'
    x=np.arange(len(directions))
    colors=['#315176','#be684b','#23756a']
    fig,axes=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
    ax=axes[0]
    for j,l in enumerate(('Same budget (best)','Full single crop','Full dual view')):
        ax.plot(x,[r[4+j] for r in tracking],marker='o',color=colors[j],label=l)
    ax.axhline(0,lw=1,color='black')
    ax.set_ylabel('HOTA difference')
    ax.set_title('Full tracking, 148 direction-videos')
    ax.legend(loc='upper right',fontsize=8)
    ax=axes[1]
    for j,l in enumerate(('Three measured edges','Other-query template')):
        ax.bar(x+(j-.5)*.36,[100*r[2+j]/r[1] for r in scope],.36,color=colors[j],label=l)
    ax.set_ylabel('First purchases with prior support (%)')
    ax.set_ylim(0,100)
    ax.set_title('Evidence before the first purchase')
    ax.legend(loc='upper right',fontsize=8)
    ax=axes[2]
    ax.bar(x,[r[-1] for r in tr],color=[colors[2] if r[-1]>0 else colors[1] for r in tr])
    ax.axhline(0,lw=1,color='black')
    ax.set_ylabel('Change in correct matches')
    ax.set_title('Held-out people, unchanged counts')
    for a in axes:
        a.set_xticks(x,directions)
        a.spines[['top','right']].set_visible(False)
    fig.savefig(PUBLIC/(name+'.png'),dpi=165)
    plt.close(fig)
    group=[r for r in split['rows'] if r[0]=='C2' and (r[2]=='ALL' or r[1]=='ALL')]
    md=['# 25% 真实注视预算下，换人和传播带来了多少增益',
        '完整 148 个方向–视频、3,506 条视频–表达、14,038 个原问题。只改变同人数两人交换的递归读出，比父学生增加 %.6f HOTA。改用三条真实回答推断第四格，六方向均下降，宏平均从 %.6f 到 %.6f。最强同费用参照、满预算单框和满预算双视野分别比较。'%(exchange['mean'][2],full['mean'][0],full['mean'][5]),
        table(['方向','父学生','三边递归','较父','较同费最强','较满费单框','较满费双视野'],tracking+[['六方向等权',*np.mean([r[1:] for r in tracking],axis=0)]]),
        '![]('+name+'.png)',
        '真实重选了问题的 12 个方向–视频包含 950 条视频–表达。两条新臂各 2,990 次逻辑询问，2,986 次实际新算。固定重选为 42.300，有反馈重选为 42.102，原学生为 42.591。后一臂 C3 降 3.006。相同视频和额度上，两条新臂累加的单视频墙钟分别为 505.43、393.71 秒；并行负载不同，不能据此宣称冷启动提速。固定原 148 条问答流做三边推断时，各单元重放耗时合计 849.25 秒，密封文件内保留逐单元时间。[换人先导](face_opposed_panel_live_20261201.md) · [固定问题的全量换人](face_opposed_full_control_20261201.md) · [官方全量跟踪和区间](face_stream_rectangle_20261201.md)',
        '## 为什么要改观察对象和传播条件',
        '探针中的三边推断在有支撑的候选上降低 GT Brier，但真实时钟中 Sports 的首次提问可用三边只有 37/907、41/902。新设计给每人建立一个由其它查询构成的描述，再以本句已问过的其它身份学习单位岭回归，用新身份上的真实回答调整融合权重。这样把 C3/C4 有历史支撑的首次提问增加到 428/907、440/902。是否产生不同的真假排序和跟踪收益必须分别验证。',
        table(['方向','首次问','已有三边','已有同句其它人'],scope),
        table(['方向','真正未问格','仅截距 AUROC','关系描述 AUROC','仅截距 Brier','关系描述 Brier','仅截距真匹配','关系描述真匹配','净变'],tr),
        'C2 同时改善三项，六方向中仅此一项通过。其余方向包含 C4 固定人数净 +6 而 Brier 变差，C3 净 −16。已登记的全跟踪扩展条件未达到。下表把 C2 的新增净匹配拆到视频与官方类别；四视频仍是开发样本。[预登记](face_relational_template_protocol_20261201.md) · [全部臂、方向和区间](face_relational_template_20261201.md) · [C2 与 C5 逐视频逐类](face_relational_template_kitti_20261201.md)',
        table(['方向','视频','类别','独立格','固定选择','原TP','新TP','换入总数','换回真','换失真','净变'],group),
        '## 同一个二值问句的逐词视觉证据',
        '24 个物理视频各前三个固定探针帧，共 72 帧。原人物裁剪与灰图各 9,960 次前向样本，一致性检查另 24 个。原 Yes/No 接口在相同批次中逐样本文字 logits 完全一致。当前实测与更早的批处理档案并非逐样本位等，按原数据集各有 7、23、24 格二值翻转；比较中的各读出共享当次实测原回答。RGB / 灰图的教师前向合计分别为 823.93 / 816.71 秒，逐词投影和收集另约 41.45 秒。图像影响某个用户输入词的可预测性，与整句能否指称该人是两种不同观测。',
        table(['方向','原二值 AUROC','递归逐词 AUROC','原正确匹配','新正确匹配','净变'],tok),
        '灰图逐词校正未提高任一目标数据集的同帧 AUROC。当前有反馈读出的同人数净变化按序为 0、−7、0、−4、−9、0。固定双视野的冷启动证据属于之前的版本；灰图的额外成本全部列出。[公式与完整测量](face_sentence_likelihood_20261201.md)',
        '## 三个创新来源怎样约束下一轮',
        '人类视觉研究给出的启发是测量一次注视之后能否在局部干扰中辨认另一位候选。冻结模型即使能在一张图上答对，也可能形成与人类不同的连续注视过程。本轮因此把同人数换对谁、先前证据覆盖了谁以及实际跟踪 HOTA 分开测。[Becker 等，2025](https://doi.org/10.1016/j.cognition.2025.106132) · [Kerkouri 等，ECCV 2026 研讨会](https://arxiv.org/abs/2608.16514)',
        '经典算法提供两个互相检验的假设。低秩补全依赖已观测矩阵的结构，关系特征岭回归依赖新人与历史例子有可迁移的区别。三边有支撑时的概率校准、扩大模板覆盖、恢复真匹配，这三件事已有不同的实测结果。[自适应低秩补全](https://proceedings.neurips.cc/paper/2013/hash/2050e03ca119580f74cca14cc6e97462-Abstract.html) · [Classemes](https://www.microsoft.com/en-us/research/wp-content/uploads/2010/09/TorresaniSzummerFitzgibbon-classemes-eccv10.pdf)',
        'RSI 的检验对象是下一次真正付费的见证。先锁定初始和修订预测，再揭示另一身份或下一帧的回答，更新只对未来生效。C2 上模板的 GT Brier 下降约 .0044，但与独立 CROP 教师的 Brier 上升约 .0039，说明教师拟合与目标判断可以给出相反方向。下一轮应能区分这种系统性分歧并定位何处值得花一次复问。原作者的校验器研究在开放文本任务上评测，本项目报告的收益均取自跟踪实验。[Xu 等，2026](https://arxiv.org/abs/2610.17609) · [视觉对比读出](https://openaccess.thecvf.com/content/CVPR2024/html/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_Decoding_CVPR_2024_paper.html)',
        '单域及整体 +15 至 +20 的首档尚未达到。固定 MOT 框和 ID 下，既有乐观证书给 C3/C4 相对满费单框的绝对增益上界 +17.938/+18.704，六方向宏平均上界 +29.266。单域 +20 和宏平均 +35 分别在这些相应口径上被排除，单域 +15 和宏平均 +20 是否可达到仍需实测。完整实验不使用未来帧；预测生成与 GT 评测分别运行。实验均在开发域，未产生新方法的全消融或冷启动加速结论。[上界与推导](face_count_ceiling_20261201.md)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(md)+'\n')


if __name__=='__main__':
    run()
