"""Produce the shared report from sealed tracking and independent probe results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.a800_face_measurement_tables import PUBLIC,table


def read(name):
    return json.loads((PUBLIC/(name+'_20261201.json')).read_text())


def build():
    panel=read('face_binding_tracking_panel')
    word=read('face_word_evidence')
    counts=read('face_word_counts')
    comparison=read('face_word_budget')
    reuse=read('face_gaze_reuse')
    cost=read('face_binding_teacher_costs')
    paths=list(panel['directions'])
    def select(rows,*prefix):
        row,=[r for r in rows if r[:len(prefix)]==list(prefix)]
        return row
    track=[];nom=[];paid=[]
    for p in paths:
        m=panel['directions'][p]['metrics']
        vals=[m[k]['HOTA'] for k in ('PARENT','RECURSIVE','SHRUNK_FLAT')]
        track.append([p,*vals,vals[1]-vals[0]])
        rs=[select(counts['rows'],p,'DUAL',k)[4] for k in ('PARENT','ACTIVE','DENSE_CROP','GT_CEILING')]
        nom.append([p,*rs])
        rs=[select(comparison['rows'],p,k) for k in ('BINARY','CROP/RECURSIVE','DUAL/RECURSIVE')]
        paid.append([p,rs[0][3],*[r[7] for r in rs],rs[1][8]])
    fig,(a,b)=plt.subplots(1,2,figsize=(10.5,3.7),layout='constrained')
    a.axhline(0,color='#56616c',lw=.75)
    vals=[r[-1] for r in track]
    a.bar(paths,vals,color=['#358575' if x>0 else '#ae553f' for x in vals])
    a.set(ylabel='HOTA difference vs parent',title='A. Official tracking (40 units)')
    x=np.arange(len(paths))
    for i,(idx,label,color) in enumerate([(2,'Direct binary','#365d81'),(3,'Crop words + verification','#b3693e'),(4,'Dual words + verification','#519a83')]):
        b.bar(x+(i-1)*.22,[r[idx] for r in paid],.22,label=label,color=color)
    b.set(xticks=x,xticklabels=paths,ylabel='Net additional true matches',title='B. Same number of calls (probe frames)')
    b.axhline(0,color='#56616c',lw=.75)
    b.legend(fontsize=8,frameon=False)
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
    name='face_binding_and_words_findings_20261201'
    fig.savefig(PUBLIC/(name+'.png'),dpi=180)
    plt.close(fig)
    counts_all=sum(r[1] for r in reuse['rows'])
    redundant=sum(r[4] for r in reuse['rows'])
    assert counts_all==14038
    totals={k:sum(u[k] for u in cost.values()) for k in ('logical','visual_tokens','archived_teacher_seconds','replay_seconds')}
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# TTA-RMOT · 一次注视应购买哪种证据',
        '**正式跟踪**　完整 148 个方向–视频沿用上一轮结果，25% 主动身份比较为 40.113 HOTA，递归选句 39.586，满预算单框和双视野 KD 为 42.124、42.891。本次 40 单元配对验证，强父学生 40.820、新的跨句跨人递归传播 40.464；C3 的小幅改善 +0.046，其视频聚类 95% 区间 [−0.129,+0.188]。两个预登记扩展门槛都未通过。第一级 +15～+20 和三个模块独立正贡献仍待验证。[上轮完整结果](face_query_visual_findings_20261201.md) · [本轮官方 TrackEval](face_binding_tracking_panel_20261201.md)',
        '!['+'两种独立实验：跟踪 HOTA 与同费抽样帧净恢复'+']('+name+'.png)',
        table(['方向','强父 HOTA','递归跨人/跨句','相同信任等权','递归减父'],track),
        '## 视觉观察、经典推断和双模型反馈用同一个问题检验',
        '人类视觉给出观察单位。将周边带因果轨迹的定位与中央凹细节绑定到同一个物理身份，询问一次显著特征；同帧全部表达共享下一词分布。Liu 等把注视解释为有限分辨率下购买证据，Yang 等将语义绑定与跨帧维持分开。这里的开放问题是该人的特征对哪句话有**增量**价值；冻结原 2B 独立实测。[Liu 等，ICML 2026](https://arxiv.org/abs/2605.01345) · [Yang 等，2026 年 11 月修订](https://arxiv.org/abs/2610.31471)',
        '经典算法规定什么证据可以互相比较。先对同一个词扣除灰图语言先验或同帧其他人的平均，再按查询词权重汇总；同时做物理 ID 错配和固定人数控制。直接改排全部人和只提议换一对另行检验。目标是保住原学生已经找对的人，量化新增真匹配能否覆盖被挤出的真匹配。Jung 等用有时间戳的独立几何记录回答运动问题；在当前三域，外观词、空间关系及运动测量应分别检验。同义表达的迁移收益不能从词面相似预设。[Jung 等，2026 年 11 月 27 日预印本](https://arxiv.org/abs/2611.37019) · [同人数对照](face_word_counts_20261201.md)',
        '递归更新使用后续独立买到的整句软答。学生先封存其预报，核查它提议用新人换掉旧人的差异；由已付款的两条软答按各句相似权重更新对视觉信号的信任，影响下一帧提名。教师参数冻结，变动的是学生状态与下一次问谁的策略。Xu 等用已知优劣的对照测试反馈器能否支持改进；本项目把错误 ID、固定凸混合、直接买整句及等费用列为必要参照。[Xu 等，2026 年 10 月预印本](https://arxiv.org/abs/2610.17609) · [实际问答及交换区间](face_word_swap_20261201.md)',
        '## 从同帧排序到真正换对人',
        '198 个真实探针帧、3,706 个表达列表、1,904 个候选图像，共 28,906 个物理候选–表达分数位置，两种源权重共用每一份视觉观测。每视路 1,904 次独立图像语义前向，覆盖约 15.2 个候选–表达位置/次。单框用了 190,400 个视觉 token 和 43.10 GPU 前向秒，双视野用了 651,434 个 token 和 57.81 秒。额外三个尺寸匹配的灰色基准共 678 个 token、0.84 秒。单个模型的前向时间未涵盖整段 RMOT 管线。KITTI 的双视野同帧 R@1 为 0.483，单框 0.387；C2 的源模型为 0.330，C5 的源模型为 0.496。Sports 直接单框词分数的 R@1 为 0.593，双视野为 0.568，Dance 分别为 0.351/0.364。未适应的对照强弱随来源而变。[视觉和整句指标、未复核候选、视频区间](face_word_evidence_20261201.md)',
        table(['方向','强学生原真匹配','同人数双视野递归重排','全量整句同人数','GT 同人数上界，仅诊断'],nom),
        '整表均按同一句同一帧的强学生输出人数计数。双视野重排六方向都丢失真匹配。尽管完整整句教师在 Dance 同帧 R@1 达 0.818，KITTI 两个方向即使穷举整句、固定父人数，也分别比父学生少 10 和 35 个真匹配。[同人数逐臂表](face_word_counts_20261201.md)',
        '## 把提名时消耗的前向也计入预算',
        '一次提名的两人整句复核可以阻止不少错误交换。C3 单框词提名加递归，确实换对 19 次、换错 1 次，净 +18；只用源模型提名且同样每对买两问，净 +14，差值的原视频区间跨零。词提名还要逐人观察。把全部描述名额改花在查询条件下的整句复核后，得到以下比较。表中各行的所有方法语义前向数相同，计算密度和视觉 token 有别。数字是净增真匹配，均以原名单为参照。',
        table(['方向','每臂调用','全用整句核查','单框词＋递归核查','双视野词＋递归核查','单框词减全用整句'],paid),
        'C3、C4 的单框词方案比同费直接复核分别少恢复 19、18 个真匹配；按每百名额计算，两个视频聚类区间均低于零。C2 的 +4 只有四个视频、28 个可换对帧。C6 的 +2 来自两次改正。误差集中处，未附加整句条件的单词会描述显眼属性，却可能与当前句子的关系无关。另一个已测可能性是更换存储表示：比较冻结视觉塔的区域/裁剪特征和廉价 RGB 时，在跨句跨人有支持的样本中，替换区域特征对六个方向的 GT Brier 改善落在 −0.007 至 +0.0023，Dance、Sports 区间均跨零。[包含全部成本的对照](face_word_budget_20261201.md) · [独立区域传感器](face_region_memory_20261201.md)',
        '## 下一版的具体设计取舍',
        f'保留整句条件、物理绑定和真实前向费用。学生用现有名单构造两个可区分的假设，即原人留下或换为眼前的挑战者；中央凹买能区分这两人的整句证据，固定人数交换规则限制一次错误传播的范围。下一次独立复核给两种预测评分，信任只应用到后续名额。现有探针说明在 Sports 直接增加整句覆盖值得继续实测，KITTI 则需要同时核查被移出者和入选者。要判断递归提名本身是否有贡献，需让固定与递归策略共享同样的视路、逐视频真实预算和时钟，观察它们实际提问不同的次数以及最终 TrackEval。仅靠共享同帧同人编码的优化空间也有边界：完整主动提问流中 {counts_all:,} 问只有 {redundant:,} 个附加同人问题；Sports 约 4%，KITTI 约 31–35%。混合问句的一次前向、跨时间复用旧图像不能算精确共享。[完整时钟的机会计数](face_gaze_reuse_20261201.md)',
        '## 复算与限制',
        f"40 单元重放了相同的 {totals['logical']:,} 个付费问题，原流 {totals['visual_tokens']:,} 个视觉 token、实测原教师前向累计 {totals['archived_teacher_seconds']:.1f} 秒；本轮增加教师调用 0，CPU 重放各单元合计 {totals['replay_seconds']:.1f} 秒。加上两个独立视觉传感器的成本须另计。这些共享设备时间和抽样帧数据均不能用于声明新方法达到 2–5 倍冷启动。生成与估计 GT 打开次数 0；离线 GT 只在预测封存后读取。全部数据为开发用验证集。第一次集成重用了父类两个属性名，真实 smoke 中发现后隔离新状态，才执行三域复验与正式面板。所有正式单元逐位核对父学生原名单、选题及事件。研究目标保持活动；全量消融与第二档精度冲刺尚未到达启动条件。[模型与成本收据](face_binding_teacher_costs_20261201.json) · [40 单元 NAS](face_binding_tracking40_NAS_20261201.json) · [词观察 NAS](face_words198_NAS_20261201.json) · [区域传感器 NAS](face_region_sensor198_NAS_20261201.json)"
        ])+'\n')


if __name__=='__main__':
    build()
