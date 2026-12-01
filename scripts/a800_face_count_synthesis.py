"""Render the results of the paid pilot, count ceiling, and equal-identity verification."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.a800_face_measurement_tables import table

D=Path('docs/a100_six_direction_20261122')


def load(stem):
    return json.loads((D/(stem+'_20261201.json')).read_text())


def main():
    pilot=load('face_count_gaze_pilot')
    sports=load('face_sports_count_rank')['results']
    bounds=load('face_count_ceiling')
    crossed=load('face_set_crossed')['results']
    pairs=list(pilot['results'])
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    x=np.arange(6)
    for dx,key,color in [(-.17,'FIXED','#527b96'),(.17,'RECURSIVE','#b65a35')]:
        a=[v['metrics'][key]['HOTA']-v['metrics']['ORIGINAL']['HOTA'] for v in pilot['results'].values()]
        ax.bar(x+dx,a,.33,label=key.lower(),color=color)
    ax.axhline(0,color='#555555',lw=.8);ax.set_xticks(x,pairs)
    ax.set_ylabel('HOTA change from original gaze');ax.set_title('Paid 25% pilot · 12 direction–videos')
    ax.legend(frameon=False)
    z=np.arange(4)
    for p,shift,color in [('C3',-.18,'#527b96'),('C4',.18,'#b65a35')]:
        bx.bar(z+shift,[sports[p]['metrics'][k]['HOTA'] for k in ('VISUAL','COUNT','RANK','BOTH')],.34,color=color,label=p)
    bx.set_xticks(z,['Actual','Count','Rank','Both']);bx.set_ylim(0,95);bx.set_ylabel('Official HOTA')
    bx.set_title('SportsMOT · 45 videos per direction');bx.legend(frameon=False)
    for a in (ax,bx):a.spines[['right','top']].set_visible(False)
    fig.savefig(D/'face_count_findings_20261201.png',dpi=190);plt.close(fig)
    rows=[]
    for p in pairs:
        comp=crossed[p]['comparisons'];v=comp['RECURSIVE/RECURSIVE minus FIXED/FIXED']
        a=comp['FIXED/RECURSIVE minus FIXED/FIXED']['delta'];b=comp['RECURSIVE/FIXED minus FIXED/FIXED']['delta']
        rows.append([p,a,b,v['delta'],'[%+.4f, %+.4f]'%tuple(v['ci']) if v['ci'] else '点估计'])
    count=sum(r[3]<0 for r in rows)
    (D/'face_count_findings_20261201.md').write_text('\n\n'.join([
        '# 看谁、选谁和选几人：从真实注视到固定候选上界',
        f'人数驱动的真实注视先导，原 HOTA 41.399、固定规则 41.360、递归规则 41.229。两条新臂各 2,990 个付费样本。新的集合决策原型在同一批 1,291 对上，完整递归相对完整固定的双人 GT Brier 在 {count}/6 个方向下降。先导和反事实的分母、指标与结论分别列在下文。',
        '![真实付费注视与独立理想干预](face_count_findings_20261201.png)',
        '## 为何重新设计',
        '先导的递归臂在 808 个付费批中有 644 次问前人数错误，其中 409 次相差超过一人。为估计人数而换注视对象 242 次，原位置上有 90 个错误成员判断，换后有 83 个。递归在 1,465 个留出身份上把对教师下一回答的 Brier 从 0.1874 降至 0.1449，但相对固定臂的 HOTA 为 −0.131。该版未达到扩展条件。C1/C6 的局部增益分别为 +0.157/+0.799，相对原注视；C5 为 −1.272。[六向主表、成本与恢复记录](face_count_gaze_pilot_20261201.md) · [截断重放校验](face_count_gaze_prefix_20261201.json)',
        '固定视觉排序、任由每个帧–句选人数，相对满预算单框 KD 的最大可能增益，在 C3/C4 分别为 +13.984/+13.754。任意更换固定候选的成员排序也只能到 +17.938/+18.704。六向等权、任意选择的增益上界为 +29.266；单域和整体需分别核验。新增 148 个排序单元逐行复现原方法及三个匹配人数对照。[六方向证书](face_count_ceiling_20261201.md)',
        '同帧可匹配人数与真实成员同时由 GT 给出时，C3/C4 的 HOTA 均为 80.224。相比只修正一个分量可以预期的相加增益，还额外多出 +8.575（95% CI [6.612,10.682]）及 +10.876（[7.603,13.702]）。若只允许交换最终名单边界紧邻的两人，能恢复的误选成员只占 24.45% / 21.28%。这些数值使用官方 Val 的离线 GT。[完整 TrackEval 与聚类区间](face_sports_count_rank_20261201.md)',
        '## 三种启发怎样决定同一次注视',
        '人类视觉启发决定可购买的证据。周边保留上一帧的身份集合与当前源模型的另一种解释，一次中央凹注视验证具体的人。LLMind 在有限像素下比较过均匀与中央凹采样；我们保留同一冻结教师，用可控的付费选题比较观看位置。[LLMind，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Debnath_LLMind_Bio-inspired_Training-free_Adaptive_Visual_Representations_for_Vision-Language_Models_CVPR_2026_paper.pdf)',
        '经典算法启发决定哪一眼能改变输出。两种解释允许不同身份排序；由成员与总人数的联合分布计算空集和各输出规模的期望集合 F1。以一次真实观察取得的期望决策收益挑选对象。小集合上的精确枚举验证了闭式决策与每个回答分支。帧内 F1 与时序 HOTA 各自评测。[Waegeman 等，JMLR](https://www.jmlr.org/papers/v15/waegeman14a.html)',
        '递归与双模型协同决定怎样更新下一次注视。FlexHook 侧先提交不同回答会怎样改变成员分配；只向额外推断器透露其中一人的冻结 Qwen 回答，随后使用另一人的独立付费回答调整两种解释的权重。模型参数保持冻结。这一设计借鉴了验证者反馈可以支持在线专家学习的结论；它在跟踪中的实际增益由数据决定。[Huang 等，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/592729d610953abb6d16065773316d00-Abstract-Conference.html) · [实现与预注册](face_set_decision_protocol_20261201.md)',
        '## 递归作用是否可归因',
        '递归在 1,291 对中改变了 449 次先看谁。下表以完全相同的两人作为评分对象，值为 GT Brier 之差，负值较好。每个反事实使用一次真实回答，原数据采集对两人都付了费。',
        table(['方向','仅改注视位置','仅改解释权重','位置与权重都改','配对 95% CI'],[[p,format(a,'+.5f'),format(b,'+.5f'),format(c,'+.5f'),ci] for p,a,b,c,ci in rows]),
        'KITTI 的错差主要发生在解释权重的更新。固定选题时只改权重，C2/C5 的双人 GT Brier 分别上升 0.06268 / 0.03480；固定读出而让递归决定先看谁，C2 下降 0.00620、C5 下降约 0.00001。Sports 两向在先看谁上的差异为 0 或很小。当前数据支持把主动选题与改变成员判据的收益分别验收，教师回答更易预测不能直接充当更新整份名单的依据。',
        '每方向的具体错误和不确定性与均值同样重要。当前集合原型提供了真实留出预测和单步决策的结果，其闭环流上的官方 HOTA、两个强基线以及端到端实测耗时仍是独立验收项。全部数据为已开发的官方 Val，所有线上生成的 GT 打开次数为 0。[双人交叉归因](face_set_crossed_20261201.md) · [先看一人后对另一人的预测](face_set_decision_20261201.md)'])+'\n')


if __name__=='__main__':main()

