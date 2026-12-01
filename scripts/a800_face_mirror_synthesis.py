"""Create a figure and an evidence summary from completed official stages."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.a800_face_measurement_tables import PUBLIC,table


def read(stem):
    return json.loads((PUBLIC/(stem+'_20261201.json')).read_text())


def run():
    mirror=read('face_mirror_teacher')
    live=read('face_mirror_live')
    limits=read('face_predicate_ceiling')
    utility=read('face_causal_utility')
    original=read('face_spatial_factor')['directions']
    all_=limits['rows'][-1]; side=limits['rows'][1]
    pairs=list(live['directions'])
    control=np.array([original[p]['reference']['100_SINGLE']['HOTA'] for p in pairs])
    # One source model per target suffices for teacher Brier. Parent counts differ by source.
    probe={p:{row[1]:row for row in mirror['rows'] if row[0]==p} for p in ('C2','C3','C4','C5')}
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.15),gridspec_kw={'width_ratios':[1,1.65]})
    ax=axes[0]
    x=np.arange(2);w=.34
    for j,(m,label,color) in enumerate([('O','Whole question','#706c86'),('NEUTRAL_X','Factorized question','#197c79')]):
        y=[probe[p][m][4] for p in ('C2','C3')]
        bars=ax.bar(x+(j-.5)*w,y,w,label=label,color=color)
        ax.bar_label(bars,fmt='%.3f',fontsize=9,padding=2)
    ax.set_xticks(x,['KITTI-V2','SportsMOT']);ax.set_ylim(0,.59)
    ax.set_ylabel('Brier score (lower is better)');ax.set_title('Spatial teacher probes',loc='left',weight='bold');ax.legend(frameon=False,fontsize=8)
    ax=axes[1];idx=np.arange(6)
    a=[live['directions'][p]['metrics']['SEPARATE']['HOTA'] for p in pairs]
    b=[live['directions'][p]['metrics']['WHOLE']['HOTA'] for p in pairs]
    ax.plot(idx-.13,np.array(b)-control,'o',ms=5,color='#706c86',label='Whole, 25% budget')
    ax.plot(idx+.13,np.array(a)-control,'D',ms=5,color='#197c79',label='Factorized, 25% budget')
    ax.scatter(idx,side['upper_minus_single'],marker='_',s=160,color='#ad6329',label='Spatial-only upper bound')
    ax.scatter(idx,all_['upper_minus_single'],marker='_',s=160,color='#262626',label='All-query upper bound')
    ax.axhline(15,color='#888',ls=':',lw=1);ax.axhline(0,color='#999',lw=.8)
    ax.set_xticks(idx,pairs);ax.set_ylabel('HOTA minus full-budget single-crop KD')
    ax.set_title('Full streams and offline bounds',loc='left',weight='bold')
    ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.13))
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.13);ax.set_axisbelow(True)
    fig.tight_layout()
    stem='face_mirror_findings_20261201'
    fig.savefig(PUBLIC/(stem+'.png'),dpi=165,bbox_inches='tight')
    plt.close(fig)
    f=live['rows'][-1];u=utility['rows'][-1]
    text=[f'# 空间判断的局部收益能否转成完整 RMOT 精度',
          f'真实 25% 预算和原因果选题下，全部 148 个方向–视频、3,506 条表达，分解问法的六向等权 HOTA 为 {f[3]:.5f}。同样视野与配额的完整句为 {f[2]:.5f}，原强学生为 {f[1]:.5f}。分解问法较最强同费 KD {f[8]:+.3f}，较满预算单框 {f[9]:+.3f}，较满预算双视野 {f[10]:+.3f}。',
          '![]('+stem+'.png)',
          table(['方向','分解 HOTA','较整句','较原学生','较同费最强','较满费单框','较满费双视野'],[[r[0],r[3],r[6],r[7],r[8],r[9],r[10]] for r in live['rows']]),
          '空间探针上，同等一问下，独立几何使 KITTI / Sports 的 Brier 从 0.289 / 0.473 降到 0.107 / 0.143，同时阈值召回下降。25% 跟踪的选题流可以随答案变化，覆盖范围、未来询问、传播和关联误差会改变结果。各问法的两条交换人数控制和视频聚类区间均列入正式报告。[探针的实际开销和所有读数](face_mirror_teacher_20261201.md) · [完整跟踪](face_mirror_live_20261201.md)',
          f'在另一项固定全量注视的独立实验，用截至当前帧的软检测与关联效用选择名单，在线版本为 {u[5]:.5f}，较原强学生 {u[8]:+.5f}。同人历史能否预报下一次冻结教师回答，与维持真实 GT 身份的难度是两个不同的问题。[各效用对照和匹配变化](face_causal_utility_20261201.md) · [付费位置校准审计](face_spatial_supervision_20261201.md)',
          '离线证书将可改变的完整句子分成五组。保持其余父输出时，只改空间组的六方向上界较满费单框 +2.493，只改颜色组 +13.866，锁住颜色只改其它四组 +12.598。保持官方 MOT 框和身份，即使放开所有句子，Sports 两方向最多达到 +17.830 / +18.596。这约束 +20 的单域目标。可购得多少真实语义信息仍需实际方法证明。[按表达组的可达结果和松弛上界](face_predicate_ceiling_20261201.md)']
    (PUBLIC/(stem+'.md')).write_text('\n\n'.join(text)+'\n')


if __name__=='__main__':
    run()
