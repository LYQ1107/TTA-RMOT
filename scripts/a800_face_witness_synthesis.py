"""Consolidate checked evidence and identify which component merits a scientific claim."""
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.a800_face_measurement_tables import table

PUB=Path('docs/a100_six_direction_20261122')
def load(name):return json.loads((PUB/('face_'+name+'_20261201.json')).read_text())


def run():
    colors=load('chromatic')['results']['full'];parents=load('parent_witness')['results']
    cm=load('parent_count_control')['results'];focus=load('parent_gaze')['results']
    info=load('identity_scope')['results']['full'];ks=sorted(colors)
    rows=[];means={};active=[]
    for p in ks:
        col=colors[p]['metrics'];mp=parents[p]['metrics']
        row=[p,col['replay/BASE']['HOTA'],info[p]['metrics']['ORIGINAL/SCOPE']['HOTA'],col['replay/COLOR']['HOTA'],
            mp['ALL']['HOTA'],mp['LEARN']['HOTA'],col['SINGLE']['HOTA'],parents[p]['kd'],mp['ALL']['HOTA']-parents[p]['kd']]
        rows.append(row)
        z=focus[p]['metrics']
        active.append([p,*[z[k]['HOTA'] for k in ('reference/ALL','active/ALL','reference/LEARN','active/LEARN')],
                        focus[p]['cost']['reference']['trials'],focus[p]['cost']['active']['trials']])
    macro=[mean(x) for x in zip(*(r[1:] for r in rows))]
    rows.append(['六方向等权',*macro])
    chart=PUB/'face_witness_synthesis_20261201.svg'
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','font.size':10})
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={'width_ratios':[1.55,1]},layout='constrained')
    x=np.arange(len(ks))
    for idx,c,tag,mark in [(1,'#767676','Previous causal model','o'),(3,'#24816d','Physical colour','s'),(4,'#114b89','Child-to-parent inclusion','D'),(7,'#a0461e','Strongest matched KD','x')]:
        a.scatter(x+(idx-3.4)*.057,[r[idx] for r in rows[:-1]],s=38,c=c,marker=mark,label=tag,zorder=3)
    a.legend(fontsize=8,frameon=False,ncol=2,loc='upper left')
    a.set_xticks(x,['C1\nDance','C2\nKITTI','C3\nSports','C4\nSports','C5\nKITTI','C6\nDance'])
    a.set_ylabel('HOTA');a.set_ylim(14,77);a.set_title('Full evaluation · matched calls',loc='left')
    gap=[cm[p]['ALL']['gap'] for p in ks]
    b.axhline(0,color='#858585',lw=.8)
    for j,p in enumerate(ks):
        yy=gap[j];pair=cm[p]['ALL']['interval']
        if pair:b.plot([j,j],pair,color='#114b89',lw=1.4)
        b.plot(j,yy,'o',color='#114b89',markersize=5)
    b.set_xticks(x,ks);b.set_ylabel('ΔHOTA, identical per-frame count')
    b.set_title('Gain from selecting the correct identity',loc='left')
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
    fig.savefig(chart);plt.close(fig)
    m=mean(r[4]-r[3] for r in active)
    af=sum(r[5] for r in active);bf=sum(r[6] for r in active)
    blocks=['# 低预算跨域指代跟踪：一次注视该改变哪条轨迹、哪条表达、多少个输出',
        f'在 148 个方向–视频单元、3,506 个查询序列上，保持原 14,038 次在线问答，先使用真实候选像素，再把同人子句输出增补给文本上的父句，六方向等权 HOTA 为 {macro[3]:.3f}。上一版因果模型为 {macro[0]:.3f}，同预算单框普通 KD 为 {macro[5]:.3f}，三种 KD 中逐方向最强者为 {macro[6]:.3f}。同人全收在 {sum(r[-1]>0 for r in rows[:-1])}/6 个方向超过这一强对照。全量按教师校准的读出是 {macro[4]:.3f}。这里逐个展示固定方法，未按方向拼接最优结果。',
        '## 全量，25% 名义预算，逐视频实际调用相同',
        table(['方向','上一版','身份私有证据','再测真实颜色¹','颜色+泛称全收','颜色+泛称校准','单框普通 KD','三种 KD 最强','全收减最强'],rows),
        '¹ 身份私有证据和真实颜色是分别从上一版出发的实验。泛称模块接在真实颜色上。普通 KD 使用完整 9,352 维和 4,800 步；另外两项为双视野普通 KD 与双视野 pooled KD。后两类控制保留历史实现的整段上下文。',
        '![同预算六方向及严格同人数的身份差值](face_witness_synthesis_20261201.svg)',
        '## 从上一轮失败中得到的三项设计',
        '**人类视觉。** 先区分“这一帧出现了哪种颜色”和“该颜色属于哪名候选”。取同人衣着区域及周围对照环，再在同帧内交换候选的测量。Sports 的 C3/C4 在真实颜色下比错配分别高 2.824/3.865 HOTA，视频聚类区间均高于零。Dance C1 的颜色却使人数过度扩张。注意对颜色及对象绑定的作用提供了实验动机。[人类眼动与相对颜色](https://doi.org/10.1016/j.cognition.2025.106132) · [对象与特征绑定](https://doi.org/10.1016/0010-0285(82)90006-8)',
        '**经典算法。** 对颜色使用区域直方图反投影；对“穿红衣的球员→球员”沿用仓库已有解析器，建立严格文本包含边，只给同一帧同一身份补入父句。归因发现，C4 相对强 KD 的 11.218 分缺口中，8.080 来自没有颜色线索的表达。C4 从颜色方案 47.046 升至 57.377；固定每帧每句人数，错置补入身份仍有 57.183，原身份的净优势是 +0.194 [0.061, 0.336]。主要恢复来自每句选几个人。C3 的等人数身份差仅 +0.001。把每条恢复的泛称行都解释为身份排序创新会高估其作用。[C4 逐句归因](face_chromatic_attribution_report_20261201.md) · [等人数对照](face_parent_count_control_report_20261201.md)',
        '**递归自我改进与双模型协同。** 专用模型先提名上次可见的物理身份，冻结教师在下一次注视给出独立软回答，在线 Beta 更新“新增候选确属泛称”的比例。定向注视按一次核查能改变多少候选的预计方差来选题。人眼的注视对象、经典算法的不确定度和下一轮纠错由同一个（父句，身份）连接。近期 DAM 的实验证明备选目标分歧可用于记忆更新，ReVISE 研究用新证据核查和纠错。本研究仅读取冻结模型的下一次回答，用同动作和同费用对照验证反馈本身。[干扰物感知记忆，IJCV 2026](https://doi.org/10.1007/s11263-026-02790-7) · [ReVISE，EMNLP 2026](https://arxiv.org/abs/2608.29374)',
        '## 独立真实提问是否比原注视更有价值',
        table(['方向','原注视全收','新注视全收','原注视校准','新注视校准','原有效复核','新有效复核'],active),
        f'预定 20 单元上的有效父句复核从 {af} 次变为 {bf} 次。固定校准读出，更换问题的六方向平均效应为 {m:+.3f} HOTA。新注视花费 3,204 次真实无缓存问答，和原颜色先导逐视频、逐帧账本一致。学习到更确定的可靠性和改善最终跟踪质量要分别比较。[定向注视全部结果及成本](face_parent_gaze_report_20261201.md)',
        '## 验收边界',
        '三个新视觉臂、颜色注视先导和父句注视先导共 16,020 次新增付费问答。所有轨迹框、源模型与 Qwen3-VL-2B 权重固定；按帧使用当前和历史证据，生成阶段 GT 打开 0 次，预测封存后单独运行官方 TrackEval。都是已开发的官方验证集。Dance 和 Sports 按来源视频聚类；KITTI 只报四视频点估计。六方向整体相对强对照 +15～+20、6/6 为正、三项独立正贡献及新设计的冷启动 2–5 倍速度均仍待达成。旧版冷启动时间不外推。固定候选的上界也约束 +35 冲刺。[固定 MOT 上界](face_fixed_mot_upper_bound_20261201.json) · [身份回放及收费明细](face_identity_scope_report_20261201.md) · [颜色完整表](face_chromatic_report_20261201.md) · [双部位人数限幅](face_binding_count_report_20261201.md)']
    (PUB/'face_witness_synthesis_20261201.md').write_text('\n\n'.join(blocks)+'\n')


if __name__=='__main__':run()

