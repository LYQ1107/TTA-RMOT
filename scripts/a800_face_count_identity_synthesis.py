"""Summarize the budgeted measurements and post-seal attainability comparisons."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.a800_face_measurement_tables import PUBLIC,table


def load(name):
    return json.loads((PUBLIC/(name+'.json')).read_text())


def main():
    count=load('face_count_threshold_20261201')
    menu=load('face_roster_choice_20261201')['directions']
    exemplar=load('face_labeled_examples_20261201')
    reach=load('face_example_coverage_20261201')['directions']
    pairs=list(sorted(menu));x=np.arange(6)
    same=load('face_entailment_20261201')['rows'][:6]
    fig,axes=plt.subplots(1,3,figsize=(13.6,4.5),layout='constrained')
    a=axes[0]
    delta=np.array([count['paired'][d+'/DIFFUSE/TWO_CROPS']['mean'][0] for d in pairs])
    for j,d in enumerate(pairs):
        ci=count['paired'][d+'/DIFFUSE/TWO_CROPS']['ci']
        if ci:a.plot([j,j],ci[0],color='#9ab0b4',lw=2)
    a.scatter(x,delta,color='#19737a',label='Compared to two individual checks')
    a.axhline(0,color='#666',lw=.9);a.set_ylabel('Mean list F1 difference');a.set_title('A   Count plus identity check',loc='left')
    a=axes[1]
    for offset,arm,col,label in ((-.16,'BLANK','#bbb8af','No examples'),(0,'CORRECT','#187b76','Earlier labels'),(.16,'SWAPPED','#c57045','Labels swapped')):
        a.bar(x+offset,[exemplar['metrics'][d][arm]['brier'] for d in pairs],width=.16,color=col,label=label)
    a.set_ylabel('Brier loss (lower is better)');a.set_title('B   Earlier visual examples',loc='left')
    a.legend(frameon=False,fontsize=8,loc='upper right')
    a=axes[2]
    for offset,vals,color,mark,label in ((-.10,[menu[d]['upper'][1]-menu[d]['full_single'] for d in pairs],'#19737a','o','Switch between two rosters'),
                (.10,[reach[d]['gap'] for d in pairs],'#b25d3b','s','Edit after two earlier examples')):
        a.scatter(x+offset,vals,color=color,marker=mark,label=label)
    a.axhline(15,color='#777',ls='--',lw=1,label='First target')
    a.axhline(0,color='#aaa',lw=.7);a.set_ylabel('Upper bound minus full-budget KD (HOTA)')
    a.set_title('C   GT-only upper bounds',loc='left')
    a.legend(frameon=False,fontsize=8,loc='center right',bbox_to_anchor=(1.,.65))
    for ax in axes:
        ax.set_xticks(x,pairs);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    name='face_count_identity_synthesis_20261201'
    fig.savefig(PUBLIC/(name+'.png'),dpi=160);plt.close(fig)
    row=[]
    for d,old in zip(pairs,same):
        assert old[0]==d
        strong=old[5]-old[9]
        a=menu[d];b=reach[d]
        row.append([d,a['parent'],a['parent']-strong,a['parent']-a['full_single'],
                    a['witness'][1],a['upper'][1],b['witness'],b['upper']])
    row.append(['六向等权',*np.array([r[1:] for r in row]).mean(0).tolist()])
    n_calls=sum(c['calls'] for c in count['costs'].values())
    cost=sum(c['forward_seconds'] for c in count['costs'].values())
    es=sum(np.sum(r[2:6]) for r in exemplar['cost'])
    calls2=sum(r[1]*4 for r in exemplar['cost'])
    volume=sum(x['counts'][2] for x in reach.values())/sum(x['counts'][3] for x in reach.values())
    mean_upper=np.mean([x['gap'] for x in reach.values()])
    text=['# 六方向进展：人数、成员与新证据的覆盖',
        '本轮部署参照沿用 25% 的严格语义包含方案，完整 148 个方向–视频的 HOTA 均值为 40.463。与同预算最强对照的差为 +1.882，与满预算单框的差为 −1.660。后面四列使用 GT，只用于分辨下一条路线能否达到预定目标。',
        table(['方向','已封存方法','减最强同费','减满费单框','时钟二选一构造','时钟二选一上界','有双参照任意修复构造','有双参照任意修复上界'],row),
        '![真实视觉实验和两种可达范围](face_count_identity_synthesis_20261201.png)',
        '同场人数比较与单人检查在两个费用相等的测试中部分互补。C4 的人数 MAE 降低 0.208，95% 区间为 [−0.402,−0.014]；C3 的误差却增加 0.031。两个方向的 HOTA 仍由前述完整预测报告；列表 F1 仅覆盖采样时刻。[真实人数测量](face_count_threshold_20261201.md) · [人数和排序的独立误差](face_count_threshold_20261201_oracle.md)',
        '如果每个已有问题改为比较两份当前名单，即使比较者能看到整个区间的真值，平均 HOTA 也最多达到 46.116（满预算单框 +3.993）。对于 C4 和 C5，上界已经低于满预算单框。若要达到 +15，需要在两份名单共同判断错误的位置修改成员。[官方 TrackEval 与上界](face_roster_choice_20261201.md)',
        f'正确展示早先正反例相对交换展示，在六方向的真实新身份上均未降低 Brier。Sports 的两个方向，历史正反例同时与 GT 一致的比例分别为 91.1% 和 92.9%。即使换成理想的相似性算法，同句双参照也只覆盖所有候选–表达行的 {volume:.1%}，六向平均放宽上界为满预算单框 {mean_upper:+.3f}。依赖同句已同时出现正反例的路线，在首批人尚未得到双端证据时没有作用。[实测](face_labeled_examples_20261201.md) · [全部后续观测的修复空间](face_example_coverage_20261201.md)',
        f'本轮新增冻结教师判断 {n_calls+calls2:,} 个，其中人数实验 {n_calls:,} 个、旧例实验 {calls2} 个。合计模型前向 {cost+es:.1f} 秒，是分卡实测之和，不含加载、官方评测或部署全链路。新增 296+148 个全视频 TrackEval 单元均标为 GT 诊断。两个 GPU 测量的预测均先封存，生成进程 GT 打开次数为 0。全部使用已开发过的官方验证数据。']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(text)+'\n')


if __name__=='__main__':main()
