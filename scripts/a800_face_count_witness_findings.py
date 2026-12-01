"""Create the milestone report directly from sealed official and probe summaries."""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.a800_face_count_witness import PUBLIC, PAIRS,read,atomic_json,file_sha
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_boundary_witness import OUT


def main():
    def result(key):
        return read(PUBLIC/(key+'_20261201.json'))
    full=result('face_count_witness');active=result('face_boundary_witness')
    oracle=result('face_count_witness_ceiling')['results']['合计']
    probe=result('face_count_double')['results'];risk=result('face_count_sampling_risk')['rows']
    shrink=result('face_count_shrink')['results']
    means=active['means'];tot=active['totals']
    head=[];differences=[]
    for p in PAIRS:
        f=full['results'][p];h=f['VALIDATED']['HOTA']
        best=max(f[k]['HOTA'] for k in ('25_SINGLE','25_FACE','25_POOLED'))
        head.append([p,f['BASE']['HOTA'],h,h-best,h-f['100_SINGLE']['HOTA'],h-f['100_FACE']['HOTA']])
        a=active['results']['先导/'+p]
        orig=a['metrics']['ORIGINAL'];new=a['metrics']['BOUNDARY']
        differences.append([p,*a['contrast'][:4],a['contrast'][5],a['contrast'][6]])
    head.append(['宏平均',*np.mean([r[1:] for r in head],axis=0).tolist()])
    differences.append(['宏平均',*means[:4],means[5],means[6]])
    fail=OUT.parent/'face_boundary_witness_20261201'
    excluded=Counter()
    for f in fail.glob('*/*/*/fresh/batches/*.json'):
        s=read(f);excluded.update(batches=1,calls=len(s['reqs']),seconds=s['seconds'])
    fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    names=list(PAIRS);pos=np.arange(6)
    for k,(idx,label,col) in enumerate([(3,'Strongest matched 25%','#197777'),(4,'Full single view','#be642f')]):
        ax[0].bar(pos+(k-.5)*.32,[r[idx] for r in head[:-1]],.31,label=label,color=col)
    ax[0].axhline(0,color='#333',lw=.8);ax[0].set_xticks(pos,names)
    ax[0].set_ylabel('HOTA difference (points)');ax[0].set_title('Full natural-stream verification')
    ax[0].legend(frameon=False,fontsize=8)
    keys=('PERIPHERAL','LOCAL','HALF','LEARNED')
    for k,label in zip(keys,['Peripheral only','Only sampled residual','Fixed half correction','Online learned correction']):
        ax[1].plot(pos,[shrink[p]['metrics']['ALL'][k][5] for p in names],marker='o',label=label,lw=1.5)
    ax[1].set_xticks(pos,names);ax[1].set_ylabel('GT count RMSE (people)');ax[1].set_title('One fixation per probe list')
    ax[1].legend(frameon=False,fontsize=8)
    for a in ax:
        a.spines[['right','top']].set_visible(False)
    name='face_witness_findings_20261201'
    fig.savefig(PUBLIC/(name+'.png'),dpi=170);plt.close(fig)
    s=active['results']['KITTI全部/C2'];s5=active['results']['KITTI全部/C5']
    counts=tot['BOUNDARY'];original=tot['ORIGINAL']
    natural=full['total'];held=[]
    for p in names:
        single=shrink[p]['metrics']['ALL'];d=probe[p]['metrics'];fb=shrink[p]['feedback'][1]
        held.append([p,risk[p]['RECURSIVE']['independent_draws'],fb[1]/fb[0],single['LEARNED'][5]-single['HALF'][5],
                     probe[p]['mean_alpha_paid'],d['LEARNED']['all'][5]-d['HALF']['all'][5]])
    q=min(held,key=lambda r:r[2])[2];z=max(held,key=lambda r:r[2])[2]
    findings=[
        '# 一次注视能纠正一个身份，何时能据此修正整句人数？',
        f'全量 25% 问答复核得到 {full["mean"][3]:.3f} HOTA，原视觉 {full["mean"][0]:.3f}。相对最强同费蒸馏的六向平均差为 {head[-1][3]:+.3f}，相对 100% 单框为 {head[-1][4]:+.3f}，相对 100% 双视野为 {head[-1][5]:+.3f}。本轮未达第一档。新发生的同费中央凹选人先导相对原选人、同一复核规则为 {means[1]:+.3f}。',
        table(['方向','原视觉','跨身份复核','较最强同费','较满费单框','较满费双视野'],head),
        '![全量 HOTA 与独立探针的人数误差](face_witness_findings_20261201.png)',
        '## 拆开能看见、能认对、能推广三个环节',
        f'已有 14,038 个真实回答，7,002 个支持批中有 5,557 个在另一物理身份上得到检验。新旧名单对实问身份产生非零教师损失差的只有 946 批。由教师决定哪些人数提议向其他未问人传播，净结果 {oracle["learned"]:+d} 行。事后仅把见证者的答案换成该人的 GT，净结果 {oracle["perfect_witness"]:+d} 行。即使在所有可辨批直接用其他人的 GT 决定是否采纳，也只有 {oracle["oracle_visible"]} 行可恢复；放开到全部批次才有 {oracle["oracle_global"]:,} 行。这是一次局部更改的离线正确行数。全序列 HOTA 见上表。',
        '在同一首次回访状态的两份反事实中，原后续流仅 5 批、替换后续流仅 2 批具有不同的硬预报。两份后续流相关，应分开解释。观察者之间标签相关，两个不同 ID 也不能保证教师误差独立。[受控首次回访](face_count_witness_fork_20261201.md) · [全量与配对区间](face_count_witness_20261201.md) · [局部可达上限](face_count_witness_ceiling_20261201.md)',
        '## 把中央凹移向两个假设有分歧的人',
        table(['方向','定向并复核','较原选人并复核','只换选题','同流复核贡献','较最强同费','较满费单框'],differences),
        f'先导六方向各两视频。另以全部四个 KITTI 视频合并，C2 原选人并复核 {s["metrics"]["ORIGINAL"]["VALIDATED"]["HOTA"]:.3f}、定向并复核 {s["metrics"]["BOUNDARY"]["VALIDATED"]["HOTA"]:.3f}；C5 分别为 {s5["metrics"]["ORIGINAL"]["VALIDATED"]["HOTA"]:.3f}、{s5["metrics"]["BOUNDARY"]["VALIDATED"]["HOTA"]:.3f}。16 个单元两种策略各花 {counts["calls"]:,} 个逻辑名额。改选 {counts["replaced"]} 次，可辨批由 {original["informative"]} 变为 {counts["informative"]}。两套策略合计实增教师样本 {sum(t.get("new_physical",0) for t in tot.values()):,}，实测前向合计 {sum(t.get("forward_s",0) for t in tot.values()):.1f} 秒。其余复用与每项耗时见机器表。原图冷启动速度不由这项实验推断。',
        '先导只用冻结学生 PCD 与原冻结 2B，不需要外加教师。148 单元自然流复用了历史外观输入，两项的绝对 HOTA 受输入和视频范围影响，方向内差值才对应同一干预。[主动实问与全部对照](face_boundary_witness_20261201.md)',
        '## 三个创新来源如何围绕同一个误差工作',
        '人类视觉给出的约束是一次固定的高清注视只能看清有限的人。周边先给出名单，中央凹应去看两个假设预报不同、能改变决定的人。Foveated Reasoner 展示低清首看与后续高清取证的结合；本项目把取证动作留在冻结教师外。FOVEA 将采集视为序贯实验设计，启发我们衡量新注视是否真能区分名单。[Foveated Reasoner，ECCV 2026](https://arxiv.org/abs/2604.21079) · [FOVEA，ICML 2026](https://arxiv.org/abs/2605.01345)',
        '经典统计给出的约束是被主动挑中的人往往不代表所有人。用非零已知选中概率对教师与周边的误差进行差分修正，在数学契约与真实探针中均逐名单复现全量教师人数的期望。真实教师的误判和单次抽样的方差都在。跨模态二值复核论文也观察到内省与外部视觉取证的效果不同；这些论文未验证本项目的跨域跟踪效果。[主动统计推断](https://proceedings.mlr.press/v235/zrnic24a.html) · [视觉定位的二值复核](https://openaccess.thecvf.com/content/CVPR2025/papers/Liao_Can_Large_Vision-Language_Models_Correct_Semantic_Grounding_Errors_By_Themselves_CVPR_2025_paper.pdf)',
        f'RSI 的可测对象是冻结教师和学生之间能迁移到下一人的预报误差。学生的残差控制下一次中央凹的购买概率，教师实答校正周边预报和传播幅度。无 GT 地预报后续另一身份的残差，六方向的均方误差都降低（{q:.4f}～{z:.4f}）。同帧攒两问也验证了可识别二阶矩的数学等式。两种学权方案的 GT 人数 RMSE 均在六方向落后同费固定一半，对 RSI 独立贡献的精度主张仍缺乏支持。',
        table(['方向','逐帧独立抽数参考','不同 ID 残差预报 MSE 降低','单注视学权较固定 RMSE','双注视平均权重','双注视学权较固定 RMSE'],held),
        '独立抽数是同帧有放回、维持相同周边与选择概率时，平均均方误差低于仅周边预报所需的理论数；没有额外购买。C4 的探针有 15 个 Sports 片段、11 个原视频。全部探针均为旧单框软答，实际教师总数与真实目标数分别结算。[同费单注视](face_count_sampling_20261201.md) · [精确风险分解](face_count_sampling_risk_20261201.md) · [跨帧随机复核](face_count_shrink_20261201.md) · [同帧不同人](face_count_double_20261201.md) · [视频聚类区间](face_count_probe_intervals_20261201.md)',
        '## 精度目标对设计的约束',
        '既有全量 ORACLE 审计给出只保留当前视觉排序时，C3 对满费单框最多可增 13.984，C4 最多可增 13.754。要在两个 Sports 方向达到 +15，必须改变身份排序。即使可以用真值任意挑选固定候选，C3 和 C4 的上界分别只有 +17.938、+18.704，六方向等权上界为 +29.266。因此，在这套固定 tracker 和同一强基线下，逐域均 +20 和整体 +35 都超出已有上界；第一档的六向均值 +15 仍未被上界排除。上界没有测量冻结 2B 的真实能力。[固定候选和排序上界](face_count_ceiling_20261201.md)',
        '## 成本、修复与研究决定',
        f'首次主动先导的开关重用了父类 active 名，破坏了原选题。逐请求重放断言捕获偏差，失效目录独立保留；其中写盘的 {excluded["batches"]:,} 个批次、{excluded["calls"]:,} 个样本、{excluded["seconds"]:.1f} 前向秒作为作废实验开销另记。修正字段后先在 C2/0005 逐条复现 473 次历史付款、全部视觉预测，再独立生成 32 份有效收据、封存后执行 128 项官方评测。首次受控分支诊断还捕获了与父类重名的审计字段，改用独立名称后重新验证 48 份历史预测。概率实验额外检查访问旧探针 GT 标签会被拒绝，重放六方向的两套封存摘要完全相同。',
        '目前有支持的是跨身份残差具有预测力、主动改变取证位置能检验人数假设。整体收益尚不足以支撑三项独立正贡献。后续优先弄清冻结教师误差能否由另一个实际可获取的视觉量判别，以及修正究竟该持续到哪一个物理身份、哪一段时间；首档精度通过后再补齐整套预算曲线与消融。所有目标视频均曾用于开发。']
    ranking_path=PUBLIC/'face_boundary_rank_20261201.json'
    rank_summary={}
    if ranking_path.is_file():
        ranks=read(ranking_path)['results']
        counts_rows=[]
        for pair in PAIRS:
            trial=ranks['先导/'+pair]
            group={}
            for tag,r in trial.items():
                first=r['new_at_opp']-r['opp']
                second=r['new']-r['opp_at_new']
                group[tag]=first>0 and second>0
                counts_rows.append([pair,tag,first,second,r['rank'],r['count']])
            rank_summary[pair]=group
        findings.extend(['## 双向等人数下的纯排序',
            table(['方向','配对对照','对照人数下排序差','定向人数下排序差','平均排序贡献','平均数量贡献'],counts_rows),
            '这里固定每帧每句的真实输出数互换排序，两种次序平均分解总 HOTA 差。原始四格、全部四视频 KITTI 和封存摘要见[完整排序分解](face_boundary_rank_20261201.md)。'])
    natural_swap=result('face_natural_swap')['results']
    views=result('face_adjacent_view')['results']
    persisted=result('face_swap_memory')['results']
    stats=[];total=Counter()
    for pair in PAIRS:
        total.update(natural_swap[pair])
        row=natural_swap[pair];sw=persisted[pair]
        prev=sw['metrics'];w=views[pair+'/NATIVE/FRAMEBOX']
        stats.append([pair,w['correct'],w['harm'],row['both'],row['queried_nontrivial'],
                      sw['evidence'].get('PERSIST_later_net',0),round(prev['PERSIST']['HOTA']-prev['NATIVE']['HOTA'],6)])
    findings.extend(['## 排序反馈有多大，现有预算为什么看不到它',
        table(['方向','探针全景换对','探针全景换错','实问两侧','实问此句时非平凡截点','以后帧净正确成员','完整官方纯排序 HOTA 差'],stats),
        f'全景与单人裁剪都各用两个身份的回答。原生人数截点 C3 全景 63 次换对、11 次换错，C4 为 24/1。额外要求局部和全景都支持才交换，把 C3 的有效交换改为 53/5，核查成本也加倍。当前正式流在 {total["queried_nontrivial"]:,} 个有实问且可换人的句–帧中只在 {total["both"]} 个同时测到了两边。正式教师与旧全景探针的输入不同。',
        '把确实问过的两人的相对次序沿同一两个物理 ID 延续，六个方向的 HOTA 点估计均比冻结原生略高，六向均值 21.85394→21.85931，增益 +0.00537。C3、C4 的原视频聚类 95% 区间分别为 [+0.00120,+0.01014] 与 [+0.00168,+0.02479]；两个 Dance 区间下界均为零。该读出有意锁定原生人数，只证明少量具体身份关系能过帧，不构成相对强 KD 的六向优势。[同人数、三种视角](face_adjacent_view_20261201.md) · [正式流覆盖率](face_natural_swap_20261201.md) · [148 单元的身份关系延续](face_swap_memory_20261201.md)',
        '下一轮要检验的是独立的选题效应。周边先明确哪两个身份处在名单边缘，中央凹在同一视频内有机会时依次测两侧；经典方法只在已测的两个 ID 间维持带方向的比较，最多持续至一方离开；反馈能否被后续付费测量推翻，将决定下一次回看或探索新身份。应同时检验被挤掉的提问和原强排序下的增益。现有数据支持这一直接身份假设的可测性，尚不足以把它列为最终方法。'])
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(findings)+'\n')
    atomic_json(PUBLIC/(name+'.json'),dict(full=head,active=differences,probe=held,excluded=dict(excluded),
        master=file_sha(OUT/'before_eval.json'),pilot_totals=tot,reciprocal_rank_wins=rank_summary,
        fair_single_full_delta=head[-1][4],first_tier_met=False))


if __name__=='__main__':main()
