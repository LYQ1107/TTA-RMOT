"""Present the official rankings, fixation attribution, and measured timing boundaries."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_set_checks import OUT,PUBLIC,TARGETS
from scripts.a800_face_set_online import PAIRS, read, file_sha, atomic_json, CONTROLS
from scripts.a800_face_set_public_inputs import OUT as RAW


def main():
    main=read(PUBLIC/'face_set_online_20261201.json')['results']
    student=read(PUBLIC/'face_set_student_20261201.json')
    audit=read(PUBLIC/'face_set_edit_audit_20261201.json')['by_direction']
    cold=read(PUBLIC/'face_set_cold_20261201.json')
    cold_acc=read(PUBLIC/'face_set_cold_accuracy_20261201.json')
    prefix=read(PUBLIC/'face_set_prefix_20261201.json')
    primary='RECURSIVE/MEMORY'
    dirs=list(main)
    scores=[];edits=[];time_rows=[];raw_rows=[]; raw_data={}
    wins=[0,0,0,0];positive_order=[]
    for p in dirs:
        h=lambda k:main[p]['metrics'][k]['HOTA']
        cur=h(primary);matched=max(h('25/'+k) for k in CONTROLS);full=max(h('100/'+k) for k in CONTROLS)
        diff=[cur-h('ORIGINAL/VISUAL'),cur-matched,cur-full,cur-h('100/SINGLE')]
        wins=[n+int(x>0) for n,x in zip(wins,diff)]
        scores.append([p,h('ORIGINAL/VISUAL'),h('FIXED/MEMORY'),cur,*diff])
        positive_order.append(all(cur>h('RECURSIVE/'+k+'_AT_P') and h('RECURSIVE/P_AT_'+k)>h('25/'+k) for k in CONTROLS))
        e=[]
        for o in ('paid_id','other_id','memory'):
            counts=audit[p+'/RECURSIVE/'+o]
            e.append(sum(counts.get(k,0)*s for k,s in [('recovered',1),('removed_FP',1),('lost',-1),('new_FP',-1)]))
        edits.append([p,*e,sum(e)])
    avg=np.mean([r[1:] for r in scores],axis=0).tolist()
    names=['原视觉','固定注视+记忆','递归注视+记忆','较原视觉','较最强同费','较最强满费','较满费单框']
    for p in TARGETS:
        c=cold[p]
        for a,row in c.items():
            time_rows.append([p,a,row['calls'],row['fit_s'],row['wall_s'],row['wall_s']/c['RECURSIVE']['wall_s'],cold_acc[p+'/'+a]['fresh_HOTA']])
        raw=read(RAW/p/'raw_cost.json')
        raw_data[p]=raw
        headroom=[c[a]['wall_s']-2*c['RECURSIVE']['wall_s'] for a in ('SINGLE','FACE')]
        raw_rows.append([p,raw['rows'],raw['wall_seconds'],raw['pcd_exact_rows'],raw['official_margin_sign_changes'],*headroom])
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.6),layout='constrained')
    bits=np.array([r[1:] for r in scores])
    for j,(tag,color) in enumerate([('Original gaze','#707984'),('Fixed gaze + memory','#17746f'),('Recursive gaze + memory','#bd502b')]):
        axes[0].plot(dirs,bits[:,j],marker='o',label=tag,color=color,linewidth=1.6)
    axes[0].set_ylabel('Official HOTA');axes[0].legend(fontsize=8,frameon=False)
    xs=np.arange(len(dirs))
    axes[1].bar(xs-.18,bits[:,4],.36,color='#17746f',label='Against best 25% KD')
    axes[1].bar(xs+.18,bits[:,5],.36,color='#bd502b',label='Against best 100% KD')
    axes[1].axhline(0,color='black',lw=.7);axes[1].set_xticks(xs,dirs)
    axes[1].set_ylabel('Paired HOTA difference');axes[1].legend(fontsize=8,frameon=False)
    for ax in axes:ax.grid(axis='y',alpha=.18)
    fig.savefig(PUBLIC/'face_set_findings_20261201.png',dpi=170);plt.close(fig)
    sections=['# 全量真实注视、对象记忆和从原图开始的成本',
        f'25% 预算下，递归注视与成员纠错的六方向等权 HOTA 为 {avg[2]:.3f}。相对原视觉读出 {avg[3]:+.3f}（{wins[0]}/6 方向胜出），相对各方向最强同费蒸馏 {avg[4]:+.3f}（{wins[1]}/6），相对最强满费蒸馏 {avg[5]:+.3f}（{wins[2]}/6）。相对满费单框的六向差为 {avg[6]:+.3f}。三项同费对照的双向等人数比较均严格为正的方向有 {sum(positive_order)}/6。',
        '![六方向官方 HOTA 及配额对照](face_set_findings_20261201.png)',
        table(['方向',*names],scores+[['六方向等权',*avg]]),
        '## 观察、推断与递归各影响了什么',
        f'固定与递归使用相同的名单决策器。单独改变注视策略的平均差值为 {avg[2]-avg[1]:+.3f}。下表比较同一条递归轨迹上成员纠错与原视觉输出，单位为固定候选上多判对的行数。该计数对长轨迹加权，与 HOTA 的单位不同。正负结果分别保留。',
        table(['方向','当前付费身份','被联动的其他身份','跨帧记忆','合计'],edits),
        '## 额外外观编码器',
        table(['方向','原方案 HOTA','仅 FlexHook PCD','差值','实问'],[[p,student[p]['original']['HOTA'],student[p]['student']['HOTA'],student[p]['student']['HOTA']-student[p]['original']['HOTA'],student[p]['calls']] for p in TARGETS]),
        '每方向各一个预先固定的视频，教师相同。全量主表仍依赖冻结 DINOv2 ViT-B/14 描述符；三视频结果只检验独立视觉编码器的影响。',
        '## 同卡零回答缓存与原图成本',
        table(['方向','臂','教师样本','适配或拟合秒','含加载墙钟秒','较递归耗时','同次运行 HOTA'],time_rows),
        '前表从预计算的公用特征开始。下面另用原始图像、候选和源 checkpoint 导出全部 FlexHook PCD 与 margin，列出与封存输入的一致性。两次实验并未逐帧串接。最后两列为简化串行模型达到 2× 加速所能容纳的公共时间 B−2M，B 和 M 分别是上表的基线和主方法耗时。不同卡和不同负载下的原图耗时仅供比较，不能相加冒充同次端到端实测。',
        table(['方向','查询–观测数','原图至学生特征秒','完全相同的 PCD 行','源 margin 符号不同','单框 2× 余量秒','双视野 2× 余量秒'],raw_rows),
        '## 范围和恢复',
        f'覆盖全部 148 个方向–视频与 3,506 个表达序列。预测先封存，再由独立进程运行官方评测。另在 {len(prefix)} 个半视频截断流核对问前预测和全部三类读出。源图测试初次缺少 wordninja，使用项目独立目录补入 2.0.0 后再运行。三视频外观检查首次汇总早于全量参考的官方结果，已保留预测并在参考完成后汇总。',
        '[三项来源与设计](face_set_transfer_20261201.md) · [全量矩阵与配对区间](face_set_online_20261201.md) · [纠错逐类分析](face_set_edit_audit_20261201.md) · [冷启动精度](face_set_cold_accuracy_20261201.md) · [机器记录](face_set_findings_20261201.json)']
    (PUBLIC/'face_set_findings_20261201.md').write_text('\n\n'.join(sections)+'\n')
    atomic_json(PUBLIC/'face_set_findings_20261201.json',dict(raw_costs=raw_data,mean=dict(zip(names,avg)),wins=wins,
        all_count_matched_positive=positive_order,timing_root=str(OUT),raw_root=str(RAW)))
    print(avg,wins,flush=True)


if __name__=='__main__':main()
