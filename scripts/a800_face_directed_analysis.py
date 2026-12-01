"""Independent post-seal scoring of information supplied by real second looks."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.a800_face_directed_revisit import ARMS,OUT,PUBLIC,read,file_sha,atomic_json,sample,PAIRS,table
from scripts.a800_face_delayed_diagnose import Truth


def audit(c):
    p,v=c['pair'],c['evaluated_video']
    labels=Truth(c['target'],v);answers={}
    def true(q,f):
        if (q,f) not in answers:answers[q,f]=labels.matches(q,f)
        return answers[q,f]
    records={}
    for a in ARMS:
        d=OUT/a/p/v;counts=Counter()
        for event in read(d/'events.json'):
            for r in event['repeat']:
                f=event['frame'];q,tr=r['q'],r['track']
                actual=float(tr in true(q,f))
                old,new,s,w=r['old'],r['answer'],r['source'],r['w']
                old_correct=(old>.5)==actual
                new_correct=(new>.5)==actual
                counts.update(n=1,old_correct=int(old_correct),new_correct=int(new_correct),
                    fixed_error=int(not old_correct and new_correct),added_error=int(old_correct and not new_correct),
                    confidence_delta=(old-actual)**2-(new-actual)**2,
                    feedback_teacher_gain=(.5*(s+old)-new)**2-((1-w)*s+w*old-new)**2,
                    feedback_GT_gain=(.5*(s+old)-actual)**2-((1-w)*s+w*old-actual)**2)
        records[a]=dict(counts)
    return p,v,records


def main():
    seal=read(OUT/'before_GT.json')
    assert len(seal['units'])==36 and all(file_sha(Path(d)/'sealed.json')==h for d,h in seal['units'].items())
    agg=defaultdict(Counter);units={}
    with ProcessPoolExecutor(6) as workers:
        for p,v,group in workers.map(audit,sample()):
            units[p+'/'+v]=group
            for a,c in group.items():agg[p+'/'+a].update(c)
    parent=read(PUBLIC/'face_directed_revisit_20261201.json')['results']
    rows=[];cost=[];repaired=[]
    for p in PAIRS:
        k=lambda a,m:parent[p][a]['metrics'][m]['HOTA']
        gain=k('RSI','CONFIRMED')
        repaired.append([p,k('PARENT','VISUAL'),k('PARENT','CARRY'),k('FIXED','CONFIRMED'),gain,
                         gain-k('PARENT','VISUAL'),gain-k('RSI','CARRY'),gain-k('FIXED','CONFIRMED')])
        for a in ARMS:
            x=agg[p+'/'+a];n=x['n']
            stats=parent[p][a]['cost']
            rows.append([p,a,n,x['fixed_error'],x['added_error'],x['old_correct'],x['new_correct'],
                         *[x[key]/n if n else '—' for key in ('confidence_delta','feedback_teacher_gain','feedback_GT_gain')]])
            cost.append([p,a,stats['calls'],stats['hits'],stats.get('changed',0),stats.get('adaptive_disagrees',0),
                         stats.get('confirmed_rows',0),stats['forward_seconds']])
    means=np.mean([a[1:] for a in repaired],axis=0).tolist()
    full=read(PUBLIC/'face_set_findings_20261201.json')
    refresh=read(PUBLIC/'face_student_refresh_20261201.json')
    source_rows=[[p,refresh[p]['dense_time']/refresh[p]['timing']['wall_s'],refresh[p]['held']['HOTA']-refresh[p]['dense']['HOTA']] for p in ('C1','C2','C3')]
    name='face_route1_evidence_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(revisit_by_unit=units,revisit_summary=agg,main_pilot_mean=means,
        full_mean=full['mean'],pilot_cost=cost,refresh=source_rows,seal=file_sha(OUT/'before_GT.json')))
    sections=['# 全量结果之后，回访同一身份值不值得',
        f'全量 25% 实验的递归注视与名单记忆为 39.173 HOTA，原视觉 39.723，最强同预算蒸馏 38.581，最强满预算蒸馏 44.925。全量归因发现，已询问的身份、受名单联动的其他身份及跨帧记忆具有不同的后果。随后在固定的 12 个方向–视频上独立支付三条新的教师流，全部使用冻结学生自己的 PCD。主读出的六方向先导均值为 {means[3]:.3f}，较原父注视原视觉 {means[4]:+.3f}，较同流直接沿用旧答 {means[5]:+.3f}，较固定价值回访 {means[6]:+.3f}。全量与先导采用不同视频分母和外观输入。',
        '## 三个思想如何在一次决策中相连',
        '人类对象记忆启发模型保持物理身份连续，用周边信息定位有争议的对象，以中央凹重新查看。经典决策算法把“旧教师仍有效”和“当前源模型更可信”写成对同一问题的两个预报，根据两者分歧来分配一个已有提问名额。第二次真实答复给出了预报前已登记的检验，递归模块据此调整下次回访的位置。冻结教师与学生共享证据，学生与教师的权重保持冻结。递归改变了多少问题、是否提高 HOTA 由下表区分。',
        '[视觉采样，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Debnath_LLMind_Bio-inspired_Training-free_Adaptive_Visual_Representations_for_Vision-Language_Models_CVPR_2026_paper.html) · [对象记忆的行为实验](https://pubmed.ncbi.nlm.nih.gov/1582172/) · [集合 F1 的贝叶斯决策](https://www.jmlr.org/papers/v15/waegeman14a.html) · [验证反馈与在线专家选择，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/592729d610953abb6d16065773316d00-Abstract-Conference.html)',
        '## 预定 12 单元的正式先导',table(['方向','父注视原视觉','父注视旧答沿用','固定回访两次确认','递归回访两次确认','较父视觉','较同流旧答','较固定回访'],repaired+[['六方向等权',*means]]),
        '## 同一物体的第二次真实回答',
        '只统计先前教师答复与当前源模型仍冲突、后来在同一物理 ID 上实际再次付费的样本。旧、第二次答复使用同一时刻的事后 GT。最后两列在完全相同的真实复核样本上比较固定和递归的预报，正值表示平方误差降低。主动选中的样本存在选择偏差。两次测量来自不同帧、相同冻结教师，同类识别错误可能相关。',
        table(['方向','策略','实问复核','第二答改对','第二答改错','旧答正确','第二答正确','第二答 GT Brier 改善','递归预报教师改善','递归预报 GT 改善'],rows),
        table(['方向','策略','实问','恢复命中','替换原题','递归与固定预选有别','确认翻转行','教师前向秒'],cost),
        '## 原图与时间',
        table(['单视频方向','学生刷新加速','原生 HOTA 变化'],source_rows),
        '三视频原图导出的完整学生 PCD 与封存值在 373,259 行全部相同，源 margin 的符号全部一致。稀疏刷新仍需读取短时历史图像，上表包含这部分真实工作。25% 全量策略从预计算输入开始的耗时与从原图开始的学生耗时分别实测。严格整链路速度仍需在同次运行中串接学生、教师和读出核验。完整名单实验的速度也不能转借给本次付费回访先导。全部目标验证视频已用于开发。',
        '[148 单元及同预算、满预算对照](face_set_findings_20261201.md) · [先导全部读出](face_directed_revisit_20261201.md) · [全量精确率与召回切面](face_set_slices_20261201.md) · [原始图像刷新](face_student_refresh_20261201.md) · [数据与每视频计数](face_route1_evidence_20261201.json)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(sections)+'\n')
    print(means,flush=True)


if __name__=='__main__':main()
