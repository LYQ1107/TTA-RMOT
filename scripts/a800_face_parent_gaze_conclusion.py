"""Combine before-registered decisions, paid costs and ranking controls without selecting a readout."""
from pathlib import Path
from statistics import mean
import numpy as np

from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_full_budget_fixed4800 import OUT as KDFULL
from scripts.a800_face_parent_gaze_full import OUT,PILOT,SEEN
from scripts.a800_face_measurement_tables import table,ci
from scripts.a800_face_stream25_report import official,hota


def run():
    f=read(PUBLIC/'face_parent_gaze_full_20261201.json')
    match=read(PUBLIC/'face_parent_gaze_countmatched_20261201.json')
    fullkd=read(PUBLIC/'face_full_budget_fixed4800_20261201.json')
    kin=read(KDFULL/'before_GT.json')
    old=read(PUBLIC/'face_chromatic_20261201.json')['results']['full']
    bound=read(PUBLIC/'face_fixed_mot_upper_bound_20261201.json')['results']
    rows=[];rank=[];final={};exposures=[]
    for p,data in sorted(f['results'].items()):
        m=data['metrics'];strong=data['strongest'];step=fullkd['results'][p]['metrics']
        compare=['FIXED4800_SOFT_KD_SINGLE_FULL','FIXED4800_SOFT_KD_FACE_FULL','FIXED4800_POOLED_FACE_FULL']
        best=max(compare,key=lambda k:step[k]['HOTA'])
        vids=data['videos']
        parents=[v.rsplit('_c',1)[0] if p in ('C3','C4') else v for v in vids]
        groups,idx=np.unique(parents,return_inverse=True)
        W=np.eye(len(groups))[np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))].sum(1)[:,idx]
        ls={v:t for t in kin['tasks'] for v in [t['video']] if t['pair']==p and t['method']==best}
        a=np.stack([official([dict(pair=p,video=v,method='LEARN',folder=str((PILOT if (p,v) in SEEN else OUT)/'active'/p/v/'LEARN'))]) for v in vids])
        b=np.stack([official([ls[v]]) for v in vids])
        d=float(hota(a.sum(0))-hota(b.sum(0)))
        assert abs(d-m['active/LEARN']['HOTA']+step[best]['HOTA'])<1e-10
        intr=np.percentile(hota(np.einsum('ij,jkl->ikl',W,a))-hota(np.einsum('ij,jkl->ikl',W,b)),[2.5,97.5]).tolist() if p not in ('C2','C5') else None
        low=m['active/LEARN']['HOTA']-m[strong]['HOTA']
        single=m['active/LEARN']['HOTA']-m['SINGLE']['HOTA']
        rank_info=match['results'][p]['contrasts']
        r1=rank_info[strong+' P@O−O'];r2=rank_info[strong+' P−O@P']
        rank.append([p,r1['delta'],ci(r1['interval']),r2['delta'],ci(r2['interval'])])
        vals=[old[p]['metrics']['replay/BASE']['HOTA'],m['reference/LEARN']['HOTA'],m['active/ALL']['HOTA'],m['active/LEARN']['HOTA'],m['SINGLE']['HOTA'],m[strong]['HOTA'],step[best]['HOTA'],low,d]
        rows.append([p,*vals]);exposures.append((data['cost']['active']['calls'],fullkd['results'][p]['budget']))
        final[p]=dict(primary=vals[3],previous=vals[0],contrast_same_cost_single=single,contrast_same_cost_best=low,
            contrast_full_cost_best=d,full_cost_cluster_interval=intr,rank_GTs_offline_only=rank_info,strongest25=strong,strongest100=best,
            max_possible_HOTA=bound[p]['any_selection_HOTA_upper'])
    avg=[mean(v) for v in zip(*(r[1:] for r in rows))]
    wins=sum(r[-2]>0 for r in rows);big=sum(r[-2]>=15 for r in rows)
    rows.append(['六方向等权',*avg])
    paid,sumfull=map(sum,zip(*exposures));assert paid==14038 and sumfull==55019
    docs=[('主实验、实际调用与区间','face_parent_gaze_full_report_20261201.md'),('反馈对教师与 GT 的前瞻性','face_parent_gaze_forecast_20261201.md'),('方向与查询类别的误差来源','face_parent_gaze_error_sources_20261201.md'),('独立视觉遮挡诊断','face_target_mask_report_20261201.md'),('三种同费对照的双向 CountMatched','face_parent_gaze_countmatched_report_20261201.md'),('全部满预算 KD','face_full_budget_fixed4800_report_20261201.md'),('两种均匀接口的真实请求重合度','face_uniform_interface_audit_20261201.md'),('研究过程、视觉生理与 2026 年文献','face_witness_synthesis_20261201.md'),('三段真实速度及精度','face_parent_gaze_full_budget_pilot_report_20261201.md')]
    paragraphs=['# 固定教师下的因果 RMOT：泛称核查研究结论',
        f'在已开发验证集全部 148 个方向–视频单元、3,506 个表达上，25% 配额定向核查+在线校准读出为 **{avg[3]:.3f} HOTA**。每方向等权，比三种同费 KD 中较强者均值 {avg[-2]:+.3f}，{wins}/6 领先；相对满预算最强 KD 为 {avg[-1]:+.3f}。逐方向同费增益达到 +15 的有 {big}/6。此统计固定使用在线校准版本，同时列出独立收集的全收与原动作校准。',
        table(['方向','上一轮因果','原颜色动作+校准','定向动作+全收','定向动作+校准','同费单框','同费三种最强','满预算三种最强','校准减同费最强','校准减满预算最强'],rows),
        f'六方向合计每个主方法或同费对照使用 {paid:,} 次真实教师判断，满预算 KD 每种视野 {sumfull:,} 次（主方法占 {paid/sumfull:.2%}）。普通 KD 均保留全部 9,352 维输入、4,800 步和原历史辅助数据。全量新动作与原颜色动作对照另行实际生成，封存之前目标 GT 打开为零。与 KD 相比，在线方法与对照的整视频上下文仍有差异。Dance 两个均匀视觉接口的请求与软答案逐行相同，源自原 FACE 的纯外观裁剪路由；这两列在 Dance 共享同一份视觉证据。',
        '## 主方案相对满预算最强 KD 的不确定性',
        table(['方向','满预算对照','差值','视频聚类 95% CI'],[[p,v['strongest100'],v['contrast_full_cost_best'],ci(v['full_cost_cluster_interval'])] for p,v in final.items()]),
        '## 双向严格等人数的身份排序',
        table(['方向','P@O−O','视频聚类 95% CI','P−O@P','视频聚类 95% CI'],rank),
        'O 为该方向同费三种 KD 中 HOTA 最高者，P 为定向核查+在线校准。正差表示在相同逐句逐帧人数下 P 的排序更好。主方法由集合延伸出的完整次序事先登记，按自身人数截断时原始预测逐行相同。KITTI 仅有 4 个验证视频；Dance 与 Sports 按来源视频 bootstrap 2,000 次、seed 0。',
        '## 三种启发各自经受了什么检验',
        '1. 人类视觉中的相对颜色与个体注意，引出按同一身份的衣着区域、周围背景和同帧错配取证。Sports 两方向出现可复核的像素归属收益，C1 的颜色人数会过量。\n2. 经典集合包含关系让已选子句为同一人的泛称提供证据；等人数对照证实 C4 的早期 10.331 分恢复大部分来自人数。\n3. 双模型协同让冻结教师付费验证上一可见时刻的具体分歧，由贝叶斯比例的预期变化决定下一次注视。表中“定向动作+校准”与“原颜色动作+校准”比较动作，“定向动作+全收”与“定向动作+校准”比较反馈读出。不能把全收的效果记为校准的贡献。',
        '这批结果从既有失败和开发集归因出发，包含正、零和负差。尚未由所测 25% 配额建立“各方向与整体领先 +15～+20”、新方法三域同机冷启动提速 2～5 倍及三项独立正贡献。其余预算与最终定型方案的完整消融保留为独立验收。', ' · '.join('['+label+']('+path+')' for label,path in docs)]
    atomic_json(PUBLIC/'face_parent_gaze_conclusion_20261201.json',dict(results=final,full_budget_each=sumfull,quarter=paid,mean_HOTA=avg[3],
        same_cost_delta=avg[-2],full_cost_delta=avg[-1],wins=wins,at_least15=big))
    (PUBLIC/'face_parent_gaze_conclusion_20261201.md').write_text('\n\n'.join(paragraphs)+'\n')


if __name__=='__main__':run()

