"""Official six-direction results for the strict PCD-only appearance reference."""
from collections import Counter
from pathlib import Path
import numpy as np

from scripts.a800_face_identity_edge import OUT, cases, verify, PAIRS, read, file_sha, atomic_json
from scripts.a800_face_identity_edge_report import visual_cost
from scripts.a800_face_pair_visual_full import OUT as HISTORICAL
from scripts.a800_face_shared_scene_report import PUBLIC, KD, KD100, CONTROLS, task, metrics
from scripts.a800_face_stream25_report import official, hota
from scripts.a800_face_measurement_tables import table


def main():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    master=read(OUT/'parent_before_eval.json')
    assert len(master['units'])==len(master['tasks'])==148
    for path,sha in master['units'].items():
        folder=Path(path)
        assert file_sha(folder/'sealed.json')==sha
        s=verify(folder)
        if s.get('reference'):
            assert file_sha(Path(s['reference'])/'sealed.json')==s['reference_sha']
    official_jobs=evaluate_many(master['tasks'],max_workers=10)
    results={}
    rows=[]
    costs=[]
    intervals=[]
    total=Counter()
    for p in PAIRS:
        vids=sorted(c['evaluated_video'] for c in cases() if c['pair']==p)
        methods={'PCD':[task(OUT/'PARENT'/p/v,'BASE') for v in vids],
                 'HISTORICAL':[task(HISTORICAL/p/v,'VISUAL') for v in vids]}
        for tag,k in CONTROLS.items():
            methods['25_'+tag]=[task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
            if tag!='POOLED':
                methods['100_'+tag]=[task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
        values={m:metrics(ts) for m,ts in methods.items()}
        h={m:v['HOTA'] for m,v in values.items()}
        cost=Counter()
        for v in vids:
            u=read(OUT/'PARENT'/p/v/'sealed.json')
            cost.update(u['cost'])
            tokens,_,historical_seconds=visual_cost(OUT/'PARENT'/p/v,with_time=True)
            cost['visual_tokens']+=tokens
            cost['original_forward_s']+=historical_seconds
            cost.update(calls=u['calls'],episodes=u['episodes'],wall=u['wall'],fit=u.get('fit',0))
        assert cost['calls']==cost['journal_replay']+cost['restored']+cost['new_physical']
        total.update(cost)
        primary=h['PCD']
        rows.append([p,primary,h['HISTORICAL'],primary-h['HISTORICAL'],primary-max(h['25_'+tag] for tag in CONTROLS),
                     primary-h['100_SINGLE'],primary-h['100_FACE'],values['PCD']['DetA'],values['PCD']['AssA'],values['PCD']['IDF1']])
        costs.append([p,len(vids),*[cost[k] for k in ('episodes','calls','visual_tokens','journal_replay','restored','new_physical','forward_s','original_forward_s','fit','wall')]])
        ci={}
        if p not in ('C2','C5'):
            groups=sorted({v.rsplit('_c',1)[0] for v in vids})
            idx=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            def draws(ts):
                x=np.stack([sum(official([t]) for t in ts if t['video'].rsplit('_c',1)[0]==g) for g in groups])
                return hota(x[idx].sum(1))
            original=draws(methods['PCD'])
            for m in methods:
                if m=='PCD':
                    continue
                ci[m]=np.percentile(original-draws(methods[m]),[2.5,97.5]).tolist()
                intervals.append([p,m,len(groups),*ci[m]])
        results[p]=dict(videos=vids,metrics=values,ci=ci,cost=cost)
    assert total['episodes']==3506 and total['calls']==14038
    avg=np.mean([r[1:] for r in rows],axis=0).tolist()
    name='face_pcd_reference_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=results,means=avg,total=total,official=official_jobs,
                seal=file_sha(OUT/'parent_before_eval.json'),archive=str(OUT)))
    doc=['# 零额外大模型的全量原注视参照',
         f'148 个方向–视频、3,506 条查询、14,038 次逻辑注视。仅用冻结 FlexHook PCD 与冻结 2B 的六方向宏平均为 {avg[0]:.3f} HOTA，较历史外观流 {avg[2]:+.3f}，较三项同费对照中每个方向的最高者 {avg[3]:+.3f}，较满费单框 {avg[4]:+.3f}，较满费双视野 {avg[5]:+.3f}。',
         table(['方向','PCD','历史外观','更换外观和选题流','较最强同费','较满费单框','较满费双视野','DetA','AssA','IDF1'],rows+[['六向等权',*avg]]),
         '相同提问时钟下更换外观会改变问题、教师答案和后续状态。上表的配对差包含这一整条因果链。三项同费参照与两项满费参照均保留既有封存的满收敛权重与预算。',
         table(['方向','视频','查询','逻辑问数','视觉 token','历史实测复用','恢复','实测样本','本批新测前向秒','全部原始前向秒','本批适配输出秒','本批作业墙秒之和'],costs),
         '历史复用列为 16 个先前已有 PCD 原注视单元。其它 132 个的成本包含边界先导阶段已产生、此处复用的真实教师测量。全部原始前向秒追溯到每个实际视觉批的原始时间收据，含 KITTI 的两条已封存完整流；各次运行共享卡负载不同。上述成本以每个唯一单元为单位累计，跨报告不得再次相加。',
         table(['方向','PCD 减参照','源视频组数','2.5%','97.5%'],intervals),
         '按原视频配对聚类、2,000 次、seed 0，KITTI 四视频只报点估计。官方逐序列 TP 加权重算 HOTA。所有目标域作为 DEV。两档精度与新方法冷启动速度另行验收。',
         '[预注册](face_pcd_reference_protocol_20261201.md) · [各方向、开销、官方评估与封存 SHA](face_pcd_reference_20261201.json)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(doc)+'\n')
    print(avg,flush=True)


if __name__=='__main__':
    main()
