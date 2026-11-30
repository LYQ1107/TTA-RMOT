"""Official metrics and paid observations for the registered dual-view interaction arms."""
from collections import Counter
from pathlib import Path
import numpy as np

from scripts.a800_face_shared_scene import OUT, COMPLETE, worklist, CORE, POLICIES, READOUTS, PAIRS, read, atomic_json, file_sha
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_conditional_transfer import PUBLIC,KD,CONTROLS
from scripts.a800_face_full_budget_fixed4800 import OUT as KD100


def task(folder,method):
    return next(t for t in read(folder/'sealed.json')['tasks'] if t['method']==method)


def metrics(tasks):
    r=full_metrics(tasks)
    assert abs(aggregates(tasks)-r['HOTA'])<1e-9
    return r


def report():
    master=read(OUT/'before_GT.json')
    assert all(file_sha(Path(p)/'sealed.json')==h for p,h in master['units'].items())
    details={};controls={};main=[];cost=[];performance=[];means=[]
    for scope,pair in [('core',p) for p in PAIRS]+[('four','C2')]:
        vids=sorted({c['evaluated_video'] for policy,c in worklist() if c['pair']==pair and (scope=='four' or c['evaluated_video']==CORE[c['target']])})
        key=scope+'/'+pair
        baseline=metrics([task(COMPLETE/pair/v,'VISUAL') for v in vids])['HOTA']
        kd={}
        for code,kind in CONTROLS.items():
            for tag,root,part in [('25',KD,'MATCH25'),('100',KD100,'FULL')]:
                name='FIXED4800_'+kind+'_'+part
                kd[tag+code]=metrics([task(root/'units'/pair/v,name) for v in vids])['HOTA']
        matched=max(kd[k] for k in kd if k.startswith('25'))
        full=max(kd[k] for k in kd if k.startswith('100'))
        controls[key]=dict(original=baseline,kd=kd)
        details[key]={}
        for policy in POLICIES if scope=='core' else ('PARENT','FEEDBACK'):
            folders=[OUT/policy/pair/v for v in vids]
            units=[read(d/'sealed.json') for d in folders]
            per={r:metrics([task(d,r) for d in folders]) for r in READOUTS}
            args=[per[r]['HOTA'] for r in READOUTS]
            h=per['RSI']
            main.append([scope,pair,policy,baseline,matched,full,*args,h['HOTA']-baseline,h['HOTA']-matched])
            performance.append([scope,pair,policy,*[h[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            agg=Counter()
            for u in units:
                agg.update({k:u[k] for k in ('calls','new_calls','replayed','forward_seconds','seconds','images','visual_tokens','temporal_verifications')})
                agg.update(u['coverage'])
            audit=[r for d in folders for r in read(d/'feedback.json')]
            assert agg['temporal_verifications']==len(audit)
            forecast=lambda r:r['base']+r['before']*(r['scene']-r['base'])
            brier=None if not audit else float(np.mean([(.5-r['y'])**2-(forecast(r)-r['y'])**2 for r in audit]))
            cost.append([scope,pair,policy,agg['calls'],agg['replayed'],agg['images'],agg['visual_tokens'],agg['forward_seconds'],agg['seconds'],max(u['peak'] for u in units)/2**30,
                         100*agg['eligible']/agg['candidates'],len(audit),brier])
            details[key][policy]=dict(metrics=per,cost=dict(agg),feedback_Brier_gain=brier)
    for policy in POLICIES:
        rows=[r[3:] for r in main if r[0]=='core' and r[2]==policy]
        means.append(['六向先导','等权',policy,*np.mean(rows,0).tolist()])
    full=details['four/C2']
    e=read(OUT/'official_eval.json')
    calls=sum(read(Path(p)/'sealed.json')['calls'] for p in master['units'])
    atomic_json(PUBLIC/'face_shared_scene_20261201.json',dict(results=details,controls=controls,calls=calls,seal=file_sha(OUT/'before_GT.json'),evaluation=e,root=str(OUT)))
    (PUBLIC/'face_shared_scene_report_20261201.md').write_text('\n\n'.join([
        '# 单次冻结推理的全景读取与局部复核',
        f"完全相同的逐帧付款时钟，{len(master['units'])} 个策略–方向–视频单元，{calls:,} 个实际计划样本，{e['total_tasks']} 项独立官方 TrackEval。C2 四个完整视频 PARENT 的局部输出 {full['PARENT']['metrics']['LOCAL']['HOTA']:.3f}，反馈排序 {full['PARENT']['metrics']['RSI']['HOTA']:.3f}；FEEDBACK 动作的反馈排序 {full['FEEDBACK']['metrics']['RSI']['HOTA']:.3f}。全部 HOTA 用两条聚合路径复算。6 个方向的 core 各只有一个视频。",
        table(['队列','方向','动作','旧 VISUAL','旧同费最强','旧满费最强',*READOUTS,'RSI 减旧','RSI 减同费最强'],main+means),
        table(['队列','方向','动作','HOTA','DetA','AssA','IDF1','IDSW'],performance),
        table(['队列','方向','动作','逻辑样本','批次恢复样本','输入图数','视觉 token','累计 forward 秒','各视频循环累计秒','峰值 GiB','可作用比例 %','后续独立复核','对固定 .5 的 Brier 增益'],cost),
        'LOCAL 使用新图文序列下的真实局部答案，保持原固定视觉读出。SCENE、HALF、RSI 逐帧逐句与 LOCAL 等人数。四个真实动作独立从空状态运行。固定与递归的单因素读出要比较同一动作内的 HALF 与 RSI；选题作用要在同名读出下比较 FEEDBACK 与 FIXED。少量单元的方向点估计不能外推到 148 单元。',
        '每次真实样本在相同前缀观察之后又编码原始一个或两个视野。它只输出一次最终局部 Yes/No。旧 KD 与新输入的图数不同；各臂在共享 GPU 执行，此处累计时间用于记录花费，不能用它宣称同机无干扰加速。[预注册](face_shared_scene_protocol_20261201.md) · [机器表](face_shared_scene_20261201.json)'])+'\n')


if __name__=='__main__':report()

