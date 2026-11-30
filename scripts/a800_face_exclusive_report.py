"""Post-seal causal witness diagnostics and official six-direction paired comparison."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.a800_face_exclusive_witness import OUT,VISUAL,READOUTS,PAIRS,PUBLIC,cases,subset_metadata,mask_from_seal,file_sha,read,atomic_json
from scripts.a800_face_shared_scene_report import task,metrics
from scripts.a800_face_stream25_report import hota,official
from scripts.a800_face_measurement_tables import table,ci
from scripts.a800_face_stay_switch_analysis import labels


def unit(group):
    target,v,dirs=group
    md=subset_metadata(target,v);_,truth=labels(md,target,v)
    out={}
    for p in dirs:
        d=OUT/p/v;s=read(d/'sealed.json');baseline=mask_from_seal(VISUAL/p/v/'VISUAL',md)
        fb=read(d/'feedback.json');assert file_sha(d/'feedback.json')==s['files']['feedback.json']
        a=Counter(calls=s['calls'],verified=len(fb),baseline_fp=int((baseline&~truth).sum()),baseline_tp=int((baseline&truth).sum()))
        a['prequential_gain']=sum((1-r['y'])**2-(1-r['weight_before']*r['strength']-r['y'])**2 for r in fb)
        for k in READOUTS:
            kept=mask_from_seal(d/k,md);deleted=baseline&~kept
            assert not (kept&~baseline).any() and int(deleted.sum())==s['deleted'][k]
            a[k+'_FP_removed']=int((deleted&~truth).sum());a[k+'_TP_lost']=int((deleted&truth).sum())
        out[p]=dict(a)
    return v,out


def report():
    m=read(OUT/'before_GT.json');ev=read(OUT/'official_eval.json');assert ev['total_tasks']==592
    assert all(file_sha(Path(p)/'sealed.json')==h for p,h in m['units'].items())
    groups=defaultdict(list)
    for c in cases():groups[c['target'],c['evaluated_video']].append(c['pair'])
    with ProcessPoolExecutor(12) as pool:units=list(pool.map(unit,[(t,v,ps) for (t,v),ps in groups.items()]))
    ctrl=read(PUBLIC/'face_rank_stream_20261201.json')['results']
    results={};main=[];diag=[];detail=[]
    for p in sorted(PAIRS):
        videos=sorted(v for v,us in units if p in us);counts=Counter()
        for _,us in units:
            if p in us:counts.update(us[p])
        tasks={k:[task(OUT/p/v,k) for v in videos] for k in READOUTS}
        tasks['VISUAL']=[task(VISUAL/p/v,'VISUAL') for v in videos]
        fields={k:metrics(ts) for k,ts in tasks.items()}
        stats={k:np.stack([official([t]) for t in ts]) for k,ts in tasks.items()}
        names,idx=np.unique([v.split('_c')[0] if p in ('C3','C4') else v for v in videos],return_inverse=True)
        weights=np.eye(len(names))[np.random.RandomState(0).randint(len(names),size=(2000,len(names)))].sum(1)[:,idx]
        h={k:float(hota(a.sum(0))) for k,a in stats.items()}
        assert all(abs(h[k]-fields[k]['HOTA'])<1e-9 for k in h) and h['HALF']==h['VISUAL']
        bs={k:hota(np.einsum('ij,jkl->ikl',weights,a)) for k,a in stats.items()} if p not in ('C2','C5') else {}
        comparisons={}
        for x,z in [('SAME','VISUAL'),('HISTORY','VISUAL'),('RSI','VISUAL'),('RSI','HISTORY')]:
            comparisons[x+' minus '+z]=dict(delta=h[x]-h[z],ci=np.percentile(bs[x]-bs[z],[2.5,97.5]).tolist() if bs else None)
        c=ctrl[p];matched=c['metrics'][c['best']]['HOTA'];full=c['metrics'][c['full']]['HOTA'];single=c['metrics']['25/SINGLE']['HOTA']
        results[p]=dict(metrics=fields,controls=dict(single=single,matched=matched,full=full),comparisons=comparisons,counts=dict(counts))
        main.append([p,h['VISUAL'],*[h[k] for k in READOUTS],h['RSI']-h['VISUAL'],ci(comparisons['RSI minus VISUAL']['ci']),
                     h['RSI']-single,h['RSI']-matched,h['RSI']-full])
        for k in READOUTS:
            fp,tp=counts[k+'_FP_removed'],counts[k+'_TP_lost']
            diag.append([p,k,counts['calls'],counts['verified'],counts['prequential_gain']/counts['verified'] if counts['verified'] else '无复核',fp,tp,fp/max(1,counts['baseline_fp']),tp/max(1,counts['baseline_tp'])])
            detail.append([p,k,*[fields[k][f] for f in ('HOTA','DetA','AssA','IDF1','IDSW')]])
    means={k:float(np.mean([d['metrics'][k]['HOTA'] for d in results.values()])) for k in ('VISUAL',*READOUTS)}
    atomic_json(PUBLIC/'face_exclusive_witness_20261201.json',dict(results=results,means=means,root=str(OUT),seal=file_sha(OUT/'before_GT.json'),
            evaluation=ev,calls=m['calls'],generation_seconds=m['generation_wall_seconds']))
    (PUBLIC/'face_exclusive_witness_report_20261201.md').write_text('\n\n'.join([
        '# 保住原动作以后，互斥属性能补多少',
        f'全部 148 单元、3,506 条表达序列。原 VISUAL 六方向 {means["VISUAL"]:.3f}，同帧互斥 {means["SAME"]:.3f}，同人历史互斥 {means["HISTORY"]:.3f}，经实际后续核查的递归读出 {means["RSI"]:.3f}。HALF 在每个帧、句、人上逐行重现 VISUAL。六方向比较均使用同一批 14,038 个真实已付费整句回答；新增教师调用 0，生成 GT 打开 0 次。',
        table(['方向','VISUAL',*READOUTS,'RSI−VISUAL','95% CI','RSI−同费单框','RSI−强同费','RSI−强满费'],main),
        table(['方向','方法','调用','后续复核','复核Brier改善/问','正确删FP','损失TP','覆盖原FP比例','损失原TP比例'],diag),
        table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW'],detail),
        '正负行基于官方 GT 的同帧固定候选一对一匹配，TrackEval 单列。独立复核只计首次，采用下一次真实软答案评分，同一教师的相关错误仍可能持续。两种校准器不能跨物理 ID 转移语义。Dance 按视频、Sports 按原录像配对抽样 2,000 次；KITTI 仅点估计。候选和评测协议相同，绝对预算与速度以原时钟为准。全数据作为 DEV。[注册方案](face_exclusive_witness_protocol_20261201.md) · [机器表](face_exclusive_witness_20261201.json)'])+'\n')
    print(means,flush=True)


if __name__=='__main__':report()

