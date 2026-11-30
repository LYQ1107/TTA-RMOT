"""Verify pooled official metrics and estimate paired changes by independent video."""
from pathlib import Path
import numpy as np
from scripts.a800_face_rank_stream import OUT, VISUAL, PUBLIC, PAIRS, READOUTS, cases, read, file_sha, atomic_json
from scripts.a800_face_shared_scene_report import task,metrics,KD,KD100,CONTROLS,table
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_measurement_tables import ci


def report():
    m=read(OUT/'before_GT.json');evaluation=read(OUT/'official_eval.json')
    assert len(m['units'])==148 and evaluation['total_tasks']==1036
    assert all(file_sha(Path(p)/'sealed.json')==h for p,h in m['units'].items())
    summary={};rows=[];detail=[];effects=[];controls=[]
    for p in sorted(PAIRS):
        videos=sorted(c['evaluated_video'] for c in cases() if c['pair']==p)
        methods={k:[task(OUT/p/v,k) for v in videos] for k in READOUTS}
        methods['VISUAL']=[task(VISUAL/p/v,'VISUAL') for v in videos]
        for tag,kind in CONTROLS.items():
            for part,root,suffix in [('25',KD,'MATCH25'),('100',KD100,'FULL')]:
                methods[part+'/'+tag]=[task(root/'units'/p/v,'FIXED4800_'+kind+'_'+suffix) for v in videos]
        vals={};stats={}
        for k,ts in methods.items():
            vals[k]=metrics(ts)
            vals[k]['rows']=sum(read(Path(t['folder'])/'predictions_seal.json')['prediction_rows'] for t in ts)
            stats[k]=np.stack([official([t]) for t in ts])
            assert abs(hota(stats[k].sum(0))-vals[k]['HOTA'])<1e-9
            detail.append([p,k,*[vals[k][f] for f in ('HOTA','DetA','AssA','IDF1','IDSW','rows')]])
        groups,idx=np.unique([v.split('_c')[0] if p in ('C3','C4') else v for v in videos],return_inverse=True)
        counts=np.eye(len(groups))[np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))].sum(1)[:,idx]
        bs={k:hota(np.einsum('ij,jkl->ikl',counts,a)) for k,a in stats.items()} if p not in ('C2','C5') else {}
        h=lambda k:vals[k]['HOTA']
        best,full=[max((prefix+'/'+c for c in CONTROLS),key=h) for prefix in ('25','100')]
        pairs=[('RECURSIVE',k) for k in ('SOURCE','HALF','VISUAL','25/SINGLE',best,full)]+[(k,'VISUAL') for k in ('NEW_RANK','NEW_COUNT')]
        comparisons={}
        for k,j in dict.fromkeys(pairs):
            bound=np.percentile(bs[k]-bs[j],[2.5,97.5]).tolist() if bs else None
            comparisons[k+' minus '+j]=dict(delta=h(k)-h(j),ci=bound)
            effects.append([p,k,j,h(k)-h(j),ci(bound)])
        units=[read(OUT/p/v/'sealed.json') for v in videos]
        cost=dict(videos=len(videos),clusters=len(groups),calls=sum(u['calls'] for u in units),unit_seconds=sum(u['seconds'] for u in units),
                  GT_open_attempts=sum(u['GT_open_attempts'] for u in units),new_calls=sum(u['new_teacher_calls'] for u in units))
        assert not cost['GT_open_attempts'] and not cost['new_calls']
        summary[p]=dict(metrics=vals,comparisons=comparisons,cost=cost,best=best,full=full)
        rows.append([p,*[h(k) for k in ('VISUAL',*READOUTS,best,full)]])
        controls.append([p,*[h(b+'/'+c) for b in ('25','100') for c in CONTROLS],cost['calls'],cost['unit_seconds']])
    mean=np.mean([r[1:] for r in rows],axis=0).tolist()
    vis,src,sign,both,half,recursive,rank,count,best,full=mean
    n=sum(d['metrics']['RECURSIVE']['HOTA']>d['metrics'][d['best']]['HOTA'] for d in summary.values())
    atomic_json(PUBLIC/'face_rank_stream_20261201.json',dict(results=summary,means=dict(zip(('VISUAL',*READOUTS,'matched','full'),mean)),
        seal=file_sha(OUT/'before_GT.json'),evaluation=evaluation,calls=m['calls'],root=str(OUT),generation_wall_seconds=m['generation_wall_seconds']))
    (PUBLIC/'face_rank_stream_report_20261201.md').write_text('\n\n'.join([
      '# 跨身份排序校准在完整因果数据流上的表现',
      f'六方向等权 HOTA，原 VISUAL {vis:.3f}，新递归读出 {recursive:.3f}，固定半权重 {half:.3f}。新方法相对各方向三种同预算 KD 中最强者平均 {recursive-best:+.3f}，获胜 {n}/6；相对满预算最强者 {recursive-full:+.3f}。固定原人数仅换排序 {rank:.3f}，固定原排序仅换人数 {count:.3f}。两个差值都相对 VISUAL 计算，各自含有官方匹配和关联分数的变化，不能线性相加。',
      table(['方向','VISUAL',*READOUTS,'同费最强','满费最强'],rows+[['六向等权',*mean]]),
      table(['方向','25% 单框','25% 双视野','25% pooled','100% 单框','100% 双视野','100% pooled','重放已付费问题','视频循环累计秒'],controls),
      table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW','预测行'],detail),
      table(['方向','方法','参照','HOTA 差','95% 区间'],effects),
      f'148 个方向–视频单元，3,506 条表达序列，14,038 个真实问答。七种名单均先封存，随后调用官方评估，共 1,036 项，每个方向另以官方充分统计量复核。生成封存墙钟 {m["generation_wall_seconds"]:.1f} 秒。当前批问题先锁定预报，递归参数只消费较早已揭示答案。生成 GT 打开为零，新增 VLM 调用为零。既有 25% 时钟和相同已付费动作允许检验跨身份读出；冷启动端到端时间需独立实测。Dance 按独立视频、Sports 按原录像聚类，2,000 次、seed 0，KITTI 四个视频只给点估计。全体视频均已用于开发。',
      '[预注册](face_rank_stream_protocol_20261201.md) · [机器表](face_rank_stream_20261201.json)'])+'\n')
    print('HOTA',mean,flush=True)


if __name__=='__main__':report()

