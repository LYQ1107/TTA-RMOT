"""Official tracking and prequential attribution for temporal rectangle witnesses."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.a800_face_stream_rectangle import ROOT,EDGE,MODES,PAIRS,cohort,read,file_sha,atomic_json,subset_metadata,mask_from_seal
from scripts.a800_face_binding_tracking_report import edits,labels
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_shared_scene_report import KD,KD100,CONTROLS,PUBLIC,task,metrics
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_measurement_tables import table


def summarize(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=ROOT/p/v
    s=read(d/'sealed.json')
    md=subset_metadata(t,v)
    obs,gt=labels(md,t,v)
    loc={tuple(point):i for i,point in enumerate(obs)}
    assert file_sha(d/'prequential.npy')==s['files']['prequential.npy']
    data=np.load(d/'prequential.npy')
    has=data[:,4]>0
    frame,q,tr=data[:,:3].astype(int).T
    lab=gt[q,[loc[f,k] for f,k in zip(frame,tr)]]
    forecasts=data[has,5:-1]
    base=mask_from_seal(EDGE/'RSI'/p/v/'LEARNED',md)
    changes={}
    for mode in MODES:
        new=mask_from_seal(d/mode,md)
        changes[mode]=edits(base,new,gt,True)
    return p+'/'+v,dict(changes=changes,meta=s['cost'],weight=s['weight'],wall=s['wall'],calls=s['calls'],
             supported=int(has.sum()),unseen=int(data[:,3].sum()),gt=((forecasts-lab[has,None])**2).sum(0).tolist(),
             teacher=((forecasts-data[has,-1,None])**2).sum(0).tolist())


def report():
    seal=ROOT/'full_seal.json'
    receipt=official_part(seal,ROOT/'full_official.json')
    data=cohort('full')
    with ProcessPoolExecutor(9) as pool:
        units=dict(pool.map(summarize,data))
    reach=read(PUBLIC/'face_rectangle_reach_20261201.json')['units']
    rows,changes,accuracy,pre,cis=[],[],[],[],[]
    result={}
    for p in PAIRS:
        vids=[c['evaluated_video'] for c in data if c['pair']==p]
        ts={m:[task(ROOT/p/v,m) for v in vids] for m in MODES}
        ts['PARENT']=[task(EDGE/'RSI'/p/v,'LEARNED') for v in vids]
        for tag,k in CONTROLS.items():
            ts['25_'+tag]=[task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
            if tag!='POOLED':
                ts['100_'+tag]=[task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
        z={m:metrics(batch) for m,batch in ts.items()}
        h={m:a['HOTA'] for m,a in z.items()}
        panel=[units[p+'/'+v] for v in vids]
        for v,a in zip(vids,panel):
            assert a['supported']==reach[p+'/'+v]['forecastable_new'] and a['unseen']==reach[p+'/'+v]['new_calls']
        rows.append([p,len(vids),h['PARENT'],*[h[m] for m in MODES],h['ADAPT']-h['PARENT'],h['ADAPT']-max(h['25_'+t] for t in CONTROLS),
                     h['ADAPT']-h['100_SINGLE'],h['ADAPT']-h['100_FACE']])
        for m,x in z.items():
            accuracy.append([p,m,*[x[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        for mode in MODES:
            changes.append([p,mode,*np.sum([a['changes'][mode] for a in panel],axis=0).tolist()])
        support=sum(u['supported'] for u in panel)
        for key in ('teacher','gt'):
            pre.append([p,key,sum(u['calls'] for u in panel),support,*np.divide(np.sum([u[key] for u in panel],axis=0),support).tolist()])
        intervals={}
        if p not in ('C2','C5'):
            groups=sorted({v.rsplit('_c',1)[0] for v in vids})
            ix=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            hats={}
            for m in ('PARENT',*MODES):
                a=np.stack([sum(official([t]) for t in ts[m] if t['video'].rsplit('_c',1)[0]==g) for g in groups])
                hats[m]=hota(a[ix].sum(1))
            for m,b in [('ADAPT','PARENT'),('MINOR','PARENT'),('MINOR','SHAM'),('MINOR','ADD'),('ADAPT','HALF')]:
                intervals[m+' minus '+b]=np.percentile(hats[m]-hats[b],[2.5,97.5]).tolist()
                cis.append([p,m,b,*intervals[m+' minus '+b]])
        result[p]=dict(metrics=z,intervals=intervals)
    mean=np.mean([row[2:] for row in rows],axis=0).tolist()
    name='face_stream_rectangle_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(mean=mean,directions=result,units=units,official=receipt,seal=file_sha(seal)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 用三条历史证据预报第四格的全量跟踪结果',
        f'25% 实际提问时钟，148 单元、3,506 条视频–表达和 14,038 个完整句问题。ADAPT 对原强学生的全量宏平均差值为 {mean[-4]:+.6f} HOTA。真实身份和查询逐帧连续消费，全部预测封存后评测。',
        table(['方向','视频','原强学生',*MODES,'ADAPT 减父','减最强同费','减满费单框','减满费双视野'],rows+[['宏平均',148,*mean]]),
        table(['方向','输出','HOTA','DetA','AssA','IDF1','IDSW'],accuracy),
        table(['方向','读出','新增 GT','损失 GT','新增未匹配','移除未匹配'],changes),
        table(['方向','参照','总问','首次且有支持','原学生 Brier',*[m+' Brier' for m in MODES]],pre),
        table(['方向','方法','对照','差 2.5%','差 97.5%'],cis),
        '三条实证边的购前支持数与使用纯身份时间戳独立计算的全部 148 份记录逐个相等。首次、重复位置和轨迹中断后再现均以官方物理 ID 计；历史残差绑定到最后一次购买前的强学生概率。零新增教师调用，部署费用仍含原 14,038 问。双方流权重和原问题逐行核对，BASE 名单逐位复现，GT 仅在独立官方评测/匹配中读取。Sports 按原视频聚类，KITTI 仅点估计。所有分数来自开发域。',
        '[全量流协议](face_stream_rectangle_protocol_20261201.md) · [机器结果](face_stream_rectangle_20261201.json)'])+'\n')
    print(mean,flush=True)


if __name__=='__main__':
    report()
