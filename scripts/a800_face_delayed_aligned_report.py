"""Compare full causal membership corrections and the stronger prior list they edit."""
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.a800_face_delayed_aligned import OUT,PREVIOUS,PAIRS,METHODS,cases,read,file_sha,atomic_json
from scripts.a800_face_shared_scene_report import task,metrics,PUBLIC
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_measurement_tables import table,ci


def main():
    m=read(OUT/'before_GT.json');evaluation=read(OUT/'eval.json')
    assert len(m['units'])==148 and evaluation['total_tasks']==888
    assert all(file_sha(Path(d)/'sealed.json')==s for d,s in m['units'].items())
    previous=read(PUBLIC/'face_delayed_full_oracle_20261201.json')
    results={};mainrows=[];effect=[];comparisons=[];cost=[];limits=[];counter=Counter()
    for p in PAIRS:
        ref=previous['results'][p];vids=ref['videos']
        parent=[v.rsplit('_c',1)[0] if p in ('C3','C4') else v for v in vids]
        clusters,index=np.unique(parent,return_inverse=True)
        pick=np.random.RandomState(0).randint(len(clusters),size=(2000,len(clusters)))
        w=np.eye(len(clusters))[pick].sum(1)[:,index]
        d=[OUT/p/v for v in vids];ms={};bs={}
        for k in (*METHODS,'VISUAL','DIRECT','RECURSIVE'):
            dirs=d if k in METHODS else [PREVIOUS/'online'/'B0'/p/v for v in vids]
            ts=[task(f,k) for f in dirs];ms[k]=metrics(ts)
            stats=np.stack([official([t]) for t in ts]);ms[k]['video_HOTA']=hota(stats).tolist()
            if len(clusters)>4:bs[k]=hota(np.einsum('nu,uij->nij',w,stats))
        h={k:r['HOTA'] for k,r in ms.items()}
        base=h['VISUAL'];kd=ref['controls']
        matched=max(y for name,y in kd.items() if name.startswith('25/'));full=max(y for name,y in kd.items() if name.startswith('100/'))
        mainrows.append([p,base,*[h[k] for k in METHODS],matched,full,h['PEER_LEARNED']-matched,h['PEER_LEARNED']-full])
        deltas={}
        for a,b in [('RAW_LOCAL','VISUAL'),('DIRECT','RAW_LOCAL'),('RECURSIVE','RAW_LOCAL'),('D_ALIGNED','VISUAL'),('R_ALIGNED','VISUAL'),
                    ('PEER_LEARNED','VISUAL'),('PEER_FIXED','VISUAL'),('PEER_FLAT','VISUAL'),('PEER_LEARNED','PEER_FIXED'),('PEER_FIXED','PEER_FLAT')]:
            deltas[a+' minus '+b]=dict(delta=h[a]-h[b],CI=np.percentile(bs[a]-bs[b],[2.5,97.5]).tolist() if bs else None)
        effect.append([p,*[deltas[k]['delta'] for k in ('RAW_LOCAL minus VISUAL','DIRECT minus RAW_LOCAL','RECURSIVE minus RAW_LOCAL','D_ALIGNED minus VISUAL','R_ALIGNED minus VISUAL')]])
        comparisons.append([p,h['PEER_LEARNED']-base,ci(deltas['PEER_LEARNED minus VISUAL']['CI']),h['PEER_FIXED']-h['PEER_FLAT'],h['PEER_LEARNED']-h['PEER_FIXED']])
        totals=Counter()
        for f in d:
            u=read(f/'sealed.json');assert not u['GT_open_attempts'] and not u['extra_teacher_calls']
            totals.update(u['cost']);totals.update({key:u[key] for key in ('paid','feedback','seconds')})
        counter.update(totals)
        cost.append([p,*[totals[k] for k in ('paid','feedback','id_support','peer_supported','older_than_two_seconds','R_ALIGNED_changed','PEER_LEARNED_changed','seconds')]])
        oracle=ref['arms']['B0']['GT_corrections'];limits.append([p,*[oracle[k]['metrics']['HOTA']-base for k in ('ID','QUERY')]])
        results[p]=dict(metrics=ms,contrasts=deltas,videos=vids,cost=dict(totals),controls=kd)
    for rows in (mainrows,effect,limits):rows.append(['六方向等权',*np.mean([r[1:] for r in rows],0).tolist()])
    assert counter['paid']==14038
    atomic_json(PUBLIC/'face_delayed_aligned_20261201.json',dict(results=results,evaluation=evaluation,
        before_GT=file_sha(OUT/'before_GT.json'),root=str(OUT),cost=dict(counter)))
    sections=['# 对齐既有名单后，教师观测改变了哪些决定',
        '148 个方向–视频、3,506 条表达，按原时钟复用 14,038 个实际教师回答。六方向等权 HOTA 如下。每个方向用官方 TP 加权聚合，再用 vendor 的 combine_sequences 独立复算。',
        table(['方向','原 V',*METHODS,'同费最强 KD','满费最强 KD','跨人递归减同费','跨人递归减满费'],mainrows),
        'RAW_LOCAL 在上次同人支持范围内回退到原始 margin>0。D_ALIGNED 和 R_ALIGNED 仅在修正改变原始学生判断时才改动强方案名单。PEER 系列使用同句上一次付费帧的另一个人，FLAT 直接复制创新，FIXED 乘外观相似系数，LEARNED 再乘截至当时由真实后续问答估计的增益。后两种零增益都会逐行复现原名单。',
        table(['方向','只回退原始 margin','旧 D 减回退','旧 R 减回退','对齐 D 减原 V','对齐 R 减原 V'],effect),
        table(['方向','跨人递归减原 V','95% 视频聚类 CI','颜色加权减直接','递归减固定颜色权重'],comparisons),
        table(['方向','方法预算','付费跨人复核','同人两秒覆盖','跨人覆盖','跨人超过两秒覆盖','对齐 R 改行','跨人递归改行','累计回放秒'],cost),
        '下表为单列的事后 GT 诊断。数字表示在固定两秒内精确纠正所有可达成员的 HOTA 增量。模型没有获得这些标签；跨人的部署读出另包含两秒以外的观测。',
        table(['方向','只允许同人','允许同句全人'],limits),
        '共享 GPU 冷启动有独立实测协议。这里的回放耗时不代表重新购买问答的端到端墙钟。单框、双视野和 pooled 的同费与满费结果、所有时距和每视频结果见机器表。开发使用官方验证集。[机器表](face_delayed_aligned_20261201.json) · [双人未来画面检验](face_delayed_peer_20261201.md) · [独立 GT 纠错诊断](face_delayed_full_oracle_20261201.md)']
    (PUBLIC/'face_delayed_aligned_20261201.md').write_text('\n\n'.join(sections)+'\n')
    print(sections[2],flush=True)


if __name__=='__main__':main()
