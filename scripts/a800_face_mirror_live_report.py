"""Pool official causal tracking results and separate direct from propagated changes."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scripts.a800_face_mirror_live import ROOT,ARMS,CROSS,SPATIAL,EDGE,PAIRS,cohort,read,file_sha,atomic_json,subset_metadata,mask_from_seal
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_shared_scene_report import task
from scripts.a800_face_measurement_tables import table,PUBLIC,ci
from scripts.a800_face_predicate_ceiling import matrices
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_raw_comparisons import full_metrics


def unit(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=ROOT/p/v
    rec=read(d/'sealed.json')
    old=task(EDGE/'RSI'/p/v,'LEARNED')
    selections={'PARENT':old,**{r['method']:r for r in rec['tasks']}}
    costs={}
    for arm in ARMS:
        assert file_sha(d/arm/'run.json')==rec['runs'][arm]
        s=read(d/arm/'run.json');assert s['gt']==0
        costs[arm]=dict(**s['cost'],calls=s['calls'],wall=s.get('wall',0),fit=s.get('fit',0),changed=s.get('changed_query_track',0))
    memo={};stats={}; split=defaultdict(dict)
    spatial=read(SPATIAL/p/v/'sealed.json')['eligible']
    for m,sel in selections.items():
        f=Path(sel['folder'])
        if f not in memo:memo[f]=matrices(f)
        vals=memo[f]
        stats[m]=sum(vals.values())
        for group in ('spatial','other'):
            q=[a for key,a in vals.items() if (key.split('+',1)[1] in spatial)==(group=='spatial')]
            split[m][group]=sum(q,np.zeros((2,19)))
    audit={}
    if not rec['alias']:
        md=subset_metadata(t,v);_,gt=labels(md,t,v)
        a,b=[mask_from_seal(Path(selections[m]['folder']),md) for m in ARMS]
        issp=np.array([e['expression_id'] in spatial for e in md['episodes']])
        for key,scope in [('spatial',issp),('other',~issp)]:
            aa,bb,yy=a[scope],b[scope],gt[scope]
            audit[key]=[int(np.sum(~aa&bb&yy)),int(np.sum(aa&~bb&yy)),int(np.sum(~aa&bb&~yy)),int(np.sum(aa&~bb&~yy))]
    return p,v,selections,costs,stats,split,audit


def main(mode):
    if mode=='official':
        receipt=read(ROOT/'full_new.json')
        assert receipt['parent']==file_sha(ROOT/'full_seal.json')
        official_part(ROOT/'full_new.json',ROOT/'official.json')
        return
    assert read(ROOT/'official.json')['seal']==file_sha(ROOT/'full_new.json')
    assert len(read(ROOT/'full_seal.json')['units'])==148
    with ProcessPoolExecutor(10) as ex:
        all_=list(ex.map(unit,cohort('full')))
    ref=read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    rows=[];auditrows=[];costrows=[];results={}
    for p in PAIRS:
        units=[u for u in all_ if u[0]==p]
        names=('PARENT',*ARMS,*CROSS)
        arrays={};metrics={}
        for m in names:
            d=defaultdict(lambda:np.zeros((2,19)))
            for _,v,sel,c,s,sp,a in units:
                d[v.rsplit('_c',1)[0]]+=s[m]
            arrays[m]=np.stack([d[k] for k in sorted(d)])
            metrics[m]=full_metrics([u[2][m] for u in units])
            assert abs(float(hota(arrays[m].sum(0)))-metrics[m]['HOTA'])<1e-8
        h={k:x['HOTA'] for k,x in metrics.items()}
        assert abs(h['PARENT']-ref[p]['metrics']['PARENT']['HOTA'])<1e-8
        n=len(arrays['PARENT']);ci95={}
        if p not in ('C2','C5'):
            draws=np.random.RandomState(0).randint(0,n,(2000,n))
            for a,b in [('SEPARATE','WHOLE'),('SEPARATE','PARENT'),(CROSS[0],'WHOLE'),('SEPARATE',CROSS[1])]:
                diff=hota(arrays[a][draws].sum(1))-hota(arrays[b][draws].sum(1))
                ci95[a+'-'+b]=np.percentile(diff,[2.5,97.5]).tolist()
        kd=ref[p]['reference']
        z=h['SEPARATE']
        rows.append([p,*[h[k] for k in names],z-h['WHOLE'],z-h['PARENT'],z-max(kd['25_'+k]['HOTA'] for k in ('SINGLE','FACE','POOLED')),
                     z-kd['100_SINGLE']['HOTA'],z-kd['100_FACE']['HOTA']])
        costs={m:sum((Counter(u[3][m]) for u in units),Counter()) for m in ARMS}
        for m,c in costs.items():
            costrows.append([p,m,c['calls'],c['physical'],c['spatial'],c['tokens'],c['forward_s'],c['fit'],c['wall'],c['changed']])
        audit={}
        for group in ('spatial','other'):
            counts=np.sum([np.array(u[-1].get(group,[0]*4)) for u in units],axis=0)
            byarm={m:sum(u[-2][m][group] for u in units) for m in names}
            score={m:(float(hota(x)) if x[1].sum()>0 else None) for m,x in byarm.items()}
            audit[group]=dict(scores=score,flips=counts.tolist())
            auditrows.append([p,group,*[score[m] if score[m] is not None else '—' for m in ARMS],*map(int,counts)])
        results[p]=dict(metrics=metrics,cost=costs,ci95=ci95,audit=audit,clusters=n)
    rows.append(['六向等权',*np.mean([r[1:] for r in rows],axis=0)])
    for arm in ARMS:assert sum(r['cost'][arm]['calls'] for r in results.values())==14038
    name='face_mirror_live_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,directions=results,prediction=file_sha(ROOT/'full_seal.json'),official=file_sha(ROOT/'official.json')))
    f=rows[-1]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 让教师核查非方位条件后的六方向真实跟踪',
        f'完整 148 个方向–视频、3,506 条视频–表达。25% 实际名额下，SEPARATE 得到 {f[3]:.5f} HOTA，对照整句 WHOLE 为 {f[2]:.5f}，差 {f[6]:+.5f}。相对原强学生 {f[7]:+.5f}，相对满费单框 {f[9]:+.3f}、双视野 {f[10]:+.3f}。',
        table(['方向','原强学生','整句','分解','分解排/整句人数','整句排/分解人数','分解减整句','分解减原强','减最强同费','减满费单框','减满费双视野'],rows),
        table(['方向','分解减整句 95% CI','分解减原强 95% CI'],[[p,ci(r['ci95'].get('SEPARATE-WHOLE')),ci(r['ci95'].get('SEPARATE-PARENT'))] for p,r in results.items()]),
        table(['方向','表达组','整句 HOTA','分解 HOTA','新匹配','失匹配','新无匹配','删无匹配'],auditrows),
        table(['方向','问法','逻辑提问','新前向样本','新算的空间问','新算视觉token','新算前向秒','适配秒','各新运行墙钟之和','新运行中较父换问题数'],costrows),
        '没有位置表达的视频按输入和状态转移恒等引用父输出。其余逐视频运行，未读问答缓存。表中引用部分保留逻辑计费，新增成本只统计实际重新运行部分。两臂可因回答不同而改变后续问题，相同的是付费帧、名额与视觉接口规则。体育按原视频重采样，KITTI 四视频仅点估计。GT 在全部预测封存后才参与跟踪与行匹配。复用的学生输入特征以及并行共享负载使本表无法推导零缓存部署提速。全部官方验证视频已用于开发。[预登记](face_mirror_live_protocol_20261201.md) · [机器表与收据](face_mirror_live_20261201.json)'])+'\n')


if __name__=='__main__':
    main(sys.argv[1])
