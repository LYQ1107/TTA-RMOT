"""Official metrics, query-group impacts and offline row diagnostics for causal utility."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scripts.a800_face_causal_utility import ROOT,MODES,EDGE,PAIRS,cohort,read,file_sha,atomic_json,subset_metadata,mask_from_seal
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_measurement_tables import PUBLIC,table,ci
from scripts.a800_face_predicate_ceiling import ROOT as COVERAGE,GROUPS,matrices
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_raw_comparisons import full_metrics


def one(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=ROOT/p/v;rc=read(d/'sealed.json')
    assert rc['gt']==0
    md=subset_metadata(t,v);_,gt=labels(md,t,v)
    base=mask_from_seal(EDGE/'RSI'/p/v/'LEARNED',md)
    groups=read(COVERAGE/'text_seal.json')['units'][t+'/'+v]['queries']
    hist=rc['history']
    cost=np.array([rc['calls'],sum(h['checks'] for h in hist),sum(h['query_error'] for h in hist),
                  sum(h['identity_error'] for h in hist),hist[-1]['next'] if hist else .5,rc['seconds'],rc['episodes']])
    out={}
    for m in ('PARENT',*MODES):
        f=EDGE/'RSI'/p/v/'LEARNED' if m=='PARENT' else d/m
        a=base if m=='PARENT' else mask_from_seal(f,md)
        stats=matrices(f)
        bygroup=defaultdict(lambda:np.zeros((2,19)))
        for key,stat in stats.items():bygroup[groups[key.split('+',1)[1]]]+=stat
        out[m]=dict(stat=sum(stats.values()),groups=dict(bygroup),rows=[int(a.sum()),int((a&~base&gt).sum()),
            int((base&~a&gt).sum()),int((a&~base&~gt).sum()),int((base&~a&~gt).sum())],
            task=dict(pair=p,video=v,method=m,folder=str(f)))
    return p,v,cost,out


def main(mode):
    if mode=='official':
        official_part(ROOT/'full_seal.json',ROOT/'official.json');return
    assert read(ROOT/'official.json')['seal']==file_sha(ROOT/'full_seal.json')
    with ProcessPoolExecutor(12) as ex:
        all_=list(ex.map(one,cohort('full')))
    ref=read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    rows=[];costs=[];audits=[];data={}
    for p in PAIRS:
        units=[u for u in all_ if u[0]==p]; metrics={};arrs={};cuts={};counts={}
        for m in ('PARENT',*MODES):
            g=defaultdict(lambda:np.zeros((2,19)))
            bygroup=defaultdict(lambda:np.zeros((2,19)))
            for _,v,c,r in units:
                g[v.rsplit('_c',1)[0]]+=r[m]['stat']
                for tag,s in r[m]['groups'].items():bygroup[tag]+=s
            arrs[m]=np.stack([g[k] for k in sorted(g)])
            metrics[m]=full_metrics([u[-1][m]['task'] for u in units])
            assert abs(float(hota(arrs[m].sum(0)))-metrics[m]['HOTA'])<1e-8
            counts[m]=np.sum([u[-1][m]['rows'] for u in units],axis=0).tolist()
            cuts[m]={k:float(hota(s)) for k,s in bygroup.items()}
        n=len(arrs['PARENT']);ci95={}
        if p not in ('C2','C5'):
            draw=np.random.RandomState(0).randint(0,n,(2000,n))
            for m in ('PARENT','HALF','DETECTION','ASSOCIATION'):
                diff=hota(arrs['ONLINE'][draw].sum(1))-hota(arrs[m][draw].sum(1))
                ci95[m]=np.percentile(diff,[2.5,97.5]).tolist()
        hs=[s['HOTA'] for s in metrics.values()]
        assert abs(hs[0]-ref[p]['metrics']['PARENT']['HOTA'])<1e-8
        control=ref[p]['reference']
        z=metrics['ONLINE']['HOTA']
        rows.append([p,*hs,z-hs[0],z-max(control['25_'+k]['HOTA'] for k in ('SINGLE','FACE','POOLED')),
                     z-control['100_SINGLE']['HOTA'],z-control['100_FACE']['HOTA']])
        c=np.sum([u[2] for u in units],axis=0)
        costs.append([p,int(c[0]),int(c[1]),c[2]/c[1] if c[1] else '—',c[3]/c[1] if c[1] else '—',c[4]/len(units),c[5]])
        audits.extend([[p,k,*counts[k]] for k in metrics])
        data[p]=dict(metrics=metrics,ci95=ci95,group_HOTA=cuts,row_counts=counts,raw_cost=c.tolist())
    assert sum(r[1] for r in costs)==14038
    rows.append(['六向等权',*np.mean([r[1:] for r in rows],axis=0)])
    name='face_causal_utility_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,directions=data,seal=file_sha(ROOT/'full_seal.json'),official=file_sha(ROOT/'official.json')))
    f=rows[-1]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 将轨迹身份历史纳入逐帧名单的全量结果',
        f'同一 25% 注视流下，在线权重的代理效用为 {f[5]:.4f} HOTA；原学生为 {f[1]:.4f}，差 {f[8]:+.4f}。148 个方向–视频及 3,506 条视频–表达均已封存和评测。',
        table(['方向','原强学生','检测效用','关联效用','固定半权','在线','在线排/父人数','父排/在线人数','在线减父','减最强同费','减满费单框','减满费双视野'],rows),
        table(['方向','真实问题','有历史的复问','句均值预报 Brier','同人预报 Brier','视频终权均值','生成墙钟之和/秒'],costs),
        table(['方向','读出','总行数','新增匹配','删去匹配','新增无匹配','删去无匹配'],audits),
        table(['方向','在线减父 95% CI','在线减固定半权 95% CI'],[[p,ci(r['ci95'].get('PARENT')),ci(r['ci95'].get('HALF'))] for p,r in data.items()]),
        '所有读出只优化截至当帧的软代理，后验身份质量以真实主动问题的软答更新信任。真实 GT 身份可能与固定 MOT ID 不同，学生给出的软概率也有误差。公平成本包含 14,038 次原提问，新增 VLM 调用为零。视频级时间含本次 CPU 写盘，冷启动另计。全部视频已用于开发。[预登记](face_causal_utility_protocol_20261201.md) · [逐语义组、完整官方指标及收据]('+name+'.json)'])+'\n')


if __name__=='__main__':
    main(sys.argv[1])
