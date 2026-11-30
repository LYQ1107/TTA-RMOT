"""Prospective forecasts of full-query answers from upper and lower garment measurements."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from scripts.a800_face_chromatic import OUT as COLOR, Reader, MeasuredQueries, cases, read, file_sha, atomic_json, generation_guard, subset_metadata
from scripts.a800_face_conditional_transfer import PUBLIC

OUT=COLOR.parent/'face_attribute_binding_20261201'
METHODS=('upper_bound','product','lower_bound','recursive')


def generate_one(case):
    guard=generation_guard()
    p,v=case['pair'],case['evaluated_video']
    folder=COLOR/'replay'/p/v
    record=read(folder/'sealed.json')
    journal=folder/'forecasts.jsonl'
    assert file_sha(journal)==record['files'][journal.name]
    texts=[r['query_text'] for r in read(Path(case['temporal_queries']))['queries']]
    rules=MeasuredQueries(texts)
    # Use the exact pre-registered colour function on one requested region at a time.
    parts=sorted({rule for rs in rules.dims if len(rs)==2 for rule in rs})
    single=MeasuredQueries([])
    single.dims=[[r] for r in parts]
    single.unique=set(parts)
    ix={rule:n for n,rule in enumerate(parts)}
    physical=Reader(case)
    forecast=[]
    num,den=.5,1.
    for t,batch in groupby((json.loads(s) for s in journal.read_text().splitlines()),key=lambda r:r['frame']):
        batch=list(batch)
        observations=physical.obs[physical.by[t]]
        tids=observations[:,1]
        hist=physical(t,tids)
        opinion,valid=single.values(hist)
        idx={tr:j for j,tr in enumerate(tids)}
        answers=[];current=[]
        for r in batch:
            q=r['q'];rs=rules.dims[q]
            if len(rs)!=2 or not r['fresh'] or not r['REAL'][2]:continue
            tr=r['track'];j=idx[tr]
            a,b=[ix[x] for x in rs]
            assert valid[a,j] and valid[b,j]
            u,l=opinion[a,j],opinion[b,j]
            if not rules.veto[q]:assert abs(min(u,l)-r['REAL'][0])<1e-6
            hi=min(u,l);prod=u*l;lo=max(0.,u+l-1)
            w=float(np.clip(num/den,0.,1.))
            current.append(dict(q=q,track=tr,frame=t,u=u,l=l,upper_bound=hi,product=prod,lower_bound=lo,recursive=hi+w*(prod-hi),w=w))
            answers.append(r)
        for a,r in zip(current,answers):
            y=r['y']
            d=a['product']-a['upper_bound']
            num+=d*(y-a['upper_bound']);den+=d*d
            a['teacher']=y
        forecast.extend(current)
    assert not guard
    path=OUT/p/(v+'.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,dict(rows=forecast,measurement=physical.sha,source=file_sha(journal),GT_open_attempts=0))
    return str(path),file_sha(path)


def evaluate_group(cases_in_video):
    from scripts.a800_face_stay_switch_analysis import labels
    c=cases_in_video[0];v=c['evaluated_video'];t=c['target']
    obs,g=labels(subset_metadata(t,v),t,v)
    idx={tuple(row):i for i,row in enumerate(obs)}
    dest={}
    for c in cases_in_video:
        p=c['pair']
        rows=read(OUT/p/(v+'.json'))['rows']
        for r in rows:r['gt']=int(g[r['q'],idx[r['frame'],r['track']]])
        dest[p+'/'+v]=rows
    return dest


def report():
    m=read(OUT/'forecasts_before_GT.json')
    assert len(m)==148 and all(file_sha(Path(k))==v for k,v in m.items())
    grouped=defaultdict(list)
    for c in cases():grouped[c['target'],c['evaluated_video']].append(c)
    with ProcessPoolExecutor(8) as w:
        raw={k:rs for u in w.map(evaluate_group,grouped.values()) for k,rs in u.items()}
    results={}
    lines=['# 两种衣着属性能否更准确地预报整句核查', '',
        '在旧注视策略首次核查、有上装和下装真实测量的同一身份上，以已冻结的教师整句软答案和封存后的一对一 GT 作评估。分数列均为 Brier 损失，越低越好。', '',
        '|方向|首次预报数|GT 正/负|平均教师/GT|上界/乘积预测均值|上界/乘积/下界/递归，对教师|上界/乘积/下界/递归，对 GT|',
        '|---|---:|---|---|---|---|---|']
    for p in sorted({k.split('/')[0] for k in raw}):
        rs=[r for k,rows in raw.items() if k.startswith(p+'/') for r in rows]
        if not rs:
            results[p]=dict(n=0)
            lines.append(f'|{p}|0|—|—|—|—|—|');continue
        n=len(rs);z={k:np.array([r[k] for r in rs]) for k in (*METHODS,'teacher','gt')}
        means={k:float(v.mean()) for k,v in z.items()}
        loss={t:{k:float(np.mean((z[k]-z[t])**2)) for k in METHODS} for t in ['gt','teacher']}
        by={str(g):{k:float(np.mean((z[k][z['gt']==g]-g)**2)) for k in METHODS} for g in [0,1] if np.any(z['gt']==g)}
        pos=int(z['gt'].sum())
        results[p]=dict(n=n,gt_positive=pos,gt_negative=n-pos,mean=means,brier=loss,brier_by_gt=by)
        value=lambda seq:' / '.join(f'{x:.4f}' for x in seq)
        lines.append('| '+' | '.join([p,str(n),f'{pos}/{n-pos}',value(means[k] for k in ('teacher','gt')),value(means[k] for k in METHODS[:2]),
                 *[value(loss[t][k] for k in METHODS) for t in ('teacher','gt')]])+' |')
    lines+=['','六方向全量访问共 14,038 次既有问答，新增教师调用 0 次。无双部位实测的方向列出 0。该诊断覆盖主动提问分布，不能直接外推为所有候选的召回或 HOTA。']
    atomic_json(OUT/'offline.json',raw)
    atomic_json(PUBLIC/'face_binding_forecast_20261201.json',dict(results=results,forecast_master=file_sha(OUT/'forecasts_before_GT.json'),offline=file_sha(OUT/'offline.json'),root=str(OUT)))
    (PUBLIC/'face_binding_forecast_report_20261201.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['generate','evaluate'])
    if parser.parse_args().mode=='generate':
        with ProcessPoolExecutor(8) as w:
            rows=dict(w.map(generate_one,cases()))
        assert len(rows)==148
        atomic_json(OUT/'forecasts_before_GT.json',rows)
    else:report()

