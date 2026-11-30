"""Prequential physical-geometry probe with separate post-seal target scoring."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import argparse,json,re

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from flex_uda.active.foveated_closed_form_core import _V4_HUM_W,_V4_VEH_W,parse_v4_query_semantics
from scripts.a800_face_chromatic import OUT as COLOR,cases,source,read,file_sha,atomic_json,generation_guard,subset_metadata
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table


OUT=COLOR.parent/'face_shape_witness_20261201'


def generate(c):
    guard=generation_guard();p,v=c['pair'],c['evaluated_video']
    md=subset_metadata(c['target'],v);bank=md['videos'][v];obs=np.asarray(bank['observations'])
    dims=np.array([row.split(',')[4:6] for row in bank['lines']],dtype=float)
    assert (dims>0).all()
    geom=np.log(dims[:,0]/dims[:,1])
    frames=defaultdict(list)
    for i,(frame,tr) in enumerate(obs):frames[frame].append(i)
    qs=read(Path(c['temporal_queries']))['queries']
    texts=[q['query_text'] for q in qs]
    cls=[a['ent'] for a in parse_v4_query_semantics(texts)]
    generic=set()
    for q,t in enumerate(texts):
        tokens=[w for w in re.findall('[a-z]+',t.lower()) if w not in {'a','an','the'}]
        if len(tokens)==1 and tokens[0] in (_V4_HUM_W|_V4_VEH_W) and cls[q]:generic.add(q)
    ji={r['query_id']:i for i,r in enumerate(qs)}
    path=source(c)/'answers.jsonl'
    assert file_sha(path)==read(COLOR/'replay'/p/v/'sealed.json')['input_answers_sha']
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    seen=set();weights=np.zeros(2);sums=np.zeros(2);sq=np.zeros(2);n=np.zeros(2,int)
    history=[];forecast=[];asked=0
    for t,group in groupby(rows,key=lambda r:r['frame_id']):
        batch=list(group);ix=np.array(frames[t]);tids=obs[ix,1]
        tid={tr:i for i,tr in enumerate(tids)}
        order=np.argsort(tids,kind='stable');perm=np.empty_like(order);perm[order]=np.roll(order,1)
        use=(n>=2).all()
        if use:
            centers=sums/weights
            var=((sq-weights*centers**2).sum()+np.var(history))/(weights.sum()+1)
            use=var>0
        pending=[]
        for r in batch:
            q=ji[r['query_id']];tr=r['track_id'];k=tid[tr]
            if q in generic:
                asked+=1
                if use:
                    sign=1 if cls[q]>0 else -1
                    prob=expit(sign*(centers[1]-centers[0])/var*(geom[ix[[k,perm[k]]]]-centers.mean()))
                    pending.append(dict(frame=t,q=q,track=tr,text=texts[q],real=prob[0],sham=prob[1],null=.5))
                else:pending.append(None)
            else:pending.append(None)
        for r,record in zip(batch,pending):
            q=ji[r['query_id']];tr=r['track_id'];y=r['probability'];g=geom[ix[tid[tr]]]
            if record is not None:forecast.append(dict(**record,teacher=y))
            history.append(g);k=int(cls[q]>0)
            if cls[q] and y>.5 and (k,tr) not in seen:
                w=2*y-1;weights[k]+=w;sums[k]+=g*w;sq[k]+=g*g*w;n[k]+=1;seen.add((k,tr))
    folder=OUT/p;folder.mkdir(exist_ok=True,parents=True)
    f=folder/(v+'.json');assert not guard
    atomic_json(f,dict(rows=forecast,asked=asked,n=n.tolist(),calls=len(rows),GT_open_attempts=0,journal=file_sha(path)))
    return str(f),file_sha(f)


def diagnose(c):
    p,v=c['pair'],c['evaluated_video']
    s=read(OUT/p/(v+'.json'))
    if s['rows']:
        from scripts.a800_face_stay_switch_analysis import labels
        obs,truth=labels(subset_metadata(c['target'],v),c['target'],v)
        index={tuple(x):i for i,x in enumerate(obs)}
        for r in s['rows']:r['gt']=int(truth[r['q'],index[r['frame'],r['track']]])
    return p,v,s


def auc(rows,k):
    y=np.array([r['gt'] for r in rows]);n=int(y.sum());m=len(y)-n
    if n*m==0:return None
    rank=rankdata([r[k] for r in rows])
    return float((rank[y.astype(bool)].sum()-n*(n+1)/2)/(n*m))


def report():
    master=read(OUT/'forecasts_before_GT.json')
    assert len(master)==148 and all(file_sha(Path(k))==h for k,h in master.items())
    by=defaultdict(list)
    with ProcessPoolExecutor(8) as w:
        for p,v,s in w.map(diagnose,cases()):by[p].append(s)
    out={};tab=[]
    for p,units in sorted(by.items()):
        rows=[r for s in units for r in s['rows']]
        words=defaultdict(list)
        for r in rows:words[r['text']].append(r)
        losses={t:{k:float(np.mean([(r[k]-r[t])**2 for r in rows])) for k in ('real','sham','null')} for t in ('gt','teacher')} if rows else {}
        by_text={k:dict(n=len(rs),pos=sum(r['gt'] for r in rs),real=auc(rs,'real'),sham=auc(rs,'sham')) for k,rs in words.items()}
        asked=sum(s['asked'] for s in units)
        out[p]=dict(issued=asked,defined=len(rows),positive=sum(r['gt'] for r in rows),brier=losses,per_text=by_text)
        fmt=lambda target:' / '.join(f'{v:.4f}' for v in losses[target].values()) if rows else '无观测'
        def avg(k):
            vs=[z[k] for z in by_text.values() if z[k] is not None]
            return f'{np.mean(vs):.3f} ({len(vs)} 词)' if vs else '无定义'
        tab.append([p,f'{len(rows)}/{asked}',out[p]['positive'],fmt('teacher'),fmt('gt'),avg('real'),avg('sham')])
    atomic_json(PUBLIC/'face_shape_witness_20261201.json',dict(results=out,root=str(OUT),master=file_sha(OUT/'forecasts_before_GT.json')))
    (PUBLIC/'face_shape_witness_report_20261201.md').write_text('# 由固定框粗形状预测下一次泛称核查\n\n'+table(['方向','有测量/泛称提问','GT 正','教师 Brier 真实/错配/0.5','GT Brier 真实/错配/0.5','真实同词平均 AUROC','错配同词平均 AUROC'],tab)+'\n\n只有两类都各得到至少两个不同身份的肯定软证据才能计算。单词泛称包含有更细语义的职业和车型；按原词的正负样本量和 AUROC 保存在机器表。每视频重置，不额外询问教师，不改变跟踪输出。\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['generate','evaluate']);mode=ap.parse_args().phase
    if mode=='generate':
        with ProcessPoolExecutor(8) as w:manifest=dict(w.map(generate,cases()))
        assert len(manifest)==148
        atomic_json(OUT/'forecasts_before_GT.json',manifest)
    else:report()
