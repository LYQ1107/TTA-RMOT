"""Use only past paid geometry to estimate the reliability of a fast candidate rank."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import re

import numpy as np
from PIL import Image

from scripts.a800_face_coordinate_likelihood import OUT as LOCATION, inputs
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_native_grounding import clip_xyxy, iou, parse
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_coordinate_fusion_20261202'
OUT=LOCATION.parent/NAME
MODES=('COUNT_SOURCE','POINT_REAL','HALF','LOO_FUSION','CAUSAL_FUSION')


def ordinal(value):
    x=np.asarray(value)
    base=np.arange(len(x))
    sorted_idx=np.lexsort((base,-x))
    ranks=np.empty(len(x),dtype=float)
    ranks[sorted_idx]=1.-base/(len(x)-1)
    return ranks


def sufficient(point, soft):
    base=np.linspace(1.,0.,len(point))
    left,right=np.triu_indices(len(point),k=1)
    s=.5+.5*(base[left]-base[right])
    p=.5+.5*(point[left]-point[right])
    y=.5+.5*(soft[left]-soft[right])
    change=p-s
    return np.array([np.mean(change*(y-s)), np.mean(change**2)])


def evaluate_weight(events):
    weights=np.asarray(events).reshape(-1,2).sum(axis=0)
    return float(np.clip((.5+weights[0])/(1.+weights[1]),0.,1.))


def top(point,k,alpha):
    base=np.linspace(1.,0.,len(point))
    targets=(1-alpha)*base+alpha*point
    return sorted(np.lexsort((np.arange(len(point)),-targets))[:k].tolist())


def contract():
    points=ordinal([.2,.1,.5])
    assert points.tolist()==[.5,0.,1.]
    assert top(points,2,0.)==[0,1] and top(points,2,1.)==[0,2]
    assert evaluate_weight([])==.5
    favor=sufficient(points,points)
    bias=sufficient(points,np.linspace(1.,0.,len(points)))
    assert evaluate_weight([favor])>.5>evaluate_weight([bias])
    print('verified convex Brier solution, equal per-list preference weight and fixed count',flush=True)


def fetch(source,i):
    path=LOCATION/'answers'/f'{i:03}.json'
    assert file_sha(path)==source['files'][str(path)]
    r=read(path)
    assert r['i']==i and not r['GT_open_attempts']
    return r


def source_record(v):
    return re.sub(r'_c\d+$','',v)


def audit_points(z,entry):
    row=z['row']
    box=entry['answers']['box']
    try:
        points=parse(box['raw'],'BOX_DUAL',len(row['tracks']))
    except ValueError:
        return None
    if not points:
        return None
    p=Path(row['image'])
    assert file_sha(p)==row['image_sha']
    with Image.open(p) as picture:
        w,h=picture.size
    ground=np.asarray(points,float)*np.array([w,h,w,h])/1000
    overlaps=iou(ground,clip_xyxy(row['boxes'],w,h))
    if overlaps.max()<.3:
        return None
    relevance=overlaps.max(axis=0)
    rank=ordinal(entry['scores']['POINT_REAL']['score'])
    stats=sufficient(rank,relevance)
    return dict(direction=row['direction'],video=row['video'],frame=row['frame'],i=entry['i'],terms=stats.tolist(),
                response_hash=file_sha(LOCATION/'answers'/f"{entry['i']:03}.json"))


def state(audits,d,v,f):
    prior=[x for x in audits[d] if source_record(x['video'])!=source_record(v)]
    current=[x for x in audits[d] if x['video']==v and x['frame']<f]
    return evaluate_weight([x['terms'] for x in prior]), evaluate_weight([x['terms'] for x in prior+current]),len(prior),len(current)


def generate():
    guard=generation_guard()
    p=LOCATION/'before_GT.json'
    parent=read(p)
    lab,pool=inputs()
    assert parent['source']==lab and not parent['GT_open_attempts']
    audits=defaultdict(list)
    audits_count=0
    for i,z in enumerate(pool):
        if z['group']=='old' and z['run']:
            audits_count+=1
            ev=audit_points(z,fetch(parent,i))
            if ev is not None:
                audits[ev['direction']].append(ev)
    assert audits_count==41
    result=[]
    for i,z in enumerate(pool):
        if z['group']!='independent':
            continue
        row=z['row']; d,v,f=(row[x] for x in ('direction','video','frame'))
        alpha0,alpha1,nprev,nlocal=state(audits,d,v,f)
        strict={a:[x for x in z0 if x['video']!=v or x['frame']<=f] for a,z0 in audits.items()}
        strict.setdefault(d,[])
        assert state(strict,d,v,f)==(alpha0,alpha1,nprev,nlocal)
        k=z['k']
        baseline=list(range(k))
        selected={arm:baseline for arm in MODES}
        if z['run']:
            obs=fetch(parent,i)
            raw=ordinal(obs['scores']['POINT_REAL']['score'])
            for m,value in zip(MODES[1:],(1.,.5,alpha0,alpha1),strict=True):
                selected[m]=top(raw,k,value)
            assert selected['POINT_REAL']==obs['scores']['POINT_REAL']['selected']
        assert all(len(x)==k for x in selected.values())
        result.append(dict(i=i,weights=[alpha0,alpha1],audits=[nprev,nlocal],outputs=selected))
    assert len(result)==160 and not guard
    atomic_json(OUT/'before_GT.json',dict(rows=result,audits=dict(audits),source=file_sha(p),GT_open_attempts=0))
    print('sealed bounded weights on 160 lists',sum(len(x) for x in audits.values()),'usable audits',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    data=read(p)
    assert not data['GT_open_attempts'] and data['source']==file_sha(LOCATION/'before_GT.json')
    _,pool=inputs()
    labels={}
    results=defaultdict(Counter)
    weights=defaultdict(Counter)
    for r in data['rows']:
        source=pool[r['i']]
        a=source['row']
        d,v,t=(a[x] for x in ('direction','video','target'))
        if (t,v) not in labels:
            md=subset_metadata(t,v)
            pos={q['expression_id']:i for i,q in enumerate(md['episodes'])}
            labels[t,v]=pos,truth(md,t,v)
        index,gt=labels[t,v]
        gold=gt[index[a['query']],a['rows']]
        n=int(gold.sum())
        metric=weights[d]
        metric.update(lists=1,used=int(source['run']),prior=r['weights'][0],causal=r['weights'][1],
                      previous_audits=r['audits'][0],local_audits=r['audits'][1])
        for m,pick in r['outputs'].items():
            hit=int(gold[pick].sum())
            k=len(pick)
            results[d,m].update(lists=1,hits=hit,f1=2*hit/(k+n) if k+n else 1.,empty_fp=int(not n and k>0),
                                changed=int(pick!=r['outputs']['COUNT_SOURCE']))
    cost=[[d,*[r[k] for k in ('lists','used','previous_audits','local_audits')],
           r['prior']/r['lists'],r['causal']/r['lists'],len(data['audits'].get(d,[]))] for d,r in sorted(weights.items())]
    metrics=[[d,m,*[r[k] for k in ('lists','hits','empty_fp','changed')],r['f1']/r['lists']]
             for (d,m),r in sorted(results.items())]
    direct={d:{m:results[d,m]['f1']/results[d,m]['lists'] for m in MODES} for d in PAIRS}
    macro={m:mean(r[m] for r in direct.values()) for m in MODES}
    gain=[macro['CAUSAL_FUSION']-macro[x] for x in ('POINT_REAL','HALF')]
    passed=min(gain)>=.02 and all(r['CAUSAL_FUSION']>=r['COUNT_SOURCE']-1e-12 for r in direct.values())
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=metrics,weights=cost,macro=macro,delta=gain,passed=passed,seal=file_sha(p),
                                        new_GPU=0,GT_open_attempts=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 基于已付费几何审计的因果权重回放',
        f'160 个开发名单。因果融合相对独立快排序、固定半权分别 {gain[0]:+.4f}、{gain[1]:+.4f} F1，'
        f'继续购买审计门槛{"通过" if passed else "未通过"}。',
        table(['方向','臂','列表','真匹配','空表误选','改变名单','F1'],metrics),
        table(['六向等权','名单F1'],list(macro.items())),
        table(['方向','列表','实际快排序','旧跨录像观察合计','旧同录像前序合计','跨录像平均权重','因果平均权重','可用旧审计'],cost),
        '旧审计是同一冻结 Qwen 的完整坐标响应。权重表示教师之间的定位一致性。'
        '同一原录像的未来回答从未进入权重，独立截断前缀一致。生成 GT 打开 0 次。'
        '新增教师或 GPU 调用为零，在线重做完整定位审计会产生额外 GPU 时间。',
        '[预登记](face_coordinate_fusion_protocol_20261202.md) · [快排序结果](face_coordinate_likelihood_20261202.md)',
    ])+'\n')
    print(macro,gain,passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
