"""Test held-out teacher ranking forecasts from causal earlier comparisons."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, groupby
from pathlib import Path

import numpy as np

from scripts import a800_face_wide_randomized_live as run
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_paired_live import recording

NAME='face_wide_pair_forecast_20261204'
OUT=run.OUT/NAME
POLICIES=('previous','frozen','history')


def measurements(events,obs,raw,fps):
    index={tuple(row):i for i,row in enumerate(obs.tolist())}
    consecutive,latest={},{}
    for t,k in index:
        last,length=latest.get(k,(-2,0))
        consecutive[t,k]=length+1 if last+1==t else 1
        latest[k]=t,consecutive[t,k]
    history={}
    counts=Counter()
    for t,group in groupby(events,key=lambda row:row[0]):
        groups=defaultdict(list)
        for _,q,k1,k2,view,x in group:
            lo,hi=sorted((k1,k2))
            groups[q,lo,hi,view].append(x if k1==lo else -x)
        for edge,values in groups.items():
            q,k1,k2,_=edge
            current=float(np.mean(values))
            counts.update(comparisons=1)
            old=history.get(edge)
            if old is not None and t-old[0]<min(fps,consecutive[t,k1],consecutive[t,k2]):
                _,previous,total,n=old
                counts.update(repeat=1)
                if current!=0:
                    baseline=float(raw[q,index[t,k1]]-raw[q,index[t,k2]])
                    sign=1 if current>0 else -1
                    counts.update(defined=1,strong=int(abs(current)>=.5))
                    for policy,value in zip(POLICIES,(previous,baseline,total/n),strict=True):
                        hit=float(value*sign>0)+.5*int(value==0)
                        counts[policy]+=hit
                        counts[policy+'_strong']+=hit*int(abs(current)>=.5)
                history[edge]=(t,current,total+current,n+1)
            else:
                history[edge]=(t,current,current,1)
    return counts


def unit(item):
    guard=run.gaze.generation_guard()
    key,pattern=item
    _,source,slots=run.addresses(pattern)
    _,_,_,target,_,obs,_,raw=run.archive.bank(source['unit'])
    marker,scores=run.observation_paths(key)
    assert run.sha(scores)==run.read(marker)['scores']
    with np.load(scores,allow_pickle=False) as replies:
        stats=measurements(run.iter_paired_scores(slots,replies),obs,raw,run.archive.FPS[target])
    assert not guard
    return key,stats


def interval(records):
    clusters=defaultdict(Counter)
    for video,row in records:
        clusters[recording(video)].update(row)
    ends=np.asarray([[x['previous']-x['frozen'],x['defined']] for x in clusters.values()])
    draws=np.random.RandomState(0).randint(len(ends),size=(2000,len(ends)))
    sums=ends[draws].sum(axis=1)
    ok=sums[:,1]>0
    supported=int(np.count_nonzero(ends[:,1]))
    ci=np.quantile(sums[ok,0]/sums[ok,1],[.025,.975]).tolist() if supported>1 else None
    return dict(clusters=len(ends),supported_clusters=supported,draws_with_evidence=int(ok.sum()),interval=ci)


def study():
    guard=run.gaze.generation_guard()
    references=run.OUT/'registration.json'
    evidence=run.OUT/'evidence_all.json'
    p=run.read(evidence)
    assert p['passed'] and not p['GT_open_attempts'] and p['registration']==run.sha(references)
    assert len(p['units'])==148
    assert all(run.sha(Path(f))==h for f,h in p['units'].items())
    with ProcessPoolExecutor(8) as pool:
        result=dict(pool.map(unit,run.read(references)['units'].items()))
    assert not guard and len(result)==148
    total,local=defaultdict(Counter),defaultdict(list)
    for key,x in result.items():
        d,v=key.split('/')
        total[d].update(x)
        local[d].append((v,x))
    intervals={d:interval(r) for d,r in local.items() if d not in ('C2','C5')}
    rows=[]
    for d,x in sorted(total.items()):
        rate=[x[p]/x['defined'] if x['defined'] else None for p in POLICIES]
        strong=[x[p+'_strong']/x['strong'] if x['strong'] else None for p in POLICIES]
        ci=intervals.get(d,{})
        rows.append([d,x['comparisons'],x['repeat'],x['defined'],*rate,x['strong'],*strong,
                     ci.get('supported_clusters'),ci.get('draws_with_evidence'),ci.get('interval')])
    evidence_sha=run.sha(evidence)
    receipts=dict(units=result,total=total,intervals=intervals,source=evidence_sha,GT_open_attempts=0)
    run.write(OUT/'sealed.json',receipts)
    run.write(run.PUBLIC/(NAME+'.json'),receipts)
    comparisons=sum(x['comparisons'] for x in total.values())
    repeated=sum(x['repeat'] for x in total.values())
    kitti=sum(total[d]['repeat'] for d in ('C2','C5'))
    doc=['# 同句异轨答复的前序预报',
         '完整 148 单元，按时间先预报后写入当次答复。间隔小于一个视频秒，两个轨迹全程可见。'
         '生成不访问 GT。区间为前次教师相对本帧冻结源的符号准确率差。',
         f'{comparisons:,} 个去重比较中，只有 {repeated:,} 个有同句同轨对的有效前序观察'
         f'（{repeated/comparisons:.2%}），其中 {kitti} 个来自 KITTI。',
         table(['方向','异轨比较','可预报','方向已定','前次教师','冻结源','历史均值','绝对差≥.5',
                '高差前次教师','高差冻结源','高差历史均值','有证据的视频组','有效重采样','视频聚类区间'],rows),
         '只有一个视频组有可预报比较时单列计数。区间按至少包含一个有证据视频组的重采样计算，'
         '样本稀少时需结合有证据的视频组数。',
         '这里的标签为下一次冻结答复，判断真实排序修正需结合独立官方匹配结果。',
         f'[登记]({NAME}_PROTOCOL.md) · [逐视频统计]({NAME}.json)']
    (run.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('CAUSAL PAIR FORECAST',rows,flush=True)


def within_arm(slots,probs):
    offset=0
    for t,slots_at_frame in groupby(slots,key=lambda row:row[0]):
        candidates=defaultdict(dict)
        for _,q,k,view,extra in slots_at_frame:
            for e in (q,*extra):
                group=candidates[e,view]
                assert k not in group
                group[k]=float(probs[offset])
                offset+=1
        for (q,view),group in candidates.items():
            for (k1,p1),(k2,p2) in combinations(sorted(group.items()),2):
                yield t,q,k1,k2,view,p1-p2
    assert offset==len(probs)


def within_unit(item):
    guard=run.gaze.generation_guard()
    key,pattern=item
    _,source,slots=run.addresses(pattern)
    _,_,_,target,_,obs,_,raw=run.archive.bank(source['unit'])
    marker,scores=run.observation_paths(key)
    assert run.sha(scores)==run.read(marker)['scores']
    with np.load(scores,allow_pickle=False) as captured:
        result={arm:measurements(within_arm(slots[arm],captured[arm]),obs,raw,run.archive.FPS[target])
                for arm in run.SIDES}
    assert not guard
    return key,result


def within_study():
    guard=run.gaze.generation_guard()
    evidence=run.OUT/'evidence_all.json'
    p=run.read(evidence)
    registry=run.OUT/'registration.json'
    assert len(p['units'])==148 and p['passed'] and p['registration']==run.sha(registry)
    assert not p['GT_open_attempts'] and all(run.sha(Path(f))==h for f,h in p['units'].items())
    with ProcessPoolExecutor(8) as pool:
        stats=dict(pool.map(within_unit,run.read(registry)['units'].items()))
    assert not guard and len(stats)==148
    directions=defaultdict(lambda:defaultdict(Counter))
    for key,arms in stats.items():
        for arm,values in arms.items():
            directions[key.split('/')[0]][arm].update(values)
    name=NAME+'_WITHIN'
    run.write(run.PUBLIC/(name+'.json'),dict(source=run.sha(evidence),units=stats,totals=directions,GT_open_attempts=0))
    rows=[[d,a,x['comparisons'],x['repeat'],x['defined'],
           *[x[k]/x['defined'] if x['defined'] else None for k in POLICIES]]
          for d,arms in sorted(directions.items()) for a,x in arms.items()]
    doc=['# 单臂付费答复能支持多少同句相对回馈',
         '每臂使用自己已付费的同帧同句异轨答复。先预报下一次同轨对比较，再消费新答复。'
         '全部 148 单元，0 新教师、0 GT。',
         table(['方向','实际费用臂','同帧异轨比较','可重复预报','方向已定','前次教师','冻结源','历史均值'],rows),
         f'[补充登记]({NAME}_PROTOCOL.md) · [完整统计]({name}.json)']
    (run.PUBLIC/(name+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('SINGLE ARM PAIR FORECAST',rows,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--within',action='store_true')
    within_study() if cli.parse_args().within else study()
