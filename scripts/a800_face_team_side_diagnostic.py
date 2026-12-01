"""Distinguish stable team membership from the screen position of an individual."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from scripts.a800_face_measurement_tables import PUBLIC,table
from scripts.a800_face_spatial_factor import parse
from scripts.a800_face_track_allocation import OUT as ROOT, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME='face_team_side_diagnostic_20261202'
OUT=ROOT.parent/NAME
READS=('SCREEN','RELATIVE','PREFIX')


def binary_auc(labels, scores):
    n=int(np.count_nonzero(labels))
    return (rankdata(scores)[labels].sum()-n*(n+1)/2)/(n*(len(labels)-n))


def evidence(c):
    guard=generation_guard()
    v=c['evaluated_video']
    md=subset_metadata('SportsMOT',v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    boxes=np.array([s.split(',')[2:6] for s in bank['lines']],float)
    x=(boxes[:,0]+.5*boxes[:,2])/bank['width']
    relative=np.empty_like(x)
    for f in np.unique(obs[:,0]):
        j=np.flatnonzero(obs[:,0]==f)
        relative[j]=x[j]-np.median(x[j])
    past=np.empty_like(relative)
    for tr in np.unique(obs[:,1]):
        j=np.flatnonzero(obs[:,1]==tr)
        o=j[np.argsort(obs[j,0])]
        past[o]=np.cumsum(relative[o])/np.arange(1,len(o)+1)
    path=Path(c['temporal_queries'])
    assert file_sha(path)==c['temporal_queries_sha256']
    records=read(path)['queries']
    assert [q['query_id'] for q in records]==[e['expression_id'] for e in md['episodes']]
    selected={i:tag for i,q in enumerate(records) if (tag:=parse(q['query_text']))}
    track=OUT/v
    track.mkdir(parents=True,exist_ok=True)
    z=track/'signals.npz'
    np.savez_compressed(z,screen=x-.5,relative=relative,prefix=past)
    assert not guard
    pin=track/'sealed.json'
    atomic_json(pin,dict(gt=0,data=file_sha(z),queries=selected,metadata=file_sha(path)))
    return str(pin),file_sha(pin)


def generate():
    cases=[c for c in cohort('full') if c['pair']=='C3']
    assert len(cases)==45
    with ProcessPoolExecutor(8) as pool:
        outputs=dict(pool.map(evidence,cases))
    atomic_json(OUT/'before_GT.json',dict(outputs=outputs,gt=0))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    ref=OUT/'before_GT.json'
    g=read(ref)
    assert not g['gt'] and len(g['outputs'])==45
    totals=defaultdict(Counter)
    auroc=defaultdict(lambda:defaultdict(list))
    for f,h in sorted(g['outputs'].items()):
        pin=Path(f)
        assert file_sha(pin)==h
        s=read(pin)
        assert s['gt']==0
        if not s['queries']:
            continue
        v=pin.parent.name
        data=pin.with_name('signals.npz')
        assert file_sha(data)==s['data']
        with np.load(data) as payload:
            measures=np.stack([payload[n.lower()] for n in READS])
        md=subset_metadata('SportsMOT',v)
        y=truth(md,'SportsMOT',v)
        obs=np.asarray(md['videos'][v]['observations'])
        _,index=np.unique(obs[:,1],return_inverse=True)
        total=np.bincount(index)
        class_order={}
        for q,(side,kind,neutral) in s['queries'].items():
            label=y[int(q)]
            class_order[side,kind,neutral]=label
            score=measures*(1 if side=='right' else -1)
            matched=np.bincount(index,weights=label,minlength=len(total))
            mixed=(matched>0)&(matched<total)
            k=totals[kind]
            k.update(queries=1,observations=len(label),positive=int(label.sum()),positive_tracks=int(sum(matched>0)),
                     mixed=int(sum(mixed)),majority_errors=int(np.minimum(matched,total-matched).sum()))
            if 0<label.sum()<len(label):
                for n,ordering in zip(READS,score,strict=True):
                    auroc[kind][n].append(binary_auc(label,ordering))
        for (side,kind,key),left in class_order.items():
            if side=='left' and ('right',kind,key) in class_order:
                right=class_order['right',kind,key]
                totals[kind].update(pairs=1,paired_obs=len(left),overlap=int(sum(left&right)),
                                    neither=int(sum(~left&~right)))
    rows=[]
    for kind,z in sorted(totals.items()):
        auc=[float(np.mean(auroc[kind][n])) for n in READS]
        rows.append([kind,z['queries'],len(auroc[kind][READS[0]]),z['observations'],z['positive'],
                     100*z['mixed']/z['positive_tracks'],100*z['majority_errors']/z['observations'],
                     *auc,z['pairs'],100*z['overlap']/max(1,z['paired_obs']),100*z['neither']/max(1,z['paired_obs'])])
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=rows,source=file_sha(ref),totals=totals))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# SportsMOT 画面方位与球队成员的独立检验',
        '全 45 个剪辑。先从固定候选提取当前画面、候选中位位置相对值和同一物理轨迹的过去到当前相对位置均值，'
        '随后单独关联已有一对一匹配 GT。定义沿用语言解析器。主表 AUROC 在正负均有的表达上计算，然后在表达之间平均。',
        table(['结构','表达','可算AUROC','候选行','正行','混合正轨迹 %','理想恒定标签行错误 %',
               '当前横坐标','相对候选中位','因果同轨平均','精确对向文本对','双方都真 %','双方都空 %'],rows),
        '混合正轨迹指同一句中至少有一条正观测但不是全正。理想恒定标签按整条轨迹真值多数在事后给定，'
        '仅用于说明稳定球队标签的容量。相对名单的核验也只使用已有固定候选。新增老师调用和 GPU 为 0。',
        'SoccerNet 将球场坐标、队伍归属、个人角色拆成不同变量，并用球衣特征聚类后依据球队场地位置锚定左右。'
        '论文使用训练好的 ReID 和球场标定器。这里先检验为什么不能用单个人的像面横坐标直接替代队伍归属。'
        ' [SoccerNet-GSR §6](https://arxiv.org/html/2404.11335) · [From Broadcast to Minimap §3](https://arxiv.org/html/2504.06357)',
    ))+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('generate','evaluate'))
    globals()[p.parse_args().mode]()
