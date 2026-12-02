"""Join changed PCD nominations to cost-matched, independently sealed answers."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_residual_retrieval as run
from scripts.a800_face_measurement_tables import table

NAME='face_residual_nomination_witness_20261203'
OUT=run.OUT/NAME
read,sha,write=run.read,run.sha,run.write
COVERAGE=('changed','same_active_address','both','one','neither','cost_mismatch','deduplicated')


def prepare_unit(job):
    f,pin=job
    p=Path(f)
    assert sha(p)==pin
    u=read(p)
    old=u['prior']['task']
    d,v=old['pair'],old['video']
    target=run.gaze.PAIRS[d][1]
    m=run.gaze.subset_metadata(target,v)
    obs=np.asarray(m['videos'][v]['observations'])
    qidx={e['expression_id']:i for i,e in enumerate(m['episodes'])}
    bank=run.audit.uniform_unit(d,v,u['uniform_sha'])
    addresses={}
    for i,row in enumerate(bank):
        r=row['request']
        key=(r['frame_id'],qidx[r['query_id']],r['track_id'])
        value=(i,r['view'],row['answer']['visual_tokens'])
        assert max(row['causal_frames'])<=key[0]
        assert key not in addresses
        addresses[key]=value
    ledger=Path(u['paid_path'])
    assert sha(ledger)==u['paid_sha']
    active={(f,q,t) for f,q,t,*_ in read(ledger)['paid']}
    shortlist=p.with_name('shortlist.npz')
    assert sha(shortlist)==u['files']['shortlist.npz']
    pairs,seen,counts=[],set(),Counter()
    for q,j,_,_,i in np.load(shortlist)['rows']:
        if i==j:
            continue
        frame,t=obs[j]
        g,k=obs[i]
        assert frame==g and t!=k
        counts['changed']+=1
        a,b=(frame,q,t),(frame,q,k)
        if a in active or b in active:
            counts['same_active_address']+=1
            continue
        left,right=addresses.get(a),addresses.get(b)
        if left is None or right is None:
            counts['one' if left is not None or right is not None else 'neither']+=1
            continue
        counts['both']+=1
        if left[1:]!=right[1:]:
            counts['cost_mismatch']+=1
            continue
        key=(int(q),int(min(t,k)),int(max(t,k)))
        if key not in seen:
            seen.add(key)
            pairs.append([int(q),int(j),int(i),left[0],right[0]])
    counts['deduplicated']=len(pairs)
    path=OUT/d/(v+'.json')
    write(path,dict(direction=d,video=v,unit=f,unit_sha=pin,counts=counts,
                    paired=pairs,GT_open_attempts=0))
    return str(path),sha(path)


def generate():
    guard=run.gaze.generation_guard()
    p=run.OUT/'before_GT.json'
    q=read(p)
    assert not q['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(prepare_unit,q['units'].items()))
    assert len(units)==148 and not guard
    write(OUT/'before_GT.json',dict(units=units,seal=sha(p),GT_open_attempts=0,new_calls=0,GPU_hours=0))
    print('SEALED the exact matched witness addresses',flush=True)


def offline_unit(row):
    from scripts.a800_face_proxy_risk import truth

    file,h=row
    p=Path(file)
    assert sha(p)==h
    r=read(p)
    d,v=r['direction'],r['video']
    target=run.gaze.PAIRS[d][1]
    assert not r['GT_open_attempts'] and sha(Path(r['unit']))==r['unit_sha']
    n=Counter(r['counts'])
    loss=np.zeros((2,5))
    if not r['paired']:
        return d,v,n,loss
    meta=run.gaze.subset_metadata(target,v)
    labels=truth(meta,target,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    full=read(Path(r['unit']))
    uniform=run.audit.uniform_unit(d,v,full['uniform_sha'])
    for q,i,j,a,b in r['paired']:
        true=np.array([labels[q,i],labels[q,j]],dtype=bool)
        values=[uniform[a],uniform[b]]
        for u,pos in zip(values,[i,j],strict=True):
            req=u['request']
            assert (req['frame_id'],req['track_id'])==tuple(obs[pos])
            assert req['query_id']==meta['episodes'][q]['expression_id']
        p=np.array([u['answer']['yes_probability'] for u in values])
        confirm=p>=.8
        loss+=np.array([true,confirm,true&confirm,~true&confirm,(p-true)**2]).T
        n['retrieval_only']+=int(true[1] and not true[0])
        n['prior_only']+=int(true[0] and not true[1])
    return d,v,n,loss


def evaluate():
    p=OUT/'before_GT.json'
    s=read(p)
    assert not s['GT_open_attempts'] and s['seal']==sha(run.OUT/'before_GT.json')
    with ProcessPoolExecutor(12) as pool:
        episodes=list(pool.map(offline_unit,s['units'].items()))
    counts,details,intervals={},{},{}
    for d,(_,target) in run.gaze.PAIRS.items():
        counts[d]=Counter()
        totals=np.zeros((2,5))
        by_video={}
        for k,v,n,loss in episodes:
            if k==d:
                counts[d].update(n)
                totals+=loss
                if n['deduplicated']:
                    name=run.host.archive.recording(v) if target=='SportsMOT' else v
                    a=np.r_[n['deduplicated'],loss[1]-loss[0]]
                    by_video[name]=by_video.get(name,0.)+a
        details[d]=totals.tolist()
        ci=None
        if by_video and target!='KITTI-V2':
            x=np.stack(list(by_video.values()))
            idx=np.random.RandomState(0).randint(len(x),size=(2000,len(x)))
            x=x[idx].sum(axis=1)
            ci=np.quantile(x[:,1:]/x[:,:1],[.025,.975],axis=0).T.tolist()
        intervals[d]=dict(clusters=len(by_video),ci95=ci)
    labels=('匹配','强确认','真且确认','错且确认','Brier总损失')
    lines=[
        '# 榜外新提名的独立付费视觉覆盖',
        '使用检索预测先封存后的同帧同句和等视觉 token 地址。每句每物理 ID 对只计首个实测比较。'
        '均匀账本外的选择缺失，主结果为受观测时钟限制的条件样本。',
        table(['方向','榜外改选','原已付费同址','两项均有','仅一项有','皆缺失','费用不符','配对去重后'],
              [[d,*[r[k] for k in COVERAGE]] for d,r in counts.items()]),
        table(['方向','首选','匹配对数',*labels],
              [[d,a,counts[d]['deduplicated'],*r] for d,z in details.items()
                for a,r in zip(('BASE','FUSED'),z,strict=True)]),
        table(['方向','录像聚类','FUSED独有真匹配','BASE独有真匹配','配对差95%区间'],
              [[d,s['clusters'],counts[d]['retrieval_only'],counts[d]['prior_only'],s['ci95']]
               for d,s in intervals.items()]),
        '区间顺序与上表的五项指标一致，每个以配对数为分母；固定 2,000 次、seed 0。'
        'KITTI 仅点估计。成对地址先封存，随后才连接独立教师账本的分数与候选匹配标签。'
        '无新增调用或 GPU，未改动任何预测名单。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器数据]({NAME}.json)',
    ]
    write(run.PUBLIC/(NAME+'.json'),dict(seal=sha(p),coverage=counts,answers=details,
              paired_intervals=intervals,new_calls=0,GPU_hours=0,GT_open_attempts=0))
    (run.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('REAL PAIRED COVERAGE',{d:r['deduplicated'] for d,r in counts.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
