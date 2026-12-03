"""Attribute the same-tape fixed-count gap to shrinking, equal and expanding rosters."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_identical_tape as tape

NAME='face_kitti_count_strata_20261203'
OUT=tape.OUT.with_name(NAME)
read,write,sha,gaze,compact=tape.read,tape.write,tape.sha,tape.gaze,tape.compact
fair,context=tape.fair,tape.context
EXCHANGES={'POOLED_COUNT':('POOLED','MAIN','MAIN_AT_POOLED'),'FACE_COUNT':('MAIN','POOLED','POOLED_AT_MAIN')}
STRATA=('SHRINK','SAME','EXPAND')


def split(obs,donor,receiver,locked):
    """Sign of the available seat change, with a separate entry for every row."""
    bins=np.empty(donor.shape,np.int8)
    for cols in gaze.by_frame(obs).values():
        available=~locked[:,cols]
        n=(donor[:,cols]&available).sum(1)-(receiver[:,cols]&available).sum(1)
        bins[:,cols]=np.sign(n)[:,None]+1
    return bins


def mix(donor,swap,bins,subset):
    allowed=np.array([bool(subset&(1<<k)) for k in range(len(STRATA))])
    return np.where(allowed[bins],swap,donor)


def partition(total):
    gain=[]
    for i in range(len(STRATA)):
        g=0.
        flag=1<<i
        for j,r in enumerate(total):
            if not j&flag:
                n=j.bit_count()
                g+=factorial(n)*factorial(len(STRATA)-n-1)/factorial(len(STRATA))*(total[j|flag]-r)
        gain.append(g)
    np.testing.assert_allclose(sum(gain),total[-1]-total[0],atol=1e-10)
    return gain


def contract():
    obs=np.array([[0,1],[0,2],[2,1],[2,2]])
    a=np.array([[True,False,True,True],[True,True,False,True]])
    b=np.array([[False,True,True,False],[False,True,True,True]])
    lock=np.array([[False,False,True,False],[False,False,False,False]])
    g=split(obs,a,b,lock)
    np.testing.assert_array_equal(g,[[1,1,2,2],[2,2,0,0]])
    np.testing.assert_array_equal(split(obs[:2],a[:,:2],b[:,:2],lock[:,:2]),g[:,:2])
    assert partition([0.,1.,2.,3.,4.,5.,6.,7.])==[1.,2.,4.]
    print('PASS fixed-count strata, prefix, and exact Shapley accounting',flush=True)


def data(path,expected):
    assert sha(path)==expected
    z=read(path)
    assert not z['GT_open_attempts'] and not z['new_teacher_calls']
    d,v=z['key'].split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    obs=np.asarray(md['videos'][v]['observations'])
    prev,reg,h=tape.fair.context.OUT/z['key']/'sealed.json',read(tape.context.OUT/'plan.json')['cases'][z['key']]['plan'],None
    prior=read(tape.context.OUT/'before_GT.json')
    assert sha(prev)==prior['records'][str(prev)]
    active=Path(reg['retained'])/'actions.json'
    assert sha(active)==z['teacher_tape']
    qids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    lock=fair.fair.paid_mask(read(active),obs,qids)
    masks={k:fair.source_mask(z['tasks'][k],z['seals'][k],md) for k in sorted(set(sum((list(x) for x in EXCHANGES.values()),[])))}
    return z,d,v,md,obs,lock,masks


def one(item):
    guard=gaze.generation_guard()
    path,h=item
    r,d,v,md,obs,lock,masks=data(Path(path),h)
    dest=OUT/d/v
    report={}
    keep=obs[:,0] <= (int(obs[0,0])+int(obs[-1,0]))//2
    card={'unit':{'case':{'pair':d,'evaluated_video':v}},'baseline_sha':h}
    for name,(left,right,last) in EXCHANGES.items():
        a,b,swap=(masks[k] for k in (left,right,last))
        strata=split(obs,a,b,lock)
        short=split(obs[keep],a[:,keep],b[:,keep],lock[:,keep])
        tasks=[]
        support=[int(((a!=swap)&(strata==i)).sum()) for i in range(3)]
        for j in range(8):
            mask=mix(a,swap,strata,j)
            np.testing.assert_array_equal(mask[:,keep],mix(a[:,keep],swap[:,keep],short,j))
            np.testing.assert_array_equal(mask[lock],a[lock])
            for cols in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(mask[:,cols].sum(1),a[:,cols].sum(1))
            if np.array_equal(mask,a):
                t=r['tasks'][left]
            elif np.array_equal(mask,swap):
                t=r['tasks'][last]
            else:
                label=f'{name}_{j}'
                t=compact.save_mask(dest/label,md,mask.ravel(),card,label,r['tasks'][left])
            tasks.append(t)
        report[name]=dict(tasks=tasks,support=support,pins=[sha(Path(t['folder'])/'packed.json') for t in tasks])
    assert not guard
    f=dest/'sealed.json'
    write(f,dict(key=r['key'],source=path,pin=h,exchanges=report,GT_open_attempts=0))
    return str(f),sha(f)


def generate():
    guard=gaze.generation_guard()
    contract()
    parent=tape.OUT/'before_GT.json'
    r=read(parent)
    assert not r['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(one,r['receipts'].items()))
    assert len(units)==8 and not guard
    write(OUT/'before_GT.json',dict(units=units,input=sha(parent),GT_open_attempts=0))


def edits(u):
    from scripts.a800_face_proxy_risk import truth
    _,d,v,md,obs,lock,masks=data(Path(u['source']),u['pin'])
    y=truth(md,'KITTI-V2',v)
    out={}
    for leg,(left,right,last) in EXCHANGES.items():
        a,b,s=(masks[k] for k in (left,right,last))
        g=split(obs,a,b,lock)
        out[leg]=[[int((((s & ~a)&y)&(g==i)).sum()),int((((a & ~s)&y)&(g==i)).sum()),
                   int((((s & ~a)&~y)&(g==i)).sum()),int((((a & ~s)&~y)&(g==i)).sum())] for i in range(3)]
    return out


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    start=perf_counter()
    p=OUT/'before_GT.json'
    z=read(p)
    assert not z['GT_open_attempts'] and z['input']==sha(tape.OUT/'before_GT.json')
    items={}
    for name,pin in z['units'].items():
        f=Path(name)
        assert sha(f)==pin
        o=read(f)
        assert not o['GT_open_attempts']
        items[o['key']]=o
    ready,pending,pins={}, {}, {}
    metrics={}
    with TemporaryDirectory(prefix='tta-count-strata-',dir='/dev/shm') as temp:
        for key,u in items.items():
            for leg,book in u['exchanges'].items():
                for j,(t,h) in enumerate(zip(book['tasks'],book['pins'],strict=True)):
                    f=Path(t['folder'])
                    assert sha(f/'packed.json')==h
                    entry=compact.rehydrate(t,Path(temp))
                    if context.balance.restore_official(t,entry):
                        if f.is_relative_to(OUT):
                            pins[str(f/'official_metrics.json')]=sha(f/'official_metrics.json')
                    else:
                        assert f.is_relative_to(OUT)
                        pending[f]=entry
                    ready[key,leg,j]=entry
        official=evaluate_many(list(pending.values()),max_workers=12,use_cache=False) if pending else {}
        for f,t in pending.items():
            compact.compact_official(t,dict(folder=str(f)))
            pins[str(f/'official_metrics.json')]=sha(f/'official_metrics.json')
        for d in ('C2','C5'):
            metrics[d]={}
            names=sorted(k for k in items if k.startswith(d+'/'))
            for leg in EXCHANGES:
                results=[]
                for j in range(8):
                    value,_,err=fair.result([ready[key,leg,j] for key in names])
                    assert err==0.
                    results.append(value)
                metrics[d][leg]=dict(all_combinations=results,
                        decomposition={k:partition([s[k] for s in results]) for k in ('HOTA','DetA','AssA')})
    with ProcessPoolExecutor(6) as pool:
        rows=dict(zip(items,pool.map(edits,items.values()),strict=True))
    write(OUT/'official_receipts.json',dict(predictions=sha(p),files=pins,exact_recompute_error=0.))
    info=dict(source=sha(p),official=official,results=metrics,row_attribution=rows,
              wall=perf_counter()-start,GT_open_attempts=0)
    write(fair.PUBLIC/(NAME+'.json'),info)
    table=[]
    for d,a in metrics.items():
        for leg,m in a.items():
            values=m['all_combinations']
            table.append([d,leg,values[-1]['HOTA']-values[0]['HOTA'],*m['decomposition']['HOTA']])
    md=['# 在固定人数的排序试验中，差距发生在哪里',
        '两方向各 4 个视频、862 个表达，0 次新教师调用。全部组合先封存，独立官方 TrackEval 后做精确分摊。'
        '以下差值统一为换入排序减人数提供方的原预测。',
        fair.table(['方向','人数提供方','总 HOTA 差','删减原名单','人数相同','原名单外补入'],table),
        '付费保护格的选择保持。所有改动在其它候选上。三个数按实际 HOTA 组合分摊，'
        '合计严格等于两端差值。仅作开发集误差诊断，不据此在相同数据上挑选交换组。'
        '机器结果提供 DetA、AssA 及冻结逐行匹配的归因。',
        f'[事前登记]({NAME}_PROTOCOL.md) · [全精度]({NAME}.json)']
    (fair.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(md)+'\n')
    print('RESULT',table,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
