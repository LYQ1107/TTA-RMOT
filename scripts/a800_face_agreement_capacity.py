"""After sealing, bound the reach of new addresses and measure displaced evidence."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import a800_face_agreement_clauses as trial
from scripts import a800_face_identity_edge_bound as envelope
from scripts.a800_face_predicate_ceiling import hota, matrices

NAME = trial.NAME+'_CAPACITY'
OUT = trial.OUT/'scope'
clock, gaze, read, sha, write = trial.clock, trial.gaze, trial.read, trial.sha, trial.write


def runs(obs,score,base,paid,anchors):
    cols = {tuple(x):j for j,x in enumerate(obs)}
    requests = {(f,q,k) for f,q,k,*_ in paid}
    support = defaultdict(set)
    for t,q,k,state in anchors:
        frame = t
        while (frame,k) in cols and (frame,q,k) not in requests:
            j=cols[frame,k]
            if base[q,j]!=state or (score[q,j]>0)!=state:
                break
            support[q].add(j)
            frame+=1
    return {int(q):sorted(map(int,js)) for q,js in sorted(support.items())}


def freeze(item):
    guard = gaze.generation_guard()
    (source,pin),f = item
    path = Path(source)
    assert sha(path)==pin
    x = read(path)
    d,v,_,target,md,obs,base,score = clock.bank(x['unit'])
    qids = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
    rows = []
    upstream = None
    if f:
        p,h,plan = f
        src = Path(p)
        assert sha(src)==h
        z = read(src)
        assert z['plan']==plan and not z['GT_open_attempts']
        values = src.with_name('scores.json')
        upstream = str(values)
        assert sha(values)==z['scores']
        records = read(values)
        rows=[(r['frame'],qids[r['query_id']],r['track'],r['state']) for r in records]
        assert len(rows)==z['budget']['accepted']
    changes = runs(obs,score,base,x['paid'],rows)
    cut = obs[:,0]<=x['cut']
    short = runs(obs[cut],score[:,cut],base[:,cut],[r for r in x['paid'] if r[0]<=x['cut']],
                 [r for r in rows if r[0]<=x['cut']])
    assert short=={q:[i for i in js if i<cut.sum()] for q,js in changes.items() if any(i<cut.sum() for i in js)}
    assert not guard and not x['GT_open_attempts']
    dst = OUT/d/(v+'.json')
    write(dst,dict(unit=x['unit'],source=str(path),pin=pin,scope=changes,probe=upstream,
                   probe_sha=sha(Path(upstream)) if upstream else None,GT_open_attempts=0))
    return str(dst),sha(dst)


def generate():
    marker=trial.OUT/'before_GT.json'
    original=clock.OUT/'before_GT.json'
    z,s=read(marker),read(original)
    assert not z['GT_open_attempts'] and not s['GT_open_attempts'] and z['plan']==sha(trial.OUT/'plan.json')
    files={Path(name).parts[-3:-1]:(name,h,z['plan']) for name,h in z['units'].items()}
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(freeze,[(p,files.get(Path(p[0]).parts[-2:-1]+(Path(p[0]).stem,)))
                                     for p in s['plans'].items()]))
    assert len(units)==148
    write(OUT/'before_GT.json',dict(units=units,source=sha(marker),GT_open_attempts=0))


def evaluate_unit(item):
    from scripts.a800_face_proxy_risk import truth

    p,h=item
    f=Path(p)
    assert sha(f)==h
    x=read(f)
    assert not x['GT_open_attempts'] and sha(Path(x['source']))==x['pin']
    d,v,_,target,md,obs,base,_=clock.bank(x['unit'])
    parent=Path(x['unit']['task']['folder'])
    base_tables=matrices(parent)
    upper=np.zeros((2,19))
    total=np.zeros((2,19))
    source_rows=np.array([r.split(',')[:6] for r in md['videos'][v]['lines']],float)
    fs=source_rows[:,0].astype(int)
    assert np.array_equal(fs,obs[:,0]+(target=='KITTI-V2'))
    ids=np.unique(source_rows[:,1],return_inverse=True)[1]
    boxes=np.vstack((source_rows[:,2:6],np.zeros(4)))
    nf=max(int(fs.max()),max(q['frame_count'] for q in md['episodes']))+1
    pad=np.full((nf,np.bincount(fs).max()),len(fs),int)
    for t,ix in gaze.by_frame(np.column_stack((fs,ids))).items():
        pad[t,:len(ix)]=ix
    path=envelope.gt_root(target)/'gt_template'/v
    stats=Counter()
    y=truth(md,target,v) if x['probe'] else None
    for q,r in enumerate(md['episodes']):
        tag=r['expression_id']
        old=base_tables[v+'+'+tag]
        total+=old
        js=x['scope'].get(str(q))
        if not js:
            upper+=old
            continue
        allowed=np.zeros(len(fs),bool)
        allowed[js]=True
        raw=np.asarray([z.split(',')[:8] for z in (path/tag/'gt.txt').read_text().splitlines() if z.strip()],
                       dtype=float).reshape(-1,8)
        values,_=envelope.episode(raw,fs,ids,boxes,pad,base[q],allowed)
        u=values[1]
        assert np.all(u[0]+1e-7>=old[0]) and np.all(u[1]<=old[1]+1e-7),(d,v,q)
        upper+=u
        stats.update(touched=1,editable=len(js),addable=int((allowed&~base[q]&y[q]).sum()),
                     removable=int((allowed&base[q]&~y[q]).sum()))
    assert abs(hota(total)-read(parent/'official_completion.json')['HOTA_unrounded'])<1e-8
    if x['probe']:
        origin=read(Path(x['source']))
        ledger={(t,q,tr):p for t,q,tr,_,p in origin['paid']}
        cols={tuple(a):i for i,a in enumerate(obs)}
        qid={r['expression_id']:i for i,r in enumerate(md['episodes'])}
        src=Path(x['probe'])
        assert sha(src)==x['probe_sha']
        for r in read(src):
            t,q,k,before = r['frame'],qid[r['query_id']],r['track'],r['old']
            old_prob=ledger[t,q,before]
            old_truth=y[q,cols[t,before]]
            new_truth=y[q,cols[t,k]]
            pred=r['readout']['JOINT']['match']
            stats.update(slots=1,old_true=int(old_truth),new_true=int(new_truth),
                         old_correct=int((old_prob>.5)==old_truth),new_correct=int((pred>.5)==new_truth))
    return d,v,dict(base=total.tolist(),upper=upper.tolist(),counts=dict(stats))


def evaluate():
    f=OUT/'before_GT.json'
    seal=read(f)
    assert not seal['GT_open_attempts'] and seal['source']==sha(trial.OUT/'before_GT.json')
    envelope.contract()
    with ProcessPoolExecutor(12) as pool:
        values=list(pool.map(evaluate_unit,seal['units'].items()))
    results={}
    history=read(trial.pilot.PUBLIC/'face_latest_count_identity_20261203.json')
    table=[]
    for d in gaze.PAIRS:
        rows=[r for name,_,r in values if name==d]
        base=hota(np.sum([r['base'] for r in rows],axis=0))
        upper=hota(np.sum([r['upper'] for r in rows],axis=0))
        assert upper+1e-8>=base and abs(base-history['metrics'][d]['BASE']['HOTA'])<1e-8
        cost=Counter()
        for r in rows:
            cost.update(r['counts'])
        single=history['single_box_reference'][d]['single']
        results[d]=dict(base=base,upper=upper,budget=dict(cost),single=single,relative=upper-single)
        table.append([d,*[cost[k] for k in ('slots','old_true','new_true','old_correct','new_correct','touched',
                                           'editable','addable','removable')],base,upper,upper-single])
    upper=mean(z['upper'] for z in results.values())
    reference=mean(z['single'] for z in results.values())
    assert sum(z['budget']['slots'] for z in results.values())==685
    dest=trial.pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(results=results,upper=upper,reference=reference,
                                        source=sha(f),details=values,oracle_only=True))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 一致区换问的旧址代价与局部 HOTA 上界',
        '【GT，仅诊断】查对 685 个实际重渲染且同费用的替换槽。统计原地址与新地址的完整真匹配和整句答案，'
        '另为沿着同一段因果一致轨迹修正名单计算上界。没有改变全量正式名单。',
        trial.pilot.table(['方向','换问','原址真','新址真','原答正确','新整句答正确','触达表达','自由行',
                           '真补入','真删除','正式HOTA','局部上界','上界减满额单框'],table),
        f'六向上界 {upper:.6f}，较满预算单框 {upper-reference:+.6f} HOTA。'
        '上界保留了旧实现的其它输出，不扣除撤问题的交叉传播损失。它不限制重新分配更大预算、改变原时钟或跨轨迹传播的方案。',
        f'[登记]({NAME}_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print('support bound',upper,upper-reference,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
