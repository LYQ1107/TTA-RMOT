"""Causal persistence controls and a separate oracle for the sealed ADD support."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_consensus as original
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table

NAME='face_kitti_add_persistence_20261202'
OUT=original.OUT.with_name(NAME)
REPORT=original.REPORT.with_name(NAME)
joint,gaze,read,write,sha=original.joint,original.gaze,original.read,original.write,original.sha
ARMS=('RUN3','RUN6','MATCHED','AUDIT')
BUCKETS=('1','2','3–5','6+')
HORIZONS=(1,2,5)
BOOK='STATIC'


def follow(obs, base, support, known, order, groups, actions):
    """All decisions and audit weights at t use only earlier completed frames."""
    n, m=base.shape
    age=np.zeros((n,m),dtype=np.int32)
    mask={key:base.copy() for key in ARMS}
    total=np.zeros((int(max(groups))+1,2),dtype=int)
    yes=np.zeros_like(total,dtype=float)
    seen=set()
    previous={}
    stats=Counter()
    for f,ix in gaze.by_frame(obs).items():
        ids={int(obs[j,1]):int(j) for j in ix}
        for tr,j in ids.items():
            at,prior=previous.get(tr,(-2,-1))
            past=age[:,prior] if at==f-1 else 0
            age[:,j]=np.where(support[:,j] & ~known[:,j],past+1,0)
        eligible=~base[:,ix] & support[:,ix] & ~known[:,ix]
        seconds=age[:,ix]
        run=eligible & (seconds>=3)
        mask['RUN3'][:,ix]|=run
        mask['RUN6'][:,ix]|=eligible & (seconds>=6)
        # At fixed per-query count, candidates are drawn from the same ADD pool.
        rank=np.argsort(np.argsort(-np.where(eligible,order[:,ix],-np.inf),axis=1,kind='stable'),
                        axis=1,kind='stable')
        matched=rank<run.sum(1)[:,None]
        mask['MATCHED'][:,ix]|=matched
        assert not (matched & ~eligible).any()
        assert np.array_equal(mask['RUN3'][:,ix].sum(1),mask['MATCHED'][:,ix].sum(1))
        g=np.broadcast_to(groups[:,None],eligible.shape)
        h=(seconds>=3).astype(int)
        amount=total[g,h]
        estimate=(2+yes[g,h])/(4+amount)
        allow=(seconds>=3)
        allow=np.where(amount>=8,np.where(estimate>.6,True,np.where(estimate<.4,False,allow)),allow)
        chosen=eligible&allow
        mask['AUDIT'][:,ix]|=chosen
        stats.update(audit_added=int((chosen & ~run).sum()),audit_suppressed=int((run & ~chosen).sum()))
        next_observations=[]
        for q,tr,p in actions.get(f,()):
            key=q,tr
            if key in seen:
                continue
            seen.add(key)
            at,previous_row=previous.get(tr,(-2,-1))
            if at!=f-1 or base[q,previous_row] or age[q,previous_row]==0:
                continue
            slot=int(groups[q]),int(age[q,previous_row]>=3)
            next_observations.append((slot,p))
            stats['audited_prior_add_candidates']+=1
        for slot,p in next_observations:
            total[slot]+=1
            yes[slot]+=p
        previous={tr:(f,j) for tr,j in ids.items()}
    for k,x in mask.items():
        assert not (base & ~x).any() and np.array_equal(x[known],base[known])
    return mask,age,dict(stats,observations=total.tolist(),positive_mass=yes.tolist())


def contract():
    obs=np.array([(1,4),(1,9),(2,4),(2,9),(3,4),(3,9),(5,4),(5,9)])
    support=np.ones((1,len(obs)),dtype=bool)
    known=np.zeros_like(support)
    known[0,5]=True
    base=np.zeros_like(support)
    a,age,_=follow(obs,base,support,known,np.arange(len(obs))[None,:],np.array([0]),{3:[(0,9,.9)]})
    np.testing.assert_array_equal(age,[[1,1,2,2,3,0,1,1]])
    np.testing.assert_array_equal(a['RUN3'],[[False,False,False,False,True,False,False,False]])
    assert np.array_equal(a['RUN3'],a['AUDIT']) and not a['RUN6'].any()
    print('PASS source continuity, gaps, protected answers and equal-count projection',flush=True)


def inputs(row, *, separate_support=False):
    base,book,_,meta,obs,setup=joint.input_for(row)
    case=row['unit']['case']
    d,v=case['pair'],case['evaluated_video']
    fold=original.fold.OUT/'units'/d/v/BOOK
    direct=original.direct.OUT/'units'/d/v
    for path,home in [(fold,original.fold.OUT),(direct,original.direct.OUT)]:
        seal=read(home/'before_GT.json')
        assert not seal['GT_open_attempts'] and sha(path/'sealed.json')==seal['units'][str(path)]
    c,a=[read(p/'sealed.json') for p in (fold,direct)]
    if BOOK=='P':
        pred=joint.OUT/'prior'/d/v
        seal=read(joint.OUT/'priors.json')
        fp=book
        task=base['task']
        add_task=None
    else:
        pred=joint.OUT/'units'/d/v/BOOK
        seal=read(joint.OUT/'before_GT.json')
        fp=pred/'actions.json'
        local=original.OUT/'units'/d/v
        local_seal=read(original.OUT/'before_GT.json')
        assert not local_seal['GT_open_attempts'] and sha(local/'sealed.json')==local_seal['units'][str(local)]
        l=read(local/'sealed.json')
        assert not l['GT_open_attempts'] and sha(fp)==l['book']
        add_task=next(t for t in l['tasks'] if t['method']=='ADD')
        task=read(pred/'sealed.json')['tasks'][0]
    assert not seal['GT_open_attempts'] and sha(pred/'sealed.json')==seal['units'][str(pred)]
    r=read(pred/'sealed.json')
    assert not any(x['GT_open_attempts'] for x in (r,c,a))
    answer_sha=sha(book) if BOOK=='P' else r['actions']
    assert sha(fp)==answer_sha==c['book']==a['paid'][BOOK]
    base=gaze.mask_from_seal(Path(task['folder']),meta)
    notice=gaze.mask_from_seal(Path(next(k for k in a['tasks'] if k['method']==BOOK+'_DIRECT')['folder']),meta)
    other=gaze.mask_from_seal(Path(next(k for k in c['tasks'] if k['method']=='FOLD')['folder']),meta)
    ids={q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    calls=defaultdict(list)
    journal=read(fp)
    for answer in journal:
        calls[ids[answer['query_id']],answer['track_id']].append((answer['frame_id'],answer['probability']))
    known=original.fold.direct_cells(obs,len(ids),calls)
    if add_task is not None:
        add=gaze.mask_from_seal(Path(add_task['folder']),meta)
        assert np.array_equal(add,base|(notice&other&~known))
    assert sha(pred/'order.npy')==r['order']
    order=np.load(pred/'order.npy',mmap_mode='r')
    vocab=sorted(set(setup['groups']))
    groups=np.asarray([vocab.index(k) for k in setup['groups']])
    support = (notice,other) if separate_support else notice&other
    return meta,obs,base,support,known,order,groups,vocab,joint.primary.events(journal,ids),task,add_task,sha(fp)


def unit(row):
    guard=gaze.generation_guard()
    c=row['unit']['case']
    d,v=c['pair'],c['evaluated_video']
    path=OUT/'units'/d/v
    path.mkdir(parents=True,exist_ok=True)
    marker=path/'sealed.json'
    meta,obs,base,support,known,order,groups,vocab,actions,parent,add,book=inputs(row)
    if marker.exists():
        s=read(marker)
        assert s['book']==book and not s['GT_open_attempts']
        for t in s['tasks']:
            gaze.verify_predictions(Path(t['folder']))
        assert not guard
        return str(path),sha(marker)
    mask,age,stats=follow(obs,base,support,known,order,groups,actions)
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    take=obs[:,0]<=cut
    short,short_age,_=follow(obs[take],base[:,take],support[:,take],known[:,take],order[:,take],groups,actions)
    np.testing.assert_array_equal(short_age,age[:,take])
    tasks=[]
    if BOOK=='P':
        mask={'ADD':base|(support&~known)}
        short={'ADD':base[:,take]|(support[:,take]&~known[:,take])}
    for arm,result_rows in mask.items():
        np.testing.assert_array_equal(result_rows[:,take],short[arm])
        folder=path/arm
        gaze.seal_mask(folder,meta,result_rows.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                       method=arm,GT_open_attempts=len(guard))
        gaze.verify_predictions(folder)
        tasks.append(dict(pair=d,video=v,method=arm,folder=str(folder)))
    if BOOK=='P':
        add=tasks[0]
    # Keep only observation age for ADD-eligible cells for sealed offline attribution.
    eligible=(~base)&support&~known
    points=np.nonzero(eligible)
    np.savez_compressed(path/'ages.npz',query=points[0],observation=points[1],
                        age=age[points],shape=base.shape)
    assert not guard
    write(marker,dict(parent=dict(parent,method='JOINT'),add=add,tasks=tasks,book=book,
                      calls=row['calls'],age_sha256=sha(path/'ages.npz'),audit=stats,vocabulary=vocab,
                      GT_open_attempts=0))
    print(d,v,int(eligible.sum()),stats['audited_prior_add_candidates'] if 'audited_prior_add_candidates' in stats else 0,
          flush=True)
    return str(path),sha(marker)


def generate():
    guard=gaze.generation_guard()
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(unit,joint.fixed.registration()))
    tasks=[t for path in units for t in read(Path(path)/'sealed.json')['tasks']]
    assert not guard and len(units)==8 and len(tasks)==(8 if BOOK=='P' else 32)
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,GT_open_attempts=0,seconds=perf_counter()-start))


def offline_diagnostic(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin=item
    folder=Path(path)
    d,v=folder.parts[-2:]
    marker=folder/'sealed.json'
    assert sha(marker)==pin
    r=read(marker)
    assert not r['GT_open_attempts']
    a=folder/'ages.npz'
    assert sha(a)==r['age_sha256']
    meta=gaze.subset_metadata('KITTI-V2',v)
    y=truth(meta,'KITTI-V2',v)
    x=gaze.mask_from_seal(Path(r['parent']['folder']),meta)
    with np.load(a) as z:
        q,col,h=(z[k] for k in ('query','observation','age'))
        assert tuple(z['shape'])==y.shape==x.shape and not x[q,col].any()
    add=gaze.mask_from_seal(Path(r['add']['folder']),meta)
    assert len(h)==(add & ~x).sum()
    cls=np.digitize(h,HORIZONS,right=True)
    matched=y[q,col]
    results={name:dict(rows=int((cls==i).sum()),matching=int(((cls==i)&matched).sum()))
             for i,name in enumerate(BUCKETS)}
    oracle=x.copy()
    oracle[q[matched],col[matched]]=True
    dest=OUT/'oracle'/d/v
    gaze.seal_mask(dest,meta,oracle.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],method='ORACLE_ADD',
                   status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(meta['episodes']),
                   extra=dict(offline_oracle_uses_GT=True,truth_source='complete one-to-one candidate match'))
    return dict(pair=d,ages=results,task=dict(pair=d,video=v,method='ORACLE_ADD',folder=str(dest)))


def f25_composition(metrics):
    reference=REPORT.with_name('face_route1_fair_synthesis_20261202.json')
    f25=read(reference)['results']['F25']
    assert set(f25)=={f'C{i}' for i in range(1,7)} and set(metrics)=={'C2','C5'}
    for direction,records in metrics.items():
        assert records['JOINT']==f25[direction]['primary']
    rows={}
    for direction,record in f25.items():
        base=record['primary']['HOTA']
        updated=metrics[direction]['ADD']['HOTA'] if direction in metrics else base
        rows[direction]=dict(F25=base,KITTI_ADD=updated,delta=updated-base,
                             vs_single_full=updated-record['full']['SINGLE_SOFT_KD']['HOTA'],
                             vs_best_full=updated-max(x['HOTA'] for x in record['full'].values()),
                             vs_best_same=updated-max(x['HOTA'] for x in record['same'].values()))
    columns=tuple(rows['C1'])
    return dict(reference_sha256=sha(reference), directions=rows,
                macro={c:mean(row[c] for row in rows.values()) for c in columns})


def evaluate():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start=perf_counter()
    f=OUT/'before_GT.json'
    manifest=read(f)
    assert not manifest['GT_open_attempts']
    official=gaze.official_part(f,OUT/'official.json')['official']
    with ProcessPoolExecutor(8) as pool:
        diagnosis=list(pool.map(offline_diagnostic,manifest['units'].items()))
    oracle_tasks=[x['task'] for x in diagnosis]
    with ProcessPoolExecutor(8) as pool:
        assert len(list(pool.map(oracle_evaluate,oracle_tasks)))==8
    rows=[]
    metrics={}
    audit=defaultdict(Counter)
    evidence=defaultdict(lambda:defaultdict(Counter))
    tasks=[*manifest['tasks'],*oracle_tasks]
    for key,pin in manifest['units'].items():
        p=Path(key)/'sealed.json'
        assert sha(p)==pin
        info=read(p)
        d=Path(key).parent.name
        tasks.append(info['parent'])
        if BOOK!='P':
            tasks.append(info['add'])
        audit[d].update({k:v for k,v in info['audit'].items() if isinstance(v,int)})
        audit[d]['calls']+=info['calls']
    for z in diagnosis:
        for key,counts in z['ages'].items():
            evidence[z['pair']][key].update(counts)
    for d in ('C2','C5'):
        m={}
        for arm in ('JOINT','ADD',*(ARMS if BOOK!='P' else ()), 'ORACLE_ADD'):
            group=[t for t in tasks if t['pair']==d and t['method']==arm]
            assert len(group)==4
            r,_,error=result(group)
            assert error<=1e-9
            m[arm]=r
            rows.append([d,arm,r['HOTA'],r['HOTA']-m['JOINT']['HOTA'],r['DetA'],r['AssA'],r['TP50'],r['FP50'],r['rows']])
        metrics[d]=m
    flags={arm:all(metrics[d][arm]['HOTA']>metrics[d]['ADD']['HOTA'] and
                        metrics[d][arm]['AssA']>=metrics[d]['ADD']['AssA'] for d in metrics)
           for arm in ('RUN3','RUN6','AUDIT') if BOOK!='P'}
    dest=REPORT
    data=dict(ledger=BOOK,metrics=metrics,triage=evidence,audit=audit,per_video_age=diagnosis,official=official,
              GT_open_attempts=0,seal=sha(f),eligible=flags,oracle=True,new_teacher_calls=0,new_GPU_calls=0,
              generation_seconds=manifest['seconds'],evaluation_seconds=perf_counter()-start)
    if BOOK=='P':
        data['dev_composition']=f25_composition(metrics)
    write(dest.with_suffix('.json'),data)
    detail=[[d,k,w['rows'],w['matching'],w['matching']/max(1,w['rows'])]
            for d,groups in sorted(evidence.items()) for k,w in groups.items()]
    text=('# KITTI 原始付费选址的即时补入复现' if BOOK=='P' else '# KITTI 联合输出的补入有效期')+'\n\n'
    text+=table(['方向','方法','HOTA','JOINT 差','DetA','AssA','TP50','FP50','行数'],rows)
    text+='\n\n'+table(['方向','因果连续年龄（帧）','原可补入行','事后 IoU≥.5 匹配','匹配比例'],detail)
    if BOOK=='P':
        c=data['dev_composition']
        composition_rows=[*c['directions'].items(),('宏平均',c['macro'])]
        text+='\n\n按方向组合验算只替换两条 KITTI 原选址的输出，其余四向引用已封存的 F25 官评。'
        text+='采用原方向等权平均。此为在既有 DEV 数据上确定 KITTI 适用范围后的比较。'
        text+='\n\n'+table(['方向','F25','KITTI 补入组合','F25 差','单框满额差','最强满额差','最强同调用差'],
                            [[d,*row.values()] for d,row in composition_rows])
    else:
        text+='\n\n'+table(['方向','原问题数','可核对上帧补入的独立实答','AUDIT 放宽新增','AUDIT 收紧抑制'],
                             [[d,a['calls'],a['audited_prior_add_candidates'],a['audit_added'],a['audit_suppressed']]
                              for d,a in sorted(audit.items())])
        text+=f"\n\n两向共同晋级方案为 {', '.join(k for k,v in flags.items() if v) or '空'}。"
    text+='\n\nORACLE_ADD 仅用于事后诊断，筛选目标是已有完整候选的一对一 IoU≥.5 匹配。其它预测生成 GT 访问为零。'
    text+='原时钟的真实答复在所有臂中共享。 [登记](face_kitti_add_persistence_20261202_PROTOCOL.md)\n'
    dest.with_suffix('.md').write_text(text,encoding='utf-8')
    print(rows,flags,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    p.add_argument('--ledger',choices=('STATIC','P'),default=BOOK)
    args=p.parse_args()
    BOOK=args.ledger
    if BOOK=='P':
        OUT=OUT.with_name(OUT.name+'_prior')
        REPORT=REPORT.with_name(REPORT.name+'_prior')
    globals()[args.phase]()
