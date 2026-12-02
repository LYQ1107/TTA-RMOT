"""Use prospective residual answers at the original paid addresses in full KITTI tracking."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_clause_probe as probe
from scripts import a800_face_kitti_compound_halfspace as compound
from scripts import a800_face_kitti_halfspace_fair as fair

NAME='face_kitti_clause_replay_20261203'
MODULE='scripts.a800_face_kitti_clause_replay'
OUT=probe.OUT.with_name(NAME)
gaze,read,sha,write=probe.gaze,probe.read,probe.sha,probe.write
full=fair.full
TARGET=probe.TARGET
ARMS=('LOCAL','HOLD','HOLD_AT_PARENT','PARENT_AT_HOLD')


def plan():
    guard=gaze.generation_guard()
    contract()
    source=compound.OUT/'before_GT.json'
    independent=full.independent.OUT/'before_GT.json'
    a,b=read(source),read(independent)
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    entries={}
    for u in a['units']:
        d,v=u['parent']['pair'],u['parent']['video']
        md=gaze.subset_metadata(TARGET,v)
        route=compound.clauses([e['query_text'] for e in md['episodes']])
        queries={e['expression_id']:route[i] for i,e in enumerate(md['episodes']) if i in route}
        ledger=full.independent.OUT/'units'/d/v/'sealed.json'
        assert sha(ledger)==b['units'][str(ledger.parent)]
        z=read(ledger)
        book=Path(z['book'])
        assert sha(book)==z['answers_sha'] and not z['GT_open_attempts']
        entry=entries.setdefault(v,dict(lists={},ledgers={},used={}))
        entry['ledgers'][d]=[str(book),sha(book),z['calls']]
        count=0
        for row in read(book):
            qid,t,k=row['query_id'],row['frame_id'],row['track_id']
            if qid not in queries or not (phrase:=probe.residual(row['query_text'])):
                continue
            _,side,*_=queries[qid]
            key=t,qid
            item=entry['lists'].setdefault(key,dict(frame=t,residual=phrase,side=side,
                                        query={x:row[x] for x in ('query_text','query_id','view')},source={}))
            asked=dict(key=row['key'],causal_frames=row['causal_frames'])
            previous=item['source'].setdefault(k,asked)
            assert previous==asked and item['query']['view']==row['view']
            count+=1
        entry['used'][d]=count
    for v,z in entries.items():
        z['lists']=[dict(row,tracks=sorted(row['source'])) for _,row in sorted(z['lists'].items())]
    assert len(entries)==4 and not guard
    write(OUT/'plan.json',dict(cases=entries,compound=sha(source),independent=sha(independent),GT_open_attempts=0))
    print({v:[z['used'],sum(len(r['tracks']) for r in z['lists'])] for v,z in entries.items()},flush=True)


def launch():
    probe.probe.launch(output=OUT,module=MODULE)


def transition(old,joint,residual,inside):
    if not inside or (old>.5)!=(joint>.5) or .5 in (old,joint,residual):
        return None
    return (residual>.5) if (residual>.5)!=(joint>.5) else None


def apply(base,obs,side,kinds,route,events):
    local,held=base.copy(),base.copy()
    state={}
    edits=Counter()
    for t,ix in gaze.by_frame(obs).items():
        for q,k,col,old,joint,new in events.get(t,()):
            kind,direction,*_=route[q]
            inside=kinds[col]==kind and side[col]==direction
            action=transition(old,joint,new,inside)
            edits['covered']+=1
            edits['different_original_sign']+=int((old>.5)!=(joint>.5))
            state[q,k]=action
            if action is not None:
                local[q,col]=action
                edits['promote' if action else 'retract']+=1
        for col in ix:
            track=int(obs[col,1])
            for q,(kind,direction,*_) in route.items():
                if kinds[col]==kind and side[col]==direction and (answer:=state.get((q,track))) is not None:
                    held[q,col]=answer
    return local,held,edits


def contract():
    obs=np.array([[f,k] for f in range(4) for k in (1,2)])
    base=np.zeros((1,8),bool)
    sides=np.array([1,1,1,1,-1,1,1,1])
    kinds=np.ones(8,int)
    events={1:[(0,1,2,.2,.3,.8)],3:[(0,1,6,.4,.6,.8)]}
    a,b,t=apply(base,obs,sides,kinds,{0:(1,1)},events)
    np.testing.assert_array_equal(a,b)
    assert list(np.flatnonzero(b[0]))==[2] and t['promote']==1
    assert t['different_original_sign']==1
    print('PASS side support, before-answer causality and restoration after next reply',flush=True)


def generation_unit(job):
    guard=gaze.generation_guard()
    unit,registered,pin=job
    old=next(x for x in unit['tasks'] if x['method']=='FACTOR')
    d,v=old['pair'],old['video']
    root=OUT/'predictions'/d/v
    receipt=root/'sealed.json'
    if receipt.exists():
        return read(receipt)
    teacher=OUT/v/'sealed.json'
    assert sha(teacher)==pin and sha(OUT/v/'scores.json')==read(teacher)['scores_sha']
    fresh={}
    data=read(OUT/v/'scores.json')
    for row in data:
        a,b=(row['arms'][arm] for arm in probe.ASK)
        assert a['visual']==b['visual'] and a['tokens']==b['tokens']
        ident=row['frame_id'],row['query_id'],row['track_id']
        assert ident not in fresh
        fresh[ident]=row
    book,h,total=registered['ledgers'][d]
    assert sha(Path(book))==h
    ledger=read(Path(book))
    md=gaze.subset_metadata(TARGET,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    index={(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    route=compound.clauses([e['query_text'] for e in md['episodes']])
    side,kinds,moving,_=compound.witnesses(v,bank,obs)
    events={}
    scope=[]
    for r in ledger:
        t,qid,k=r['frame_id'],r['query_id'],r['track_id']
        if ids[qid] not in route:
            continue
        key=t,qid,k
        row=fresh.get(key)
        if row is None:
            continue
        assert r['key']==row['key'] and r['causal_frames']==row['causal_frames'] and max(row['causal_frames'])<=t
        col=index[t,k]
        q=ids[qid]
        event=[q,k,col,r['probability'],row['arms']['JOINT']['prob'],row['arms']['RESIDUAL']['prob']]
        if route[q][3] and moving[col]:
            event[-1]=event[-2]
        events.setdefault(t,[]).append(event)
        scope.append([t,qid,k])
    assert len(ledger)==total and len(scope)==registered['used'][d]
    parent=gaze.mask_from_seal(Path(old['folder']),md)
    local,hold,edits=apply(parent,obs,side,kinds,route,events)
    split=(int(obs[0,0])+int(obs[-1,0]))//2
    n=int(np.searchsorted(obs[:,0],split,side='right'))
    short={f:r for f,r in events.items() if f<=split}
    a,b,_=apply(parent[:,:n],obs[:n],side[:n],kinds[:n],route,short)
    np.testing.assert_array_equal(a,local[:,:n])
    np.testing.assert_array_equal(b,hold[:,:n])
    # The original compound rule vetoes confirmed motion for stationary queries.
    for q,(_,_,_,stationary,_) in route.items():
        if stationary:
            local[q,moving]=parent[q,moving]
            hold[q,moving]=parent[q,moving]
    original_order=fair.rank_check.joint.OUT/'prior'/d/v
    p=read(original_order/'sealed.json')
    stamp=read(fair.rank_check.joint.OUT/'priors.json')
    assert sha(original_order/'sealed.json')==stamp['units'][str(original_order)]
    assert sha(original_order/'order.npy')==p['order'] and not p['GT_open_attempts']
    rank=np.load(original_order/'order.npy',mmap_mode='r')
    x=fair.project_framewise(fair.operational_order(rank,hold,obs),parent,obs)
    y=fair.project_framewise(fair.operational_order(rank,parent,obs),hold,obs)
    tasks=[]
    assert not guard
    for arm,mask in zip(ARMS,(local,hold,x,y),strict=True):
        tasks.append(full.publish_prediction(root/arm,md,mask,d,arm))
    for arm,mask in (('LOCAL',local),('HOLD',hold)):
        edits[arm+'_adds']=int((mask&~parent).sum())
        edits[arm+'_drops']=int((~mask&parent).sum())
    moved=dict(tasks=tasks,parent=dict(old,method='PARENT'),edits=dict(edits),calls=total,
               replaced=len(scope),verified=scope,GT_open_attempts=0)
    write(receipt,moved)
    print(d,v,dict(edits),flush=True)
    return moved


def generate():
    guard=gaze.generation_guard()
    p,source,answers=(OUT/'plan.json',compound.OUT/'before_GT.json',OUT/'before_GT.json')
    a,b,c=map(read,(p,source,answers))
    assert a['compound']==sha(source) and c['plan']==sha(p)
    assert not any(z['GT_open_attempts'] for z in (a,b,c))
    jobs=[]
    for u in b['units']:
        old=next(x for x in u['tasks'] if x['method']=='FACTOR')
        assert sha(Path(old['folder'])/'predictions_seal.json')==b['pins'][old['folder']]
        v=old['video']
        jobs.append((u,a['cases'][v],c['pins'][v]))
    with ProcessPoolExecutor(8) as pool:
        units=list(pool.map(generation_unit,jobs))
    tasks=[t for u in units for t in u['tasks']]
    pins={}
    for t in tasks:
        f=Path(t['folder'])
        gaze.verify_predictions(f)
        pins[str(f)]=sha(f/'predictions_seal.json')
    assert len(tasks)==len(pins)==32 and not guard
    write(OUT/'predictions_before_GT.json',dict(tasks=tasks,units=units,pins=pins,GT_open_attempts=0,
                  inputs={str(f):sha(f) for f in (p,source,answers)}))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    p=OUT/'predictions_before_GT.json'
    z=read(p)
    assert not z['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in z['inputs'].items())
    assert all(sha(Path(f)/'predictions_seal.json')==h for f,h in z['pins'].items())
    official=evaluate_many(z['tasks'],max_workers=20,use_cache=False)
    assert not official['cache_hits'] and official['evaluated_tasks']==32
    stats,table_rows,deltas,costs={},{},{},[]
    for d in ('C2','C5'):
        units=[u for u in z['units'] if u['parent']['pair']==d]
        ts=[t for u in units for t in [u['parent'],*u['tasks']]]
        scores={}
        table_rows[d]=[]
        for arm in ('PARENT',*ARMS):
            use=[t for t in ts if t['method']==arm]
            m,_,err=full.run.cold.result(use)
            assert len(use)==4 and err==0
            scores[arm]=m
            table_rows[d].append([d,arm,*[m[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50')]])
        stats[d]=scores
        deltas[d]=dict(HOLD=scores['HOLD']['HOTA']-scores['PARENT']['HOTA'],
                      rank_at_parent=scores['HOLD_AT_PARENT']['HOTA']-scores['PARENT']['HOTA'],
                      rank_at_hold=scores['HOLD']['HOTA']-scores['PARENT_AT_HOLD']['HOTA'])
    for v,h in read(OUT/'before_GT.json')['pins'].items():
        f=OUT/v/'sealed.json'
        assert sha(f)==h
        a=read(f)
        for arm,m in a['costs'].items():
            costs.append([v,a['physical_gpu'],arm,m['samples'],m['tokens'],m['forward'],m['wall']])
    passed=all(v['HOLD']>0 and v['rank_at_parent']>=0 for v in deltas.values())
    q=full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(predictions_sha=sha(p),official=official,stats=stats,deltas=deltas,
         passed=passed,costs=costs,edits=[dict(u['edits'],pair=u['parent']['pair'],video=u['parent']['video'],
                      calls=u['calls'],replaced=u['replaced']) for u in z['units']]))
    table=fair.table
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 原地址的剩余谓词全视频复评',
        '四视频、两源、32 份新预测先封存后独立官评。复算误差 0.0。'
        '根据原付费账本重建原图、请求键和因果帧。两种问法使用相同双视野像素和视觉 token。',
        table(['方向','读出','HOTA','DetA','AssA','IDF1','TP50','FP50'],[r for a in table_rows.values() for r in a]),
        table(['方向','保持答复差','固定原人数差','固定新人数差'],[[d,*a.values()] for d,a in deltas.items()]),
        table(['视频','GPU','实答方式','实际调用','视觉 token','forward 秒','实答墙钟秒'],costs),
        table(['方向','视频','旧总调用','匹配调用','整句符号改变','直接肯定','直接否定','持续增行','持续减行'],
              [[u['parent']['pair'],u['parent']['video'],u['calls'],u['replaced'],
                *[u['edits'].get(k,0) for k in ('different_original_sign','promote','retract','HOLD_adds','HOLD_drops')]]
               for u in z['units']]),
        f'晋级门槛为 {passed}。原方法每地址仍是一问，同地址两种问法为本次诊断额外前向。全部为 DEV。',
        f'[原登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(deltas,passed,flush=True)


def diagnose():
    """With sealed predictions untouched, measure recoverable positives per paid slot."""
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'predictions_before_GT.json'
    z=read(p)
    plan=read(OUT/'plan.json')
    assert not z['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in z['inputs'].items())
    rows=[]
    for v,case in plan['cases'].items():
        md=gaze.subset_metadata(TARGET,v)
        bank=md['videos'][v]
        obs=np.asarray(bank['observations'])
        frames=gaze.by_frame(obs)
        index={(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
        ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        route=compound.clauses([e['query_text'] for e in md['episodes']])
        side,kinds,_,_=compound.witnesses(v,bank,obs)
        labels=truth(md,TARGET,v)
        for d,(book,h,_) in case['ledgers'].items():
            assert sha(Path(book))==h
            sealed=next(u for u in z['units'] if (u['parent']['pair'],u['parent']['video'])==(d,v))
            assert len(sealed['verified'])==case['used'][d]
            groups=defaultdict(list)
            for t,q,k in sealed['verified']:
                groups[t,ids[q]].append(index[t,k])
            tally=Counter()
            for (t,q),asked in groups.items():
                kind,direction,*_=route[q]
                ix=frames[t]
                inside=(side==direction)&(kinds==kind)
                contradicted=(side==-direction)|(kinds!=kind)
                assert len(set(asked))==len(asked)
                y=labels[q].astype(bool,copy=False)
                positive=int(y[asked].sum())
                admissible=int((y[ix]&~contradicted[ix]).sum())
                possible=int(y[ix].sum())
                tally.update(calls=len(asked),strict_supported=int(inside[asked].sum()),
                    contradicted=int(contradicted[asked].sum()),asked_positive=positive,
                    viable_positive=admissible,all_positive=possible,
                    geometric_cap=min(len(asked),admissible),unrestricted_cap=min(len(asked),possible))
            rows.append(dict(pair=d,video=v,**tally))
    names=('calls','strict_supported','contradicted','asked_positive','viable_positive','all_positive',
           'geometric_cap','unrestricted_cap')
    totals={d:{k:sum(r[k] for r in rows if r['pair']==d) for k in names} for d in ('C2','C5')}
    title=NAME+'_ADDRESS_AUDIT'
    q=full.run.PUBLIC/title
    write(q.with_suffix('.json'),dict(predictions_sha=sha(p),rows=rows,totals=totals,GT_after_seal=True))
    headers=('方向','视频','实际提问','严格同侧同类','可直接反证','已问真匹配',
             '兼容真匹配','全部真匹配','相同配额的兼容容量','相同配额的无约束容量')
    table=fair.table(headers,[[r['pair'],r['video'],*[r[k] for k in names]] for r in rows]+
                           [[d,'全部',*[r[k] for k in names]] for d,r in totals.items()])
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 原付费地址的几何反证与固定预算容量',
        '独立离线 GT 诊断，输入为此前封存数据，候选和预测完全保持。'
        '每个原来有合取提问的逐句逐帧名单固定提问量。容量是当前候选中可与 GT 匹配的数目截于该配额，'
        '允许在同一句、同一帧内改问另一轨迹。兼容容量排除错误类别或对侧全框，跨中线候选仍可问。'
        '这些值只计候选命中，既非教师准确率也非 HOTA 上限。',
        table,
        '本诊断用于决定是否优先调整问谁。不会改变原地址换问法的晋级记录，全部为 DEV。',
        f'[全视频复评]({NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(totals,flush=True)


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('phase',choices=('plan','launch','worker','generate','evaluate','diagnose'))
    a.add_argument('video',nargs='?')
    args=a.parse_args()
    if args.phase=='worker':
        probe.probe.worker(args.video,output=OUT,arms=probe.ASK,variant=probe.variant)
    else:
        globals()[args.phase]()
