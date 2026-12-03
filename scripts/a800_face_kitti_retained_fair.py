"""Evaluate the same KITTI geometry and temporal ordering on both sides of count swaps."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_compound_fair as old_fair
from scripts import a800_face_kitti_context_validity as context
from scripts.a800_face_causal_fair_kitti_slices import CATEGORY
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_kitti_query_refresh import protected_projection

NAME = 'face_kitti_retained_fair_20261203'
OUT = context.OUT.with_name(NAME)
PUBLIC, table = context.PUBLIC, context.table
gaze, read, sha, write = context.gaze, context.read, context.sha, context.write
compact, spatial = context.compact, context.spatial
fair, budget = old_fair.fair, old_fair.budget
SOURCES = {
    'context': context.OUT / 'before_GT.json',
    'old_fair': old_fair.OUT / 'before_GT.json',
    'old_half': fair.OUT / 'before_GT.json',
    'budget': budget.OUT / 'before_score.json',
    'kd': budget.kd.OUT / 'before_GT.json',
}
OPPONENTS = ('NEAR_FACE_SOFT_KD', 'NEAR_FACE_POOLED')
DIRECTIONS = ['C2', 'C5']


def percentile(scores):
    # Match the established decreasing-score order, including ties.
    order = np.argsort(-scores, axis=1, kind='stable')
    rank = np.empty(order.shape, float)
    rel = np.linspace(1., 0., order.shape[1]) if order.shape[1] > 1 else [0.5]
    np.put_along_axis(rank, order, np.broadcast_to(rel, order.shape), axis=1)
    return rank


def rankings(scores, native, obs, side, queries, side_scope, events):
    """Order by past and current percentiles with prospective audits on first answers."""
    initial = context.operational_order(scores, native, obs)
    query_groups = [(k, bool(s)) for (k, _), s in zip(queries, side_scope, strict=True)]
    side_only = np.asarray(side_scope, bool)
    groups = sorted(set(query_groups))
    memories = {}
    audited = set()
    losses = {g: {} for g in groups}
    totals = dict.fromkeys(groups, 0.)
    variants = {k: np.empty_like(initial) for k in ('HISTORY', 'ADAPT')}
    stats = Counter()
    for frame, cols in gaze.by_frame(obs).items():
        current = percentile(initial[:, cols])
        tracks = obs[cols, 1].tolist()
        by_track = {tr:j for j,tr in enumerate(tracks)}
        past = np.zeros_like(current)
        previous = np.zeros_like(current)
        available = np.zeros(current.shape, bool)
        activate = available.copy()
        sides = side[cols]
        for j, (track, now_side) in enumerate(zip(tracks, sides, strict=True)):
            old = memories.get(track)
            if old is None or old[0] != frame - 1:
                continue
            _, old_side, previous[:,j], past[:,j] = old
            switched = old_side != 0 and now_side != 0 and old_side != now_side
            available[:,j] = ~side_only if switched else True
            for group in groups:
                n = len(losses[group]) - int(track in losses[group])
                if n >= 4 and (totals[group] - losses[group].get(track, 0.)) / n >= .02:
                    activate[:,j] |= [q == group for q in query_groups]
        activate &= available
        stats.update(available=int(available.sum()), activated=int(activate.sum()))
        for mode, use in (('HISTORY',available), ('ADAPT',activate)):
            cost = np.where(use, .5 * (current + past), current)
            variants[mode][:, cols] = 2. * native[:, cols] + cost
        for q,track,p in events.get(frame, ()):
            address = (q,track)
            j = by_track[track]
            group = query_groups[q]
            if address not in audited and track not in losses[group] and available[q,j]:
                first = (previous[q,j] - p)**2
                history = (past[q,j] - p)**2
                gain = float(first-history)
                totals[group] += gain
                losses[group][track] = gain
            audited.add(address)
        for j,(track,value) in enumerate(zip(tracks,sides,strict=True)):
            old = memories.get(track)
            previous_side = old[1] if old is not None and old[0] == frame-1 else 0
            filtered = np.where(available[:,j], .2*current[:,j]+.8*past[:,j], current[:,j])
            memories[track] = (frame, int(value or previous_side), current[:,j], filtered)
    audit = [{'category':g[0],'side':g[1],'tracks':len(losses[g]),'brier_improvement_sum':totals[g]}
             for g in groups]
    return {'BASE': initial, **variants}, dict(stats), audit


def contract():
    obs=np.array([(t,tr) for t in range(6) for tr in range(3)])
    side=np.array([-1,-1,1]*6)
    side[9]=1
    score=np.array([[9,8,7,6,7,8,2,3,4,8,1,6,7,4,8,1,2,3]], float)
    native=score>4
    events={2:[(0,0,.9),(0,1,.2)],4:[(0,1,.8)]}
    queries=[(1,False)]
    a, support, audit=rankings(score,native,obs,side,queries,[True],events)
    assert support['activated']==0 and sum(r['tracks'] for r in audit)==2
    for k,z in a.items():
        np.testing.assert_array_equal(fair.project_framewise(z,native,obs),native)
        prefix=rankings(score[:,:12],native[:,:12],obs[:12],side[:12],queries,[True],events)[0][k]
        np.testing.assert_array_equal(z[:,:12],prefix)
    np.testing.assert_array_equal(percentile(np.array([[0.,0.,1.]])),[[.5,0.,1.]])
    assert a['HISTORY'][0,9]%2==1.0
    print('PASS held-out history, context reset, native-roster parity, and prefix', flush=True)


def book_events(rows, qids, control):
    grouped=defaultdict(list)
    for row in rows:
        a=row['request'] if control else row
        p=row['answer']['yes_probability'] if control else a['probability']
        assert max(row['causal_frames'])<=a['frame_id']
        grouped[a['frame_id']].append((qids[a['query_id']],a['track_id'],p))
    return grouped


def source_mask(task, pin, md):
    p=Path(task['folder'])
    stamp=p/('packed.json' if (p/'packed.json').exists() else 'predictions_seal.json')
    assert sha(stamp)==pin
    return context.ref_mask(task,md)


def one(address, paths):
    guard=gaze.generation_guard()
    d,v=address
    dest=OUT/d/v
    done=dest/'sealed.json'
    if done.exists():
        stamp=read(done)
        assert stamp['address']==list(address) and stamp['GT_open_attempts']==0
        for label,ref in stamp['tasks'].items():
            root=Path(ref['folder'])
            seal=root/'packed.json'
            assert stamp['seals'][label]==sha(seal if seal.exists() else root/'predictions_seal.json')
            compact.check_mask(root)
        return str(done),sha(done)
    z={k:read(p) for k,p in paths.items()}
    assert not any(r['GT_open_attempts'] for r in z.values())
    source=next((Path(p),h) for p,h in z['context']['records'].items() if tuple(Path(p).parts[-3:-1])==tuple(address))
    mark,pin=source
    assert sha(mark)==pin
    r=read(mark)
    assert not r['GT_open_attempts']
    origin=read(context.OUT/'plan.json')['cases'][f'{d}/{v}']['plan']
    ret=Path(origin['retained'])
    assert sha(ret/'sealed.json')==origin['retained_sha']
    ledger=read(ret/'sealed.json')
    assert ledger['order']==sha(ret/'order.npy') and ledger['actions']==sha(ret/'actions.json')
    main_book=read(ret/'actions.json')
    main_cost=[ledger['calls'],ledger['cost']['tokens']]
    assert main_cost==[r['calls'],r['tokens']]
    fixed=next(u for u in z['old_fair']['units'] if tuple(u['address'])==tuple(address))
    matrix=next(u for u in z['old_half']['units'] if (u['main']['pair'],u['main']['video'])==tuple(address))
    qcost=next(u for u in z['budget']['units'] if (u['direction'],u['video'])==tuple(address))
    assert main_cost==fixed['main_cost']==matrix['main_cost']==[qcost['main_calls'],qcost['main_tokens']]
    md=gaze.subset_metadata('KITTI-V2',v)
    obs=np.asarray(md['videos'][v]['observations'])
    side,types,moving,motion=spatial.witnesses(v,md['videos'][v],obs)
    assert motion==r['motion']
    texts=[e['query_text'] for e in md['episodes']]
    queries=[context.intent(t) for t in texts]
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    simple,compound=spatial.half.scope(texts),spatial.clauses(texts)
    side_scope=simple[:,0]!=0
    side_scope[list(compound)] = True
    protect=fair.paid_mask(main_book,obs,ids)
    main=source_mask(r['tasks']['RET_GEO'],r['outputs']['RET_GEO'],md)
    before=source_mask(r['tasks']['RETAIN'],r['outputs']['RETAIN'],md)
    np.testing.assert_array_equal(context.common(before,protect,side,types,moving,simple,compound),main)
    source_rank=np.load(ret/'order.npy',mmap_mode='r')
    assert source_rank.shape==main.shape
    cut=obs[:,0] <= (int(obs[0,0])+int(obs[-1,0]))//2

    def ordered(raw, roster, book, control):
        events=book_events(book,ids,control)
        args=(queries,side_scope,events)
        rank,counts,proxy=rankings(raw,roster,obs,side,*args)
        short=rankings(raw[:,cut],roster[:,cut],obs[cut],side[cut],*args)[0]
        for k,v in rank.items():
            np.testing.assert_array_equal(v[:,cut],short[k])
            np.testing.assert_array_equal(fair.project_framewise(v,roster,obs),roster)
        return rank,dict(counts=counts,proxy=proxy)

    ranked, main_support=ordered(source_rank,main,main_book,False)
    input_pins={str(mark):pin,str(ret/'sealed.json'):origin['retained_sha']}
    outputs, tasks, guards, scores, costs = {}, {}, {}, {}, {}
    refs_by_label={t['method']:t for t in matrix['refs']}
    official_by_arm={t['method']:t for t in fixed['tasks']}
    control_scope={}
    for view,limits in qcost['views'].items():
        for level,tag in zip(fair.LEVELS,(limits['tag'],'FULL'),strict=True):
            kd=budget.kd.OUT/'units'/tag/d/v
            assert sha(kd/'sealed.json')==z['kd']['units'][str(kd)]
            manifest=read(kd/'sealed.json')
            cfg=manifest['outputs'][view]
            assert not manifest['GT_open_attempts'] and cfg['features']==9352 and cfg['steps']==4800
            answers=kd/view/'answers.json'
            assert sha(answers)==cfg['answers_sha']
            docs=read(answers)
            label=f'{level}_{view}'
            cost=[len(docs),sum(x['answer']['visual_tokens'] for x in docs)]
            assert cost==fixed['cost'][label] and all(x>=y for x,y in zip(cost,main_cost,strict=True))
            costs[label]=cost
            input_pins[str(kd/'sealed.json')]=sha(kd/'sealed.json')
            lock=fair.paid_mask(docs,obs,ids,control=True)
            for a in fair.ARMS:
                name=f'{label}_{a}'
                raw_ref=refs_by_label[name+'_RAW']
                root=Path(raw_ref['folder'])
                raw_hash=sha(root/'predictions_seal.json')
                verified=next(t for t in manifest['tasks'] if t['folder']==str(root))
                assert verified['method']==raw_ref['method'].removesuffix('_RAW') or verified['method'].endswith('_'+a)
                raw=source_mask(raw_ref,raw_hash,md)
                same_type=context.type_decode(raw,lock,types,queries)['TYPE_GENERIC']
                out=context.common(same_type,lock,side,types,moving,simple,compound)
                np.testing.assert_array_equal(raw[lock],out[lock])
                archive=official_by_arm[name]
                h=z['old_fair']['pins'][archive['folder']]
                if np.array_equal(source_mask(archive,h,md),out):
                    tasks[name]=archive
                else:
                    outputs[name]=out
                input_pins[str(root/'predictions_seal.json')]=raw_hash
                if name in OPPONENTS:
                    order=np.load(root/'causal_scores.npy',mmap_mode='r')
                    np.testing.assert_array_equal(order>0,raw)
                    scores[name],control_scope[name]=ordered(order,out,docs,True)
                    guards[name]=(out,lock)
    all_keys={}
    for name,(donor,lock) in guards.items():
        union=lock|protect
        for a,order,provider in [(f'MAIN_AT_{name}',ranked,donor),(f'{name}_AT_MAIN',scores[name],main)]:
            for mode in ('BASE','HISTORY','ADAPT'):
                p=protected_projection(order[mode],provider,union,obs)
                np.testing.assert_array_equal(p[union],provider[union])
                for cols in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(p[:,cols].sum(1),provider[:,cols].sum(1))
                key=f'{a}_{mode}_UNION'
                outputs[key]=p
                all_keys[key]=int((p!=provider).sum())
            key=a+'_BASE_FREE'
            outputs[key]=fair.project_framewise(order['BASE'],provider,obs)
            all_keys[key]=int((outputs[key]!=provider).sum())
    card={'unit':{'case':{'pair':d,'evaluated_video':v}},'baseline_sha':pin}
    tasks.update(MAIN=r['tasks']['RET_GEO'],FORMAL=r['tasks']['FORMAL'])
    by_result={}
    from hashlib import sha256
    for name,pred in outputs.items():
        digest=sha256(np.packbits(pred).tobytes()).hexdigest()
        if digest not in by_result:
            by_result[digest]=compact.save_mask(dest/name,md,pred.ravel(),card,name,r['tasks']['RET_GEO'])
        tasks[name]=by_result[digest]
    pins={}
    for k,t in tasks.items():
        root=Path(t['folder'])
        seal=root/'packed.json'
        pins[k]=sha(seal if seal.exists() else root/'predictions_seal.json')
        compact.check_mask(root)
    assert not guard
    write(done,dict(address=address,tasks=tasks,seals=pins,inputs=input_pins,costs=costs,main_cost=main_cost,
                    observation_support=main_support,rival_support=control_scope,edits=all_keys,
                    GT_open_attempts=0,new_teacher_calls=0))
    print(d,v,len(outputs),len(by_result),flush=True)
    return str(done),sha(done)


def generate():
    guard=gaze.generation_guard()
    contract()
    start=perf_counter()
    context_records=read(SOURCES['context'])['records']
    addresses=[tuple(Path(p).parts[-3:-1]) for p in context_records]
    assert len(addresses)==len(set(addresses))==8
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(one,a,SOURCES) for a in sorted(addresses)]
        records=dict(job.result() for job in jobs)
    assert not guard
    write(OUT/'before_GT.json',dict(records=records,sources={str(p):sha(p) for p in SOURCES.values()},
                              seconds=perf_counter()-start,GT_open_attempts=0,new_teacher_calls=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_kitti_balanced_coverage import restore_official
    t0=perf_counter()
    p=OUT/'before_GT.json'
    master=read(p)
    assert not master['GT_open_attempts'] and not master['new_teacher_calls']
    assert all(sha(Path(m))==sig for m,sig in master['sources'].items())
    official_pins={}
    measures={}
    category=read(CATEGORY)['mapping']
    assert all(sha(Path(f))==h for f,h in master['records'].items())
    units=[read(Path(f)) for f in master['records']]
    assert len(units)==8 and not any(x['GT_open_attempts'] for x in units)
    with TemporaryDirectory(prefix='tta-kitti-retained-fair-',dir='/dev/shm') as temp:
        pending, decoded, tasks={}, {}, {}
        for u in units:
            d,v=u['address']
            for name,t in u['tasks'].items():
                root=Path(t['folder'])
                marker=root/'packed.json'
                assert u['seals'][name]==sha(marker if marker.exists() else root/'predictions_seal.json')
                if root not in decoded:
                    task=compact.rehydrate(t,Path(temp)) if marker.exists() else t
                    decoded[root]=task
                    if marker.exists():
                        if not restore_official(t,task):
                            pending[root]=task
                        else:
                            official_pins[str(root/'official_metrics.json')]=sha(root/'official_metrics.json')
                tasks[d,v,name]=decoded[root]
        run=evaluate_many(list(pending.values()),max_workers=20,use_cache=False) if pending else {}
        for root,task in pending.items():
            assert root.is_relative_to(OUT),root
            compact.compact_official(task,dict(folder=str(root)))
            official_pins[str(root/'official_metrics.json')]=sha(root/'official_metrics.json')
        for d in DIRECTIONS:
            clips=sorted(u['address'][1] for u in units if u['address'][0]==d)
            measures[d]={}
            groups={v:context.group_queries(gaze.subset_metadata('KITTI-V2',v)) for v in clips}
            for v, queries in groups.items():
                for q,tags in queries.items():
                    tags.append(category[v+'+'+q])
            for name in sorted({n for g,_,n in tasks if g==d}):
                entries=[tasks[d,v,name] for v in clips]
                m,_,error=result(entries)
                assert error==0.0
                m['slices']=context.slices(entries,groups)
                measures[d][name]=m
    seal=OUT/'official_receipts.json'
    write(seal,dict(predictions=sha(p),files=official_pins,exact_recompute_error=0.0))
    z=dict(befores=sha(p),official=run,official_seal=sha(seal),metrics=measures,eval_seconds=perf_counter()-t0,
           scope={f"{u['address'][0]}/{u['address'][1]}":{k:u[k] for k in ('main_cost','costs','edits','observation_support','rival_support')}
                  for u in units},GT_open_attempts=0,new_teacher_calls=0,generation_seconds=master['seconds'])
    report(z)


def report(z):
    native,counts,limits=[],[],{}
    for d,vals in z['metrics'].items():
        h=lambda k:vals[k]['HOTA']
        main=h('MAIN')
        own=[(name,v) for name,v in vals.items() if name in ('MAIN','FORMAL') or '_AT_' not in name]
        for name,val in own:
            native.append([d,name,val['HOTA'],val['DetA'],val['AssA'],val['DetRe'],val['IDF1'],
                           val['slices']['car']['HOTA'],val['slices']['pedestrian']['HOTA'],val['slices']['motion']['HOTA']])
        near=max((h(k),k) for k in vals if k.startswith('NEAR') and '_AT_' not in k)
        full=max((h(k),k) for k in vals if k.startswith('FULL') and '_AT_' not in k)
        limits[d]=[main-h('FORMAL'),main-near[0],main-full[0],near[1],full[1]]
        for other in OPPONENTS:
            for suffix in ('BASE_FREE','BASE_UNION','HISTORY_UNION','ADAPT_UNION'):
                take=f'MAIN_AT_{other}_{suffix}'
                swap=f'{other}_AT_MAIN_{suffix}'
                counts.append([d,other,suffix,h(take)-h(other),main-h(swap),h(take),h(swap)])
    ok=all(x[1]>0 and x[2]>0 for x in limits.values()) and all(
        row[3]>0 and row[4]>0 for row in counts if row[2] in ('BASE_FREE','BASE_UNION'))
    variants={}
    for variant in ('HISTORY','ADAPT'):
        baseline={(r[0],r[1]):r[3:5] for r in counts if r[2]=='BASE_UNION'}
        experiments=[r for r in counts if r[2]==variant+'_UNION']
        variants[variant]=all(r[3]>max(0,baseline[r[0],r[1]][0]) and
                              r[4]>max(0,baseline[r[0],r[1]][1]) for r in experiments)
    z.update(gates=dict(base=ok,ranking=variants),native_deltas=limits)
    write(PUBLIC/(NAME+'.json'),z)
    buf=['# KITTI 共同读出、近档比较与双向人数锁定',
         f'预登记晋级 {ok}，历史排序门槛 {variants}。四视频两方向。生成 GT 打开为零，新增教师调用为零。完整预测封存后由独立官方评测进程处理，复算误差 0.0。',
         table(['方向','方法','HOTA','DetA','AssA','DetRe','IDF1','车辆 HOTA','行人 HOTA','动静 HOTA'],native),
         table(['方向','主减正式','主减近档最高','主减满额最高','近档最高','满额最高'],[[d,*v] for d,v in limits.items()]),
         table(['方向','双视野对照','规则','固定对照人数的主方法优势','固定主人数的主方法优势','主方法@对照人数','对照@主方法人数'],counts),
         'UNION 锁定双方付费地址并集，保持人数提供方的决策。HISTORY 与 ADAPT 对两方使用同一排序算法，单独更改一侧的效果可直接比较同列。全部结果是 DEV 点估计。',
         f"封存墙钟 {z['generation_seconds']:.2f} 秒，官评与归因 {z['eval_seconds']:.2f} 秒。源像素推理及实际付费成本保持原记录。",
         f'[预登记]({NAME}_PROTOCOL.md) · [逐视频证据与精确指标]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(buf)+'\n')
    print('RESULT',ok,limits,counts,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','unit','generate','evaluate'))
    parser.add_argument('address',nargs='?')
    args=parser.parse_args()
    if args.phase=='unit':
        one(args.address.split('/'),SOURCES)
    else:
        globals()[args.phase]()
