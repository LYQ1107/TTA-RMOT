"""Measure which tracking errors a wider observation could actually reach."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_latest_count_identity as parent
from scripts.a800_face_measurement_tables import table

NAME = 'face_observation_reach_20261204'
OUT = Path('/dev/shm') / NAME
PROTOCOL = parent.PUBLIC / (NAME + '_PROTOCOL.md')
archive, gaze, read, sha, write = parent.archive, parent.gaze, parent.read, parent.sha, parent.write
SCOPES = ('POINT', 'QUERY_LIST', 'OBJECT_QUERIES', 'SCENE')
ARMS = tuple(group + '_' + kind for group in SCOPES for kind in ('HOLD', 'FRESH'))


def anchor_index(obs, nq, book, fps):
    """Return the most recent visible observation column for each permitted cell."""
    _, columns = np.unique(obs[:, 1], return_inverse=True)
    size = int(columns.max()) + 1
    memories = dict(POINT=np.full((nq, size), -1, np.int32),
                    QUERY_LIST=np.full((nq, size), -1, np.int32),
                    OBJECT_QUERIES=np.full((1, size), -1, np.int32),
                    SCENE=np.full((1, size), -1, np.int32))
    last_frame = np.full(size, -2, np.int32)
    forecasts = {g:np.full((len(m), len(obs)), -1, np.int32) for g,m in memories.items()}
    pending = defaultdict(list)
    for t,q,k,*_ in book:
        pending[t].append((q,k))
    horizon = int(fps)
    for t,rows in gaze.by_frame(obs).items():
        tr = columns[rows]
        discontinuous = tr[last_frame[tr] != t - 1]
        for m in memories.values():
            m[:, discontinuous] = -1
        last_frame[tr] = t
        where = {int(obs[r,1]):r for r in rows}
        events = pending.get(t, ())
        if events:
            for q,k in events:
                r = where[k]
                memories['POINT'][q, columns[r]] = r
                memories['OBJECT_QUERIES'][0, columns[r]] = r
            qs = sorted({q for q,_ in events})
            memories['QUERY_LIST'][np.ix_(qs,tr)] = rows
            memories['SCENE'][0, tr] = rows
        for g,m in memories.items():
            src = m[:,tr]
            valid = (src >= 0) & (t - obs[np.maximum(src,0), 0] < horizon)
            forecasts[g][:,rows] = np.where(valid,src,-1)
    return forecasts


def replay(base, labels, indices, obs, fps):
    predictions, counts = {}, {}
    q = np.arange(len(base))[:, None]
    pos = labels & ~base
    neg = ~labels & base
    for group, choices in indices.items():
        choice = np.broadcast_to(choices, base.shape)
        scope = choice >= 0
        pinned = labels[q, np.maximum(choice,0)]
        predictions[group + '_HOLD'] = np.where(scope,pinned,base)
        predictions[group + '_FRESH'] = np.where(scope,labels,base)
        age = obs[None,:,0] - obs[np.maximum(choice,0), 0]
        counts[group] = dict(covered=int(scope.sum()),
                             positive_reachable=int((scope & pos).sum()),
                             negative_reachable=int((scope & neg).sum()),
                             stale=int((scope & (pinned != labels)).sum()),
                             age_counts=[[int(x.sum()),int((x & (pinned != labels)).sum())] for x in (
                                 scope & (age==0), scope & (0<age) & (age<fps/2), scope & (fps/2<=age))])
        for kind in ('HOLD','FRESH'):
            m = predictions[group + '_' + kind]
            add, remove = m & ~base, base & ~m
            counts[group][kind] = [int(x.sum()) for x in (add & labels, add & ~labels, remove & labels, remove & ~labels)]
    counts['BASE'] = dict(missed_matching=int(pos.sum()), selected_unmatched=int(neg.sum()), candidates=int(base.size))
    return predictions, counts


def contract():
    obs = np.array([(0,1),(0,3),(1,1),(1,3),(2,1),(3,3),(4,1),(4,3)])
    index = anchor_index(obs,2,[(0,0,1),(3,1,3)],fps=2)
    np.testing.assert_array_equal(index['POINT'],[[0,-1,0,-1,-1,-1,-1,-1],[-1,-1,-1,-1,-1,5,-1,5]])
    np.testing.assert_array_equal(index['QUERY_LIST'],[[0,1,0,1,-1,-1,-1,-1],[-1,-1,-1,-1,-1,5,-1,5]])
    np.testing.assert_array_equal(index['OBJECT_QUERIES'],[[0,-1,0,-1,-1,5,-1,5]])
    np.testing.assert_array_equal(index['SCENE'],[[0,1,0,1,-1,5,-1,5]])
    before = np.zeros((2,len(obs)),bool)
    labels = before.copy()
    labels[0,0] = True
    labels[0,3] = True
    out,stats = replay(before,labels,index,obs,2)
    assert out['QUERY_LIST_HOLD'][0,2] and not out['QUERY_LIST_HOLD'][0,3]
    assert out['QUERY_LIST_FRESH'][0,3] and not out['QUERY_LIST_FRESH'][0,2]
    assert stats['QUERY_LIST']['stale'] == 2
    print('PASS same-frame receipt, four scopes, one-second age, gap reset and stale correction audit',flush=True)


def unit_plan(item):
    guard = gaze.generation_guard()
    ref,h = item
    f = Path(ref)
    row = read(f)
    assert sha(f)==h and not row['GT_open_attempts']
    d,v,_,target,md,obs,base,_ = archive.bank(row['unit'])
    fps = archive.FPS[target]
    indices = anchor_index(obs,len(md['episodes']),row['paid'],fps)
    stop = (int(obs[0,0])+int(obs[-1,0]))//2
    early = obs[:,0] <= stop
    prefix = anchor_index(obs[early],len(md['episodes']),[r for r in row['paid'] if r[0]<=stop],fps)
    for name,mask in indices.items():
        np.testing.assert_array_equal(mask[:,early],prefix[name])
    root = OUT/'scope'/d/v
    root.mkdir(parents=True,exist_ok=True)
    data = root/'index.npz'
    np.savez_compressed(data,obs=obs,**indices)
    proof = root/'sealed.json'
    assert not guard
    write(proof,dict(direction=d, video=v, source=(ref,h), prediction=row['unit']['seal_sha256'],
                     payload=sha(data), prefix_end=stop, fps=fps, GT_open_attempts=0,
                     episodes=len(base), calls=row['unit']['calls'], tokens=row['unit']['tokens']))
    return str(proof),sha(proof)


def register():
    start = perf_counter()
    guard = gaze.generation_guard()
    contract()
    source = archive.OUT/'before_GT.json'
    data = read(source)
    assert not data['GT_open_attempts'] and len(data['plans'])==148
    assert all(sha(Path(f))==h for f,h in data['margin_hashes'].items())
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(unit_plan,data['plans'].items()))
    totals = {k:sum(read(Path(f))[k] for f in units) for k in ('episodes','calls','tokens')}
    assert totals==dict(episodes=3506,calls=14038,tokens=2422554) and len(units)==148 and not guard
    write(OUT/'before_GT.json',dict(units=units, source=sha(source), protocol=sha(PROTOCOL),
                  totals=totals, seconds=perf_counter()-start, GT_open_attempts=0))
    print('SCOPE SEALED',len(units),totals,flush=True)


def oracle_unit(item):
    from scripts.a800_face_proxy_risk import truth

    path,h = item
    f = Path(path)
    row = read(f)
    assert sha(f)==h and not row['GT_open_attempts']
    source,digest = row['source']
    original = read(Path(source))
    assert sha(Path(source))==digest and original['unit']['seal_sha256']==row['prediction']
    d,v,model,target,meta,obs,base,_ = archive.bank(original['unit'])
    file = f.with_name('index.npz')
    assert sha(file)==row['payload']
    with np.load(file) as arrays:
        np.testing.assert_array_equal(obs,arrays['obs'])
        scopes = {g:arrays[g] for g in SCOPES}
    labels = truth(meta,target,v)
    outputs,counts = replay(base,labels,scopes,obs,row['fps'])
    root = OUT/'oracle'/d/v
    tasks = {'BASE':original['unit']['task']}
    pins = {'BASE':row['prediction']}
    compact = {}
    for method,mask in outputs.items():
        label = 'ORACLE_'+method
        where = root/method
        gaze.seal_mask(where,meta,mask.ravel(),target=target,model=model,method=label,
                       GT_open_attempts=len(meta['episodes']),status='SEALED_ORACLE_AFTER_GT',
                       extra=dict(offline_oracle_uses_GT=True,input_plan_sha256=h,source_GT_open_attempts=0))
        pins[method] = sha(where/'predictions_seal.json')
        tasks[method] = dict(pair=d,video=v,method=label,folder=str(where))
        compact[method] = np.packbits(mask.ravel())
    archive_file = root/'packed_oracle_masks.npz'
    np.savez_compressed(archive_file,shape=np.asarray(base.shape),**compact)
    receipt = root/'unit.json'
    write(receipt,dict(direction=d,video=v,tasks=tasks,pins=pins,counters=counts,scope=(path,h),
                       packed=sha(archive_file),offline_oracle_uses_GT=True))
    return str(receipt),sha(receipt)


def oracle():
    start = perf_counter()
    source = OUT/'before_GT.json'
    scopes = read(source)
    assert not scopes['GT_open_attempts'] and scopes['protocol']==sha(PROTOCOL)
    assert scopes['source']==sha(archive.OUT/'before_GT.json')
    with ProcessPoolExecutor(14) as pool:
        units = dict(pool.map(oracle_unit,scopes['units'].items()))
    assert len(units)==148
    write(OUT/'before_eval.json',dict(units=units,source=sha(source),oracle=True,seconds=perf_counter()-start))
    print('ORACLE SEALED',len(units)*len(ARMS),flush=True)


def evaluate():
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start = perf_counter()
    p = OUT/'before_eval.json'
    signed = read(p)
    reg = OUT/'before_GT.json'
    assert signed['source']==sha(reg) and signed['oracle'] and not read(reg)['GT_open_attempts']
    units = []
    tasks = []
    for ref,h in signed['units'].items():
        f = Path(ref)
        unit = read(f)
        assert sha(f)==h and unit['offline_oracle_uses_GT']
        for arm,task in unit['tasks'].items():
            assert sha(Path(task['folder'])/'predictions_seal.json')==unit['pins'][arm]
        tasks.extend(unit['tasks'][m] for m in ARMS)
        units.append(unit)
    assert len(units)==148
    with ProcessPoolExecutor(16) as pool:
        consumed = list(pool.map(oracle_evaluate,tasks))
    receipts = {}
    reused = 0
    for folder in map(Path,consumed):
        f = folder/'official_completion.json'
        row = read(f)
        assert row['status']=='PASS' and row['offline_oracle_uses_GT']
        assert row['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert row['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        reused += row['exact_episode_reuse']
        receipts[str(f)] = sha(f)
    receipt = OUT/'official.json'
    write(receipt,dict(source=sha(p),files=receipts,exact_episode_reuse=reused,exact_recompute_error=0.))
    metrics,intervals,audit = {},{},{}
    for d,(_,target) in gaze.PAIRS.items():
        local = [u for u in units if u['direction']==d]
        per_video = defaultdict(dict)
        metrics[d] = {}
        for arm in ('BASE',*ARMS):
            values,detail,error = result([u['tasks'][arm] for u in local])
            assert error==0.
            metrics[d][arm] = values
            for v,s in detail.items():
                key = archive.recording(v) if target=='SportsMOT' else v
                per_video[key][arm] = per_video[key].get(arm,0)+s
        intervals[d] = {arm:archive.intervals(per_video,arm,'BASE',target=='KITTI-V2') for arm in ARMS}
        audit[d] = {}
        for g in (*SCOPES,'BASE'):
            source = [u['counters'][g] for u in local]
            audit[d][g] = {k:np.sum([x[k] for x in source],axis=0).tolist() for k in source[0]}
    summarize(metrics,intervals,audit,reg,p,receipt,list(signed['units']),perf_counter()-start)


def summarize(metrics,intervals,audit,reg,seal,receipt,units,seconds):
    published = read(parent.PUBLIC/(parent.NAME+'.json'))
    reference = published['single_box_reference']
    for d,group in metrics.items():
        assert group['BASE']['HOTA']==published['metrics'][d]['BASE']['HOTA']
    single = mean(x['single'] for x in reference.values())
    macro = {a:mean(x[a]['HOTA'] for x in metrics.values()) for a in ('BASE',*ARMS)}
    gate = single+15.
    rows = [[a,macro[a],macro[a]-single,macro[a]-macro['BASE'],max(0.,gate-macro[a])] for a in ('BASE',*ARMS)]
    machine = dict(metrics=metrics,paired=intervals,audit=audit,macro=macro,macro_single_box=single,goal_first_tier=gate,
                   totals=read(reg)['totals'],register_sha=sha(reg),oracle_prediction_sha=sha(seal),
                   official_sha=sha(receipt),root=str(OUT),units=units,eval_seconds=seconds,
                   offline_oracle_uses_GT=True,GT_open_attempts_scope=0,teacher_calls=0,GPU_hours=0)
    write(parent.PUBLIC/(NAME+'.json'),machine)
    text = [
        '# 六方向时钟固定的观察范围与证据有效期',
        '【ORACLE，仅诊断】覆盖 148 个方向–视频单元和 3,506 条表达。每个反事实都使用相同来源的 14,038 个已付费地址。FRESH 表示许可范围内可随时获知正确成员。HOLD 只读取相应历史时刻的理想答复并保持最多一秒。所有结果均为 DEV。',
        table(['方法','宏 HOTA','相对历史满额单框','相对正式 F25','距 +15'],rows),
        table(['方向','方法','HOTA','对正式','DetA','AssA','IDF1','行数','95% 配对聚类区间'],[
            [d,a,z['HOTA'],z['HOTA']-vals['BASE']['HOTA'],z['DetA'],z['AssA'],z['IDF1'],z['rows'],
             intervals[d].get(a,{}).get('ci95') or '点估计'] for d,vals in metrics.items() for a,z in vals.items()]),
        table(['方向','范围','原漏选候选中可触达 %','原误选中可触达 %','许可内标签过期 %',
               'HOLD 新增匹配／新增误选／误删匹配／删误选'],[
            [d,g,100*vals[g]['positive_reachable']/max(1,vals['BASE']['missed_matching']),
             100*vals[g]['negative_reachable']/max(1,vals['BASE']['selected_unmatched']),
             100*vals[g]['stale']/max(1,vals[g]['covered']),vals[g]['HOLD']]
            for d,vals in audit.items() for g in SCOPES]),
        f"原答复总视觉 token 2,422,554。各范围是反事实信息权限，实际同成本视觉读取和收益仍需验证。"
        f"新增 GPU 与教师均为 0。作用域生成 GT 打开 0，先封存作用域，再由独立 oracle 读取标签。"
        f"全部反事实封存后运行官方 TrackEval，精确复算误差为 0.0。容量计算 {read(reg)['seconds']:.2f} 秒，官评和汇总 {seconds:.2f} 秒。",
        f'[预登记]({PROTOCOL.name}) · [机器报告]({NAME}.json)',
    ]
    (parent.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print('MACRO',macro, flush=True)


def families():
    from scripts.a800_face_kitti_entailment_scope import predicate
    from scripts.a800_face_kitti_latest_predicate_capacity import families as broad_scope
    from scripts.a800_face_predicate_ceiling import hota, matrices

    scopes = ('STRICT','VISUAL_PREDICATES','ALL')
    arms = ('BASE','OBJECT_QUERIES_HOLD','OBJECT_QUERIES_FRESH')
    hold,fresh = arms[1:]
    definition = parent.PUBLIC/(NAME+'_FAMILIES_PROTOCOL.md')
    official = OUT/'official.json'
    evidence = read(official)
    seal = OUT/'before_eval.json'
    signed = read(seal)
    assert evidence['source']==sha(seal) and signed['oracle']
    paths = {}
    count = defaultdict(lambda:np.zeros(len(scopes),int))
    total = defaultdict(lambda:np.zeros((len(scopes),len(arms),2,19)))
    colors = ('body:','worn:','all:','shirt:','tshirt:','coat:','jacket:','shorts:','pants:','jeans:','skirt:')
    atoms = {'car','vehicle','person','stationary','moving','position:left','position:right',
             'tshirt','shirt','coat','jacket','shorts','pants','jeans','skirt'}

    for ref,pin in signed['units'].items():
        r = read(Path(ref))
        d,v = r['direction'],r['video']
        if d not in ('C2','C5'):
            continue
        assert sha(Path(ref))==pin
        paths[f'{d}/{v}'] = {}
        series = []
        for arm in arms:
            folder = Path(r['tasks'][arm]['folder'])
            receipt = folder/'official_completion.json'
            assert sha(folder/'predictions_seal.json')==r['pins'][arm]
            signature = sha(receipt)
            if arm!=arms[0]:
                assert evidence['files'][str(receipt)]==signature
            paths[f'{d}/{v}'][arm] = signature
            series.append(matrices(folder))
        base = series[0]
        queries = gaze.subset_metadata('KITTI-V2',v)['episodes']
        assert all(set(x)=={v+'+'+q['expression_id'] for q in queries} for x in series)
        for ep in queries:
            text = ep['query_text']
            tag = predicate(text)
            strict = bool(tag and all(x in atoms or x.startswith(colors) for x in tag))
            allowed = np.asarray([strict,broad_scope(text)[3],True],bool)
            key = v+'+'+ep['expression_id']
            count[d] += allowed
            for i,current in enumerate(series):
                total[d][:,i] += np.where(allowed[:,None,None],current[key],base[key])
    assert len(paths)==8
    completed = read(parent.PUBLIC/(NAME+'.json'))
    scores = {d:{s:dict(zip(arms,map(hota,values),strict=True)) for s,values in zip(scopes,data,strict=True)}
              for d,data in total.items()}
    current = {d:values['BASE']['HOTA'] for d,values in completed['metrics'].items()}
    for d,group in scores.items():
        assert abs(group['ALL'][fresh]-completed['metrics'][d][fresh]['HOTA'])<1e-9
        assert abs(group['ALL'][hold]-completed['metrics'][d][hold]['HOTA'])<1e-9
        assert abs(group['ALL']['BASE']-current[d])<1e-9
    dance = read(parent.PUBLIC/'face_dance_dual_readout_20261203.json')
    conditioned = dict(current,**{d:dance['scores'][d]['RSI_ANY']['HOTA'] for d in ('C1','C6')})
    gate = completed['goal_first_tier']
    macro = {s:{name:dict(formal=mean(dict(current,**{d:v[s][name] for d,v in scores.items()}).values()),
                          conditional=mean(dict(conditioned,**{d:v[s][name] for d,v in scores.items()}).values()))
                for name in (hold,fresh)} for s in scopes}
    rows = [[s,*[count[d][i] for d in ('C2','C5')],*[scores[d][s][name] for d in ('C2','C5') for name in (hold,fresh)],
             *[macro[s][name][label] for label in ('formal','conditional') for name in (hold,fresh)],
             gate-macro[s][fresh]['formal']] for i,s in enumerate(scopes)]
    stem = NAME+'_FAMILIES'
    write(parent.PUBLIC/(stem+'.json'),dict(scores=scores,counts={d:x.tolist() for d,x in count.items()},
          scopes=scopes,macro=macro,gate=gate,official=sha(official),predictions=sha(seal),inputs=paths,
          protocol=sha(definition),offline_oracle_uses_GT=True,new_predictions=0,teacher_calls=0))
    (parent.PUBLIC/(stem+'.md')).write_text('\n\n'.join([
        '# KITTI 跨句物体观察的可解析表达范围',
        '【ORACLE，仅诊断】逐表达 TP 加权复算。只替换 C2/C5 名单的相应表达。在条件组合中另外换入已封存 Dance 双读出。FRESH 逐帧使用范围内的当前真值。HOLD 用最近锚点真值。',
        table(['范围','C2 表达','C5 表达','C2 HOLD','C2 FRESH','C5 HOLD','C5 FRESH',
               '正式起点六向 HOLD','正式起点六向 FRESH','条件六向 HOLD','条件六向 FRESH','正式 FRESH 距 +15'],rows),
        'STRICT 的词表只指出哪些语句可按已有语法拆分。通过语法检查仍需要冻结模型或原图几何给出可靠属性。ALL 允许一次观察回答针对该对象的任意表达，信息许可比真实教师更宽。未新建任何名单或调用。',
        f'[范围登记]({definition.name}) · [完整六方向官评]({NAME}.md) · [机器结果]({stem}.json)',
    ])+'\n',encoding='utf-8')
    print('FAMILY MACRO',macro,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('stage',choices=('contract','register','oracle','evaluate','families'))
    globals()[p.parse_args().stage]()
