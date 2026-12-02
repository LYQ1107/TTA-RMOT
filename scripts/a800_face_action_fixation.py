"""Retest sustained roster disagreements using matched real causal teacher calls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_posterior_roster as parent
from scripts import a800_face_active_witness_full as official
from scripts.a800_face_recovered_credit_audit import fresh_replies, unit_draw
from scripts.a800_face_measurement_tables import table

NAME = 'face_action_fixation_20261203'
OUT = parent.OUT.with_name(NAME)
PUBLIC = parent.PUBLIC
gaze, read, sha, write = parent.gaze, parent.read, parent.sha, parent.write
ARMS = ('FOCUS_DIRECT', 'FOCUS_HOLD', 'UNIFORM_HOLD', 'FOCUS_RECURSIVE')
FPS = parent.archive.FPS


def schedule(obs, base, proposed, queries, paid, fps, limit, namespace):
    requests = {(f,q,tr) for f,q,tr,*_ in paid}
    tracks, columns = np.unique(obs[:,1],return_inverse=True)
    previous = np.zeros((len(base),len(tracks)),dtype=np.int8)
    length = np.zeros_like(previous,dtype=np.int32)
    last = np.full(len(tracks),-2,dtype=np.int32)
    known = set()
    output = []
    next_frame = 0
    for f, rows in gaze.by_frame(obs).items():
        cols = columns[rows]
        ids = obs[rows,1]
        old, new = base[:,rows], proposed[:,rows]
        mode = np.where(old==new,0,np.where(new,1,2))
        same = (last[cols]==f-1) & (previous[:,cols]==mode) & (mode>0)
        length[:,cols] = np.where(same,length[:,cols]+1,mode>0)
        previous[:,cols],last[cols] = mode,f
        if f < next_frame:
            continue
        ages = length[:,cols]
        options = defaultdict(list)
        for q,j in zip(*np.nonzero(ages>=int(np.ceil(fps/4)))):
            q,tr = int(q),int(ids[j])
            if (q,tr) not in known and (f,q,tr) not in requests:
                options[q,int(mode[q,j])].append((tr,int(ages[q,j])))
        groups = {k:v for k,v in options.items() if len(v)>=2}
        if not groups:
            continue
        q, direction = min(groups,key=lambda k:(-max(a for _,a in groups[k]),*k))
        pool = sorted(groups[q,direction])
        focus = min(pool,key=lambda a:(-a[1],a[0]))
        uniform = pool[int(len(pool)*unit_draw(len(output),f,namespace))]
        query = queries[q]
        choices = dict(FOCUS=focus,UNIFORM=uniform)
        output.append(dict(frame=f,serial=len(output),released=f,route=official.route(query),
                           sign=direction,pool_size=len(pool),view=query['view'],
                           arms={k:dict(query=q,track=tr,duration=age) for k,(tr,age) in choices.items()}))
        known.update((q,tr) for tr,_ in choices.values())
        next_frame = f+fps
        if len(output)==limit:
            break
    return output


def emit(obs, base, proposed, ledger, fps):
    answers = {t['frame']:t for t in ledger}
    masks = {key:base.copy() for key in ARMS}
    state = {key:{} for key in ARMS}
    successes, counts = np.full(3,2.), np.full(3,4.)
    horizon = []
    for f,rows in gaze.by_frame(obs).items():
        packet = answers.get(f)
        if not packet and not any(state.values()):
            continue
        where = dict(zip(obs[rows,1],rows,strict=True))

        def supported(q,tr,wanted):
            j = where.get(tr)
            return j if j is not None and base[q,j]!=proposed[q,j] and proposed[q,j]==wanted else None

        for key,active in state.items():
            for (q,tr),(formerly,until,wanted) in list(active.items()):
                j = supported(q,tr,wanted)
                if j is None or f!=formerly+1 or f>until:
                    del active[q,tr]
                else:
                    masks[key][q,j] = wanted
                    active[q,tr] = (f,until,wanted)
        if packet is None:
            continue
        sign = packet['sign']
        wanted = sign==1
        ttl = int(np.floor(fps*successes[sign]/counts[sign]+.5))
        horizon.append(ttl)
        for method,choice,hold in zip(ARMS,('FOCUS','FOCUS','UNIFORM','FOCUS'),(0,fps,fps,ttl),strict=True):
            row = packet['arms'][choice]
            q,tr = row['query'],row['track']
            j = supported(q,tr,wanted)
            assert j is not None
            p = row['answer']['yes_probability']
            ok = p>=.8 if wanted else p<=.2
            state[method].pop((q,tr),None)
            if ok:
                masks[method][q,j] = wanted
                if hold:
                    state[method][q,tr] = (f,f+hold,wanted)
        p = packet['arms']['FOCUS']['answer']['yes_probability']
        successes[sign] += p>=.8 if wanted else p<=.2
        counts[sign] += 1
    return masks,horizon


def contract():
    q=[dict(query_id='sample',query_text='woman in white',view='CROP')]
    obs=np.array([(0,1),(1,1),(1,3),(2,1),(2,3),(3,1),(3,3),(5,1),(5,3)])
    old=np.zeros((1,len(obs)),bool)
    proposal=np.ones_like(old)
    proposal[0,6]=False
    calls=schedule(obs,old,proposal,q,[],4,1,'test')
    assert len(calls)==1 and calls[0]['frame']==1 and calls[0]['arms']['FOCUS']['track']==1
    for row in calls[0]['arms'].values():
        row['answer']=dict(yes_probability=.95)
    full,h=emit(obs,old,proposal,calls,4)
    assert h==[2]
    np.testing.assert_array_equal(np.flatnonzero(full['FOCUS_DIRECT']),[1])
    np.testing.assert_array_equal(np.flatnonzero(full['FOCUS_HOLD']),[1,3,5])
    np.testing.assert_array_equal(np.flatnonzero(full['FOCUS_RECURSIVE']),[1,3,5])
    for name,expected in emit(obs[:5],old[:,:5],proposal[:,:5],calls,4)[0].items():
        np.testing.assert_array_equal(expected,full[name][:,:5])
    assert not schedule(obs[:1],old[:,:1],proposal[:,:1],q,[],4,1,'test')
    print('PASS causal duration, matched pool, same-frame evidence and expiry',flush=True)


def inputs(path,pin,case):
    assert sha(Path(path))==pin
    ref=read(Path(path))
    d,v,model,t,md,obs,base,_=parent.archive.bank(ref['prior'])
    assert not ref['GT_open_attempts'] and (d,v,t)==(case['pair'],case['evaluated_video'],case['target'])
    f=Path(case['temporal_queries'])
    assert sha(f)==case['temporal_queries_sha256']
    queries=read(f)['queries']
    assert [a['query_id'] for a in queries]==[a['expression_id'] for a in md['episodes']]
    proposed=Path(ref['tasks']['POOLED']['folder'])
    assert sha(proposed/'predictions_seal.json')==ref['seals']['POOLED']
    result=gaze.mask_from_seal(proposed,md)
    return ref,model,md,obs,base,result,queries


def plan_unit(job):
    path,pin,case,paid_pin=job
    ref,_,_,obs,base,result,queries=inputs(path,pin,case)
    d,v=case['pair'],case['evaluated_video']
    paid=parent.archive.OUT/'plan'/d/(v+'.json')
    assert sha(paid)==paid_pin==ref['inputs']
    book=read(paid)['paid']
    fps=FPS[case['target']]
    limit=int(np.ceil(.08*len(book)))
    assert len(book)==ref['prior']['calls'] and limit>0
    full=schedule(obs,base,result,queries,book,fps,limit,f'{d}/{v}')
    cut=int(obs[:,0].min()+obs[:,0].max())//2
    keep=obs[:,0]<=cut
    truncated=schedule(obs[keep],base[:,keep],result[:,keep],queries,
                       [t for t in book if t[0]<=cut],fps,limit,f'{d}/{v}')
    assert truncated==[t for t in full if t['frame']<=cut]
    return dict(case=case,path=path,pin=pin,cut=cut,plan=full,calls=len(book),limit=limit,
                episodes=ref['prior']['episodes'])


def prepare():
    guard=gaze.generation_guard()
    contract()
    roster=parent.OUT/'before_GT.json'
    sealed=read(roster)
    addresses=official.OUT/'comparison_plan.json'
    casebook=read(addresses)
    frozen=parent.archive.OUT/'before_GT.json'
    old=read(frozen)
    assert all(not r['GT_open_attempts'] for r in (sealed,casebook,old))
    assert sealed['inputs']==sha(frozen)
    cases={(r['case']['pair'],r['case']['evaluated_video']):r['case'] for r in casebook['rows']}
    jobs=[]
    for path,pin in sealed['units'].items():
        unit=read(Path(path))
        key=unit['direction'],unit['video']
        paid=parent.archive.OUT/'plan'/key[0]/(key[1]+'.json')
        jobs.append((path,pin,cases[key],old['plans'][str(paid)]))
    with ProcessPoolExecutor(12) as pool:
        rows=list(pool.map(plan_unit,jobs))
    assert len(rows)==148 and sum(u['episodes'] for u in rows)==3506 and not guard
    counts=Counter()
    for r in rows:
        counts[r['case']['pair']]+=len(r['plan'])
    manifest=dict(rows=rows,parents={str(p):sha(p) for p in (roster,addresses,frozen)},
                  protocol=sha(PUBLIC/(NAME+'_PROTOCOL.md')),GT_open_attempts=0,counts=dict(counts))
    path=OUT/'plan.json'
    if path.exists():
        assert read(path)==manifest
    else:
        write(path,manifest)
    print('REGISTERED matched real-address budget by direction',dict(counts),flush=True)


def run_unit(job,teacher,plan_pin):
    start=perf_counter()
    c=job['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    dest=OUT/d/v
    receipt=dest/'sealed.json'
    if receipt.exists():
        unit=read(receipt)
        assert unit['plan']==plan_pin and not unit['GT_open_attempts']
        assert all(sha(dest/f)==pin for f,pin in unit['files'].items())
        return str(receipt),sha(receipt)

    ref,model,md,obs,basis,proposed,queries=inputs(job['path'],job['pin'],c)
    ledger=fresh_replies(teacher,job,md,obs,queries)
    masks,horizons=emit(obs,basis,proposed,ledger,FPS[t])
    keep=obs[:,0]<=job['cut']
    prefix,_=emit(obs[keep],basis[:,keep],proposed[:,keep],
                  [a for a in ledger if a['frame']<=job['cut']],FPS[t])
    write(dest/'answers.json',ledger)
    files={'answers.json':sha(dest/'answers.json')}
    tasks={'BASE':dict(ref['prior']['task'],method='BASE')}
    for arm,mask in masks.items():
        np.testing.assert_array_equal(mask[:,keep],prefix[arm])
        assert not ((mask!=basis) & (proposed==basis)).any()
        gaze.seal_mask(dest/arm,md,mask.ravel(),target=t,model=model,method=arm,GT_open_attempts=0)
        files[f'{arm}/predictions_seal.json']=sha(dest/arm/'predictions_seal.json')
        tasks[arm]=dict(pair=d,video=v,method=arm,folder=str(dest/arm))
    write(receipt,dict(plan=plan_pin,tasks=tasks,files=files,source=job['pin'],old=job['calls'],
                       episodes=job['episodes'],reference_sha=ref['prior']['seal_sha256'],
                       cost=dict(teacher.usage) if ledger else {},count=len(ledger),
                       horizon=horizons,wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',d,v,len(ledger),flush=True)
    return str(receipt),sha(receipt)


def worker(index):
    from scripts.a800_face_causal_pareto_kd import configure
    from scripts.a800_face_generic_reassign import MeteredTeacher
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

    guard=gaze.generation_guard()
    configure()
    plan=OUT/'plan.json'
    admission=read(OUT/'admission.json')
    pin=sha(plan)
    assert admission['plan']==pin
    cases=read(plan)['rows']
    teacher=MeteredTeacher(OUT/f'worker{index}.sqlite')
    results=dict(run_unit(cases[i],teacher,pin) for i in admission['units'][index])
    proof=teacher.client.close() if teacher.client else None
    if proof:
        assert proof['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and proof['backend_unmodified'] and not proof['cache_hits']
    assert not guard
    write(OUT/f'worker{index}.json',dict(results=results,teacher=proof,GT_open_attempts=0))


def launch(smoke=False):
    plan=OUT/'plan.json'
    pin=sha(plan)
    cases=read(plan)['rows']
    cards,resource=gaze.admit()
    assert cards
    path=OUT/'admission.json'
    if not path.exists():
        units=[[] for _ in cards]
        loads=np.zeros(len(cards))
        for i in sorted(range(len(cases)),key=lambda j:-len(cases[j]['plan'])):
            j=int(np.argmin(loads))
            units[j].append(i)
            loads[j]+=1+2*len(cases[i]['plan'])
        write(path,dict(plan=pin,cards=cards,units=units,resources=resource))
    rules=read(path)
    assert rules['plan']==pin
    reps={}
    if smoke:
        for i,row in enumerate(cases):
            if row['plan']:
                reps.setdefault(row['case']['target'],i)
        assert len(reps)==3
        # Reuse the same real per-video entry point with only one slot each.
        setup=OUT/'smoke_cases.json'
        write(setup,dict(plan=pin,cases=list(reps.values()),cards=cards[:3]))
        pending=list(enumerate(cards[:3]))
    else:
        pending=[(i,g) for i,g in enumerate(rules['cards']) if not (OUT/f'worker{i}.json').exists()]
    if not pending:
        return seal_run()
    assert all(g in cards for _,g in pending)
    start=perf_counter()

    def call(item):
        i,gpu=item
        cmd=[sys.executable,'-m','scripts.a800_face_action_fixation','smoke_worker' if smoke else 'worker','--index',str(i)]
        with (OUT/f'{"smoke" if smoke else "worker"}{i}.log').open('a') as log:
            subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),
                           stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(len(pending)) as pool:
        list(pool.map(call,pending))
    if smoke:
        receipts={str(OUT/f'smoke{i}.json'):sha(OUT/f'smoke{i}.json') for i in range(3)}
        write(OUT/'smoke_receipt.json',dict(receipts=receipts,wall=perf_counter()-start,GT_open_attempts=0))
        print('PASS real matched teacher smoke',flush=True)
    else:
        seal_run(perf_counter()-start)


def smoke_worker(index):
    from scripts.a800_face_causal_pareto_kd import configure
    from scripts.a800_face_generic_reassign import MeteredTeacher
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

    guard=gaze.generation_guard()
    configure()
    plan=OUT/'plan.json'
    choice=read(OUT/'smoke_cases.json')
    assert choice['plan']==sha(plan)
    j=read(plan)['rows'][choice['cases'][index]]
    _,_,md,obs,_,_,q=inputs(j['path'],j['pin'],j['case'])
    teacher=MeteredTeacher(OUT/f'smoke{index}.sqlite')
    replies=fresh_replies(teacher,dict(j,plan=j['plan'][:1]),md,obs,q)
    proof=teacher.client.close()
    assert not guard and not proof['cache_hits'] and proof['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
    assert proof['backend_unmodified'] and len(replies)==1
    write(OUT/f'smoke{index}.json',dict(case=j['case']['target'],teacher=proof,ledger=replies,
                                      cost=dict(teacher.usage),GT_open_attempts=0))


def seal_run(wall=None):
    files=sorted(OUT.glob('worker[0-9].json'))
    assert len(files)==len(read(OUT/'admission.json')['cards'])
    units={}
    for f in files:
        packet=read(f)
        assert not packet['GT_open_attempts']
        units.update(packet['results'])
    assert len(units)==148
    write(OUT/'before_GT.json',dict(units=units,plan=sha(OUT/'plan.json'),
               workers={str(f):sha(f) for f in files},wall=wall,GT_open_attempts=0))
    print('SEALED',len(units),'full units',flush=True)


def diagnose(job):
    from scripts.a800_face_proxy_risk import truth

    path,unit=job
    base_task=unit['tasks']['BASE']
    d,v=base_task['pair'],base_task['video']
    t=gaze.PAIRS[d][1]
    meta=gaze.subset_metadata(t,v)
    base=gaze.mask_from_seal(Path(base_task['folder']),meta)
    labels=truth(meta,t,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    pos={tuple(row):j for j,row in enumerate(obs)}
    totals=Counter()
    for row in read(path/'answers.json'):
        for arm,value in row['arms'].items():
            q,tr=value['query'],value['track']
            sign=row['sign']==1
            p=value['answer']['yes_probability']
            y=bool(labels[q,pos[row['frame'],tr]])==sign
            ok=(p>=.8 if sign else p<=.2)
            k=f'{arm}/{"ADD" if sign else "DROP"}/'
            totals.update({k+'n':1,k+'confirm':int(ok),k+'correct':int(y),k+'confirmed_correct':int(y and ok),
                           k+'duration':value['duration']})
        totals['same']+=row['arms']['FOCUS']['track']==row['arms']['UNIFORM']['track']
    edits={}
    for arm in ARMS:
        select=gaze.mask_from_seal(Path(unit['tasks'][arm]['folder']),meta)
        a,r=select & ~base,base & ~select
        edits[arm]=[int(z.sum()) for z in (a&labels,a&~labels,r&labels,r&~labels)]
    return d,edits,totals


def evaluate():
    from scripts.a800_face_deferred_gaze import result
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    s=OUT/'before_GT.json'
    seal=read(s)
    assert not seal['GT_open_attempts'] and seal['plan']==sha(OUT/'plan.json')
    assert all(sha(Path(f))==pin for f,pin in seal['workers'].items())
    units=[]
    for f,pin in seal['units'].items():
        path=Path(f)
        assert sha(path)==pin
        unit=read(path)
        assert not unit['GT_open_attempts'] and unit['plan']==seal['plan']
        assert all(sha(path.parent/k)==h for k,h in unit['files'].items())
        units.append((path.parent,unit))
    canonical=read(parent.OUT/'before_GT.json')['units']
    canonical_order={pin:i for i,pin in enumerate(canonical.values())}
    units.sort(key=lambda row:canonical_order[row[1]['source']])
    tasks=[u['tasks'][a] for _,u in units for a in ARMS]
    for t in tasks:
        gaze.verify_predictions(Path(t['folder']))
    receipt=evaluate_many(tasks,max_workers=20,use_cache=False)
    with ProcessPoolExecutor(12) as pool:
        evidence=list(pool.map(diagnose,units))
    metrics,paired,edits,calibration,cost,receipts={},{},{},{},{},{}
    controls=read(PUBLIC/(parent.NAME+'.json'))
    for d,(_,target) in gaze.PAIRS.items():
        rows=[u for _,u in units if u['tasks']['BASE']['pair']==d]
        scores, videos={},defaultdict(dict)
        for arm in ('BASE',*ARMS):
            group=[u['tasks'][arm] for u in rows]
            scores[arm],detail,error=result(group)
            assert error==0
            for v,value in detail.items():
                key=parent.archive.recording(v) if target=='SportsMOT' else v
                videos[key][arm]=videos[key].get(arm,0.)+value
        assert scores['BASE']['HOTA']==controls['metrics'][d]['BASE']['HOTA']
        metrics[d]=scores
        pairs=[(a,'BASE') for a in ARMS]+[('FOCUS_HOLD','UNIFORM_HOLD'),
                ('FOCUS_RECURSIVE','FOCUS_HOLD'),('FOCUS_HOLD','FOCUS_DIRECT')]
        paired[d]={f'{a}-{b}':parent.archive.intervals(videos,a,b,target=='KITTI-V2') for a,b in pairs}
        edits[d]={a:np.sum([row[a] for k,row,_ in evidence if k==d],axis=0).tolist() for a in ARMS}
        counts=Counter()
        for k,_,c in evidence:
            if k==d:
                counts.update(c)
        calibration[d]=dict(counts)
        tally=Counter()
        for u in rows:
            tally.update(u['cost'])
            assert u['cost'].get('calls',0)==2*u['count']
        cost[d]=dict(old=sum(u['old'] for u in rows),additional_per_arm=sum(u['count'] for u in rows),
                     extra_visual_tokens_per_arm=int(tally['tokens'])//2,forward_seconds=tally['forward'],
                     worker_wall_seconds=sum(u['wall'] for u in rows),
                     peak_bytes=max(u['cost'].get('peak',0) for u in rows))
    unique=set()
    for t in tasks:
        folder=Path(t['folder'])
        f=folder/'official_completion.json'
        q=read(f)
        assert q['status']=='PASS' and q['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert q['detailed_sha256']==sha(folder/'results'/'pedestrian_detailed.csv')
        assert not q['official_episode_reuse']['cached']
        unit_seal=read(folder/'predictions_seal.json')
        unique.update((t['pair'],e['video'],e['expression'],e['prediction_sha256']) for e in unit_seal['episodes'])
        receipts[str(f)]=sha(f)
    receipt.update(verified_official_tasks=len(receipts),unique_sealed_episodes=len(unique),
                   historical_cache_hits=0)
    write(OUT/'official.json',dict(seal=sha(s),receipts=receipts,evaluation=receipt))
    macro={a:mean(r[a]['HOTA'] for r in metrics.values()) for a in ('BASE',*ARMS)}
    diff=macro['FOCUS_HOLD']-macro['UNIFORM_HOLD']
    positive=sum(r['FOCUS_HOLD']['HOTA']>r['UNIFORM_HOLD']['HOTA'] for r in metrics.values())
    gates=dict(matched_margin=diff>=.20,positive=positive>=4,parent_margin=macro['FOCUS_HOLD']-macro['BASE']>=.40)
    machine=dict(metrics=metrics,macro=macro,paired=paired,edits=edits,calibration=calibration,cost=cost,
          gates=gates,passed=all(gates.values()),GT_open_attempts=0,official=receipt,
          seal_sha=sha(s),official_sha=sha(OUT/'official.json'),generation_wall=seal['wall'],
          official_recompute_max_error=0.,smoke_sha=sha(OUT/'smoke_receipt.json'))
    write(PUBLIC/(NAME+'.json'),machine)
    report(machine)
    print('MACRO',macro,'GATES',gates,flush=True)


def report(x):
    macro=x['macro']
    fields=('HOTA','DetA','AssA','IDF1','TP50','FP50','FN50')
    rows=[]
    for d,c in x['calibration'].items():
        for arm in ('FOCUS','UNIFORM'):
            for sign in ('ADD','DROP'):
                vals=[c.get(f'{arm}/{sign}/{k}',0) for k in ('n','confirm','correct','confirmed_correct','duration')]
                rows.append([d,arm,sign,*vals])
    official_wall=x['official'].get('total_wall_seconds')
    timing=(f'官评墙钟 {official_wall:.3f} 秒。' if official_wall is not None else
            '首次官评后的汇总因浮点累加顺序差中止。修正为原单元顺序后核对现成官评收据，首次官评的完整墙钟未保留。')
    sections=[
        '# 持续名单分歧的真实付费复核',
        f'全 148 方向–视频、3,506 表达。FOCUS_HOLD 宏 HOTA {macro["FOCUS_HOLD"]:.6f}，'
        f'相对同费用 UNIFORM_HOLD {macro["FOCUS_HOLD"]-macro["UNIFORM_HOLD"]:+.6f}，'
        f'相对旧 BASE {macro["FOCUS_HOLD"]-macro["BASE"]:+.6f}。'
        f'持有长度反馈相对固定持有 {macro["FOCUS_RECURSIVE"]-macro["FOCUS_HOLD"]:+.6f}。'
        f'晋级条件通过状态为 {x["passed"]}。',
        table(['方案','六向宏 HOTA','较旧 BASE'],[[a,h,h-macro['BASE']] for a,h in macro.items()]),
        table(['方向','方案',*fields],[[d,a,*[r[k] for k in fields]] for d,g in x['metrics'].items() for a,r in g.items()]),
        '## 当下证据与名单影响',
        table(['方向','实际注视','拟改动','真实提问','教师确认','该动作正确','正确且被确认','分歧帧龄总和'],rows),
        table(['方向','方案','新增匹配','新增误选','删除匹配','删除误选'],
          [[d,a,*v] for d,g in x['edits'].items() for a,v in g.items()]),
        '动作真值只在封存之后以固定候选 IoU 0.5 一对一标签诊断。'
        '本试验只验证在当前候选分歧、相同语义路由、真实同费用下对已发生决定的局部影响。',
        '两个 KITTI 方向合计 44 个定向问题。新增方向得到 9 次教师确认，其中仅 1 次与固定候选真值一致。'
        '同句拟新增与已选轨迹的独立盘点有 457 对，其中 19 对适合按真值做固定人数换位。'
        '这两项结果都将下一步问题指向提案质量与覆盖。 [配对覆盖及真值诊断](face_action_exchange_20261203.md)',
        '## 配对区间与开销',
        table(['方向','对比','点估计','原视频 95% CI'],
              [[d,k,r['delta'],r['ci95']] for d,g in x['paired'].items() for k,r in g.items()]),
        'SportsMOT 按原录像，Dance 按视频，2,000 次成对 bootstrap、seed 0。KITTI 只报告点估计。',
        table(['方向','原教师调用','每臂新调用','每臂新视觉 token','两臂新前向秒','执行器累计秒','峰值分配字节'],
          [[d,*r.values()] for d,r in x['cost'].items()]),
        f'调度墙钟 {x["generation_wall"]:.3f} 秒。{timing}'
        '本轮新增前向两臂对等。旧 BASE 预算较低，以上时间只计增量实验，端到端旧速度记录另保留。'
        '三域真实 smoke 的两次调用/域单列在机器收据，正式生成未复用 smoke 缓存。',
        '模型和输入路线由冻结权重 SHA 核验。全部因果前缀一致，生成 GT 打开数 0，官方 HOTA 精确复算误差 0.0。'
        '全部为 DEV 数据。',
        table(['预登记条件','通过'],list(x['gates'].items())),
        f'[预登记]({NAME}_PROTOCOL.md) · [机器值及封存摘要]({NAME}.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(sections)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('contract','prepare','smoke','launch','worker','smoke_worker','evaluate'))
    parser.add_argument('--index',type=int)
    a=parser.parse_args()
    if a.phase=='smoke':
        launch(smoke=True)
    elif a.phase in ('worker','smoke_worker'):
        globals()[a.phase](a.index)
    else:
        globals()[a.phase]()
