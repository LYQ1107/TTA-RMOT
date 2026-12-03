"""Run the two hybrid address policies and compare all four sealed policies."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep, time

import numpy as np

from scripts import a800_face_wide_crossed_addresses as plans
from scripts import a800_face_wide_randomized_live as run
from scripts.a800_face_measurement_tables import table

NAME='face_wide_crossed_live_20261204'
MODULE='scripts.a800_face_wide_crossed_live'
PREVIOUS=run.OUT
OUT=PREVIOUS.with_name(NAME)
PROTOCOL=run.PUBLIC/(NAME+'_PROTOCOL.md')
HYBRIDS=('RANDOM_TRACK','RANDOM_QUERY')
POLICIES=('RANDOM','RANDOM_QUERY','RANDOM_TRACK','ACTIVE')
COUNTS=('NATIVE','ACTIVE','RANDOM')
read,write,sha,pinned,verified=run.read,run.write,run.sha,run.pinned,run.verified


def registration():
    guard=run.gaze.generation_guard()
    run.random_plan.contract()
    run.live.tree.contract()
    run.controls.contract()
    old_registry=PREVIOUS/'registration.json'
    old_pred=PREVIOUS/'before_GT.json'
    old_official=PREVIOUS/'official_receipts.json'
    refs=read(old_pred)
    official=read(old_official)
    assert len(refs['units'])==148 and not refs['GT_open_attempts']
    assert refs['sources'][str(old_registry)]==sha(old_registry)
    assert official['predictions']==sha(old_pred) and not official['exact_recompute_error']
    address_path=plans.OUT/'sealed.json'
    rendered_path=plans.OUT/'rendered.json'
    address=read(address_path)
    rendered=read(rendered_path)
    assert address['registration']==sha(old_registry) and rendered['source']==sha(address_path)
    assert not address['GT_open_attempts'] and not rendered['GT_open_attempts']
    mixed={verified(pin)['key']:pin for pin in address['units'].items()}
    costs=defaultdict(dict)
    for arm,pin in rendered['results']:
        val=verified(pin)
        stats=val['stats']
        meter=verified(val['source'])
        assert not val['GT_open_attempts'] and val['key']==meter['key']
        assert stats['roots']==stats['exact_slots'] and stats['original_visual']==stats['random_visual']
        assert stats['questions']==stats['random_questions']
        assert meter['slots']==verified(mixed[val['key']])['variants'][arm]
        costs[val['key']][arm]=pin
    units={}
    for key,entry in read(old_registry)['units'].items():
        file=PREVIOUS/'predictions'/key/'sealed.json'
        prior=verified((str(file),refs['units'][str(file)]))
        assert prior['key']==key and not prior['GT_open_attempts']
        assert set(costs[key])==set(HYBRIDS)
        units[key]=dict(entry,mixed=mixed[key],mixed_cost=costs[key],previous=pinned(file))
    assert len(units)==len(mixed)==148 and set(run.PILOT)<=set(units) and not guard
    assert sum(u['pin']['queries'] for u in units.values())==3506
    book=dict(units=units,protocol=sha(PROTOCOL),GT_open_attempts=0,
              sources=dict(map(pinned,(address_path,rendered_path,old_registry,old_pred,old_official))))
    f=OUT/'registration.json'
    if f.exists():
        assert book==read(f)
    else:
        write(f,book)
    print('CROSSED LIVE REGISTRATION SEALED',len(units),flush=True)


def addresses(unit):
    plan,source,_=run.addresses(unit)
    sealed=verified(unit['mixed'])
    return plan,source,{a:sealed['variants'][a] for a in HYBRIDS}


def costs(unit):
    out={}
    for a in HYBRIDS:
        p=verified(unit['mixed_cost'][a])['stats']
        out[a]=(p['roots'],p['random_visual'],p['random_questions'],p['random_tree_text'])
    return out


def scout(gpu,wave):
    run.scout(gpu,wave,collector=partial(run.observe_unit,address_loader=addresses,cost_loader=costs))


def observe():
    guard=run.gaze.generation_guard()
    start=perf_counter()
    registry=OUT/'registration.json'
    book=read(registry)
    assert book['protocol']==sha(PROTOCOL) and not book['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in book['sources'].items())
    keys=list(book['units'])
    for tag,items in (('pilot',run.PILOT),('all',keys)):
        pending=[k for k in items if not run.observation_paths(k)[0].exists()]
        if pending:
            run.admit(pending,tag,'scout')
        seal=run.summarize_observations(items,HYBRIDS)
        seal.update(registration=sha(registry),wall=perf_counter()-start)
        for a in HYBRIDS:
            if tag=='all':
                assert [sum(r[a][x] for r in seal['cost'].values()) for x in ('calls','tokens','answers')]==[
                    14038,2422554,146857]
        assert not guard
        write(OUT/f'evidence_{tag}.json',seal)
        print('CROSSED MEASUREMENT',tag,len(items),seal['passed'],flush=True)
        assert seal['passed'],seal['parity']


def fit_path(key,arm):
    return OUT/'training'/key/arm/'sealed.json'


def fit_one(key,arm,unit,guard):
    import torch

    start=perf_counter()
    fit_file=fit_path(key,arm)
    reply_path,probs=run.observation_paths(key)
    reply_pin=pinned(reply_path)
    reply=verified(reply_pin)
    assert reply['scores']==sha(probs) and not reply['GT_open_attempts']
    assert reply['registration']==sha(OUT/'registration.json')
    if fit_file.exists():
        old=read(fit_file)
        assert old['input']==list(reply_pin) and verified(old['output'])['key']==key
        assert not old['GT_open_attempts']
        return
    torch.cuda.reset_peak_memory_stats()
    d,v=key.split('/')
    case=unit['pin']['case']
    plan,source,slots=addresses(unit)
    old=verified(unit['previous'])
    _,_,_,target,metadata,obs,_,_=run.archive.bank(source['unit'])
    texts=verified((case['temporal_queries'],case['temporal_queries_sha256']))['queries']
    assert [q['query_id'] for q in texts]==[q['expression_id'] for q in metadata['episodes']]
    with np.load(probs,allow_pickle=False) as data:
        labels=run.replies(slots[arm],data[arm],data[arm+'_frontier'],metadata['episodes'],v,target)
    assert len(labels)==reply['budget'][arm]['answers']
    values,state,diag=run.controls.fit(case,obs,texts,labels)
    prefix_audit=unit['pin']['audit']
    if prefix_audit:
        mid=plan['mid']
        visible=obs[:,0]<=mid
        short,repeat,_=run.controls.fit(case,obs,texts,labels,cutoff=mid)
        assert state['appearance_sha']==repeat['appearance_sha']
        for full,prefix in zip(values,short,strict=True):
            np.testing.assert_array_equal(full[:,visible],prefix[:,visible])
    assert state['steps']==4800 and not guard
    folder=OUT/'predictions'/key/arm
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['BASE'])
    tasks={}
    for decoder,scores in zip(run.DECODERS,values,strict=True):
        native=scores>0
        rank=run.operational_order(scores,native,obs)
        allowed=np.zeros_like(native)
        np.testing.assert_array_equal(run.controls.project(rank,native,allowed,obs),native)
        cells={'NATIVE':native}
        for count in ('ACTIVE','RANDOM'):
            donor=f'{count}_{decoder}'
            keep=run.official.fair.source_mask(old['tasks'][donor],old['pins'][donor],metadata)
            cells[count]=run.controls.project(rank,keep,allowed,obs)
        for count,mask in cells.items():
            name=cell(decoder,count,arm)
            tasks[name]=run.official.compact.save_mask(folder/name,metadata,mask.ravel(),card,name,old['tasks']['BASE'])
    result=run.official.seal(folder,dict(key=key,tasks=tasks,audit=dict(input=reply_pin)))
    write(fit_file,dict(key=key,arm=arm,input=reply_pin,output=result,steps=state['steps'],features=9352,
                       fit=diag,prefix=prefix_audit,optimizer_seconds=state['cost']['fit_seconds'],
                       device=os.environ['CUDA_VISIBLE_DEVICES'],ended=time(),seconds=perf_counter()-start,
                       peak_bytes=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    print('CROSSED STUDENT SEALED',key,arm,flush=True)


def worker():
    guard=run.gaze.generation_guard()
    run.controls.kd.configure()
    units=read(OUT/'registration.json')['units']
    for line in sys.stdin:
        key,arm=json.loads(line)
        lock=fit_path(key,arm).with_name('worker.lock')
        lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            fit_one(key,arm,units[key],guard)


def observer_alive(pid):
    path=Path(f'/proc/{int(pid)}/cmdline')
    try:
        return MODULE.encode() in path.read_bytes().split(b'\0')
    except (FileNotFoundError,ProcessLookupError):
        return False


def fit_stream(observer):
    from scripts.a800_face_causal_cold import snapshot

    guard=run.gaze.generation_guard()
    start=perf_counter()
    p=OUT/'evidence_pilot.json'
    while not p.exists() and observer_alive(observer):
        sleep(4)
    assert read(p)['passed']
    units=read(OUT/'registration.json')['units']
    todo={(key,arm) for key in units for arm in HYBRIDS if not fit_path(key,arm).exists()}
    usage=snapshot()
    slots=[]
    for gpu,value in sorted(usage.items(),key=lambda x:len(x[1]['jobs'])):
        free=int(value['memory.free'])
        if 'A800' not in value['name'] or free<24*1024:
            continue
        own_only=all(observer_alive(job['pid']) for job in value['jobs'])
        slots.extend([gpu]*(2 if own_only and free>=48*1024 else 1))
    assert slots
    write(OUT/'fit_admission.json',dict(usage=usage,slots=slots,pilot=pinned(p),GT_open_attempts=0))
    print('CROSSED FIT ADMISSION',len(todo),len(slots),len(set(slots)),flush=True)
    workers=[]
    logs=OUT/'logs'
    logs.mkdir(exist_ok=True)
    try:
        for i,gpu in enumerate(slots):
            log=(logs/f'fit_{gpu}_{i}.log').open('a')
            task=subprocess.Popen([sys.executable,'-u','-m',MODULE,'worker'],stdin=subprocess.PIPE,text=True,
                                  stdout=log,stderr=subprocess.STDOUT,
                                  env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
            workers.append(dict(process=task,log=log,task=None))
        while todo or any(x['task'] for x in workers):
            for w in workers:
                if w['process'].poll() is not None:
                    raise RuntimeError(f'Fit process exited early. See {w["log"].name}')
                if w['task'] and fit_path(*w['task']).exists():
                    w['task']=None
            ready=sorted((pair for pair in todo if run.observation_paths(pair[0])[0].exists()),
                         key=lambda pair:(-units[pair[0]]['pin']['calls'],pair))
            for w,pair in zip((x for x in workers if x['task'] is None),ready):
                w['process'].stdin.write(json.dumps(pair)+'\n')
                w['process'].stdin.flush()
                w['task']=pair
                todo.remove(pair)
            if todo and not ready and not observer_alive(observer):
                raise RuntimeError('Observation ended with missing sealed video replies')
            sleep(2)
    finally:
        for w in workers:
            w['process'].stdin.close()
        for w in workers:
            w['process'].wait()
            w['log'].close()
    while not (OUT/'evidence_all.json').exists() and observer_alive(observer):
        sleep(2)
    assert not guard
    seal(perf_counter()-start)


def cell(decoder,count,policy):
    return f'{decoder}_{count}_{policy}'


def effects(values):
    rr,aq,ra,aa=values
    return dict(track=((aq-rr)+(aa-ra))/2,query=((ra-rr)+(aa-aq))/2,
                interaction=aa+rr-aq-ra,active_minus_random=aa-rr)


def contract():
    numbers=effects(np.array([40.,42.,39.,45.]))
    assert numbers==dict(track=4.,query=1.,interaction=4.,active_minus_random=5.)
    obs=np.array([[0,10],[0,20],[1,10],[1,20]])
    scores=np.array([[-.2,.1,.6,.5],[-.7,-.2,.1,-.4]])
    donor=np.array([[True,False,False,False],[True,True,False,True]])
    native=scores>0
    rank=run.operational_order(scores,native,obs)
    got=run.controls.project(rank,donor,np.zeros_like(native),obs)
    np.testing.assert_array_equal(got,[[False,True,False,False],[True,True,True,False]])
    print('PASS crossed factorial identities and common-donor per-frame counts',flush=True)


def seal(wall):
    guard=run.gaze.generation_guard()
    p=OUT/'evidence_all.json'
    evidence=read(p)
    registry=OUT/'registration.json'
    units=read(registry)['units']
    assert evidence['passed'] and len(evidence['units'])==148 and not evidence['GT_open_attempts']
    assert evidence['registration']==sha(registry)
    predictions,fits={},{}
    for key,unit in units.items():
        old=verified(unit['previous'])
        tasks={a:old['tasks'][a] for a in ('BASE','WIDE')}
        for decoder in run.DECODERS:
            for policy in ('ACTIVE','RANDOM'):
                for count in COUNTS:
                    suffix='_AT_OTHER' if count not in ('NATIVE',policy) else ''
                    tasks[cell(decoder,count,policy)]=old['tasks'][f'{policy}_{decoder}{suffix}']
        for arm in HYBRIDS:
            f=fit_path(key,arm)
            row=read(f)
            assert not row['GT_open_attempts'] and row['steps']==4800 and row['features']==9352
            assert row['prefix']==unit['pin']['audit']
            assert evidence['units'][row['input'][0]]==row['input'][1]
            tasks.update(verified(row['output'])['tasks'])
            fits[str(f)]=sha(f)
        reply=str(run.observation_paths(key)[0])
        f,h=run.official.seal(OUT/'predictions'/key,dict(key=key,tasks=tasks,audit=dict(evidence=evidence['units'][reply])))
        predictions[f]=h
    assert len(predictions)==148 and len(fits)==296 and not guard
    write(OUT/'before_GT.json',dict(units=predictions,fits=fits,seconds=wall,GT_open_attempts=0,
                                  sources=dict(map(pinned,(p,registry,PREVIOUS/'official_receipts.json'))),
                                  totals=dict(queries=3506,units=148,visual_per_hybrid=14038)))
    print('CROSSED PREDICTIONS SEALED',len(predictions),flush=True)


def cluster_effects(weights,metrics):
    from scripts.a800_face_paired_live import recording

    names=sorted(next(iter(weights.values())))
    if len(names)==4 and all(v.isdigit() for v in names):
        return dict(clusters=len(names),intervals={})
    labels=sorted({recording(v) for v in names})
    groups=[[v for v in names if recording(v)==g] for g in labels]
    draws=np.random.RandomState(0).randint(len(labels),size=(2000,len(labels)))
    boot={}
    for key,video in weights.items():
        values=np.array([sum(video[v] for v in seq) for seq in groups])
        total=values.sum(axis=0)
        assert abs(100*np.sqrt(total[0]/np.maximum(total[1],1)).mean()-metrics[key]['HOTA'])<1e-9
        sampled=values[draws].sum(axis=1)
        boot[key]=100*np.sqrt(sampled[:,0]/np.maximum(sampled[:,1],1)).mean(axis=1)
    intervals={}
    for d in run.DECODERS:
        for k in COUNTS:
            for factor,arr in effects([boot[cell(d,k,p)] for p in POLICIES]).items():
                intervals[f'{d}_{k}_{factor}']=np.quantile(arr,[.025,.975]).tolist()
    return dict(clusters=len(labels),intervals=intervals)


def support_one(item):
    guard=run.gaze.generation_guard()
    key,unit=item
    _,source,slots=addresses(unit)
    slots.update(run.addresses(unit)[2])
    _,_,_,target,_,_,_,_=run.archive.bank(source['unit'])
    fps=run.archive.FPS[target]
    result={}
    for arm,rows in slots.items():
        last={}
        roots=set()
        stats=Counter()
        for t,root,k,_,extra in rows:
            roots.add(k)
            for q in (root,*extra):
                prev=last.get((k,q))
                stats.update(answers=1,first=int(prev is None),
                             repeat_within_second=int(prev is not None and 0<t-prev<fps))
                last[k,q]=t
        assert stats['first']==len(last)
        stats['physical_tracks']=len(roots)
        result[arm]=stats
    assert not guard
    return key,result


def support():
    guard=run.gaze.generation_guard()
    registry=OUT/'registration.json'
    with ProcessPoolExecutor(8) as pool:
        rows=dict(pool.map(support_one,read(registry)['units'].items()))
    counts=defaultdict(lambda:defaultdict(Counter))
    for key,values in rows.items():
        for a,x in values.items():
            counts[key.split('/')[0]][a].update(x)
    assert len(rows)==148 and not guard
    assert all(sum(v[a]['answers'] for v in counts.values())==146857 for a in POLICIES)
    doc=dict(registration=sha(registry),rows=rows,counts=counts,GT_open_attempts=0)
    write(OUT/'coverage.json',doc)
    print('CROSSED ADDRESS EXPOSURE SEALED',len(rows),flush=True)


def reply_quality(item):
    from scripts.a800_face_proxy_risk import truth

    key,unit=item
    _,v=key.split('/')
    _,source,slots=addresses(unit)
    _,_,_,target,metadata,obs,base,_=run.archive.bank(source['unit'])
    labels=truth(metadata,target,v)
    positions={tuple(o):i for i,o in enumerate(obs.tolist())}
    result={}
    for root,arms in ((OUT,slots),(PREVIOUS,run.addresses(unit)[2])):
        folder=root/'evidence'/key
        reply=read(folder/'sealed.json')
        path=folder/'scores.npz'
        assert reply['scores']==sha(path) and not reply['GT_open_attempts']
        with np.load(path,allow_pickle=False) as values:
            for name,slots0 in arms.items():
                candidates=[(q,positions[t,k]) for t,r,k,_,extra in slots0 for q in (r,*extra)]
                q,col=np.asarray(candidates).T
                p=values[name].astype(float)
                y=labels[q,col]
                high=p>=.9
                missed=y&~base[q,col]
                result[name]=dict(answers=len(p),positive=int(y.sum()),brier_sum=float(np.square(p-y).sum()),
                                  high=int(high.sum()),high_true=int((high&y).sum()),
                                  missed=int(missed.sum()),missed_high=int((high&missed).sum()))
    return key.split('/')[0],result


def evaluate():
    seal_path=OUT/'before_GT.json'
    master=read(seal_path)
    assert len(master['units'])==148 and not master['GT_open_attempts']
    fits=[verified(pin) for pin in master['fits'].items()]
    assert len(fits)==296 and all(not x['GT_open_attempts'] for x in fits)
    methods=[cell(d,k,p) for d in run.DECODERS for k in COUNTS for p in POLICIES]
    comparisons=[(cell(d,k,p),cell(d,k,'RANDOM')) for d in run.DECODERS for k in COUNTS for p in POLICIES[1:]]
    scores=run.official.evaluate(OUT,methods=methods,expected_units=148,comparisons=comparisons,
                                 diagnostic=cluster_effects)
    old=read(run.PUBLIC/(PREVIOUS.name+'.json'))
    metrics=scores['metrics']['native']
    for direction,row in metrics.items():
        for a in ('BASE','WIDE'):
            assert row[a]['HOTA']==old['scores']['metrics']['native'][direction][a]['HOTA']
        for d in run.DECODERS:
            for p in ('ACTIVE','RANDOM'):
                for k in COUNTS:
                    suffix='_AT_OTHER' if k not in ('NATIVE',p) else ''
                    assert row[cell(d,k,p)]['HOTA']==old['scores']['metrics']['native'][direction][f'{p}_{d}{suffix}']['HOTA']
    registry=read(OUT/'registration.json')
    exposure=read(OUT/'coverage.json')
    assert exposure['registration']==sha(OUT/'registration.json') and not exposure['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        per=list(pool.map(reply_quality,registry['units'].items()))
    quality=defaultdict(lambda:defaultdict(Counter))
    for d,values in per:
        for a,x in values.items():
            quality[d][a].update(x)
    observation=read(OUT/'evidence_all.json')
    factorials,macro={},{}
    for d in run.DECODERS:
        factorials[d]={k:{key:effects([v[cell(d,k,p)]['HOTA'] for p in POLICIES])
                           for key,v in metrics.items()} for k in COUNTS}
        macro[d]={k:effects([float(np.mean([s[cell(d,k,p)]['HOTA'] for s in metrics.values()]))
                             for p in POLICIES]) for k in COUNTS}
    births=[v['ended']-v['seconds'] for v in fits]
    fit_wall=max(v['ended'] for v in fits)-min(births)
    result=dict(scores=scores,effects=factorials,macro=macro,observation=observation,exposure=exposure,
                quality=quality,train=fits,fit_wall=fit_wall,before_GT=sha(seal_path),GT_open_attempts=0)
    path=run.PUBLIC/(NAME+'.json')
    write(path,result)
    report(result)


def report(result):
    metrics=result['scores']['metrics']['native']
    effects0=result['effects']
    head=['方向','读出','人数','联合随机','主动轨迹','主动表达','联合主动','选轨效应','选句效应','交互']
    directions=[]
    macro=[]
    for d in run.DECODERS:
        for k in COUNTS:
            x=result['macro'][d][k]
            macro.append(['六向等权',d,k,*[float(np.mean([a[cell(d,k,p)]['HOTA'] for a in metrics.values()])) for p in POLICIES],
                          x['track'],x['query'],x['interaction']])
            for direction,row in metrics.items():
                v=effects0[d][k][direction]
                directions.append([direction,d,k,*[row[cell(d,k,p)]['HOTA'] for p in POLICIES],
                                   v['track'],v['query'],v['interaction']])
    teach=[[d,a,x['answers'],x['positive'],x['brier_sum']/x['answers'],x['high'],x['high_true'],x['missed'],x['missed_high']]
           for d,v in sorted(result['quality'].items()) for a,x in v.items()]
    costs=[[d,a,x['language'],x['prepare_seconds'],x['score_seconds'],x['audit_calls'],x['audit_seconds']]
           for d,v in sorted(result['observation']['cost'].items()) for a,x in v.items()]
    exposure=[[d,a,x['physical_tracks'],x['first'],x['repeat_within_second'],x['answers']]
              for d,v in sorted(result['exposure']['counts'].items()) for a,x in v.items()]
    csv_intervals=result['scores']['posthoc_diagnostic']
    interval_rows=[]
    for d,c in csv_intervals.items():
        for method in run.DECODERS:
            for k in COUNTS:
                interval_rows.append([d,c['clusters'],method,k,*[c['intervals'].get(f'{method}_{k}_{e}')
                    for e in ('track','query','interaction')]])
    gpu_fits=Counter(x['device'] for x in result['train'])
    kitti_kl=[x['fit']['excess_kl'] for x in result['train'] if x['key'].startswith(('C2/','C5/'))]
    gpu_summary='，'.join(f'{gpu} 号卡 {n} 次' for gpu,n in sorted(gpu_fits.items()))
    doc=['# 交叉选轨与选句的全量 TrackEval',
         '全部 148 个方向–视频、3,506 条表达。两条混合臂各有 14,038 次主视觉前向、'
         '146,857 条冻结教师答复及 2,422,554 个视觉 token。原主动和联合随机的封存评测直接复用。',
         '选轨效应比较是否主动选轨，并分别在主动和随机表达下计算后取等权均值。选句效应采用对称定义。'
         '两项相加等于联合主动减联合随机。人数固定时，同一列四格共享逐帧逐句输出人数。',
         '原生读出中，选句效应比选轨效应更负。Dance 的 C1 与 SportsMOT 的 C3 在两种读出上，'
         '原生选句效应的视频聚类区间均低于零。冻结随机人数后，联合主动在两种读出上仍落后。'
         '冻结主动人数时方向反转，说明排序结论受人数提供方影响。',
         table(head,macro),table(head,directions),
         table(['方向','视频组数','读出','人数','选轨区间','选句区间','交互区间'],interval_rows),
         table(['方向','地址','答复','真匹配','Brier','高置信肯定','真肯定','原漏选覆盖','真肯定原漏选'],teach),
         table(['方向','地址','触及轨迹','首次触及轨迹–表达','一秒内复问同一轨迹–表达','答复'],exposure),
         table(['方向','混合臂','语言节点','准备累计秒','评分累计秒','独立审计数','审计累计秒'],costs),
         f'真实教师采集墙钟 {result["observation"]["wall"]:.2f} 秒，学生首个开始到最后封存 '
         f'{result["fit_wall"]:.2f} 秒，部分运行重叠。独立 TrackEval {result["scores"]["eval_seconds"]:.2f} 秒。'
         '新拟合全部使用 9,352 维与 4,800 步。生成 GT 打开为 0，原始轨迹检测框和 ID 复用，'
         '预测封存后官评及聚合，复算误差 0.0。',
         f'八卡拟合分布为 {gpu_summary}。峰值已分配显存 '
         f'{max(x["peak_bytes"] for x in result["train"])/2**30:.3f} GiB。'
         f'KITTI-V2 的 {len(kitti_kl)} 次拟合终点 KL 范围 {min(kitti_kl):.5f}–{max(kitti_kl):.5f}，'
         '均高于历史 .005 参考值。这轮采用固定步数比较。',
         f'[登记]({PROTOCOL.name}) · [完整指标及审核信息]({NAME}.json)']
    (run.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('CROSSED OFFICIAL FACTORS',result['macro'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('registration','observe','scout','contract','fit_stream','worker','support','evaluate'))
    cli.add_argument('extra',nargs='*')
    args=cli.parse_args()
    run.OUT,run.MODULE=OUT,MODULE
    globals()[args.phase](*args.extra)
