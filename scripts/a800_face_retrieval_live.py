"""Give two off-roster nominees equal-cost causal queries and compare write rules."""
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

from scripts import a800_face_residual_retrieval as archive
from scripts import a800_face_active_witness_full as reference
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_recovered_credit_audit import fresh_replies

NAME = 'face_retrieval_live_20261203'
OUT = archive.OUT.with_name(NAME)
PUBLIC = archive.PUBLIC
gaze, read, sha, write = archive.gaze, archive.read, archive.sha, archive.write
FPS = archive.host.archive.FPS
POLICIES = ('PRIOR', 'RETRIEVAL')
DECODERS = {
    'PRIOR_ADD': ('PRIOR', False, False),
    'RETRIEVAL_ADD': ('RETRIEVAL', False, False),
    'PRIOR_SWAP': ('PRIOR', True, False),
    'RETRIEVAL_SWAP': ('RETRIEVAL', True, False),
    'RETRIEVAL_ADAPT_SWAP': ('RETRIEVAL', True, True),
}


def schedule(obs, nominations, query, paid, fps, cap):
    """Visit changing nominations once, at the first eligible present frame."""
    groups = defaultdict(list)
    for q, prior, _, _, entrant in nominations:
        if prior != entrant:
            f,tr = obs[prior]
            other,new = obs[entrant]
            assert f == other and tr != new
            groups[int(f)].append((int(q), int(tr), int(new)))
    owned = {(f,q,tr) for f,q,tr,*_ in paid}
    seen = set()
    last = {}
    result = []
    ready = 0
    for f,ix in gaze.by_frame(obs).items():
        for tr in obs[ix,1]:
            old,start = last.get(tr,(-2,f))
            last[tr] = (f, start if old == f-1 else f)
        if f < ready or f not in groups:
            continue
        for q,prior,entrant in sorted(groups[f]):
            ids = (prior,entrant)
            if any((q,tr) in seen or (f,q,tr) in owned for tr in ids):
                continue
            duration = [f-last[tr][1]+1 for tr in ids]
            if min(duration) < int(np.ceil(fps/4)):
                continue
            result.append(dict(frame=f, released=f, serial=len(result), view=query[q]['view'],
                      route=reference.route(query[q]),
                      arms={name:dict(query=q,track=tr,duration=age)
                            for name,tr,age in zip(POLICIES,ids,duration,strict=True)}))
            seen.update((q,tr) for tr in ids)
            ready = f+fps
            break
        if len(result) == cap:
            break
    return result


def decode(obs, base, margin, ledger, fps):
    claims = {policy: {} for policy in DECODERS}
    output = {policy:base.copy() for policy in DECODERS}
    packets = {entry['frame']:entry for entry in ledger}
    successes, opportunities = 2, 4
    expires = []
    for f,ix in gaze.by_frame(obs).items():
        row = packets.get(f)
        if not row and not any(claims.values()):
            continue
        ids = obs[ix,1]
        where = dict(zip(ids,ix,strict=True))
        horizon = int(np.floor(fps*successes/opportunities+.5))
        for name,(picker,swap,adaptive) in DECODERS.items():
            memory = claims[name]
            if row:
                r = row['arms'][picker]
                q,tr = r['query'],r['track']
                p = r['answer']['yes_probability']
                assert not base[q,where[tr]]
                if p>=.8:
                    memory[q,tr] = (f, f+(horizon if adaptive else fps), p, f-1)
            by_query = defaultdict(list)
            for (q,tr),(stamp,limit,p,last) in list(memory.items()):
                j = where.get(tr)
                if j is None or base[q,j] or f > limit or last != f-1:
                    del memory[q,tr]
                else:
                    by_query[q].append((stamp,p,-tr,j))
                    memory[q,tr] = (stamp,limit,p,f)
            for q,choices in by_query.items():
                _,_,_,j = max(choices)
                if swap:
                    selected = ix[base[q,ix]]
                    if not len(selected):
                        continue
                    outgoing = min(selected,key=lambda i:(margin[q,i],-obs[i,1]))
                    output[name][q,outgoing] = False
                output[name][q,j] = True
        if row:
            expires.append(horizon)
            successes += row['arms']['RETRIEVAL']['answer']['yes_probability']>=.8
            opportunities += 1
    return output,expires


def contract():
    obs = np.array([(0,1),(0,2),(0,3),(1,1),(1,2),(1,3),(3,1),(3,2),(3,3)])
    q = [dict(query_id='q',query_text='woman in white',view='CROP')]
    rows = np.array([[0,1,1,2,2],[0,4,4,5,5],[0,7,7,8,8]])
    plan = schedule(obs,rows,q,[],4,1)
    assert len(plan)==1 and plan[0]['frame']==0
    for k,r in plan[0]['arms'].items():
        r['answer']=dict(yes_probability=.95 if k=='RETRIEVAL' else .15)
    base = obs[:,1][None,:]==1
    m = np.zeros(base.shape)
    masks,_ = decode(obs,base,m,plan,4)
    np.testing.assert_array_equal(masks['PRIOR_ADD'],base)
    assert np.flatnonzero(masks['RETRIEVAL_ADD'] & ~base).tolist()==[2,5]
    assert np.flatnonzero(base & ~masks['RETRIEVAL_SWAP']).tolist()==[0,3]
    earlier = decode(obs[:6],base[:,:6],m[:,:6],plan,4)[0]
    for k,a in masks.items():
        np.testing.assert_array_equal(a[:,:6],earlier[k])
    assert schedule(obs,rows,q,[(0,0,2,'CROP',.9)],4,1)[0]['frame']==1
    print('PASS address exclusions, gap reset, matched outcomes, frozen-prefix count swap',flush=True)


def inputs(file,pin,case):
    path=Path(file)
    assert sha(path)==pin
    unit=read(path)
    d,v,model,target,md,obs,base,margin=archive.host.archive.bank(unit['prior'])
    assert not unit['GT_open_attempts'] and (d,v,target)==(case['pair'],case['evaluated_video'],case['target'])
    q=Path(case['temporal_queries'])
    assert sha(q)==case['temporal_queries_sha256']
    query=read(q)['queries']
    assert [a['query_id'] for a in query]==[r['expression_id'] for r in md['episodes']]
    return unit,model,md,obs,base,margin,query


def make_plan(job):
    file,pin,case=job
    unit,_,_,obs,_,_,q=inputs(file,pin,case)
    folder=Path(file).parent
    nominees=folder/'shortlist.npz'
    assert sha(nominees)==unit['files']['shortlist.npz']
    rows=np.load(nominees)['rows']
    paid_path=Path(unit['paid_path'])
    assert sha(paid_path)==unit['paid_sha']
    paid=read(paid_path)['paid']
    fps=FPS[case['target']]
    cap=int(np.ceil(.05*len(paid)))
    assert len(paid)==unit['prior']['calls'] and cap>0
    plan=schedule(obs,rows,q,paid,fps,cap)
    cut=unit['cut']
    early=obs[:,0]<=cut
    filtered=rows[obs[rows[:,1],0]<=cut].copy()
    remap=np.full(len(obs),-1,dtype=int)
    remap[early]=np.arange(early.sum())
    filtered[:,1:]=remap[filtered[:,1:]]
    assert (filtered[:,1:]>=0).all()
    short=schedule(obs[early],filtered,q,[r for r in paid if r[0]<=cut],fps,cap)
    assert short==[r for r in plan if r['frame']<=cut]
    return dict(case=case,file=file,pin=pin,plan=plan,cap=cap,cut=cut,
                original_calls=len(paid),original_tokens=unit['prior']['tokens'],
                episodes=unit['prior']['episodes'])


def prepare():
    contract()
    guard=gaze.generation_guard()
    frozen=archive.OUT/'before_GT.json'
    official=archive.OUT/'official_receipts.json'
    case_file=reference.OUT/'comparison_plan.json'
    src=read(frozen)
    assert not src['GT_open_attempts'] and read(official)['seal']==sha(frozen)
    cases=read(case_file)
    assert not cases['GT_open_attempts']
    keyed={(r['case']['pair'],r['case']['evaluated_video']):r['case'] for r in cases['rows']}
    jobs=[]
    for f,pin in src['units'].items():
        u=read(Path(f))['prior']['task']
        jobs.append((f,pin,keyed[u['pair'],u['video']]))
    with ProcessPoolExecutor(12) as pool:
        units=list(pool.map(make_plan,jobs))
    assert len(units)==148 and not guard
    assert sum(u['episodes'] for u in units)==3506 and sum(u['original_calls'] for u in units)==14038
    p=OUT/'plan.json'
    data=dict(units=units,GT_open_attempts=0,parents={str(f):sha(f) for f in (frozen,official,case_file)},
              protocol=sha(PUBLIC/(NAME+'_PROTOCOL.md')))
    if p.exists():
        assert read(p)==data
    else:
        write(p,data)
    count=Counter()
    for u in units:
        count[u['case']['pair']]+=len(u['plan'])
    print('REGISTERED matched live addresses',dict(count),flush=True)


def run_unit(job,teacher,pin,smoke=False):
    mark=perf_counter()
    case=job['case']
    d,v,target=case['pair'],case['evaluated_video'],case['target']
    folder=(OUT/'smoke' if smoke else OUT/'videos')/d/v
    path=folder/'sealed.json'
    if path.exists():
        prev=read(path)
        assert prev['plan']==pin and not prev['GT_open_attempts'] and prev['smoke']==smoke
        assert all(sha(folder/f)==h for f,h in prev['files'].items())
        return str(path),sha(path)
    original,model,md,obs,base,margin,q=inputs(job['file'],job['pin'],case)
    pl=job['plan'][:1] if smoke else job['plan']
    ledger=fresh_replies(teacher,dict(job,plan=pl),md,obs,q,comparison=POLICIES)
    cost=dict(teacher.usage) if ledger else {}
    write(folder/'answers.json',ledger)
    files={'answers.json':sha(folder/'answers.json')}
    tasks={'BASE':dict(original['prior']['task'],method='BASE')}
    horizons=[]
    if not smoke:
        fps=FPS[target]
        masks,horizons=decode(obs,base,margin,ledger,fps)
        keep=obs[:,0]<=job['cut']
        prefix,_=decode(obs[keep],base[:,keep],margin[:,keep],
                        [r for r in ledger if r['frame']<=job['cut']],fps)
        for arm,x in masks.items():
            np.testing.assert_array_equal(x[:,keep],prefix[arm])
            if DECODERS[arm][1]:
                for ix in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(x[:,ix].sum(1),base[:,ix].sum(1))
            dest=folder/arm
            gaze.seal_mask(dest,md,x.ravel(),target=target,model=model,method=arm,GT_open_attempts=0)
            files[f'{arm}/predictions_seal.json']=sha(dest/'predictions_seal.json')
            tasks[arm]=dict(pair=d,video=v,method=arm,folder=str(dest))
    write(path,dict(tasks=tasks,files=files,plan=pin,input=job['pin'],queries=job['episodes'],
                    count=len(ledger),original_calls=job['original_calls'],original_tokens=job['original_tokens'],
                    cost=cost,smoke=smoke,horizons=horizons,GT_open_attempts=0,wall=perf_counter()-mark))
    print('SEALED',d,v,len(ledger),flush=True)
    return str(path),sha(path)


def worker(slot,smoke):
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
    from scripts.a800_face_causal_pareto_kd import configure
    from scripts.a800_face_generic_reassign import MeteredTeacher

    guard=gaze.generation_guard()
    configure()
    src=OUT/'plan.json'
    pin=sha(src)
    admission=read(OUT/('smoke_admission.json' if smoke else 'admission.json'))
    assert admission['plan']==pin
    units=read(src)['units']
    mode='smoke' if smoke else 'worker'
    teacher=MeteredTeacher(OUT/f'{mode}{slot}.sqlite')
    done=dict(run_unit(units[i],teacher,pin,smoke) for i in admission['slots'][slot])
    proof=teacher.client.close() if teacher.client else None
    if proof:
        assert proof['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and proof['backend_unmodified']
        assert not proof['cache_hits']
    assert not guard and (not smoke or proof)
    write(OUT/f'{mode}{slot}.json',dict(units=done,GT_open_attempts=0,teacher=proof))


def launch(smoke):
    p=OUT/'plan.json'
    pin=sha(p)
    plan=read(p)
    assert not plan['GT_open_attempts'] and all(sha(Path(f))==h for f,h in plan['parents'].items())
    units=plan['units']
    cards,resources=gaze.admit()
    path=OUT/('smoke_admission.json' if smoke else 'admission.json')
    if not path.exists():
        if smoke:
            reps={}
            for i,u in enumerate(units):
                if u['plan']:
                    reps.setdefault(u['case']['target'],i)
            assert len(reps)==3 and len(cards)>=3
            cards=cards[:3]
            slots=[[i] for i in reps.values()]
        else:
            assert cards and read(OUT/'smoke_receipt.json')['plan']==pin
            slots=[[] for _ in cards]
            load=np.zeros(len(cards))
            for i in sorted(range(len(units)),key=lambda i:-len(units[i]['plan'])):
                pick=int(load.argmin())
                slots[pick].append(i)
                load[pick]+=1+2*len(units[i]['plan'])
        write(path,dict(cards=cards,slots=slots,plan=pin,resources=resources))
    admission=read(path)
    assert admission['plan']==pin
    mode='smoke' if smoke else 'worker'
    pending=[(i,gpu) for i,gpu in enumerate(admission['cards'])
             if admission['slots'][i] and not (OUT/f'{mode}{i}.json').exists()]
    assert all(gpu in cards for _,gpu in pending)
    mark=perf_counter()

    def invoke(pair):
        slot,gpu=pair
        with (OUT/f'{mode}{slot}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_retrieval_live','worker','--slot',str(slot),
                            *(['--smoke'] if smoke else [])],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,
                           check=True)

    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(invoke,pending))
    # Preserve the canonical prior order for exact FP64 aggregation.
    receipts={}
    by_unit={}
    paths=[OUT/f'{mode}{i}.json' for i,items in enumerate(admission['slots']) if items]
    for q in paths:
        r=read(q)
        assert not r['GT_open_attempts']
        receipts[str(q)]=sha(q)
        by_unit.update(r['units'])
    wanted=3 if smoke else 148
    assert len(by_unit)==wanted
    order=[]
    for u in units:
        c=u['case']
        folder=(OUT/'smoke' if smoke else OUT/'videos')/c['pair']/c['evaluated_video']
        f=str(folder/'sealed.json')
        if f in by_unit:
            order.append(f)
    stamp=OUT/('smoke_receipt.json' if smoke else 'before_GT.json')
    if not stamp.exists():
        write(stamp,dict(units={f:by_unit[f] for f in order},workers=receipts,plan=pin,
                         GT_open_attempts=0,dispatch_wall_seconds=perf_counter()-mark,
                         gpu_slots=admission['cards'],resumed=bool(len(pending)!=len(paths))))
    print('SEALED',mode,wanted,'units',flush=True)


def diagnose(item):
    from scripts.a800_face_proxy_risk import truth

    folder,receipt=item
    original=receipt['tasks']['BASE']
    d,v=original['pair'],original['video']
    source,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    index={tuple(x):i for i,x in enumerate(obs)}
    labels=truth(md,target,v)
    old=gaze.mask_from_seal(Path(original['folder']),md)
    schedule=gaze.by_frame(obs)
    episodes=[r for r in gaze.metadata(target)['episodes'] if r['video_id']==v]
    assert [r['expression_id'] for r in episodes]==[r['expression_id'] for r in md['episodes']]
    margin=gaze.margin_bank(target,source)
    both=np.zeros((2,8))
    unique=Counter()
    for event in read(folder/'answers.json'):
        true=[]
        a,b=(event['arms'][policy]['answer'] for policy in POLICIES)
        assert a['visual_tokens']==b['visual_tokens']
        unique['same_causal_frames']+=int(a['clip']['causal_frames']==b['clip']['causal_frames'])
        if all('input_tokens' in answer for answer in (a,b)):
            unique['prior_input_tokens']+=a['input_tokens']
            unique['retrieval_input_tokens']+=b['input_tokens']
        for i,policy in enumerate(POLICIES):
            r=event['arms'][policy]
            q,tr=r['query'],r['track']
            j=index[event['frame'],tr]
            y=bool(labels[q,j])
            p=r['answer']['yes_probability']
            yes=p>=.8
            columns=schedule[event['frame']]
            selected=columns[old[q,columns]]
            fix=False
            if len(selected):
                start=episodes[q]['start']
                outgoing=min(selected,key=lambda k:(margin[start+k],-obs[k,1]))
                fix=y and not labels[q,outgoing]
            both[i]+=[int(y),int(yes),int(yes and y),int(yes and not y),(p-y)**2,
                      int(bool(len(selected))),int(fix),int(yes and fix)]
            true.append(y)
        unique['retrieval_only']+=int(true[1] and not true[0])
        unique['prior_only']+=int(true[0] and not true[1])
        unique['pairs']+=1
    edits={}
    for name in DECODERS:
        method=receipt['tasks'][name]
        x=gaze.mask_from_seal(Path(method['folder']),md)
        add,drop=x&~old,old&~x
        edits[name]=[int(z.sum()) for z in (add&labels,add&~labels,drop&labels,drop&~labels)]
    return d,v,both,unique,edits


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    source=OUT/'before_GT.json'
    seal=read(source)
    assert not seal['GT_open_attempts'] and seal['plan']==sha(OUT/'plan.json')
    assert all(sha(Path(f))==h for f,h in seal['workers'].items())
    units=[]
    for path,pin in seal['units'].items():
        p=Path(path)
        assert sha(p)==pin
        unit=read(p)
        assert not unit['GT_open_attempts'] and unit['plan']==seal['plan']
        assert all(sha(p.parent/f)==h for f,h in unit['files'].items())
        units.append((p.parent,unit))
    tasks=[u['tasks'][m] for _,u in units for m in DECODERS]
    assert len(tasks)==740
    for t in tasks:
        gaze.verify_predictions(Path(t['folder']))
    recorded=OUT/'evaluation.json'
    if recorded.exists():
        prior=read(recorded)
        assert prior['seal']==sha(source)
        official=prior['official']
    else:
        official=evaluate_many(tasks,max_workers=20,use_cache=False)
        write(recorded,dict(official=official,seal=sha(source)))
    with ProcessPoolExecutor(12) as pool:
        effects=list(pool.map(diagnose,units))
    metrics,paired,cost,answers,edits={},{},{},{},{}
    base_ref=read(PUBLIC/(archive.NAME+'.json'))
    for d,(_,target) in gaze.PAIRS.items():
        videos=defaultdict(dict)
        rows=[u for _,u in units if u['tasks']['BASE']['pair']==d]
        ratings={}
        for arm in ('BASE',*DECODERS):
            ratings[arm],by_video,error=result([u['tasks'][arm] for u in rows])
            assert error==0
            for v,x in by_video.items():
                k=archive.host.archive.recording(v) if target=='SportsMOT' else v
                videos[k][arm]=videos[k].get(arm,0.)+x
        assert abs(ratings['BASE']['HOTA']-base_ref['metrics'][d]['BASE']['HOTA'])<1e-12
        metrics[d]=ratings
        comparisons=[(a,'BASE') for a in DECODERS]+[('RETRIEVAL_SWAP','PRIOR_SWAP'),
                      ('RETRIEVAL_ADD','PRIOR_ADD'),('RETRIEVAL_ADAPT_SWAP','RETRIEVAL_SWAP')]
        paired[d]={f'{a}-{b}':archive.host.archive.intervals(videos,a,b,target=='KITTI-V2') for a,b in comparisons}
        match=[(v,x,n,e) for k,v,x,n,e in effects if k==d]
        totals=np.sum([x for _,x,_,_ in match],axis=0)
        exclusive=Counter()
        clusters={}
        for v,values,n,_ in match:
            exclusive.update(n)
            size=n['pairs']
            if size:
                key=archive.host.archive.recording(v) if target=='SportsMOT' else v
                row=np.r_[size,values[1]-values[0]]
                clusters[key]=clusters.get(key,0.)+row
        new=sum(u['count'] for u in rows)
        for u in rows:
            assert u['cost'].get('calls',0)==2*u['count']
            assert u['cost'].get('tokens',0)%2==0
        cost[d]=dict(base_calls=sum(u['original_calls'] for u in rows),
                     base_tokens=sum(u['original_tokens'] for u in rows),additional_per_policy=new,
                     additional_tokens_per_policy=sum(u['cost'].get('tokens',0) for u in rows)//2,
                     both_teacher_forward_sec=sum(u['cost'].get('forward',0.) for u in rows),
                     peak_allocated_bytes=max(u['cost'].get('peak',0) for u in rows),
                     worker_seconds=sum(u['wall'] for u in rows))
        assert exclusive['pairs']==new
        ci=None
        if clusters and target!='KITTI-V2':
            sample=np.stack(list(clusters.values()))
            draw=np.random.RandomState(0).randint(len(sample),size=(2000,len(sample)))
            totals_by_draw=sample[draw].sum(axis=1)
            ci=np.quantile(totals_by_draw[:,1:]/totals_by_draw[:,:1],[.025,.975],axis=0).T.tolist()
        answers[d]=dict(values=totals.tolist(),exclusive=dict(exclusive),clusters=len(clusters),ci95=ci)
        edits[d]={a:np.sum([e[a] for _,_,_,e in match],axis=0).tolist() for a in DECODERS}
    pins={}
    for t in tasks:
        folder=Path(t['folder'])
        p=folder/'official_completion.json'
        r=read(p)
        assert r['status']=='PASS' and r['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert r['detailed_sha256']==sha(folder/'results'/'pedestrian_detailed.csv')
        assert not r['official_episode_reuse']['cached']
        pins[str(p)]=sha(p)
    write(OUT/'official_receipts.json',dict(seal=sha(source),evaluation=sha(recorded),receipts=pins))
    macro={a:mean(r[a]['HOTA'] for r in metrics.values()) for a in ('BASE',*DECODERS)}
    swap=macro['RETRIEVAL_SWAP']-macro['PRIOR_SWAP']
    count=sum(s['RETRIEVAL_SWAP']['HOTA']>s['PRIOR_SWAP']['HOTA'] for s in metrics.values())
    gates=dict(swap=swap>=.15,positive=count>=4,add=macro['RETRIEVAL_ADD']>=macro['PRIOR_ADD'],
               sports_confirm=all(answers[d]['values'][1][2]>answers[d]['values'][0][2] for d in ('C3','C4')))
    report(dict(metrics=metrics,paired=paired,macro=macro,cost=cost,answers=answers,edits=edits,gates=gates,
                passes=all(gates.values()),dispatch=seal['dispatch_wall_seconds'],GPUs=seal['gpu_slots'],
                official=official,recompute_max_error=0.,generation_GT_open_attempts=0,
                smoke_sha=sha(OUT/'smoke_receipt.json'),seal=sha(source),
                official_sha=sha(OUT/'official_receipts.json')))


def report(data):
    names=('HOTA','DetA','AssA','IDF1','IDSW','TP50','FP50','FN50','rows')
    macro=data['macro']
    calculations=[
        '# 等费用真实教师复核榜外检索',
        '六方向、148 单元、3,506 条表达。只测量已封存候选提名对同费用实际注视的影响。'
        f'固定人数检索比原榜外首选差 {macro["RETRIEVAL_SWAP"]-macro["PRIOR_SWAP"]:+.6f} HOTA，'
        f'允许增加人数时差 {macro["RETRIEVAL_ADD"]-macro["PRIOR_ADD"]:+.6f}。'
        f'替换原预算槽的预登记门槛通过状态为 {data["passes"]}。',
        table(['方案','六向宏 HOTA','较共享 BASE'],[[a,h,h-macro['BASE']] for a,h in macro.items()]),
        table(['方向','方案',*names],[[d,a,*[v[k] for k in names]] for d,row in data['metrics'].items() for a,v in row.items()]),
        '## 哪些候选得到真实核验',
        table(['方向','来源','各臂问数','GT匹配','p≥.8','匹配且确认','误选且确认','教师GT Brier'],
              [[d,a,data['cost'][d]['additional_per_policy'],*[int(y) for y in vals[:4]],
                 vals[4]/max(1,data['cost'][d]['additional_per_policy'])]
               for d,row in data['answers'].items() for a,vals in zip(POLICIES,row['values'],strict=True)]),
        table(['方向','仅检索候选匹配','仅原先验候选匹配'],
              [[d,row['exclusive'].get('retrieval_only',0),row['exclusive'].get('prior_only',0)]
               for d,row in data['answers'].items()]),
        table(['方向','时间上下文帧相同的提问对','原先验总输入 token','检索总输入 token'],
              [[d,*[r['exclusive'].get(k,0) for k in
                     ('same_causal_frames','prior_input_tokens','retrieval_input_tokens')]]
               for d,r in data['answers'].items()]),
        table(['方向','来源','查询有可换的旧目标','换旧末位会恢复匹配','恢复匹配且新目标获确认'],
              [[d,a,*map(int,vals[5:])] for d,row in data['answers'].items()
               for a,vals in zip(POLICIES,row['values'],strict=True)]),
        table(['方向','原视频组','每问题匹配差的95%区间','每问题正确确认差的95%区间'],
              [[d,r['clusters'],r['ci95'][0] if r['ci95'] else None,r['ci95'][2] if r['ci95'] else None]
               for d,r in data['answers'].items()]),
        table(['方向','方案','新增匹配','新增误选','删掉匹配','删掉误选'],
              [[d,a,*e] for d,m in data['edits'].items() for a,e in m.items()]),
        '真匹配用于先封存后的独立候选分析。官方 TP/FP 另用逐设置官方匹配。'
        '所有预测按当时可见的候选和榜单生成。不开目标 GT，回复超过请求帧会失败。',
        table(['方向','对照','点差','95%区间'],
              [[d,a,r['delta'],r['ci95']] for d,m in data['paired'].items() for a,r in m.items()]),
        'SportsMOT 按原视频，Dance 按视频，成对聚类 2,000 次、seed 0。KITTI 仅点估计。',
        '## 实际成本及约束',
        table(['方向','原调用','原视觉token','每臂新增调用','每臂新增视觉token','新增双臂前向秒',
               '峰值分配字节','作业单元累计秒'],[[d,*r.values()] for d,r in data['cost'].items()]),
        f'A800 调度墙钟 {data["dispatch"]:.3f} 秒，官评墙钟 {data["official"].get("total_wall_seconds",0):.3f} 秒。'
        '共享 BASE 前端未重测，本表时间不等同于原图部署时钟。两个对照每笔视觉 token 逐条完全配平，'
        '三域独立 smoke 另作成本。740 套预测均做中途前缀，保持原人数的三臂逐帧断言。'
        '无历史评测缓存，HOTA 精确复算误差 0.0。全部为 DEV。',
        table(['预登记条件','通过'],list(data['gates'].items())),
        f'[预登记]({NAME}_PROTOCOL.md) · [机器指标与封存摘要]({NAME}.json)',
    ]
    write(PUBLIC/(NAME+'.json'),data)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(calculations)+'\n',encoding='utf-8')
    print('MACRO',macro,'GATES',data['gates'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('contract','prepare','smoke','launch','worker','evaluate'))
    parser.add_argument('--slot',type=int)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.phase in ('smoke','launch'):
        launch(args.phase=='smoke')
    elif args.phase=='worker':
        worker(args.slot,args.smoke)
    else:
        globals()[args.phase]()
