"""Expire held local answers after causal scene changes, with a same-clock geometry control."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np
from scipy.special import expit

from scripts import a800_face_kitti_balanced_coverage as balance
from scripts import a800_face_kitti_compound_halfspace as spatial
from scripts import a800_face_visual_credit_validation as compact
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_boundary_comparison import group_queries
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_foreground_flow import slices
from scripts.a800_face_kitti_tracker_type import apply as type_decode, intent
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_kitti_context_validity_20261203'
OUT = balance.OUT.with_name(NAME)
gaze, read, sha, write = balance.gaze, balance.read, balance.sha, balance.write
joint, retire = balance.joint, balance.retain
DIRECTIONS = ('C2','C5')
MODES = ('HOLD','GAP','CONTEXT','RECURRENT')
ARMS = ('P_GEO','RET_GEO','RET_CONTEXT','BAL_GEO','BAL_GAP','BAL_CONTEXT','BAL_RECURRENT',
        'CONTEXT_AT_GEO','GEO_AT_CONTEXT')


def track_epochs(obs, sides, moving):
    """Code each observed gap, confirmed half change, and strong motion transition."""
    runs = {}
    seq = np.zeros((3,len(obs)),dtype=np.int32)
    for tr in np.unique(obs[:,1]):
        ids = np.flatnonzero(obs[:,1]==tr)
        ids = ids[np.argsort(obs[ids,0],kind='stable')]
        runs[int(tr)] = ids
        gap = np.r_[False,np.diff(obs[ids,0])!=1]
        seq[0,ids]=np.cumsum(gap)
        last = 0
        count = 0
        for j in ids:
            known = int(sides[j])
            if known:
                count += int(last!=0 and known!=last)
                last = known
            seq[1,j]=count
        seq[2,ids]=np.cumsum(moving[ids])
    return runs,seq


def invalidity(q, where, anchor, replies, epoch, known_side, stationary, moving):
    gap = epoch[0,where]!=epoch[0,anchor]
    side = known_side[q] & (epoch[1,where]!=epoch[1,anchor])
    motion = (stationary[q] & (replies>.5) & ~moving[anchor] &
              (epoch[2,where]>epoch[2,anchor]))
    # For paired diagnostics, each edit is attributed to one specific trigger.
    return np.select((gap,side,motion),(1,2,3),default=0).astype(np.int8)


def decisions(ordered, probes):
    """Estimate whether past audits support releasing the current paid label."""
    active={}
    for reason in (1,2,3):
        past={}
        total=0.
        stream=iter(ordered.get(reason, ()))
        current=next(stream,None)
        allow={}
        for t,tr in probes.get(reason, ()):
            while current is not None and current[0]<t:
                _,track,improve=current
                if track not in past:
                    past[track]=improve
                    total+=improve
                current=next(stream,None)
            own=tr in past
            n=len(past)-own
            allow[t,tr]=n>=4 and (total-past.get(tr,0.))/n>=.02
        active[reason]=allow
    return active


def inheritance(obs, strict, book, sides, moving, known_side, stationary, source):
    """Apply the late direct labels within their physically valid context."""
    known_side = np.asarray(known_side, dtype=bool)
    stationary = np.asarray(stationary, dtype=bool)
    ids,epoch = track_epochs(obs,sides,moving)
    output = {m:strict.copy() for m in MODES}
    protected = {m:np.zeros_like(strict) for m in MODES}
    origin = {}
    probes=defaultdict(set)
    forecast=defaultdict(list)
    events=defaultdict(list)
    by_address={tuple(col):i for i,col in enumerate(obs)}
    for f,q,tr,p in book:
        events[q,tr].append((f,p))
    parts=[]
    counts = Counter()
    for (q,tr),e in events.items():
        positions=ids[tr]
        ts=obs[positions,0]
        action_frames=np.array([f for f,_ in e],dtype=int)
        assert np.all(np.diff(action_frames)>0)
        p=np.array([a for _,a in e],dtype=float)
        action=np.array([by_address[f,tr] for f in action_frames])
        hits=np.searchsorted(action_frames,ts,side='right')-1
        valid=hits>=0
        here,k=positions[valid],hits[valid]
        prior_action,answer=action[k],p[k]
        reason=invalidity(q,here,prior_action,answer,epoch,known_side,stationary,moving)
        for i in range(1,len(e)):
            w,previous=action[i],action[i-1]
            why=int(invalidity(q,w,previous,p[i-1],epoch,known_side,stationary,moving))
            if why:
                forced=float(expit(source[q,w]))
                loss=(p[i-1]-p[i])**2-(forced-p[i])**2
                forecast[why].append((int(obs[w,0]),int(tr),float(loss)))
        for i in np.flatnonzero(reason):
            probes[int(reason[i])].add((int(obs[here[i],0]),tr))
        parts.append((q,tr,here,answer,reason))
    applicable=decisions({why:sorted(r) for why,r in forecast.items()},
                         {why:sorted(r) for why,r in probes.items()})
    for q,tr,here,answer,reason in parts:
        recurrence=np.array([bool(flag) and applicable[int(flag)][int(obs[j,0]),tr]
                             for flag,j in zip(reason,here,strict=True)])
        masks=(np.ones(len(here),bool),reason!=1,reason==0,~recurrence)
        for m,keep in zip(MODES,masks,strict=True):
            protected[m][q,here[keep]]=True
            changed=keep & (answer!=.5)
            output[m][q,here[changed]]=answer[changed]>.5
            counts[m+'_protected']+=int(keep.sum())
        for key,val in zip(('gap','side','motion'),(1,2,3),strict=True):
            touched=(reason==val)
            counts[key+'_released']+=int(touched.sum())
            if touched.any():
                origin.setdefault(key,[]).extend([[int(q),int(j)] for j in here[touched]])
        counts['recursive_released']+=int(recurrence.sum())
    return output,protected,counts,origin,{str(k):dict(n=len(r),gain=sum(x[-1] for x in r),
                  tracks=len({x[1] for x in r})) for k,r in forecast.items()}


def contract():
    obs=np.array([[0,3],[1,3],[2,3],[3,3],[5,3],[6,3]])
    side=np.array([-1,0,1,-1,0,-1])
    moving=np.array([False,False,False,True,True,True])
    raw=np.zeros((2,len(obs)))
    base=np.array([[True]*6,[False]*6])
    events=[(0,0,3,.1),(1,1,3,.9)]
    r,known,n,_,_=inheritance(obs,base,events,side,moving,np.array([1,0]),np.array([0,1]),raw)
    np.testing.assert_array_equal(r['HOLD'],[[0]*6,[0,1,1,1,1,1]])
    np.testing.assert_array_equal(r['GAP'],[[0,0,0,0,1,1],[0,1,1,1,0,0]])
    np.testing.assert_array_equal(r['CONTEXT'],[[0,0,1,1,1,1],[0,1,1,0,0,0]])
    np.testing.assert_array_equal(r['RECURRENT'],r['HOLD'])
    assert n['side_released']==2 and n['motion_released']==1 and n['gap_released']==4
    for a in MODES:
        np.testing.assert_array_equal(r[a][:,:4],inheritance(obs[:4],base[:,:4],events,side[:4],moving[:4],
                                        np.array([1,0]),np.array([0,1]),raw[:,:4])[0][a])
    cert=decisions({2:[(1,1,.1),(2,2,.1),(3,4,.1),(4,5,.1)]},{2:[(4,9),(5,1),(5,9)]})
    assert not cert[2][4,9] and not cert[2][5,1] and cert[2][5,9]
    print('PASS delayed gate, contiguous IDs, unknown half-plane, movement transition and exact prefix',flush=True)


def prepare():
    guard=gaze.generation_guard()
    contract()
    master=balance.OUT/'before_GT.json'
    ledger=read(master)
    plan=read(balance.OUT/'plan.json')
    assert ledger['plan']==sha(balance.OUT/'plan.json') and not ledger['GT_open_attempts']
    cases={}
    for path,pin in ledger['units'].items():
        f=Path(path)
        assert sha(f)==pin
        key='/'.join(f.parts[-3:-1])
        cases[key]=dict(source=str(f),pin=pin,plan=plan['cases'][key])
    assert len(cases)==8 and not guard
    write(OUT/'plan.json',dict(cases=cases,input=sha(master),source=sha(balance.OUT/'plan.json'),
                              prereg=sha(PUBLIC/(NAME+'_PROTOCOL.md')),GT_open_attempts=0))


def ref_mask(task, md):
    p=Path(task['folder'])
    out=compact.unpack(p).reshape(len(md['episodes']),-1) if (p/'packed.json').exists() else gaze.mask_from_seal(p,md)
    return out


def tape(book, mapping):
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in book)
    values=[(int(a['frame_id']),mapping[a['query_id']],int(a['track_id']),float(a['probability'])) for a in book]
    assert len(values)==len(set(a[:3] for a in values))
    return values


def common(native,protected,sides,kinds,moving,simple,compound):
    k,side = simple.T
    scope=(k[:,None]!=0) & (sides[None,:]!=0)
    simple_mask=(k[:,None]==kinds[None,:]) & (side[:,None]==sides[None,:])
    adjusted=np.where(scope & ~protected,simple_mask,native)
    ans,_=spatial.decode(adjusted,protected,sides,kinds,moving,compound)
    np.testing.assert_array_equal(ans['FACTOR'][protected],native[protected])
    return ans['FACTOR']


def fresh_replay(job, md, obs, setup, paid, task, learner, work):
    strict = []
    root = joint.primary.gaze
    original=root.outputs

    def capture(*args,**kwargs):
        z=original(*args,**kwargs)
        strict.append((z['STRICT'],args[2].calls))
        return z

    with patch.object(root,'outputs',capture):
        base,rank,generated,stat,_=joint.replay(job,work,setup,journal=paid,arm=task['method'],ranker=learner)
    assert not generated and len(strict)==1 and stat['actual_calls']==len(paid)
    np.testing.assert_array_equal(base,ref_mask(task,md))
    sc,used=strict[0]
    raw=[(int(f),int(q),int(tr),float(p)) for (q,tr),vals in used.items() for f,p in vals]
    return base,rank,sc,raw


def worker(key):
    guard=gaze.generation_guard()
    joint.primary.configure_worker()
    start=perf_counter()
    plan=OUT/'plan.json'
    draft=read(plan)
    assert not draft['GT_open_attempts']
    d,v=key.split('/')
    job=draft['cases'][key]
    main=job['plan']
    pinned=Path(job['source'])
    assert sha(pinned)==job['pin']
    input_record=read(pinned)
    assert not input_record['GT_open_attempts']
    a=main['input']
    _,old,original,md,obs,setup=joint.input_for(a)
    assert sha(old)==a['book_sha']
    queries=[u['query_text'] for u in md['episodes']]
    qids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    sides,kinds,moving,motion_pin=spatial.witnesses(v,md['videos'][v],obs)
    simple=spatial.half.scope(queries)
    groups=spatial.clauses(queries)
    kind_side=simple[:,0]!=0
    kind_side[list(groups)]=True
    parked=np.array([bool(x and 'stationary' in x) for x in map(predicate,queries)])
    formal=Path(main['formal'][0])
    assert sha(formal)==main['formal'][1]
    from scripts.a800_face_entry_budget import bank
    _,_,_,_,_,rows,_,source=bank(read(formal)['unit'])
    np.testing.assert_array_equal(rows,obs)
    warm_cut=int((obs[0,0]+obs[-1,0])//2)
    here=obs[:,0]<=warm_cut
    refs={k:input_record['tasks'][k] for k in ('P','RETAIN','FORMAL','BALANCED')}
    p_book=tape(original,qids)
    from scripts.a800_face_signed_decision import lock_rows
    p_geo=common(ref_mask(refs['P'],md),lock_rows(obs,source.shape,p_book),
                 sides,kinds,moving,simple,groups)
    output={'P_GEO':p_geo}
    costs={}
    provenance={}
    with TemporaryDirectory(prefix=f'kit-context-{d}-{v}-',dir='/dev/shm') as transient:
        tmp=Path(transient)
        for name,alias in [('BALANCED','BAL'),('RETAIN','RET')]:
            if name=='BALANCED':
                rec=pinned.with_name('answers.json.gz')
                assert sha(rec)==input_record['inputs']['answers.json.gz']
                saved=balance.packed_read(rec)
                parameters=balance.setup_sides(a,md,obs,setup)
                agent=balance.Balanced
            else:
                rec=Path(main['retained'])/'actions.json'
                claim=rec.with_name('sealed.json')
                assert sha(claim)==main['retained_sha'] and sha(rec)==read(claim)['actions']
                saved=read(rec)
                parameters=setup
                agent=retire.RetainedClock
            assert len(saved)==input_record['cost']['calls']
            timing=perf_counter()
            parent,rank,strict,consumed = fresh_replay(a,md,obs,parameters,saved,refs[name],agent,tmp)
            usable=tape(saved,qids)
            assert sorted(consumed)==sorted(usable)
            inference,protected,counts,reasons,feedback=inheritance(obs,strict,usable,sides,moving,
                                                                  kind_side,parked,source)
            short,check,_,_,_=inheritance(obs[here],strict[:,here],[r for r in usable if r[0]<=warm_cut],
                                         sides[here],moving[here],kind_side,parked,source[:,here])
            for mode in MODES:
                current=type_decode(inference[mode],protected[mode],kinds,[intent(q) for q in queries])['TYPE_GENERIC']
                if mode=='HOLD':
                    np.testing.assert_array_equal(current,parent)
                geo=common(current,protected[mode],sides,kinds,moving,simple,groups)
                replay=type_decode(short[mode],check[mode],kinds[here],[intent(q) for q in queries])['TYPE_GENERIC']
                np.testing.assert_array_equal(geo[:,here],common(replay,check[mode],sides[here],kinds[here],moving[here],
                                                                  simple,groups))
                if alias=='BAL' or mode in ('HOLD','CONTEXT'):
                    label='GEO' if mode=='HOLD' else mode
                    output[alias+'_'+label]=geo
            if alias=='BAL':
                normal,moved=output['BAL_GEO'],output['BAL_CONTEXT']
                output['CONTEXT_AT_GEO']=project_framewise(operational_order(rank,moved,obs),normal,obs)
                output['GEO_AT_CONTEXT']=project_framewise(operational_order(rank,normal,obs),moved,obs)
            provenance[alias]=dict(coverage=dict(counts),feedback=feedback,book=sha(rec),
                                   candidates={k:len(v) for k,v in reasons.items()})
            costs[alias]=perf_counter()-timing
    for k in ARMS:
        assert output[k].shape==source.shape
    card={'unit':{'case':{'pair':d,'evaluated_video':v}},'baseline_sha':job['pin']}
    root=OUT/d/v
    tasks=dict(refs)
    retained={k:ref_mask(t,md) for k,t in refs.items()}
    changed={}
    for k in ARMS:
        mask=output[k]
        same=next((x for x,val in retained.items() if np.array_equal(val,mask)),None)
        if same:
            tasks[k]=tasks[same]
        else:
            tasks[k]=compact.save_mask(root/k,md,mask.ravel(),card,k,refs['BALANCED'])
            retained[k]=mask
        changed[k]=[int((mask&~output['BAL_GEO']).sum()),int((~mask&output['BAL_GEO']).sum())]
    for a,b in (('CONTEXT_AT_GEO','BAL_GEO'),('GEO_AT_CONTEXT','BAL_CONTEXT')):
        for i in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(output[a][:,i].sum(1),output[b][:,i].sum(1))
    pinned_tasks={}
    for k,t in tasks.items():
        p=Path(t['folder'])
        packed=p/'packed.json'
        pinned_tasks[k] = sha(packed if packed.exists() else p/'predictions_seal.json')
    assert not guard
    write(root/'sealed.json',dict(plan=sha(plan),source=job['pin'],tasks=tasks,outputs=pinned_tasks,
                                  provenance=provenance,motion=motion_pin,changes=changed,seconds=perf_counter()-start,
                                  GPU=os.environ['CUDA_VISIBLE_DEVICES'],costs=costs,new_teacher_calls=0,
                                  calls=input_record['cost']['calls'],tokens=input_record['cost']['tokens'],
                                  GT_open_attempts=0))
    print(key,'replayed',costs,changed['BAL_CONTEXT'],flush=True)


def launch():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    master=read(p)
    assert not master['GT_open_attempts']
    cases=master['cases']
    pending=[key for key in sorted(cases) if not (OUT/key/'sealed.json').exists()]
    start=perf_counter()
    if pending:
        state=balance.cold.snapshot()
        gpu=[g for g,s in state.items() if 'A800' in s['name'] and int(s['memory.free'])>=24*1024]
        gpu.sort(key=lambda g:(len(state[g]['jobs']),int(state[g]['utilization.gpu']),
                              -int(state[g]['memory.free']),int(g)))
        assert gpu
        work=defaultdict(list)
        for i,k in enumerate(sorted(pending,key=lambda k:-cases[k]['plan']['input']['calls'])):
            work[gpu[i%len(gpu)]].append(k)
        write(OUT/'admission.json',dict(snapshot=state,work=work,plan=sha(p)))
        def run(assigned):
            g,items=assigned
            for k in items:
                root=OUT/k
                root.mkdir(exist_ok=True,parents=True)
                with (root/'worker.log').open('a') as f:
                    subprocess.run([sys.executable,'-u','-m','scripts.a800_face_kitti_context_validity','worker',k],
                                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True,
                                   stdout=f,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(len(work)) as pool:
            list(pool.map(run,work.items()))
    records={}
    for k in cases:
        f=OUT/k/'sealed.json'
        r=read(f)
        assert not r['GT_open_attempts'] and r['plan']==sha(p)
        assert r['new_teacher_calls']==0 and r['source']==cases[k]['pin']
        for arm,t in r['tasks'].items():
            folder=Path(t['folder'])
            q=folder/'packed.json'
            assert sha(q if q.exists() else folder/'predictions_seal.json')==r['outputs'][arm]
            compact.check_mask(folder)
        records[str(f)]=sha(f)
    assert not guard and len(records)==8
    write(OUT/'before_GT.json',dict(records=records,plan=sha(p),wall=perf_counter()-start,
                                    GT_open_attempts=0,new_teacher_calls=0))


def row_deltas(z):
    from scripts.a800_face_proxy_risk import truth

    d,v=(z['tasks']['BALANCED'][k] for k in ('pair','video'))
    md=gaze.subset_metadata('KITTI-V2',v)
    gt=truth(md,'KITTI-V2',v)
    initial=ref_mask(z['tasks']['BAL_GEO'],md)
    out={}
    for k in ('BAL_GAP','BAL_CONTEXT','BAL_RECURRENT','CONTEXT_AT_GEO'):
        mask=ref_mask(z['tasks'][k],md)
        add,drop=~initial&mask,initial&~mask
        out[k]=dict(recovered=int((add & gt).sum()),lost=int((drop & gt).sum()),
                    add_wrong=int((add&~gt).sum()),drop_wrong=int((drop&~gt).sum()))
    return d,v,out


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_causal_fair_kitti_slices import CATEGORY

    f=OUT/'before_GT.json'
    master=read(f)
    assert not master['GT_open_attempts'] and master['plan']==sha(OUT/'plan.json')
    items={}
    for path,pin in master['records'].items():
        p=Path(path)
        assert sha(p)==pin
        z=read(p)
        assert not z['GT_open_attempts']
        items[tuple(p.parts[-3:-1])]=z
    assert len(items)==8
    t0=perf_counter()
    aggregate,detail,receipts,references = {},{},{},{}
    category=read(CATEGORY)['mapping']
    with TemporaryDirectory(prefix='face-context-eval-',dir='/dev/shm') as temporary:
        all_tasks={}
        pending={}
        for (d,v),u in items.items():
            for k,t in u['tasks'].items():
                root=Path(t['folder'])
                p=root/'packed.json'
                assert sha(p if p.exists() else root/'predictions_seal.json')==u['outputs'][k]
                if p.exists() and str(root) not in pending:
                    pending[str(root)] = compact.rehydrate(t,Path(temporary))
                all_tasks[d,v,k]=pending.get(str(root),t)
        fresh=[]
        for root,x in pending.items():
            if not balance.restore_official(dict(folder=root),x):
                fresh.append(x)
        stats=evaluate_many(fresh,max_workers=12,use_cache=False) if fresh else {}
        for root,task in pending.items():
            file=Path(root)/'official_metrics.json'
            if not file.exists():
                compact.compact_official(task,dict(folder=root))
            pins=receipts if file.is_relative_to(OUT) else references
            pins[str(file)]=sha(file)
        arms=list(next(iter(items.values()))['tasks'])
        for d in DIRECTIONS:
            videos=sorted(v for a,v in items if a==d)
            queries={v:group_queries(gaze.subset_metadata('KITTI-V2',v)) for v in videos}
            for v,ids in queries.items():
                for q,tags in ids.items():
                    tags.append(category[v+'+'+q])
            aggregate[d],detail[d]={},{}
            for a in arms:
                block=[all_tasks[d,v,a] for v in videos]
                val,_,recomputed=result(block)
                assert recomputed==0.
                aggregate[d][a]=val
                detail[d][a]=slices(block,queries)
    write(OUT/'official_receipts.json',dict(source=sha(f),receipts=receipts,references=references,recompute_error=0.))
    with ProcessPoolExecutor(4) as pool:
        moves={f'{d}/{v}':u for d,v,u in pool.map(row_deltas,items.values())}
    gates={}
    for d,m in aggregate.items():
        def h(s): return m[s]['HOTA']
        gates[d]=dict(GEOMETRY=h('BAL_CONTEXT')>h('BAL_GEO'),retained=h('BAL_CONTEXT')>h('RET_CONTEXT'),
                      formal=h('BAL_CONTEXT')>h('FORMAL'),own_count=h('BAL_CONTEXT')>h('GEO_AT_CONTEXT'),
                      geo_count=h('CONTEXT_AT_GEO')>h('BAL_GEO'))
    report=dict(gates=gates,metrics=aggregate,slices=detail,category_mapping=sha(CATEGORY),
                causal_row_changes=moves,official=stats,
                provenance={f'{d}/{v}':{k:value for k,value in z.items() if k not in ('tasks',)}
                            for (d,v),z in items.items()},
                generation_seconds=master['wall'],eval_seconds=perf_counter()-t0,before_GT=sha(f),
                official_sha=sha(OUT/'official_receipts.json'),new_calls=0,GT_open_attempts=0)
    write(PUBLIC/(NAME+'.json'),report)
    narrate(report)
    print('RESULT',gates,{d:{k:x['HOTA'] for k,x in z.items()} for d,z in aggregate.items()},flush=True)


def narrate(z):
    values=('HOTA','DetA','AssA','IDF1','DetRe','rows')
    rows=[[d,m,*[x[k] for k in values]] for d,r in z['metrics'].items() for m,x in r.items()]
    moved=defaultdict(Counter)
    for key,p in z['causal_row_changes'].items():
        for method,r in p.items():
            moved[key[:2],method].update(r)
    effects=[[d,a,*[x[k] for k in ('recovered','lost','add_wrong','drop_wrong')]]
             for (d,a),x in sorted(moved.items())]
    coverage=[]
    for d in DIRECTIONS:
        for a in ('BAL','RET'):
            stats=Counter()
            for f,z0 in z['provenance'].items():
                if f.startswith(d):
                    stats.update(z0['provenance'][a]['coverage'])
            coverage.append([d,a,*(stats[k] for k in ('gap_released','side_released','motion_released','recursive_released'))])
    result=all(all(v.values()) for v in z['gates'].values())
    doc=['# KITTI 的因果答复有效期与共同几何读出',
         f"预登记主要晋级门槛{'通过' if result else '未通过'}。C2、C5 各覆盖四段完整录像和 862 条表达。"
         '所有新读出使用各自已付费的单一账本，共同几何计算一致。',
         table(['方向','方案',*values],rows),
         table(['方向','方案','新真匹配','丢失真匹配','新增误选','删除误选'],effects),
         table(['方向','账本','断帧释放','半区变化释放','强运动释放','递归启用释放'],coverage),
         f"冻结视觉答复回放及封存墙钟 {z['generation_seconds']:.2f} 秒，独立官评和诊断 {z['eval_seconds']:.2f} 秒。"
         '无新教师推理，生成 GT 打开为 0，按官方充分统计量复算误差为 0.0。'
         '证据失效不会从共享核中删除旧证据，本轮仅修改局部覆盖与相同几何读出的保护。',
         '[预登记](face_kitti_context_validity_20261203_PROTOCOL.md) · [逐视频机器结果](face_kitti_context_validity_20261203.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('contract','prepare','launch','worker','evaluate'))
    p.add_argument('name',nargs='?')
    args=p.parse_args()
    if args.step=='worker':
        worker(args.name)
    else:
        globals()[args.step]()
