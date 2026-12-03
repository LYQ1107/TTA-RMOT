"""Factor KITTI acquisition and inference at the same causal clock and visual cost."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.special import expit

from scripts import a800_face_kitti_identical_tape as tape
from scripts.a800_face_kitti_query_refresh import protected_projection

NAME='face_kitti_exact_uniform_20261203'
OUT=tape.OUT.with_name(NAME)
fair, kd, context=tape.fair,tape.kd,tape.context
joint, compact=context.joint,fair.compact
gaze, read, write, sha=fair.gaze,fair.read,fair.write,fair.sha
ARMS=('FACE','SOFT_KD','POOLED')
ROUTE=joint.classify_semantic_cortical_route


def uniform_addresses(obs,clock,routes,views):
    """Balance query then query-track coverage inside the required view class."""
    groups=defaultdict(list)
    for j,key in enumerate(zip(routes,views,strict=True)):
        groups[key].append(j)
    counts=np.zeros(len(routes),dtype=int)
    pairs=Counter()
    rng=np.random.RandomState(0)
    for frame,cols in gaze.by_frame(obs).items():
        tracks=[int(t) for t in obs[cols,1]]
        used=set()
        for route,original,_ in clock.get(frame,()):
            key=(route,views[original])
            available=[q for q in groups[key] if any((q,t) not in used for t in tracks)]
            m=min(counts[q] for q in available)
            q=int(rng.choice([q for q in available if counts[q]==m]))
            possible=[tr for tr in tracks if (q,tr) not in used]
            h=min(pairs[q,tr] for tr in possible)
            tr=int(rng.choice([tr for tr in possible if pairs[q,tr]==h]))
            used.add((q,tr))
            counts[q]+=1
            pairs[q,tr]+=1
            yield int(frame),q,tr


def contract():
    obs=np.array([[0,12],[0,21],[1,12],[1,33],[2,12],[2,33]])
    clock={0:[('x',0,12),('x',1,21),('x',1,12)],1:[('x',0,33)],2:[('x',0,12),('y',2,33)]}
    routes=['x','x','y']
    views=['CROP','FRAME_BOX','FRAME_BOX']
    plan=list(uniform_addresses(obs,clock,routes,views))
    assert list(uniform_addresses(obs[:4],clock,routes,views))==plan[:4]
    assert len(set(plan))==len(plan)==6
    assert [b[1] for b in plan]==[0,1,1,0,0,2]
    assert plan[3][2] != plan[0][2]
    print('PASS deterministic uniform coverage, current support, prefix, and view quotas',flush=True)


class UniformClock(context.retire.RetainedClock):
    def __init__(self,*args,uniform,**kwargs):
        super().__init__(*args,**kwargs)
        self.uniform=uniform

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        slots=self.uniform.get(frame, ())
        if not slots:
            return np.empty(0,int),np.empty(0,int)
        assert len(slots)<=batch<=4
        original_q, original_k=joint.primary.BudgetGaze.choose(
            self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        base,_=joint.pre_visual(self,margin,prediction)
        raw=expit(np.where(base,-margin,margin).astype(float))
        risk=self.estimate.predictions(base,raw)
        qnew=[q for q,_ in slots]
        knew=[self.edge_ids[tr] for _,tr in slots]
        self.chosen=[(q,j,True,bool(base[q,j]),float(raw[q,j]),float(risk[q,j])) for q,j in zip(qnew,knew,strict=True)]
        self.address_trace.extend([[int(frame),q,int(tr)] for q,tr in slots])
        return self.finish_selection(frame,tracks,original_q,original_k,qnew,knew)


def context_inputs(key):
    master=context.OUT/'before_GT.json'
    seal=context.OUT/key/'sealed.json'
    prior=read(master)
    assert not prior['GT_open_attempts'] and prior['records'][str(seal)]==sha(seal)
    u=read(seal)
    recipe=read(context.OUT/'plan.json')['cases'][key]['plan']
    assert recipe['retained_sha']==sha(Path(recipe['retained'])/'sealed.json')
    return u,recipe,sha(seal)


def prepare():
    guard=gaze.generation_guard()
    contract()
    units={}
    exact=tape.OUT/'before_GT.json'
    original=read(exact)
    assert not original['GT_open_attempts']
    for path,h in sorted(original['receipts'].items()):
        p=Path(path)
        assert sha(p)==h
        u=read(p)
        key=u['key']
        old,recipe,oldpin=context_inputs(key)
        _,_,_,_,obs,setup=joint.input_for(recipe['input'])
        plan=list(uniform_addresses(obs,setup['clock'],setup['routes'],setup['views']))
        mid=(int(obs[0,0])+int(obs[-1,0]))//2
        assert plan[:sum(f<=mid for f,_,_ in plan)]==list(uniform_addresses(obs[obs[:,0]<=mid],
                     setup['clock'],setup['routes'],setup['views']))
        b=Path(recipe['retained'])/'actions.json'
        assert sha(b)==u['teacher_tape']
        active=read(b)
        fixed=lambda x:(x['frame_id'],ROUTE(x['query_text'],x['view'])[0],x['view'])
        assert Counter(map(fixed,active))==Counter((f,setup['routes'][q],str(setup['views'][q])) for f,q,_ in plan)
        assert len(plan)==len(active)==u['costs'][0]
        q=OUT/'plans'/f'{key.replace("/","_")}.json'
        write(q,dict(addresses=plan,GT_open_attempts=0))
        units[key]=dict(case=recipe['input'],active_pin=oldpin,tape_ref=path,tape_pin=h,
                        match=[old['calls'],old['tokens']],plan=str(q),plan_sha=sha(q))
    assert len(units)==8 and not guard
    write(OUT/'registration.json',dict(units=units,GT_open_attempts=0,
            prereg=sha(fair.PUBLIC/(NAME+'_PROTOCOL.md')),exact_tape=sha(exact)))


def fresh(job,path,md,obs,setup,reg,case):
    guard=gaze.generation_guard()
    seal=path/'observation.json'
    keys={'actions.json':'actions','batches.json':'batches','face_order.npy':'order'}
    if seal.exists():
        z=read(seal)
        assert not z['GT_open_attempts'] and z['plan']==job['plan_sha']
        assert all(sha(path/f)==z[k] for f,k in keys.items())
        return z
    plan=read(Path(job['plan']))['addresses']
    chosen=defaultdict(list)
    for f,q,tr in plan:
        chosen[f].append((q,tr))
    setup={**setup,'uniform':chosen}
    teacher=gaze.MeteredTeacher(path/'teacher.sqlite')
    teacher.start()
    start=perf_counter()
    mask,order,book,stats,audit=joint.replay(job['case'],path,setup,teacher=teacher,
                                           arm='UNIFORM',ranker=UniformClock)
    wall=perf_counter()-start
    w=teacher.client.close()
    assert w['teacher_weight_sha256']==kd.EXPECTED_WEIGHT_SHA and w['backend_unmodified'] and not w['cache_hits']
    assert [teacher.usage['calls'],teacher.usage['tokens']]==job['match']
    assert stats['actual_calls']==len(book)==len(plan) and not any(x['cache_hit'] for x in book)
    qids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    asked=[[x['frame_id'],qids[x['query_id']],x['track_id']] for x in book]
    assert asked==plan==audit['address_trace']
    assert all(max(x['causal_frames'])<=x['frame_id'] for x in book)
    ref=read(Path(reg['retained'])/'actions.json')
    assert [len(b['keys']) for b in teacher.batches] == [len(b['keys']) for b in read(Path(reg['retained'])/'batches.json')]
    clock=lambda a:(a['frame_id'],ROUTE(a['query_text'],a['view'])[0],a['view'])
    assert list(map(clock,ref))==list(map(clock,book))
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    early=obs[:,0]<=mid
    partial,order_short,generated,_,a_short=joint.replay(job['case'],path,setup,journal=book,cutoff=mid,
                                           arm='UNIFORM',ranker=UniformClock)
    assert not generated and a_short['address_trace']==[a for a in plan if a[0]<=mid]
    np.testing.assert_array_equal(mask[:,early],partial)
    np.testing.assert_array_equal(order[:,early],order_short[:,early])
    order=context.operational_order(order,mask,obs)
    np.save(path/'face_order.npy',order)
    write(path/'actions.json',book)
    write(path/'batches.json',teacher.batches)
    card={'unit':{'case':{'pair':case['pair'],'evaluated_video':case['evaluated_video']}},'baseline_sha':job['active_pin']}
    task=compact.save_mask(path/'FACE_ORIGINAL',md,mask.ravel(),card,'FACE_ORIGINAL',None)
    assert not guard
    record=dict(plan=job['plan_sha'],teacher=w,cost=dict(teacher.usage),stream_seconds=wall,
                same_addresses=len(set(map(tuple,asked))&{(a['frame_id'],qids[a['query_id']],a['track_id']) for a in ref}),
                candidate_query_pairs=len({(a[1],a[2]) for a in asked}),queries=len({a[1] for a in asked}),
                task=task,task_pin=sha(Path(task['folder'])/'packed.json'),stats=stats,GT_open_attempts=0)
    record.update({k:sha(path/f) for f,k in keys.items()})
    write(seal,record)
    return record


def worker(key):
    import torch
    guard=gaze.generation_guard()
    joint.primary.configure_worker()
    start=perf_counter()
    job=read(OUT/'registration.json')['units'][key]
    old,reg,h=context_inputs(key)
    assert h==job['active_pin'] and sha(Path(job['tape_ref']))==job['tape_pin']
    assert sha(Path(job['plan']))==job['plan_sha']
    d,v=key.split('/')
    path=OUT/key
    path.mkdir(parents=True,exist_ok=True)
    _,_,_,md,obs,setup=joint.input_for(job['case'])
    case=job['case']['unit']['case']
    z=fresh(job,path,md,obs,setup,reg,case)
    book=read(path/'actions.json')
    torch.cuda.empty_cache()
    qfile=Path(case['temporal_queries'])
    assert sha(qfile)==case['temporal_queries_sha256']
    texts=read(qfile)['queries']
    ids={u['expression_id']:i for i,u in enumerate(md['episodes'])}
    assert list(ids)==[t['query_id'] for t in texts]
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    early=obs[:,0]<=mid
    t0=perf_counter()
    full=tape.fit(case,obs,texts,book)
    seconds=perf_counter()-t0
    short=tape.fit(case,obs,texts,book,cutoff=mid)
    assert full[2]['appearance_sha']==short[2]['appearance_sha']
    for a,b in zip(full[:2],short[:2],strict=True):
        np.testing.assert_array_equal(a[:,early],b[:,early])
    orig=read(Path(job['tape_ref']))
    active={a:orig['tasks'][b] for a,b in zip(ARMS,('MAIN','SOFT_KD','POOLED'),strict=True)}
    source={a:fair.source_mask(active[a],orig['seals'][b],md)
            for a,b in zip(ARMS,('MAIN','SOFT_KD','POOLED'),strict=True)}
    retained=Path(reg['retained'])
    active_book=read(retained/'actions.json')
    assert sha(retained/'actions.json')==orig['teacher_tape']
    active_lock=fair.fair.paid_mask(active_book,obs,ids)
    uniform_lock=fair.fair.paid_mask(book,obs,ids)
    side,kinds,moving,pin=context.spatial.witnesses(v,md['videos'][v],obs)
    assert pin==old['motion']
    words=[t['query_text'] for t in texts]
    prior=np.load(retained/'order.npy',mmap_mode='r')
    assert sha(retained/'order.npy')==orig['input_order']
    active_order=context.operational_order(prior,source['FACE'],obs)
    simple=context.spatial.half.scope(words)
    compound=context.spatial.clauses(words)
    uniform_face=fair.source_mask(z['task'],z['task_pin'],md)
    raw={'FACE':uniform_face, 'SOFT_KD':full[0]>0, 'POOLED':full[1]>0}
    pre_order=dict(zip(ARMS,(np.load(path/'face_order.npy',mmap_mode='r'),*full[:2]),strict=True))
    refined={}
    for arm,x in raw.items():
        typed=x if arm=='FACE' else context.type_decode(x,uniform_lock,kinds,[context.intent(s) for s in words])['TYPE_GENERIC']
        refined[arm]=context.common(typed,uniform_lock,side,kinds,moving,simple,compound)
        np.testing.assert_array_equal(refined[arm][uniform_lock],x[uniform_lock])
    rankings={k:context.operational_order(pre_order[k],x,obs) for k,x in refined.items()}
    tasks={'ACTIVE_'+a:t for a,t in active.items()}
    card={'unit':{'case':{'pair':d,'evaluated_video':v}},'baseline_sha':h}
    outputs={**{'UNIFORM_'+a:x for a,x in refined.items()},
             **{'RAW_'+a:x for a,x in raw.items() if a!='FACE'}}
    changes={}
    protective=active_lock|uniform_lock
    for op in ('SOFT_KD','POOLED'):
        for v0,src_count,target_order,y,lock in (
                ('A_AT_'+op, refined[op],active_order,'UNIFORM_'+op,protective),
                (op+'_AT_A',source['FACE'],rankings[op],'ACTIVE_FACE',protective),
                ('U_AT_'+op,refined[op],rankings['FACE'],'UNIFORM_'+op,uniform_lock),
                (op+'_AT_U',refined['FACE'],rankings[op],'UNIFORM_FACE',uniform_lock)):
            modes=('LOCK','FREE') if v0.startswith('A_AT_') or v0.endswith('_AT_A') else ('LOCK',)
            # Compare whole rosters at the provider's fixed number for every expression and frame.
            for mode in modes:
                x=protected_projection(target_order,src_count,lock,obs) if mode=='LOCK' else fair.fair.project_framewise(target_order,src_count,obs)
                if mode=='LOCK':
                    np.testing.assert_array_equal(x[lock],src_count[lock])
                for cols in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(x[:,cols].sum(1),src_count[:,cols].sum(1))
                outputs[v0+'_'+mode]=x
                changes[v0+'_'+mode]=dict(donor=y,locked=int(((x!=src_count)&lock).sum()),
                                         open=int(((x!=src_count)&~lock).sum()))
    for label,x in outputs.items():
        tasks[label]=compact.save_mask(path/label,md,x.ravel(),card,label,active['FACE'])
    masks=path/'paid_partitions.npz'
    np.savez_compressed(masks,a=np.packbits(active_lock),u=np.packbits(uniform_lock))
    pins={}
    for key0,t in tasks.items():
        f=Path(t['folder'])
        m=f/'packed.json'
        pins[key0]=sha(m if m.exists() else f/'predictions_seal.json')
        compact.check_mask(f)
    assert not guard and full[2]['steps']==4800
    write(path/'sealed.json',dict(key=key,tasks=tasks,pins=pins,changes=changes,partitions=sha(masks),
                    observation=sha(path/'observation.json'),reg=sha(OUT/'registration.json'),
                    features=9352,steps=full[2]['steps'],kd_seconds=seconds,used_seconds=perf_counter()-start,
                    paths=z['cost'],shared_paid=z['same_addresses'],q_uniform=z['queries'],q_track_pairs=z['candidate_query_pairs'],
                    teacher_seconds=z['stream_seconds'],peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    GT_open_attempts=0, **full[3]))
    print('SEALED',key,z['cost']['calls'],z['cost']['tokens'],full[3],flush=True)


def launch():
    guard=gaze.generation_guard()
    start=perf_counter()
    reg=OUT/'registration.json'
    z=read(reg)
    assert not z['GT_open_attempts']
    pending=[k for k in sorted(z['units'],key=lambda k:-z['units'][k]['match'][0]) if not (OUT/k/'sealed.json').exists()]
    if pending:
        snapshot=joint.cold.snapshot()
        cards=sorted((g for g,x in snapshot.items() if 'A800' in x['name'] and int(x['memory.free'])>=24*1024),
                      key=lambda g:(len(snapshot[g]['jobs']),int(snapshot[g]['utilization.gpu']),int(g)))
        assert cards
        queues=defaultdict(list)
        for i,key in enumerate(pending):
            queues[cards[i % len(cards)]].append(key)
        write(OUT/'device_admission.json',dict(snapshot=snapshot,queues=queues))
        def run(pair):
            device,units=pair
            for key in units:
                assert int(joint.cold.snapshot()[device]['memory.free'])>=24*1024
                where=OUT/key
                where.mkdir(exist_ok=True,parents=True)
                with (where/'worker.log').open('a') as log:
                    args=[sys.executable,'-u','-m','scripts.a800_face_kitti_exact_uniform','worker',key]
                    subprocess.run(args,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,
                                   stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(queues)) as pool:
            list(pool.map(run,queues.items()))
    receipts={}
    for key,job in z['units'].items():
        p=OUT/key/'sealed.json'
        s=read(p)
        assert not s['GT_open_attempts'] and s['reg']==sha(reg)
        assert [s['paths']['calls'],s['paths']['tokens']]==job['match']
        receipts[str(p)]=sha(p)
    assert not guard and len(receipts)==8
    write(OUT/'before_GT.json',dict(receipts=receipts,wall=perf_counter()-start,registration=sha(reg),GT_open_attempts=0))


def partition_errors(u):
    from scripts.a800_face_proxy_risk import truth

    d,v=u['key'].split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    y=truth(md,'KITTI-V2',v)
    f=OUT/u['key']/'paid_partitions.npz'
    assert sha(f)==u['partitions']
    with np.load(f) as z:
        a,b=(np.unpackbits(z[k],count=y.size).reshape(y.shape).astype(bool) for k in ('a','u'))
    masks={}
    def data(label):
        if label not in masks:
            masks[label]=fair.source_mask(u['tasks'][label],u['pins'][label],md)
        return masks[label]
    result={}
    for name,z in u['changes'].items():
        pred=data(name)
        donor=data(z['donor'])
        lock=a|b if name.startswith('A_AT_') or '_AT_A_' in name else b
        result[name]=[[int(((pred & ~donor)&y&region).sum()),int(((donor & ~pred)&y&region).sum()),
                       int(((pred & ~donor)&~y&region).sum()),int(((donor & ~pred)&~y&region).sum())] for region in (lock,~lock)]
    return result


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from concurrent.futures import ProcessPoolExecutor

    start=perf_counter()
    p=OUT/'before_GT.json'
    z=read(p)
    assert not z['GT_open_attempts'] and z['registration']==sha(OUT/'registration.json')
    assert len(z['receipts'])==8 and all(sha(Path(f))==h for f,h in z['receipts'].items())
    units={s['key']:s for s in map(lambda f:read(Path(f)),z['receipts'])}
    with TemporaryDirectory(prefix='tta-exact-uniform-',dir='/dev/shm') as work:
        all_tasks,pending,stamps={},{},{}
        for key,u in units.items():
            for label,task in u['tasks'].items():
                f=Path(task['folder'])
                mark=f/'packed.json'
                assert sha(mark)==u['pins'][label]
                entry=compact.rehydrate(task,Path(work))
                all_tasks[key,label]=entry
                if context.balance.restore_official(task,entry):
                    if f.is_relative_to(OUT):
                        stamps[str(f/'official_metrics.json')]=sha(f/'official_metrics.json')
                else:
                    assert f.is_relative_to(OUT)
                    pending[f]=entry
        official=evaluate_many(list(pending.values()),max_workers=20,use_cache=False) if pending else {}
        for f,t in pending.items():
            compact.compact_official(t,dict(folder=str(f)))
            p0=f/'official_metrics.json'
            stamps[str(p0)]=sha(p0)
        measures={}
        names=list(next(iter(units.values()))['tasks'])
        cats=read(fair.CATEGORY)['mapping']
        for d in fair.DIRECTIONS:
            keys=sorted(k for k in units if k.startswith(d+'/'))
            topics={k.split('/')[1]:context.group_queries(gaze.subset_metadata('KITTI-V2',k.split('/')[1])) for k in keys}
            for v,queries in topics.items():
                for q,tags in queries.items():
                    tags.append(cats[v+'+'+q])
            measures[d]={}
            for name in names:
                group=[all_tasks[k,name] for k in keys]
                score,_,error=fair.result(group)
                assert len(group)==4 and error==0.
                score['slices']=context.slices(group,topics)
                measures[d][name]=score
    with ProcessPoolExecutor(8) as pool:
        attribution=dict(zip(units,pool.map(partition_errors,units.values()),strict=True))
    write(OUT/'official_receipts.json',dict(predictions=sha(p),files=stamps,exact_recompute_error=0.))
    record=dict(source=sha(p),metrics=measures,edits=attribution,official=official,
                recorded_seconds=perf_counter()-start,generated_wall=z['wall'],
                units={k:{n:v for n,v in u.items() if n not in ('pins','tasks','changes')} for k,u in units.items()})
    report(record)


def report(r):
    native,compare=[],[]
    for d,m in r['metrics'].items():
        def h(k): return m[k]['HOTA']
        for a in ARMS:
            native.append([d,a,h('ACTIVE_'+a),h('UNIFORM_'+a),h('ACTIVE_'+a)-h('UNIFORM_'+a)])
        for a in ('SOFT_KD','POOLED'):
            for mode in ('LOCK','FREE'):
                compare.append([d,a,mode,h('A_AT_'+a+'_'+mode)-h('UNIFORM_'+a),h('ACTIVE_FACE')-h(a+'_AT_A_'+mode)])
            compare.append([d,a,'UNIFORM_LOCK',h('U_AT_'+a+'_LOCK')-h('UNIFORM_'+a),
                            h('UNIFORM_FACE')-h(a+'_AT_U_LOCK')])
    gate=all(all(m['ACTIVE_FACE']['HOTA']>m['UNIFORM_'+a]['HOTA'] for a in ARMS[1:]) for m in r['metrics'].values())
    gate &= all(min(row[3:])>0 for row in compare if row[2]!='UNIFORM_LOCK')
    r.update(native=native,countmatched=compare,gate=gate)
    write(fair.PUBLIC/(NAME+'.json'),r)
    ab=[]
    for d,m in r['metrics'].items():
        for s in ARMS[1:]:
            a=m['ACTIVE_FACE']['HOTA']-m['ACTIVE_'+s]['HOTA']
            b=m['UNIFORM_FACE']['HOTA']-m['UNIFORM_'+s]['HOTA']
            ab.append([d,s,a,b,a-b])
    doc=['# 锁定问答时刻和视觉预算后的 KITTI 均匀对照',
         f'晋级门槛 {gate}。两方向各四个完整视频与 862 条表达。每个单位逐帧、逐视路等额买到全新冻结答复，'
         '生成 GT 打开为 0。全体预测先封存再官评复算，HOTA 误差 0.0。',
         fair.table(['方向','推断','主动 HOTA','均匀 HOTA','主动减均匀'],native),
         fair.table(['方向','标尺','人数对照','固定对照人数的主差','固定主人数的主差'],compare),
         fair.table(['方向','对照','同主动答复闭式优势','同均匀答复闭式优势','交互'],ab),
         '锁定已付费并集的比较保持人数提供方在保护格的决定。FREE 允许在这些格换人。UNIFORM_LOCK 在相同均匀流的两个推断方案间交换。',
         f"回放与封存 {r['generated_wall']:.2f} 秒，GT 隔离官评与归因 {r['recorded_seconds']:.2f} 秒。"
         '冻结视觉输入为实时重算，学生从既有封存特征开始，CPU 特征准备和原图全程另独立测量。',
         f'[事前登记]({NAME}_PROTOCOL.md) · [全精度与付费分层]({NAME}.json)']
    (fair.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('FINAL',gate,native,compare,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','worker','launch','evaluate'))
    parser.add_argument('key',nargs='?')
    a=parser.parse_args()
    if a.phase=='worker':
        worker(a.key)
    else:
        globals()[a.phase]()
