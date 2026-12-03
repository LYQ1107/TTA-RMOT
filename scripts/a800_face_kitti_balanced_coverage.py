"""Replay the exact KITTI clock with query-balanced, audited candidate discovery."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import gzip
import json
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import expit

from scripts import a800_face_causal_cold as cold
from scripts import a800_face_kitti_joint_clock as joint
from scripts import a800_face_kitti_retained_clock as retain
from scripts import a800_face_visual_credit_validation as compact
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_count_witness import pre_visual
from scripts.a800_face_entry_budget import bank
from scripts.a800_face_kitti_foreground_flow import slices, sources
from scripts.a800_face_kitti_boundary_comparison import group_queries
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_spatial_factor import parse
from scripts.a800_face_stream25_counts import project_framewise
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route

NAME = 'face_kitti_balanced_coverage_20261203'
OUT = joint.OUT.with_name(NAME)
gaze, read, sha, write = joint.gaze, joint.read, joint.sha, joint.write
DIRECTIONS = ('C2','C5')
ARMS = ('BALANCED', 'BALANCED_AT_P', 'P_AT_BALANCED', 'BALANCED_AT_FORMAL', 'FORMAL_AT_BALANCED')


def frontier(allowed, seen, quota, role_seen, members):
    permitted = allowed & ~seen
    pool = permitted if permitted.any() else allowed
    if not pool.any():
        return pool
    query = pool.any(1)
    pool = pool & (quota <= quota[query].min())[:, None]
    role = role_seen[np.arange(len(role_seen))[:,None], members.astype(int)]
    few = np.min(np.where(pool, role, np.iinfo(np.int32).max), axis=1, keepdims=True)
    return pool & (role == few)


class Balanced(joint.JointClock):
    def __init__(self, *args, query_sides, sides, **kwargs):
        super().__init__(*args, **kwargs)
        self.query_sides = query_sides
        self.sides = sides
        self.role_seen = np.zeros((self.nq,2), dtype=int)
        self.address_trace = []

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix,
               batch, available, descriptors):
        wanted = self.clock.get(frame, ())
        if not wanted:
            return np.empty(0,int), np.empty(0,int)
        assert len(wanted) <= batch <= 4
        old_q,old_k = joint.primary.BudgetGaze.choose(
            self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors)
        base,_ = pre_visual(self,margin,prediction)
        p = expit(margin.astype(float))
        raw = np.where(base,1-p,p)
        risk = self.estimate.predictions(base,raw)
        age = np.array([self.by_age[int(t)] for t in tracks])
        value = risk * np.sqrt(np.minimum(age,20))[None,:]
        side = (self.query_sides[:,None] == 0) | (self.sides[frame] == self.query_sides[:,None])
        class_match = (self.category[:,None] == 0) | (self.types[frame] == self.category[:,None])
        seen = np.zeros_like(base)
        for (q,tr), prior in self.calls.items():
            if tr in self.edge_ids and frame-prior[-1][0] < self.by_age[tr]:
                seen[q,self.edge_ids[tr]] = True
        distinct = np.ones_like(base)
        unused_old = {(q,self.edge_ids[tr]) for route,q,tr in wanted}
        qnew,knew = [],[]
        self.chosen = []
        for slot,(route,oq,otr) in enumerate(wanted):
            oj = self.edge_ids[otr]
            unused_old.remove((oq,oj))
            reserved = distinct.copy()
            for qr,jr in unused_old:
                reserved[qr,jr] = False
            legal = reserved & ((self.teacher_routes == route) & (self.views == self.views[oq]))[:,None]
            gated = legal & class_match & side
            no_compatibility = not gated.any()
            if no_compatibility:
                # Leave the original address in place when the preferred pool is empty.
                is_fallback = np.zeros_like(gated)
                is_fallback[oq,oj] = True
                gated = legal & is_fallback
            pool = frontier(gated,seen,self.quota,self.role_seen,base)
            choices = np.flatnonzero(pool)
            assert len(choices)
            auditing = (self.count+slot)%4==0
            if auditing:
                seed = int(sha256(f'{self.video}/{frame}/{slot}/0'.encode()).hexdigest()[:8],16)
                index = int(choices[np.random.RandomState(seed).randint(len(choices))])
            else:
                index = int(choices[np.argmax(value.ravel()[choices])])
            q,j = divmod(index,len(tracks))
            member,first = bool(base[q,j]),not seen[q,j]
            self.quota[q] += 1
            self.role_seen[q,int(member)] += 1
            tr = int(tracks[j])
            self.chosen.append((q,j,auditing,member,float(raw[q,j]),float(risk[q,j])))
            self.address_trace.append(dict(frame=int(frame),query=int(q),track=tr,old_q=int(oq),old_track=int(otr),
                                           audit=auditing,pool=len(choices),probability=1/len(choices) if auditing else None,
                                           previous_member=member,first_in_segment=first,
                                           frozen_risk=float(raw[q,j]),recursive_risk=float(risk[q,j])))
            self.allocation_audit.update(query_changed=q!=oq,track_changed=tr!=otr,first_in_segment=int(first),
                                         unselected_first=int(first and not member),fallback=int(no_compatibility))
            qnew.append(q)
            knew.append(j)
            distinct[q,j] = False
        return self.finish_selection(frame,tracks,old_q,old_k,qnew,knew)


def contract():
    joint.contract()
    ok = np.array([[1,1,0],[1,1,1],[0,0,0]],bool)
    seen = np.array([[0,1,0],[0,0,1],[0,0,0]],bool)
    members = np.array([[1,0,0],[1,0,1],[0,0,0]],bool)
    got = frontier(ok,seen,np.array([3,1,0]),np.array([[0,0],[2,1],[0,0]]),members)
    np.testing.assert_array_equal(got,[[0,0,0],[1,0,0],[0,0,0]])
    np.testing.assert_array_equal(frontier(ok,ok,np.array([1,2,0]),np.zeros((3,2),int),members),
                                  [[1,1,0],[0,0,0],[0,0,0]])
    print('PASS feasible-role balancing, segment novelty, same-clock fallback',flush=True)


def setup_sides(job, md, obs, setup):
    c = job['unit']['case']
    v = c['evaluated_video']
    query = Path(c['temporal_queries'])
    assert sha(query)==c['temporal_queries_sha256']
    qs = read(query)['queries']
    parsed = [parse(q['query_text']) if not re.search(r'\b(?:not|or|than)\b|\b(?:left|right) of\b',
                                                     q['query_text'].lower()) else None for q in qs]
    qside = np.array([(-1 if p[0]=='left' else 1) if p and p[1]=='location' else 0 for p in parsed])
    m = md['videos'][v]
    bbox = np.array([row.split(',')[2:6] for row in m['lines']],dtype=float)
    with Image.open(Path(m['image_root'])/f'{obs[0,0]:06d}.png') as image:
        mid = image.width/2
    at = np.where(bbox[:,0]+bbox[:,2]<=mid,-1,np.where(bbox[:,0]>=mid,1,0))
    return dict(setup, query_sides=qside, sides={f:at[ix] for f,ix in gaze.by_frame(obs).items()})


def plan():
    guard = gaze.generation_guard()
    contract()
    parent, origin = sources()
    older = joint.OUT/'priors.json'
    retained = retain.OUT/'before_GT.json'
    assert not read(older)['GT_open_attempts'] and not read(retained)['GT_open_attempts']
    out = {}
    for row in joint.plans():
        d,v = (row['unit']['case'][x] for x in ('pair','evaluated_video'))
        dst = retain.OUT/'units'/d/v/retain.ARM
        prior = joint.OUT/'prior'/d/v
        assert read(retained)['units'][str(dst)]==sha(dst/'sealed.json')
        assert read(older)['units'][str(prior)]==sha(prior/'sealed.json')
        _,_,_,meta,obs,setup=joint.input_for(row)
        scoped=setup_sides(row,meta,obs,setup)
        assert set(scoped['sides'])==set(setup['types'])
        assert all(scoped['sides'][t].shape==setup['types'][t].shape for t in setup['types'])
        out[f'{d}/{v}']=dict(input=row,prior=str(prior),prior_sha=sha(prior/'sealed.json'),retained=str(dst),
                             retained_sha=sha(dst/'sealed.json'),formal=list(parent[d,v]))
    assert len(out)==8 and not guard
    write(OUT/'plan.json',dict(cases=out,formal_master=sha(origin),retain_master=sha(retained),
                              prior_master=sha(older),protocol=sha(PUBLIC/(NAME+'_PROTOCOL.md')),GT_open_attempts=0))
    print('PLAN', {k:v['input']['calls'] for k,v in out.items()},flush=True)


def packed_write(file, payload):
    with file.open('wb') as f,gzip.GzipFile(fileobj=f,mode='wb',mtime=0,compresslevel=3) as z:
        z.write(json.dumps(payload,separators=(',',':')).encode())
    return sha(file)


def pair_scores(item, meta, obs, output, raw):
    prior = Path(item['prior'])
    rp = prior/'sealed.json'
    assert sha(rp)==item['prior_sha']
    r = read(rp)
    assert not r['GT_open_attempts'] and sha(prior/'order.npy')==r['order']
    p = dict(r['task'],method='P')
    base = gaze.mask_from_seal(Path(p['folder']),meta)
    order = np.load(prior/'order.npy',mmap_mode='r')
    np.testing.assert_array_equal(project_framewise(order,base,obs),base)
    formal = Path(item['formal'][0])
    assert sha(formal)==item['formal'][1]
    z = read(formal)
    assert not z['GT_open_attempts']
    _,_,_,_,_,check,main,_=bank(z['unit'])
    np.testing.assert_array_equal(check,obs)
    main_result = dict(z['unit']['task'],method='FORMAL')
    # The registered geometry/focal result preserves its published binary output.
    # Its tie order uses the same original rank projection as the formal fair study.
    main_order = operational_order(order,main,obs)
    new = operational_order(raw,output,obs)
    return {'P':p,'FORMAL':main_result}, dict(BALANCED=output, BALANCED_AT_P=project_framewise(new,base,obs),
                 P_AT_BALANCED=project_framewise(order,output,obs),
                 BALANCED_AT_FORMAL=project_framewise(new,main,obs),
                 FORMAL_AT_BALANCED=project_framewise(main_order,output,obs))


def worker(key):
    guard = gaze.generation_guard()
    joint.primary.configure_worker()
    path = OUT/'plan.json'
    manifest=read(path)
    assert not manifest['GT_open_attempts']
    claim=manifest['cases'][key]
    job=claim['input']
    old,book,original,meta,obs,setup=joint.input_for(job)
    assert sha(book)==job['book_sha'] and not old['GT_open_attempts']
    setup=setup_sides(job,meta,obs,setup)
    d,v=key.split('/')
    folder=OUT/d/v
    folder.mkdir(parents=True,exist_ok=True)
    completion=folder/'paid_seal.json'
    start=perf_counter()
    with TemporaryDirectory(prefix=f'face-cover-{d}-{v}-',dir='/dev/shm') as transient:
        tmp=Path(transient)
        expected=joint.independent_cost(old,book)
        if completion.exists():
            record=read(completion)
            assert record['plan']==sha(path) and not record['GT_open_attempts']
            assert all(sha(folder/k)==h for k,h in record['raw'].items())
            paid=packed_read(folder/'answers.json.gz')
            final,raw,used,stats,check=joint.replay(job,tmp,setup,journal=paid,arm='BALANCED',ranker=Balanced)
            assert not used and check['address_trace']==packed_read(folder/'trace.json.gz')
        else:
            teacher=gaze.MeteredTeacher(tmp/'teacher.sqlite')
            teacher.start()
            final,raw,paid,stats,check=joint.replay(job,tmp,setup,teacher=teacher,arm='BALANCED',ranker=Balanced)
            gpu_wall=perf_counter()-start
            proof=teacher.client.backend.seal_frozen()
            model=teacher.client.close()
            proof.update(model)
            assert len(paid)==teacher.usage['calls']==job['calls']==stats['actual_calls']
            assert not model['cache_hits'] and all(not x['cache_hit'] and max(x['causal_frames'])<=x['frame_id'] for x in paid)
            assert model['teacher_weight_sha256']==joint.EXPECTED_WEIGHT_SHA
            assert [x['frame_id'] for x in paid]==[x['frame_id'] for x in original]
            exact = lambda rows: Counter((int(a['frame_id']),a['view'],
                classify_semantic_cortical_route(a['query_text'],a['view'])[0]) for a in rows)
            assert exact(paid)==exact(original)
            assert teacher.usage['tokens']==expected['tokens'] and not guard
            receipts={
                'answers.json.gz':packed_write(folder/'answers.json.gz',paid),
                'batches.json.gz':packed_write(folder/'batches.json.gz',teacher.batches),
                'trace.json.gz':packed_write(folder/'trace.json.gz',check['address_trace'])
            }
            record=dict(plan=sha(path),raw=receipts,cost=teacher.usage,streaming=gpu_wall,
                        card=os.environ['CUDA_VISIBLE_DEVICES'],teacher=proof,GT_open_attempts=0)
            write(completion,record)
        cut=int((int(obs[-1,0])+int(obs[0,0]))//2)
        p,_,used,_,prefix=joint.replay(job,tmp,setup,journal=paid,cutoff=cut,arm='BALANCED',ranker=Balanced)
        assert not used and prefix['address_trace']==[a for a in check['address_trace'] if a['frame']<=cut]
        np.testing.assert_array_equal(final[:,obs[:,0]<=cut],p)
        refs,answers=pair_scores(claim,meta,obs,final,raw)
    card={'unit':{'case':{'pair':d,'evaluated_video':v}},'baseline_sha':claim['formal'][1]}
    tasks={k:compact.save_mask(folder/k,meta,mask.ravel(),card,k,refs['P']) for k,mask in answers.items()}
    kept=Path(claim['retained'])/'sealed.json'
    assert sha(kept)==claim['retained_sha']
    ret=read(kept)
    assert ret['cost']['calls']==record['cost']['calls'] and ret['cost']['tokens']==record['cost']['tokens']
    tasks.update(refs,RETAIN=ret['tasks'][0])
    check.pop('address_trace')
    seals={k:sha(Path(t['folder'])/('packed.json' if k in ARMS else 'predictions_seal.json')) for k,t in tasks.items()}
    assert not guard
    write(folder/'sealed.json',dict(tasks=tasks,prediction_seals=seals,plan=sha(path),inputs=record['raw'],
                                   audit=check,stats=stats,teacher=record['teacher'],cost=record['cost'],
                                   original_cost=expected,card=record['card'],seconds=perf_counter()-start,
                                   streaming=record['streaming'],GT_open_attempts=0))
    print('SEALED',key,len(paid),record['cost']['tokens'],round(record['streaming'],2),flush=True)


def launch():
    guard = gaze.generation_guard()
    path = OUT/'plan.json'
    plan = read(path)
    assert not plan['GT_open_attempts']
    jobs=sorted(plan['cases'],key=lambda k:-plan['cases'][k]['input']['calls'])
    pending=[x for x in jobs if not (OUT/x/'sealed.json').exists()]
    start=perf_counter()
    if pending:
        before=cold.snapshot()
        cards=[g for g,r in before.items() if 'A800' in r['name'] and int(r['memory.free'])>=24*1024]
        cards.sort(key=lambda g:(len(before[g]['jobs']),int(before[g]['utilization.gpu']),
                                -int(before[g]['memory.free']),int(g)))
        assert cards
        lanes=defaultdict(list)
        for i,key in enumerate(pending):
            lanes[cards[i%len(cards)]].append(key)
        write(OUT/'admission.json',dict(devices=before,lanes=lanes,plan=sha(path)))
        def run(assigned):
            gpu, keys=assigned
            for key in keys:
                out = OUT/key
                out.mkdir(exist_ok=True,parents=True)
                with (out/'worker.log').open('a') as f:
                    subprocess.run([sys.executable,'-u','-m','scripts.a800_face_kitti_balanced_coverage','worker',key],
                                   check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),
                                   stdout=f,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(len(lanes)) as p:
            list(p.map(run,lanes.items()))
    records={}
    for key in jobs:
        f=OUT/key/'sealed.json'
        u=read(f)
        assert u['plan']==sha(path) and not u['GT_open_attempts']
        assert all(sha(f.parent/k)==h for k,h in u['inputs'].items())
        for k,t in u['tasks'].items():
            p=Path(t['folder'])
            assert sha(p/('packed.json' if k in ARMS else 'predictions_seal.json'))==u['prediction_seals'][k]
            compact.check_mask(p)
        records[str(f)]=sha(f)
    assert not guard and len(records)==8
    write(OUT/'before_GT.json',dict(units=records,time=perf_counter()-start,GT_open_attempts=0,plan=sha(path)))


def packed_read(f):
    with gzip.open(f,'rt') as u:
        return json.load(u)


def inspect(file, pin, ctx):
    p=Path(file)
    assert sha(p)==pin
    z=read(p)
    assert not z['GT_open_attempts']
    d,v=p.parts[-3:-1]
    md=gaze.subset_metadata('KITTI-V2',v)
    assert z['inputs']['answers.json.gz']==sha(p.with_name('answers.json.gz'))
    book=packed_read(p.with_name('answers.json.gz'))
    prior,_,first,*_=joint.input_for(ctx['input'])
    old=Path(ctx['retained'])
    assert sha(old/'sealed.json')==ctx['retained_sha']
    ret=read(old/'sealed.json')
    assert ret['actions']==sha(old/'actions.json')
    scores=joint.address_diagnostic(v,z['tasks']['FORMAL'],
                                    {'P':first,'RETAIN':read(old/'actions.json'),'BALANCED':book})
    trace_path=p.with_name('trace.json.gz')
    assert sha(trace_path)==z['inputs']['trace.json.gz']
    trace=packed_read(trace_path)
    assert len(trace)==len(book)
    before=defaultdict(Counter)
    for r,a in zip(trace,book,strict=True):
        assert r['frame']==a['frame_id'] and r['track']==a['track_id']
        if r['audit']:
            assert r['probability']==1/r['pool']
            before['audit'].update(audits=1,pool=r['pool'])
    seen=len(set(a['query_id'] for a in book))
    return d,v,dict(scores),dict(queries=len(md['episodes']),seen=seen,trace=trace_path.name,
                               cost=z['cost'],streaming=z['streaming'],runtime=z['seconds'],
                               gpu=z['card'],prequential=z['audit'],**before['audit'])


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    f=OUT/'before_GT.json'
    master=read(f)
    p=OUT/'plan.json'
    assert master['plan']==sha(p) and not master['GT_open_attempts']
    plan=read(p)
    units=[]
    for marker,h in master['units'].items():
        rec=Path(marker)
        assert sha(rec)==h
        z=read(rec)
        assert not z['GT_open_attempts']
        units.append((rec.parts[-3],rec.parts[-2],z))
    assert len(units)==8
    metrics,sub,official={}, {}, {}
    start=perf_counter()
    with TemporaryDirectory(prefix='face-balance-eval-',dir='/dev/shm') as temp:
        tasks={(d,v,k):compact.rehydrate(t,Path(temp)) if k in ARMS else t
               for d,v,z in units for k,t in z['tasks'].items()}
        evaluation=evaluate_many([t for (d,v,k),t in tasks.items() if k in ARMS],max_workers=12,use_cache=False)
        for d in DIRECTIONS:
            clips=sorted(v for r,v,_ in units if r==d)
            groups={v:group_queries(gaze.subset_metadata('KITTI-V2',v)) for v in clips}
            metrics[d],sub[d]={},{}
            for arm in ('P','RETAIN','FORMAL',*ARMS):
                block = [tasks[d,v,arm] for v in clips]
                m,_,error=result(block)
                assert error==0.
                metrics[d][arm]=m
                sub[d][arm]=slices(block,groups)
        for d,v,z in units:
            for k in ARMS:
                address,digest=compact.compact_official(tasks[d,v,k],z['tasks'][k])
                official[address]=digest
    pairs = [((file,pin),plan['cases']['/'.join(Path(file).parts[-3:-1])]) for file,pin in master['units'].items()]
    calls = defaultdict(lambda:defaultdict(Counter))
    audit={}
    with ProcessPoolExecutor(4) as pool:
        for d,v,stats,r in pool.map(inspect,[a for (a,b) in pairs],[b for (a,b) in pairs]):
            for m,entry in stats.items():
                calls[d][m].update(entry)
            audit[f'{d}/{v}']=r
    gate={}
    for d in DIRECTIONS:
        m=metrics[d]
        h=lambda k:m[k]['HOTA']
        gate[d]=dict(above_retain=h('BALANCED')>h('RETAIN'),
                     at_old=h('BALANCED_AT_P')>=h('P'), at_new=h('BALANCED')>=h('P_AT_BALANCED'),
                     misses=calls[d]['BALANCED']['old_missed']>calls[d]['P']['old_missed'])
    write(OUT/'official_receipts.json',dict(source=sha(f),sealed=official,recompute_error=0.))
    z=dict(metrics=metrics,slices=sub,diagnostics=calls,passes=gate,units=audit,evaluation=evaluation,
           generation_wall=master['time'],eval_wall=perf_counter()-start,GT_open_attempts=0,
           certified=sha(OUT/'official_receipts.json'),seal=sha(f),root=str(OUT))
    write(PUBLIC/(NAME+'.json'),z)
    report(z)
    print('RESULT',gate,{d:{a:x['HOTA'] for a,x in g.items()} for d,g in metrics.items()},flush=True)


def report(z):
    fields=('HOTA','DetA','AssA','IDF1','DetRe','rows')
    counts=('calls','first_ask','old_missed','old_false_positive','true_yes','false_yes','oracle_net_rows')
    rows=[[d,a,*(x[k] for k in fields)] for d,g in z['metrics'].items() for a,x in g.items()]
    footprint=[[d,a,*(r.get(k,0) for k in counts)] for d,g in z['diagnostics'].items() for a,r in sorted(g.items())]
    usage=[]
    for k,u in z['units'].items():
        a=u['prequential']
        n=a.get('audits',0)
        usage.append([k,u['gpu'],u['seen'],u['queries'],u['cost']['calls'],u['cost']['tokens'],n,
                      a.get('source_sq',0)/n if n else None,a.get('feedback_sq',0)/n if n else None,
                      u['streaming'],u['runtime']])
    passed=all(all(x.values()) for x in z['passes'].values())
    text=['# 原付费时钟的查询均衡与新身份发现',
          f"预登记晋级门槛{'通过' if passed else '未通过'}。两方向各四段完整录像、各 862 条表达。",
          table(['方向','读出',*fields],rows),
          table(['方向','账本','调用','首问','当前漏选目标','当前误选','真肯定','假肯定','真值净行容量'],footprint),
          table(['方向/视频','GPU','问过的句子','句子','调用','视觉 token','随机审计','源 Brier','递归 Brier',
                 '流式秒','全流程秒'],usage),
          f"并行生成墙钟 {z['generation_wall']:.2f} 秒，官评和独立真值诊断 {z['eval_wall']:.2f} 秒。"
          '全部视觉 slot 逐视频逐帧同比配平。生成阶段打开 GT 为 0，先封存图像问答与预测，官评独立复算误差为 0。'
          '四个物理视频只提供点估计，HOTA 与同人数结果分别报告。',
          '[预登记](face_kitti_balanced_coverage_20261203_PROTOCOL.md) · [机器结果](face_kitti_balanced_coverage_20261203.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('step',choices=('contract','plan','launch','worker','evaluate'))
    parser.add_argument('name',nargs='?')
    args=parser.parse_args()
    if args.step=='worker':
        worker(args.name)
    else:
        globals()[args.step]()
