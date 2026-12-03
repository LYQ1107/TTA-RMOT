"""Spend existing same-query KITTI slots on causal incumbent/challenger pairs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.special import expit

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, classify_semantic_cortical_route
from scripts import a800_face_causal_association_gain as official
from scripts import a800_face_kitti_balanced_coverage as balanced
from scripts import a800_face_kitti_joint_clock as joint
from scripts.a800_face_kitti_boundary_comparison import scope
from scripts.a800_face_kitti_paraphrase_pool import equivalent_groups
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_pair_clock_20261203'
OUT = joint.OUT.with_name(NAME)
REPORT = joint.REPORT.with_name(NAME)
PROTOCOL = REPORT.with_name(NAME+'_PROTOCOL.md')
OLD = balanced.OUT/'plan.json'
TARGET = 'KITTI-V2'
METHODS = ('PAIR','PAIR_AT_P','P_AT_PAIR','PAIR_AT_FORMAL','FORMAL_AT_PAIR')
gaze,read,write,sha = joint.gaze,joint.read,joint.write,joint.sha
compact = official.compact
HORIZON = 10


def prospect(member, risk, free, left, kinds, sides, seen, tracks):
    """Best eligible endpoints on opposite sides of the membership boundary."""
    options = []
    for half in sides:
        pool = free & (left==half) & kinds
        best = []
        for role in (True,False):
            ix = np.flatnonzero(pool & (member==role))
            if not len(ix):
                break
            ix = min(ix,key=lambda j:(seen[j],-risk[j],int(tracks[j])))
            best.append(ix)
        if len(best)==2:
            a,b = best
            options.append((int(seen[a])+int(seen[b]),-risk[a]-risk[b],int(tracks[a]),int(tracks[b]),a,b,half))
    if not options:
        return None
    return min(options)[4:]


def duration_ok(prior, frame, half, residence):
    return prior is not None and prior[2] == half and frame-prior[0] <= HORIZON and frame-prior[0] < residence


class PairClock(joint.JointClock):
    def __init__(self,*args,query_scope,halves,aliases,**kwargs):
        super().__init__(*args,**kwargs)
        self.scope= query_scope
        self.halves = halves
        self.aliases = aliases
        self.last_side = {}
        self.side_ages = {}
        self.latest = {}
        self.address_trace = []
        self.bracket_events = []

    def step(self,frame,tracks,boxes,features,valid,margin,ask):
        previous = self.last_side if self.last_frame==frame-1 else {}
        ages = self.side_ages if self.last_frame==frame-1 else {}
        current = dict(zip(map(int,tracks),self.halves[frame],strict=True))
        self.last_side=current
        self.side_ages = {t:ages.get(t,0)+1 if previous.get(t,0)==s else 1 for t,s in current.items()}
        return super().step(frame,tracks,boxes,features,valid,margin,ask)

    def key(self,q,t):
        group = self.aliases.get(q)
        return (int(q),int(t)), None if group is None else ('alias',group,int(t))

    def recent(self,q,t,frame,member):
        keys = self.key(q,t)
        for identity in keys:
            w=self.latest.get(identity)
            if duration_ok(w,frame,self.last_side[t],self.side_ages[t]) and (w[1]>=.8 if member else w[1]<=.2):
                return True
        return False

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        wanted = self.clock.get(frame, ())
        if not wanted:
            return np.empty(0,int),np.empty(0,int)
        assert len(wanted)<=batch<=4
        orig_q,orig_k=joint.primary.BudgetGaze.choose(
            self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        base,_ = joint.pre_visual(self,margin,prediction)
        raw = expit(np.where(base,-margin,margin).astype(float))
        risk = self.estimate.predictions(base,raw)
        eligible = defaultdict(list)
        plan = [(q,self.edge_ids[t]) for _,q,t in wanted]
        q_routes=Counter(q for q,_ in plan)
        halves = self.halves[frame]
        continuity = np.asarray([self.side_ages[int(t)]>=2 for t in tracks])
        for slot,(_,q,_) in enumerate(wanted):
            if q in self.scope:
                eligible[q].append(slot)
        self.bracket_events = []
        for q,slots in sorted(eligible.items()):
            if len(slots)<2:
                continue
            a,b=slots[:2]
            _,old_a=plan[a]
            _,old_b=plan[b]
            kind,side=self.scope[q]
            sides = (side,) if side else (-1,1)
            same = self.types[frame]==kind
            legal = continuity & same
            existing = legal[old_a] and legal[old_b] and halves[old_a]==halves[old_b] and halves[old_a] in sides
            if existing and base[q,old_a]!=base[q,old_b]:
                self.allocation_audit['already_brackets']+=1
                continue
            blocked = {j for slot,(row,j) in enumerate(plan) if row==q and slot not in (a,b)}
            free = continuity.copy()
            for j in blocked:
                free[j]=False
            seen = np.zeros(len(tracks),bool)
            for j,t in enumerate(tracks):
                p = self.latest.get((q,int(t)))
                seen[j] = duration_ok(p,frame,halves[j],self.side_ages[int(t)])
            chosen = prospect(base[q],risk[q],free,halves,same,sides,seen,tracks)
            if chosen is None:
                continue
            i,j,half=chosen
            # Use the existing physical slot order wherever an endpoint already matches.
            if old_a==j or old_b==i:
                pair=(j,i)
            else:
                pair=(i,j)
            if pair==(old_a,old_b):
                continue
            redundant=sum(self.recent(q,int(tracks[k]),frame,bool(base[q,k])) for k in (old_a,old_b))
            self.bracket_events.append(dict(frame=int(frame),query=int(q),half=int(half),
                 old=[int(tracks[k]) for k in (old_a,old_b)], inc=int(tracks[i]), out=int(tracks[j]),
                 prior_inside=float(risk[q,i]),prior_outside=float(risk[q,j]),strong_repeat=int(redundant)))
            self.allocation_audit.update(pairs=1,replaced=int(pair[0]!=old_a)+int(pair[1]!=old_b),
                                         repeat_donors=int(redundant),spatial=int(bool(side)))
            plan[a],plan[b]=(q,pair[0]),(q,pair[1])
        assert len(set(plan))==len(plan)
        self.chosen = [(q,j,q_routes[q]==1,bool(base[q,j]),float(raw[q,j]),float(risk[q,j])) for q,j in plan]
        self.allocation_audit['slots']+=len(plan)
        qnew,knew=zip(*plan,strict=True)
        return self.finish_selection(frame,tracks,orig_q,orig_k,qnew,knew)

    def local_evidence(self,frame,tracks,q,k,y):
        answer = {(int(qi),int(tracks[ki])):float(p) for qi,ki,p in zip(q,k,y,strict=True)}
        for a in self.bracket_events:
            query=a['query']
            self.address_trace.append(dict(a,qwen_inside=answer[query,a['inc']],qwen_outside=answer[query,a['out']]))
        for (query,t),p in answer.items():
            record=(int(frame),p,self.last_side[t])
            for h in self.key(query,t):
                if h is not None:
                    self.latest[h]=record
        return super().local_evidence(frame,tracks,q,k,y)


def contract():
    tracks=np.array([17,4,81,12,20,77])
    member=np.array([1,1,0,0,0,1],bool)
    seen=np.array([0,1,0,0,0,0],bool)
    free=np.ones(len(tracks),bool)
    halves=np.array([1,1,1,-1,-1,-1])
    kinds=np.ones(len(tracks),bool)
    risk=np.array([.3,.9,.5,.7,.6,.8])
    assert prospect(member,risk,free,halves,kinds,(1,),seen,tracks)==(0,2,1)
    assert prospect(member,risk,free,halves,kinds,(1,-1),seen,tracks)==(5,3,-1)
    assert prospect(member,risk,free,halves,kinds,(),seen,tracks) is None
    p=(5,.9,1)
    assert duration_ok(p,10,1,6) and not duration_ok(p,10,-1,6) and not duration_ok(p,10,1,5)
    print('PASS type/side eligibility, priority for unused identities, and no reuse across discontinuities',flush=True)


def setup_for(case,meta,obs,options):
    case_view=case['input']['unit']['case']
    path=Path(case_view['temporal_queries'])
    assert sha(path)==case_view['temporal_queries_sha256']
    q = read(path)['queries']
    text_groups=equivalent_groups([r['query_text'] for r in q])
    aliases={int(i):g for g,(ids,_) in enumerate(text_groups) for i in ids}
    eligible = {i:tuple(r[:2]) for i,r in scope(q).items()}
    camera = balanced.setup_sides(case['input'],meta,obs,options)['sides']
    return dict(options,query_scope=eligible,halves=camera,aliases=aliases)


def plan():
    contract()
    guard=gaze.generation_guard()
    base=read(OLD)
    assert not base['GT_open_attempts'] and len(base['cases'])==8
    cases={}
    for k,case in base['cases'].items():
        job=case['input']
        old,answers,_,meta,obs,o=joint.input_for(job)
        assert sha(answers)==job['book_sha'] and not old['GT_open_attempts']
        config=setup_for(case,meta,obs,o)
        counts=Counter()
        for f,rows in o['clock'].items():
            q=Counter(i for _,i,_ in rows)
            counts.update(slots=len(rows),eligible=sum(n for i,n in q.items() if i in config['query_scope']),
                          dual_groups=sum(n>=2 for i,n in q.items() if i in config['query_scope']))
        cases[k]=dict(case,inventory=counts,eligible_queries=len(config['query_scope']))
    assert not guard
    write(OUT/'plan.json',dict(cases=cases,source=sha(OLD),prereg=sha(PROTOCOL),GT_open_attempts=0))
    print('PLAN',{k:dict(v['inventory']) for k,v in cases.items()},flush=True)


def roster_masks(meta,obs,pair,order,claim):
    ref=Path(claim['prior'])/'sealed.json'
    formal=Path(claim['formal'][0])
    assert sha(ref)==claim['prior_sha'] and sha(formal)==claim['formal'][1]
    s,f=read(ref),read(formal)
    assert not (s['GT_open_attempts'] or f['GT_open_attempts'])
    task0,task1=s['task'],f['unit']['task']
    assert sha(ref.with_name('order.npy'))==s['order']
    earlier=np.load(ref.with_name('order.npy'),mmap_mode='r')
    p=gaze.mask_from_seal(Path(task0['folder']),meta)
    parent=gaze.mask_from_seal(Path(task1['folder']),meta)
    pred=joint.swap.operational_order(order,pair,obs)
    parent_order=joint.swap.operational_order(earlier,parent,obs)
    by=joint.project_framewise
    result=dict(PAIR=pair,PAIR_AT_P=by(pred,p,obs),P_AT_PAIR=by(earlier,pair,obs),
                PAIR_AT_FORMAL=by(pred,parent,obs),FORMAL_AT_PAIR=by(parent_order,pair,obs))
    for key, donor in (('PAIR_AT_P',p),('P_AT_PAIR',pair),('PAIR_AT_FORMAL',parent),('FORMAL_AT_PAIR',pair)):
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(result[key][:,cols].sum(1),donor[:,cols].sum(1))
    return {'P':task0,'BASE':task1},result


def worker(key):
    guard=gaze.generation_guard()
    joint.primary.configure_worker()
    planfile=OUT/'plan.json'
    master=read(planfile)
    assert master['source']==sha(OLD) and master['prereg']==sha(PROTOCOL)
    claim=master['cases'][key]
    row=claim['input']
    src,book,original,meta,obs,setup=joint.input_for(row)
    setup=setup_for(claim,meta,obs,setup)
    assert sha(book)==row['book_sha']
    root=OUT/'units'/key
    root.mkdir(parents=True,exist_ok=True)
    ticket=root/'paid_seal.json'
    d,v=key.split('/')
    start=perf_counter()
    expected=joint.independent_cost(src,book)
    with TemporaryDirectory(prefix=f'face-pair-clock-{d}-{v}-',dir='/dev/shm') as scratch:
        transient=Path(scratch)
        if ticket.exists():
            a=read(ticket)
            assert a['plan']==sha(planfile) and not a['GT_open_attempts']
            assert all(sha(root/f)==h for f,h in a['files'].items())
            paid=balanced.packed_read(root/'answers.json.gz')
            mask,order,result,state,audit=joint.replay(row,transient,setup,journal=paid,arm='PAIR',ranker=PairClock)
            assert not result and audit['address_trace']==balanced.packed_read(root/'proposals.json.gz')
        else:
            teacher=gaze.MeteredTeacher(transient/'answers.sqlite')
            teacher.start()
            mask,order,paid,state,audit=joint.replay(row,transient,setup,teacher=teacher,arm='PAIR',ranker=PairClock)
            proof=teacher.client.backend.seal_frozen()
            proof.update(teacher.client.close())
            assert proof['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and proof['backend_unmodified']
            assert not proof['cache_hits'] and not guard
            assert len(paid)==row['calls']==teacher.usage['calls']==state['actual_calls']
            assert all(not p['cache_hit'] and max(p['causal_frames'])<=p['frame_id'] for p in paid)
            slot=lambda p:(p['frame_id'],p['query_id'],p['view'],classify_semantic_cortical_route(p['query_text'],p['view'])[0])
            assert [slot(p) for p in paid]==[slot(p) for p in original]
            assert teacher.usage['tokens']==expected['tokens']
            files={k:balanced.packed_write(root/k,p) for k,p in (
                ('answers.json.gz',paid),('batches.json.gz',teacher.batches),('proposals.json.gz',audit['address_trace']))}
            a=dict(plan=sha(planfile),files=files,GT_open_attempts=0,teacher=proof,wall=perf_counter()-start,
                   cost=dict(teacher.usage),original_cost=dict(expected),gpu=os.environ['CUDA_VISIBLE_DEVICES'])
            write(ticket,a)
        mid=(int(obs[0,0])+int(obs[-1,0]))//2
        cut,_,left,_,aud=joint.replay(row,transient,setup,journal=paid,cutoff=mid,arm='PAIR',ranker=PairClock)
        assert not left
        np.testing.assert_array_equal(cut,mask[:,obs[:,0]<=mid])
        assert aud['address_trace']==[r for r in audit['address_trace'] if r['frame']<=mid]
        tasks,masks=roster_masks(meta,obs,mask,order,claim)
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=claim['formal'][1])
    tasks.update({k:compact.save_mask(root/k,meta,value.ravel(),card,k,tasks['P']) for k,value in masks.items()})
    assert not guard
    audit.pop('address_trace')
    official.seal(root,dict(key=key,tasks=tasks,source={str(ticket):sha(ticket)},audit=dict(
                  policy=audit,paid=a,wall=perf_counter()-start,input=sha(planfile))))
    print(key,'SEALED',state['actual_calls'],audit,flush=True)


def launch():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    if not p.is_file():
        plan()
    m=read(p)
    assert m['source']==sha(OLD) and m['prereg']==sha(PROTOCOL)
    pending=[k for k in m['cases'] if not (OUT/'units'/k/'sealed.json').is_file()]
    start=perf_counter()
    if pending:
        gpus,snapshot=gaze.admit()
        assert gpus
        pending.sort(key=lambda k:-m['cases'][k]['input']['calls'])
        schedule={g:pending[i::len(gpus)] for i,g in enumerate(gpus) if i<len(pending)}
        write(OUT/'admission.json',dict(jobs=schedule,snapshot=snapshot,plan=sha(p)))

        def run(item):
            gpu,cases=item
            for key in cases:
                cards,_=gaze.admit()
                assert gpu in cards
                with (OUT/(key.replace('/','_')+'.log')).open('a') as log:
                    subprocess.run([sys.executable,'-u','-m','scripts.a800_face_kitti_pair_clock','worker',key],
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),check=True,stdout=log,stderr=subprocess.STDOUT)

        with ThreadPoolExecutor(len(schedule)) as pool:
            list(pool.map(run,schedule.items()))
    units={}
    for k in m['cases']:
        f=OUT/'units'/k/'sealed.json'
        s=read(f)
        assert not s['GT_open_attempts'] and s['audit']['input']==sha(p)
        units[str(f)]=sha(f)
    assert len(units)==8 and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p),str(PROTOCOL):sha(PROTOCOL)},
          totals=dict(units=8,episodes=1724),seconds=perf_counter()-start,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_kitti_family_nuisance import single_video

    start=perf_counter()
    r=official.evaluate(OUT,methods=('P',*METHODS),expected_units=8)
    units=sorted(read(OUT/'before_GT.json')['units'].items())
    with ProcessPoolExecutor(8) as pool:
        by_video=dict(pool.map(single_video,units))
    r['per_video_eval_seconds']=perf_counter()-start-r['eval_seconds']
    by_side=[]
    checks={}
    for d,x in r['metrics']['native'].items():
        p=x['P']['HOTA']
        gains=x['PAIR']['HOTA']-p,x['PAIR_AT_P']['HOTA']-p,x['PAIR']['HOTA']-x['BASE']['HOTA']
        checks[d]=gains[0]>=.15 and gains[1]>0 and gains[2]>0
        for a,m in x.items():
            by_side.append([d,a,m['HOTA'],m['HOTA']-p,m['HOTA']-x['BASE']['HOTA'],
                           *[m[k] for k in ('DetA','DetRe','AssA','IDF1','TP50','FP50','rows')]])
    clock=[]
    paid_costs={}
    for k,v in r['audits'].items():
        a,c=v['policy'],v['paid']
        paid_costs[k]=c
        clock.append([k,c['gpu'],a.get('pairs',0),a.get('replaced',0),a.get('already_brackets',0),
                     a.get('repeat_donors',0),a['slots'],c['cost']['tokens'],c['wall']])
    cost=dict(calls=sum(x['teacher']['new_calls'] for x in paid_costs.values()),
              tokens=sum(x['cost']['tokens'] for x in paid_costs.values()),
              cache_hits=sum(x['teacher']['cache_hits'] for x in paid_costs.values()),
              forward_seconds=sum(x['cost']['forward'] for x in paid_costs.values()),
              peak_allocated_bytes=max(x['cost']['peak'] for x in paid_costs.values()),
              devices=sorted({x['gpu'] for x in paid_costs.values()}))
    assert cost['calls']==10456 and not cost['cache_hits']
    r.update(gates=checks,by_video=by_video,teacher_new_calls=cost['calls'],cost=cost)
    write(REPORT.with_suffix('.json'),r)
    pages=[
        '# KITTI 原时钟的成对换问',
        f'晋级 {checks}。两方向四个完整物理视频各 862 个表达。保留原帧句、批大小、视野、路由、框和 ID。'
        '逐视频视觉 token 完全相同。整段预测先封存再独立官评，复算误差 0.0。生成 GT、未来帧及新模型均为 0。',
        table(['方向','方法','HOTA','较 P','较正式','DetA','DetRe','AssA','IDF1','TP50','FP50','行数'],by_side),
        table(['单元','GPU','新边界对子','实际换槽','原已是边界','重复捐赠槽','教师逻辑问数','视觉 token','流阶段秒'],clock),
        table(['单元',*next(iter(by_video.values()))],[[k,*v.values()] for k,v in by_video.items()]),
        table(['方向','方法','切面','HOTA'],
              [[d,a,k,v['HOTA']] for d,r in r['metrics']['native'].items() for a,u in r.items() for k,v in u['slices'].items()]),
        f'并行封存 {r["generated_seconds"]:.2f} 秒，官评与归因 {r["eval_seconds"]:.2f} 秒，'
        f'逐视频官评补充耗时 {r["per_video_eval_seconds"]:.2f} 秒。'
        f'新成功前向 {cost["calls"]:,} 问，{cost["tokens"]:,} 视觉 token，缓存命中 {cost["cache_hits"]}。'
        f'{len(cost["devices"])} 张 A800，教师前向累加 {cost["forward_seconds"]:.2f} 秒，'
        f'单卡峰值分配显存 {cost["peak_allocated_bytes"]/2**30:.3f} GiB。'
        '这轮各臂复用原时钟约束。速度冷启动和更高预算结果保留原独立报告。',
        f'[预登记]({PROTOCOL.name})'
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(pages)+'\n',encoding='utf-8')
    print(checks,[(a[0],a[1],a[2]) for a in by_side],flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('contract','plan','worker','launch','evaluate'))
    cli.add_argument('case',nargs='?')
    a=cli.parse_args()
    worker(a.case) if a.phase=='worker' else globals()[a.phase]()
