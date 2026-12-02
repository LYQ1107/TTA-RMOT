"""Trade a paid fixation on a confirmed query for a better first-confirmation prospect."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_dance_garment_live as live
from scripts.a800_face_kitti_numeric_motion import BrierMemory
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_first_yes_20261203'
OUT = live.OUT.with_name(NAME)
primary, gaze = live.primary, live.gaze
parts, parent, read, sha, write = live.parts, live.parent, live.read, live.sha, live.write
ARMS = ('TEXT','FIXED','RSI')


def locations(q,tracks,opened,parts_only,known):
    """A target is new, currently unconfirmed, and absent from the retained batch."""
    donors = np.flatnonzero(opened[q])
    eligible = np.logical_and(~opened,parts_only)
    eligible[q] = False
    rows,cols = np.nonzero(np.broadcast_to(eligible[:,None],(len(opened),len(tracks))))
    fresh = np.array([(int(a),int(tracks[b])) not in known for a,b in zip(rows,cols,strict=True)],dtype=bool)
    return donors, rows[fresh], cols[fresh]


def exchange_slot(donors, rows, cols, tracks, donor_cost, receiver_value):
    minimum = np.argmin(donor_cost)
    slot = donors[minimum]
    preferred = np.lexsort((tracks[cols], rows, -receiver_value))[0]
    if receiver_value[preferred] <= donor_cost[minimum]:
        return None
    return int(slot),int(rows[preferred]),int(cols[preferred]),int(preferred)


class FirstConfirmation(primary.BudgetGaze):
    def __init__(self,*args,policy,**kw):
        super().__init__(*args,**kw)
        self.policy_first = policy
        self.parts_only = np.array([parts.description(query) is not None for query in args[0]])
        self.fit_first = BrierMemory()
        self.latest_first = defaultdict(dict)
        self.first_trace = []
        self.probabilities_first = None
        self.edit_first = None

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        self.probabilities_first = None
        self.edit_first = None
        if not len(q):
            return q,k
        alternate = self.visual(margin,prediction)
        self.probabilities_first = prediction[q,k],alternate[q,k]
        opened = np.array([any(p>.5 for p in self.latest_first[i].values()) for i in range(self.nq)])
        donors,rows,cols = locations(q,tracks,opened,self.parts_only,self.calls)
        if not len(donors) or not len(rows):
            return q,k
        if self.policy_first=='RSI':
            weight = self.fit_first.weight(tracks)[self.parts_only.astype(int)]
        else:
            weight = np.full_like(prediction,.5)
        forecast = prediction + weight*(alternate-prediction)
        points = np.r_[rows,q[donors]]
        identities = np.r_[cols,k[donors]]
        variance = sum(w*s.variance(x,points,identities) for w,s,x in zip(mix,self.streams,crosses,strict=True))
        uncertainty = np.sqrt(np.maximum(0,variance))
        tested = np.ones(self.nq)
        for (a,_),replies in self.calls.items():
            tested[a] += len(replies)
        attempts = tested[rows]
        rank = forecast[rows,cols]*uncertainty[:len(rows)]/attempts
        p = forecast[q[donors],k[donors]]
        cost = np.minimum(p,1-p)*uncertainty[len(rows):]
        moved = exchange_slot(donors,rows,cols,tracks,cost,rank)
        if moved is None:
            return q,k

        slot,a,b,ix = moved
        old = int(q[slot]),int(tracks[k[slot]])
        q,k = q.copy(),k.copy()
        q[slot],k[slot] = a,b
        new = int(tracks[b])
        state = self.comparisons
        pending = state.pending
        cancelled = bool(pending and pending['key'][0]==old[0] and old[1] in pending['key'][1:])
        if cancelled:
            state.pending=None
            state.cancelled+=1
        self.tested = [x for x in self.tested if slot not in x[1:3]]
        retained = set(zip(q,k,strict=True))
        self.selected_pairs = [(i,j,l) for i,j,l in self.selected_pairs if (i,j) in retained and (i,l) in retained]
        previous = self.parents.prev.get(new)
        self.pending[slot] = dict(frame=int(frame),q=a,track=new,
            proposed=bool(previous[a]) if previous is not None else False,
            fresh=(a,new) not in self.parents.checked,parent_mean=float(self.parents.num[a]/self.parents.den[a]))
        self.probabilities_first = prediction[q,k],alternate[q,k]
        self.edit_first = dict(frame=int(frame),slot=slot,query=a,track=new,old_query=old[0],
                               old_track=old[1],value=float(rank[ix]),cost=float(cost.min()),
                               weight=float(weight[a,b]),forecast=float(forecast[a,b]),
                               cancelled_comparison=cancelled)
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        native,alternative = self.probabilities_first
        if self.edit_first is not None:
            self.edit_first['answer'] = float(y[self.edit_first['slot']])
            self.first_trace.append(self.edit_first)
        for a,b,p0,p1,p in zip(q,k,native,alternative,y,strict=True):
            track = int(tracks[b])
            self.fit_first.observe(int(a),track,int(self.parts_only[a]),float(p0),float(p1),float(p))
            self.latest_first[int(a)][track] = float(p)
        return super().local_evidence(frame,tracks,q,k,y)


def contract():
    parts.contract()
    q,tracks = np.array([0,0,2]),np.array([730,10,501])
    opened = np.array([True,False,False,False])
    factored = np.array([False,True,True,False])
    donors,rows,cols = locations(q,tracks,opened,factored,{(1,501)})
    assert donors.tolist()==[0,1]
    assert rows.tolist()==[1,1] and cols.tolist()==[0,1]
    values = np.array([.8,.8])
    assert exchange_slot(donors,rows,cols,tracks,np.array([.6,.6]),values)==(0,1,1,1)
    assert exchange_slot(donors,rows,cols,tracks,np.array([.8,.8]),values) is None
    mem = BrierMemory()
    np.testing.assert_array_equal(mem.weight([730,10])[1],[.5,.5])
    assert mem.observe(1,730,1,.2,.8,.9)
    assert not mem.observe(1,730,1,.2,.8,.99)
    assert mem.weight([730,10])[1,0]==.5 and mem.weight([730,10])[1,1]>.5
    primary.contract()
    print('PASS one-for-one fixation, stable ties, closed-query eligibility, first-paid LOTO',flush=True)


def replay(unit,tag,root,teacher=None,journal=None,cutoff=None,*,policy):
    if policy=='TEXT':
        return primary.replay_case(unit,tag,root,teacher=teacher,journal=journal,cutoff=cutoff)
    case = unit['case']
    d,v = case['pair'],case['evaluated_video']
    rankers = []

    def build(*args):
        ranker = FirstConfirmation(*args,reader=gaze.Reader(case),dest=root,tag=tag,
                                   mode='KEEP',video=v,policy=policy)
        rankers.append(ranker)
        return ranker

    outputs = {}
    _,calls,stats = gaze.stream(case,teacher,root,cutoff=cutoff,journal=journal,ranker_class=build,
                                feature_root=gaze.INPUT/'student'/d,extra_readouts=outputs,external_budget=False)
    ranker, = rankers
    selected = primary.masks(case,gaze.subset_metadata('Dance',v),
                             calls if journal is None else journal,outputs,ranker,cutoff)
    trace = ranker.first_trace
    stats.update(reassignments=len(trace),first_trace_yes=sum(z['answer']>.5 for z in trace))
    if cutoff is None:
        stats['fixation_trace'] = trace
    return selected,calls,stats,ranker.skipped


def worker(slot):
    guard = gaze.generation_guard()
    parts.configure_worker()
    cases,source = live.harness()
    admission = read(OUT/'admission.json')
    assert source==admission['source'] and not admission['GT_open_attempts']
    began = perf_counter()
    teacher = live.LiveTeacher(OUT/f'no_cache{slot}.sqlite')
    init = perf_counter()-began
    completed = {}
    for i in admission['shards'][slot]:
        offset = i%len(ARMS)
        for arm in ARMS[offset:]+ARMS[:offset]:
            path,hash_ = live.unit(cases[i],teacher,arm,run_root=OUT,
                                  replay=partial(replay,policy=arm),teacher_arm='TEXT')
            completed[path] = hash_
    teacher.hook.remove()
    proof = teacher.client.backend.seal_frozen()
    assert not guard and proof['frozen_parameters_unchanged'] and not teacher.client.stats['cache_hits']
    write(OUT/f'worker_{slot}.json',dict(pins=completed,proof=proof,wall=perf_counter()-began,
                                       warmup=init,GT_open_attempts=0))


def launch():
    guard = gaze.generation_guard()
    contract()
    cases,source = live.harness()
    devices,inventory = parts.admit()
    assert devices
    file = OUT/'admission.json'
    if not file.exists():
        shards = [[] for _ in devices]
        loads = np.zeros(len(devices))
        for i,u in sorted(enumerate(cases),key=lambda z:-z[1]['case']['logical_budget']):
            s = np.argmin(loads)
            shards[s].append(i)
            loads[s] += 30 + u['case']['logical_budget']
        write(file,dict(shards=shards,gpus=devices,inventory=inventory,source=source,GT_open_attempts=0))
    plan = read(file)
    assert plan['source']==source and not plan['GT_open_attempts']
    jobs = [(i,d) for i,d in enumerate(plan['gpus']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(d in devices for _,d in jobs)
    started = perf_counter()

    def run(job):
        i,device = job
        with (OUT/f'worker_{i}.log').open('a') as output:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_dance_first_yes','worker',str(i)],
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),
                           stdout=output,stderr=subprocess.STDOUT)

    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    units,receipts = {},{}
    for i in range(len(plan['gpus'])):
        p = OUT/f'worker_{i}.json'
        z = read(p)
        assert not z['GT_open_attempts'] and z['proof']['frozen_parameters_unchanged']
        units.update(z['pins'])
        receipts[str(p)] = sha(p)
    assert len(units)==150 and not guard
    write(OUT/'before_GT.json',dict(sets=units,workers=receipts,admission=sha(file),
                                  wall=perf_counter()-started,GT_open_attempts=0))
    print('SEALED',len(units),'fixation runs on',plan['gpus'],flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_dance_scene_switch_report import label_presence

    manifest = OUT/'before_GT.json'
    z = read(manifest)
    ref_path = live.OUT/'before_GT.json'
    ref = read(ref_path)
    reference_official = read(live.OUT/'official_receipts.json')
    assert reference_official['source'] == sha(ref_path)
    assert len(reference_official['receipts'])==100
    assert all(sha(Path(p))==h for p,h in reference_official['receipts'].items())
    assert not z['GT_open_attempts'] and not ref['GT_open_attempts']
    assert z['admission']==sha(OUT/'admission.json')
    assert len(z['sets'])==150
    assert all(sha(Path(p))==h for p,h in (z['sets']|z['workers']|ref['sets']).items())
    units = [read(Path(p)) for p in z['sets']]
    control = [read(Path(p)) for p in ref['sets'] if Path(p).parent.name=='WHOLE']
    assert len(control)==50
    targets = [u['task'] for u in units]
    for u in units+control:
        p = Path(u['task']['folder'])
        assert not u['GT_open_attempts'] and all(sha(p.parent/k)==v for k,v in u['files'].items())
        gaze.verify_predictions(p)
    official = evaluate_many(targets,max_workers=16,use_cache=False)
    receipts = {}
    for task in targets:
        folder = Path(task['folder'])
        rec = folder/'official_completion.json'
        completed = read(rec)
        assert completed['status']=='PASS' and completed['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert completed['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        receipts[str(rec)] = sha(rec)
    write(OUT/'official_receipts.json',dict(source=sha(manifest),receipts=receipts))

    scores, paired, budget, gates, membership = {},{},{},{},{}
    for d in parent.DIRECTIONS:
        current = [u for u in units+control if u['task']['pair']==d]
        videos = sorted({u['task']['video'] for u in current})
        assert len(videos)==25
        table_by_video = defaultdict(dict)
        scores[d],budget[d] = {},{}
        costs = defaultdict(dict)
        for arm in ('WHOLE',*ARMS):
            subset = [u for u in current if u['task']['method']==arm]
            scores[d][arm],clusters,error = result([u['task'] for u in subset])
            assert error==0. and len(clusters)==25
            for v,array in clusters.items():
                table_by_video[v][arm] = array
            counts = Counter()
            for u in subset:
                costs[u['task']['video']][arm] = u['calls'],u['cost']['tokens']
                counts.update(u['cost'])
                counts.update(online=u['wall'],moves=u['stream_stats'].get('reassignments',0),
                              move_yes=u['stream_stats'].get('first_trace_yes',0))
            counts['peak'] = max(u['cost']['peak'] for u in subset)
            budget[d][arm] = dict(counts)
        comparisons = [('RSI','WHOLE'),('FIXED','WHOLE'),('TEXT','WHOLE'),('RSI','TEXT'),('FIXED','TEXT'),('RSI','FIXED')]
        paired[d] = {f'{a}-{b}':parent.archive.intervals(table_by_video,a,b,False) for a,b in comparisons}
        rc = scores[d]['RSI']['DetRe']-scores[d]['WHOLE']['DetRe']
        gates[d] = dict(equal=all(len(set(u.values()))==1 for u in costs.values()),
                        positive=paired[d]['RSI-WHOLE']['ci95'][0]>0.,
                        detre=rc>=-1.,hota_not_below_text=paired[d]['RSI-TEXT']['delta']>=0.)
        folders = {(u['task']['video'],u['task']['method']):u['task']['folder'] for u in current}
        jobs = [(d,v,{k:folders[v,k] for k in ('WHOLE',*ARMS)}) for v in videos]
        with ProcessPoolExecutor(10) as pool:
            records = dict(pool.map(attribute,jobs))
        membership[d] = {a:{k:sum(item[a][k] for item in records.values()) for k in records[videos[0]][a]}
                         for a in ('WHOLE',*ARMS)}
    summary = dict(scores=scores,paired=paired,budget=budget,gates=gates,attribution=membership,
                   pass_gate=all(all(x.values()) for x in gates.values()) and
                       sum(x['RSI-TEXT']['delta'] for x in paired.values())>0.,
                   wall=z['wall'],GT_open_attempts=0,reference=sha(ref_path),source=sha(manifest),
                   official=official,official_sha=sha(OUT/'official_receipts.json'),recomputation_error=0.,
                   gpus=read(OUT/'admission.json')['gpus'])
    write(parts.PUBLIC/(NAME+'.json'),summary)
    report(summary)
    print('RESULT', {d:{a:m['HOTA'] for a,m in row.items()} for d,row in scores.items()},gates,flush=True)


def attribute(job):
    from scripts.a800_face_dance_scene_switch_report import label_presence

    _,video,table_by_arm = job
    md = gaze.subset_metadata('Dance',video)
    obs = np.asarray(md['videos'][video]['observations'])
    ids = {row['expression_id']:i for i,row in enumerate(md['episodes'])}
    locations = {tuple(x):i for i,x in enumerate(obs)}
    present,_,truth = label_presence(md,video)
    masks = {a:gaze.mask_from_seal(Path(f),md) for a,f in table_by_arm.items()}
    stats = {}
    for a,path in table_by_arm.items():
        bought = read(Path(path).parent/'actions.json')
        paid = [(r['frame_id'],ids[r['query_id']],r['track_id'],r['view'],r['probability']) for r in bought]
        gate,past = parent.rejection_scope(obs,len(ids),paid)
        assert not (masks[a] & ~gate).any()
        lost = (masks['WHOLE'] & truth) & ~masks[a]
        traced = Path(path).parent/'fixation.json'
        moves = read(traced) if traced.exists() else []
        matched = [bool(truth[m['query'],locations[m['frame'],m['track']]]) for m in moves]
        yes = [m['answer']>.5 for m in moves]
        stats[a] = dict(true_rows=int((masks[a] & truth).sum()),
                        new_truth=int((masks[a] & truth & ~masks['WHOLE']).sum()),
                        lost_before_yes=int((lost & ~past).sum()),
                        lost_after_closed=int((lost & past & ~gate).sum()),
                        lost_open=int((lost & gate).sum()),
                        empty=int(masks[a][~present].sum()),
                        moved_match=sum(matched),true_yes=sum(m and y for m,y in zip(matched,yes,strict=True)),
                        false_yes=sum(not m and y for m,y in zip(matched,yes,strict=True)))
    return video,stats


def report(z):
    keys = ('HOTA','DetA','DetRe','AssA','IDF1','TP50','FP50','rows')
    cost = ('calls','tokens','language','moves','move_yes','forward','online')
    lines = [
        '# 首次肯定的同预算闭环验证',
        '两向各 25 个完整 DEV 录像、425 个表达。'
        + ('达到预注册实时晋级。' if z['pass_gate'] else '预注册实时晋级未通过。'),
        table(['方向','方法',*keys],[[d,a,*[m[k] for k in keys]] for d,r in z['scores'].items() for a,m in r.items()]),
        table(['方向','比较','HOTA 差','95% 视频聚类区间'],
              [[d,k,v['delta'],ci(v['ci95'])] for d,r in z['paired'].items() for k,v in r.items()]),
        table(['方向','方法',*cost,'峰值 GiB'],
              [[d,a,*[m[k] for k in cost],m['peak']/1024**3] for d,r in z['budget'].items() for a,m in r.items()]),
        table(['方向','费用逐录像配平','对整句 HOTA 区间下界为正','DetRe 损失 ≤1','相对 TEXT 不下降'],
              [[d,*['通过' if ok else '未过' for ok in r.values()]] for d,r in z['gates'].items()]),
        table(['方向','方法','真匹配行','新增真匹配','首个 Yes 前丢失','开门后关闭丢失','开门时丢失','空表达行','改问的真匹配','改问真 Yes','改问误 Yes'],
              [[d,a,*r.values()] for d,arms in z['attribution'].items() for a,r in arms.items()]),
        f'GPU {z["gpus"]}，本次三臂队列历时 {z["wall"]:.2f} 秒。'
        '测时起点为封存前端特征。全为实际冻结教师答复，生成 GT 打开、教师缓存命中和未来帧均为 0。',
        '共 150 套完整预测经前缀重放并先封存后独立官评，复算误差 0。WHOLE 为此前封存的实时整句对照。'
        '使用 2,000 次成对录像聚类自举，seed 0。真匹配按固定候选的一对一 IoU 口径归因。',
        f'逐视频原始答复、调度、采购、日志和封存文件位于 `{OUT}`。',
    ]
    (parts.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('contract','launch','worker','evaluate'))
    parser.add_argument('slot',type=int,nargs='?')
    args = parser.parse_args()
    if args.stage=='worker':
        worker(args.slot)
    else:
        globals()[args.stage]()
