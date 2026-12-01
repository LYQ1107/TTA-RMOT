"""Measure whether causal reservation changes the value of the original paid clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import csv

import numpy as np
from scipy.special import expit

from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, seal_mask,
)

NAME = 'face_deferred_gaze_20261202'
OUT = CLOCK.parent / NAME
METHODS = ('ORIGINAL', 'EAGER', 'RESERVE')


def box_overlap(boxes):
    """Fraction of a box's area covered by its most overlapping neighbor."""
    start = np.asarray(boxes)[:, :2]
    extent = np.asarray(boxes)[:, 2:].clip(0)
    stop = start + extent
    overlap = np.minimum(stop[:, None, :], stop[None, :, :]) - np.maximum(start[:, None, :], start[None, :, :])
    intersection = overlap.clip(0).prod(axis=2)
    np.fill_diagonal(intersection, 0.)
    return np.divide(intersection.max(axis=1), extent.prod(axis=1),
                     out=np.ones(len(boxes)), where=extent.prod(axis=1) > 0)


def frame_columns(obs):
    frames = defaultdict(list)
    for i, (f, _) in enumerate(obs):
        frames[int(f)].append(i)
    return {f: np.asarray(sorted(idx, key=lambda i: obs[i, 1]), dtype=int)
            for f, idx in sorted(frames.items())}


def plan_stream(obs, boxes, margin, credits, fps, reserve):
    columns = frame_columns(obs)
    balance = deque()
    track_state = {}
    sampled = defaultdict(set)
    query_spend = np.zeros(len(margin), dtype=int)
    actions = []
    trace = []
    for frame, index in columns.items():
        balance.extend([frame]*credits.get(frame, 0))
        tracks = obs[index, 1]
        age = []
        for track in tracks:
            last, length = track_state.get(int(track), (-2, 0))
            stable = length+1 if last+1 == frame else 1
            age.append(stable)
            track_state[int(track)] = frame, stable
        if not balance:
            continue
        overlap = box_overlap(boxes[index])
        clear = (np.asarray(age) >= 3) & (overlap <= .5)
        p = expit(margin[:, index].astype(np.float64))
        priority = 4*p*(1-p)*(1-overlap[None, :])
        allowed = np.ones(priority.shape, dtype=bool)
        for j, track in enumerate(tracks):
            allowed[list(sampled[int(track)]), j] = False
        bought = 0
        while balance and bought < 4:
            eligible = allowed
            if reserve and frame-balance[0] <= .6*fps:
                eligible = allowed & clear[None, :]
            if not np.any(eligible):
                break
            scores = np.where(eligible, priority/np.sqrt(1+query_spend[:, None]), -np.inf)
            query, j = np.unravel_index(np.argmax(scores), scores.shape)
            track = int(tracks[j])
            actions.append([frame, int(query), track, balance.popleft(), float(p[query, j]), age[j], float(overlap[j])])
            allowed[query, j] = False
            sampled[track].add(int(query))
            query_spend[query] += 1
            bought += 1
        assert len(actions)+len(balance) == sum(credits[f] for f in credits if f <= frame)
        trace.append([frame, bought, len(balance)])
    return actions, trace


def attach_quality(schedule, obs, boxes, margins):
    """Give the inherited schedule the same reporting fields as the new planners."""
    events = defaultdict(list)
    for frame, q, track in schedule:
        events[frame].append((q, track))
    state = {}
    quality = []
    for frame, index in frame_columns(obs).items():
        positions = {int(obs[idx, 1]): j for j, idx in enumerate(index)}
        for track in positions:
            last, age = state.get(track, (-2, 0))
            state[track] = frame, age+1 if frame == last+1 else 1
        if not events[frame]:
            continue
        overlap = box_overlap(boxes[index])
        for q, track in events[frame]:
            j = positions[track]
            quality.append([frame, q, track, frame, float(expit(margins[q, index[j]])), state[track][1], float(overlap[j])])
    assert len(quality) == len(schedule)
    return quality


def span_index(obs):
    tracks = defaultdict(list)
    for i, (_, track) in enumerate(obs):
        tracks[int(track)].append(i)
    spans = {}
    for indexes in tracks.values():
        indexes = np.asarray(indexes)
        times = obs[indexes, 0]
        assert np.all(np.diff(times) > 0)
        for local in np.split(indexes, np.flatnonzero(np.diff(times)>1)+1):
            for start, i in enumerate(local):
                spans[(int(obs[i,0]), int(obs[i,1]))] = local[start:]
    return spans


def intervention(base, obs, actions, answers, frames_ttl):
    """Hold an individual answer only in the current contiguous visible span."""
    out = base.copy()
    covered = np.zeros_like(base)
    spans = span_index(obs)
    for (frame, q, track, *_), yes in zip(actions, answers, strict=True):
        span = spans[frame, track]
        indexes = span[obs[span, 0] < frame+frames_ttl]
        out[q, indexes] = yes
        covered[q, indexes] = True
    return out, covered


def contract():
    obs = np.array([[f, t] for f in range(5) for t in (11, 22)])
    boxes = np.tile([[0, 0, 4, 4], [7, 0, 4, 4]], (5, 1))
    margin = np.zeros((2, len(obs)))
    credits = {0: 2, 1: 1}
    eager, _ = plan_stream(obs, boxes, margin, credits, 10, False)
    reserved, _ = plan_stream(obs, boxes, margin, credits, 10, True)
    assert [a[0] for a in eager] == [0, 0, 1]
    assert [a[0] for a in reserved] == [2, 2, 2]
    assert [a[3] for a in reserved] == [0, 0, 1]
    assert len({(q, tr) for _, q, tr, *_ in reserved}) == len(reserved)
    prefix, _ = plan_stream(obs[:4], boxes[:4], margin[:, :4], credits, 10, True)
    assert not prefix
    np.testing.assert_allclose(box_overlap([[0,0,4,4],[0,0,2,2]]), [.25,1.])
    occluded = np.array([[f,t] for f in range(9) for t in (11,22)])
    expired,_ = plan_stream(occluded,np.ones((len(occluded),4)),np.zeros((1,len(occluded))),{0:1},10,True)
    assert len(expired)==1 and expired[0][0]==7 and expired[0][3]==0
    obs = np.array([[0, 1], [1, 1], [3, 1], [4, 1]])
    base = np.zeros((1,4), dtype=bool)
    selected, _ = intervention(base, obs, [[0,0,1],[3,0,1]], [True,True], 1)
    np.testing.assert_array_equal(selected, [[True,False,True,False]])
    selected, _ = intervention(base, obs, [[0,0,1]], [True], 10)
    np.testing.assert_array_equal(selected, [[True,True,False,False]])
    print('budget timing, exact deadlines, reward deferral, tie order, overlap and expiry contract passed', flush=True)


def plan_unit(job):
    guard = generation_guard()
    case, rec, source = job
    d,v = rec['direction'],rec['video']
    _,target,md,ids,obs,_,_,_ = load_unit(d,v,rec['parent'])
    f = Path(rec['journal'])
    assert file_sha(f)==rec['journal_sha']
    assert file_sha(Path(rec['parent']['folder'])/'predictions_seal.json')==rec['parent_sha']
    original = read(f)
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in original)
    clock = [[a['frame_id'],ids[a['query_id']],a['track_id']] for a in original]
    credits = Counter(f for f, *_ in clock)
    assert set(credits)<=set(obs[:,0]) and max(credits.values())<=4 and len(clock)==rec['calls']
    bank = md['videos'][v]
    boxes = np.array([line.split(',')[2:6] for line in bank['lines']],float)
    margin = native_scores(d,v,md)
    assert margin.shape == (len(ids),len(obs)) and np.isfinite(margin).all()
    schedules = {'ORIGINAL':attach_quality(clock,obs,boxes,margin)}
    traces = {}
    middle = int((obs[:,0].min()+obs[:,0].max())//2)
    cut = obs[:,0]<=middle
    for method in ('EAGER','RESERVE'):
        settings = (FPS[target], method=='RESERVE')
        actions,trace = plan_stream(obs,boxes,margin,credits,*settings)
        early,short = plan_stream(obs[cut],boxes[cut],margin[:,cut],
                                  {f:c for f,c in credits.items() if f<=middle},*settings)
        assert early == [a for a in actions if a[0]<=middle]
        assert short == [a for a in trace if a[0]<=middle]
        schedules[method],traces[method] = actions,trace
    assert all(len(a)<=len(clock) for a in schedules.values()) and not guard
    path = OUT/'plans'/d/(v+'.json')
    atomic_json(path,dict(gt=0,case=case,source=source,cutoff=middle,reference=rec,schedules=schedules,trace=traces))
    return str(path),file_sha(path),len(ids),len(clock),Counter({m:len(a) for m,a in schedules.items()})


def prepare():
    guard = generation_guard()
    pin = CLOCK/'before_GT.json'
    src = read(pin)
    assert not src['GT_open_attempts']
    cases = {(c['pair'], c['evaluated_video']): c for c in cohort('full')}
    jobs = []
    for name,digest in src['units'].items():
        path = Path(name)
        assert file_sha(path)==digest
        r = read(path)
        assert not r['GT_open_attempts']
        jobs.append((cases[r['direction'],r['video']],r,[name,digest]))
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        plans = list(pool.map(plan_unit,jobs))
    assert not guard and len(plans)==148 and sum(p[2] for p in plans)==3506 and sum(p[3] for p in plans)==14038
    chosen = Counter()
    for p in plans:
        chosen.update(p[4])
    atomic_json(OUT/'registered.json',dict(gt=0,clock_pin=file_sha(pin),plans={p:h for p,h,*_ in plans},
                totals=chosen,wall=perf_counter()-start))
    print('all prospective schedules sealed',dict(chosen),flush=True)


def oracle_unit(job):
    from scripts.a800_face_proxy_risk import truth

    name,digest = job
    path = Path(name)
    assert file_sha(path)==digest and not read(path)['gt']
    item = read(path)
    r = item['reference']
    d,v = r['direction'],r['video']
    model,target,md,ids,obs,base,_,_ = load_unit(d,v,r['parent'])
    dest = OUT/d/v
    stamp = dest/'sealed.json'
    if stamp.exists():
        saved = read(stamp)
        assert saved['plan']==digest and saved['oracle_uses_GT']
        for task in saved['tasks']:
            receipt = read(Path(task['folder'])/'predictions_seal.json')
            assert receipt['offline_oracle_uses_GT']
            assert all(file_sha(Path(r['prediction_path']))==r['prediction_sha256'] for r in receipt['episodes'])
        return str(dest),file_sha(stamp),saved['tasks']
    y = truth(md,target,v)
    details = {}
    tasks = []
    slots = {(f,t):i for i,(f,t) in enumerate(obs)}
    cutoff = item['cutoff']
    prefix = obs[:,0]<=cutoff
    horizon = round(2.4*FPS[target])
    for method in METHODS:
        schedule=item['schedules'][method]
        answers=[bool(y[q,slots[frame,track]]) for frame,q,track,*_ in schedule]
        out,coverage = intervention(base,obs,schedule,answers,horizon)
        end = sum(a[0]<=cutoff for a in schedule)
        early,_ = intervention(base[:,prefix],obs[prefix],schedule[:end],answers[:end],horizon)
        np.testing.assert_array_equal(early,out[:,prefix])
        folder = dest/method
        mode = method+'_PERFECT'
        seal_mask(folder,md,out.ravel(),target=target,model=model,method=mode,
                  status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(md['episodes']),
                  extra=dict(offline_oracle_uses_GT=True,schedule_sha256=digest))
        tasks.append(dict(pair=d,video=v,method=mode,folder=str(folder)))
        details[method]=dict(
            calls=len(schedule), true_answers=sum(answers), unique_queries=len({a[1] for a in schedule}),
            distinct_addresses=len({(a[1],a[2]) for a in schedule}), delayed=sum(a[0]>a[3] for a in schedule),
            delay_frames=sum(a[0]-a[3] for a in schedule), overlap_mass=sum(a[6] for a in schedule),
            visually_clear=sum(a[5]>=3 and a[6]<=.5 for a in schedule), effective_rows=int(coverage.sum()),
            recovered=int((out&~base&y).sum()), lost=int((~out&base&y).sum()),
            false_added=int((out&~base&~y).sum()), false_removed=int((~out&base&~y).sum()),
        )
    atomic_json(stamp,dict(plan=digest,tasks=tasks,details=details,original=r['parent'],oracle_uses_GT=True))
    return str(dest),file_sha(stamp),tasks


def oracle():
    pin = OUT/'registered.json'
    q = read(pin)
    assert not q['gt'] and len(q['plans'])==148
    now=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        rows=list(pool.map(oracle_unit,q['plans'].items()))
    atomic_json(OUT/'before_eval.json',dict(plan=file_sha(pin),units={p:h for p,h,_ in rows},
                tasks=[t for _,_,jobs in rows for t in jobs],wall=perf_counter()-now,oracle_uses_GT=True))
    print('perfect current answers applied and sealed for every schedule',len(rows)*len(METHODS),flush=True)


def result(tasks):
    summary = full_metrics(tasks)
    error = abs(summary['HOTA']-aggregates(tasks))
    assert error < 1e-9
    tp,fp,fn = np.zeros((3,19))
    rows=0
    by_video={}
    for task in tasks:
        path=Path(task['folder'])
        receipt=read(path/'predictions_seal.json')
        rows+=receipt['prediction_rows']
        weighted=np.zeros((2,19))
        with (path/'results/pedestrian_detailed.csv').open() as handle:
            for row in csv.DictReader(handle):
                if row['seq']!='COMBINED':
                    a,b,c,assoc=(np.array([float(row[f'{key}___{threshold}']) for threshold in range(5,100,5)])
                                 for key in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA'))
                    tp+=a
                    fp+=b
                    fn+=c
                    weighted[0]+=a*assoc
                    weighted[1]+=a+b+c
        by_video[task['video']]=weighted
    return (dict(summary, DetRe=float(100*np.mean(tp/np.maximum(tp+fn,1))), rows=rows,
                 TP50=int(tp[9]), FP50=int(fp[9]), FN50=int(fn[9])), by_video, error)


def report():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    pin = OUT/'before_eval.json'
    seal = read(pin)
    assert seal['plan']==file_sha(OUT/'registered.json') and len(seal['tasks'])==444
    assert all(file_sha(Path(p)/'sealed.json')==h for p,h in seal['units'].items())
    official_path=OUT/'official.json'
    if official_path.exists():
        official=read(official_path)
        assert official['seal']==file_sha(pin) and official['tasks']==444 and official['oracle_uses_GT']
        assert all(file_sha(Path(p)/'official_completion.json')==h for p,h in official['receipts'].items())
    else:
        start=perf_counter()
        with ProcessPoolExecutor(14) as pool:
            completed=list(pool.map(oracle_evaluate,seal['tasks']))
        official=dict(tasks=len(completed),wall=perf_counter()-start,seal=file_sha(pin),oracle_uses_GT=True,
                      receipts={path:file_sha(Path(path)/'official_completion.json') for path in completed})
        atomic_json(official_path,official)
    scores = {}
    all_cost = []
    rows = []
    scores_bootstrap={}
    errors=[]
    metrics = ('HOTA','DetA','AssA','DetRe','IDF1','IDSW','rows','TP50','FP50','FN50')
    cost_names=('calls','true_answers','unique_queries','distinct_addresses','delayed','delay_frames','overlap_mass',
                'visually_clear','effective_rows','recovered','lost','false_added','false_removed')
    for d in PAIRS:
        unit=[read(Path(p)/'sealed.json') for p in seal['units'] if Path(p).parent.name==d]
        base,_,delta=result([p['original'] for p in unit])
        errors.append(delta)
        scores[d]={'BASE':base}
        rows.append([d,'BASE',*[scores[d]['BASE'][m] for m in metrics]])
        groups=defaultdict(lambda: defaultdict(lambda: np.zeros((2,19))))
        target=PAIRS[d][1]
        for arm in METHODS:
            tasks=[t for t in seal['tasks'] if t['pair']==d and t['method']==arm+'_PERFECT']
            assert len(tasks)==len(unit)
            stats,by_video,delta=result(tasks)
            errors.append(delta)
            for video,weighted in by_video.items():
                cluster=video.rsplit('_c',1)[0] if target=='SportsMOT' else video
                groups[cluster][arm]+=weighted
            scores[d][arm]=stats
            rows.append([d,arm,*[stats[m] for m in metrics]])
            observed=Counter()
            for p in unit:
                observed.update(p['details'][arm])
            all_cost.append([d,arm,*[observed[n] for n in cost_names]])
        scores_bootstrap[d]={b:intervals(groups,'RESERVE',b,target=='KITTI-V2') for b in ('ORIGINAL','EAGER')}
        scores_bootstrap[d]['clusters']=len(groups)
    effects=[]
    for d,s in scores.items():
        r,e,o=(s[m]['HOTA'] for m in ('RESERVE','EAGER','ORIGINAL'))
        effects.append([d,e-o,r-o,r-e])
    mean=np.mean([r[1:] for r in effects],axis=0).tolist()
    gate=mean[-1]>=.3 and sum(row[2]>0 for row in effects)>=4
    out=dict(scores=scores,effects=effects,mean=mean,advance=bool(gate),cost=all_cost,
             bootstrap=scores_bootstrap,trackeval_max_reproduction_error=max(errors),
             names=cost_names,plans=file_sha(OUT/'registered.json'),seal=file_sha(pin),
             timing=dict(plan=read(OUT/'registered.json')['wall'],oracle=seal['wall'],official=official['wall']),
             no_GT_generation=True,oracle_uses_GT=True,teacher_calls=0)
    atomic_json(PUBLIC/(NAME+'.json'),out)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 在原预算到账顺序下延期核验',
        '六个方向 148 单元、3,506 表达。封存计划后才读取 GT 模拟各地址完美答复。'
        '三臂从相同历史底表出发，2.4 秒同一可见段。无新增 VLM 耗时。'
        f'晋级条件{"通过" if gate else "未通过"}。',
        table(['方向','方案',*metrics],rows),
        table(['方向','立即 − 原地址','延期 − 原地址','延期 − 立即'],effects+[['六向等权',*mean]]),
        table(['方向','原录像数','延期 − 原地址 95% CI','延期 − 立即 95% CI'],
              [[d,m['clusters'],ci(m['ORIGINAL']['ci95']),ci(m['EAGER']['ci95'])] for d,m in scores_bootstrap.items()]),
        table(['方向','方案',*cost_names],all_cost),
        '指标由官方 TrackEval 与独立 TP 加权复算。这些条件反事实使用已有开发样本，仍缺真实教师回答、部署预算到账器与递归校准。',
        '[预登记](face_deferred_gaze_protocol_20261202.md) · [机器表](face_deferred_gaze_20261202.json)',
    ])+'\n')
    print('deferred official effects',effects,'mean',mean,'advance',bool(gate),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','prepare','oracle','report'))
    name=parser.parse_args().stage
    globals()[name]()
