"""Replace redundant foveal revisits while preserving the entire paid visual clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit, logit

from scripts import a800_face_boundary_value as value
from scripts.a800_face_kitti_tracker_type import typed_candidates

OUT = value.OUT.with_name('face_revisit_spread_20261204')
ARMS = ('SPREAD', 'UNIFORM')
METHODS = ('OLD', *ARMS, 'OLD_FIXED', *(a+'_FIXED' for a in ARMS))
gaze, review, official, ledger = value.gaze, value.review, value.official, value.ledger
read, write, pin, verify = value.read, value.write, value.pin, value.verify
focus = ledger.focus
backend_code = focus.native
PRICE = focus.PAIR_TOKENS


def assignment(options, priority):
    best = None
    answer = None
    for row in product(*(tuple(x)+(-1,) for x in options)):
        moved = [k for k in row if k != -1]
        if len(set(moved)) != len(moved):
            continue
        novelty, gap = 0, 0
        for i,k in enumerate(row):
            if k != -1:
                a,b = priority[i][k]
                novelty += a
                gap += b
        key = -len(moved), -novelty, -gap, row
        if best is None or key < best:
            best, answer = key, row
    return answer


def plan_stream(key, obs, types, base, raw, roots, old, fps):
    frames = defaultdict(list)
    for row in old:
        frames[row['t']].append((row['k'], tuple(row['queries'])))
    last_seen, original_seen = {}, {}
    since = {}
    history = {arm:{} for arm in ARMS}
    output = {arm:[] for arm in ARMS}
    for t, cols in gaze.by_frame(obs).items():
        here = {int(obs[j,1]): j for j in cols}
        for k in here:
            if last_seen.get(k) != t-1:
                since[k] = t
            last_seen[k] = t
        if t not in frames:
            continue
        present = list(dict.fromkeys(k for k,_ in frames[t]))
        protected = set(roots.get(t,{}))
        slots = []
        for slot,(old_id, qids) in enumerate(frames[t]):
            previous = original_seen.get(old_id, -10_000)
            allowed = previous >= since[old_id] and t-previous <= fps
            candidates = [k for k in here if k not in present and types[here[k]] == types[here[old_id]]
                          and all((q,k) not in protected for q in qids)] if allowed else []
            slots.append(candidates)
            original_seen[old_id] = t
        for arm in ARMS:
            memo = history[arm]
            priorities = []
            for slot, ((_,qids), choices) in enumerate(zip(frames[t],slots,strict=True)):
                row = {}
                for k in choices:
                    if arm == 'SPREAD':
                        start = max(t-10*fps,since[k])
                        novelty = sum(memo.get((q,k),-10_000) < start for q in qids)
                        col = here[k]
                        gap = float(np.abs(base[np.asarray(qids),col]-expit(raw[np.asarray(qids),col])).sum())
                    else:
                        tag = f'{key}/{t}/{slot}/{k}/uniform'.encode()
                        novelty, gap = int.from_bytes(sha256(tag).digest()[:8], 'big'), 0
                    row[k] = novelty,gap
                priorities.append(row)
            chosen = assignment(slots, priorities)
            for slot,((old_id,qids), new_id) in enumerate(zip(frames[t],chosen,strict=True)):
                k = old_id if new_id == -1 else new_id
                assert all((q,k) not in protected for q in qids)
                fresh = sum(memo.get((q,k),-10_000) < max(t-10*fps,since[k]) for q in qids)
                output[arm].append(dict(t=t,k=k,source_k=old_id,queries=list(qids),
                                        moved=(k!=old_id),slot=slot,fresh=fresh))
                for q in qids:
                    memo[q,k] = t
    assert all(len(s)==len(old) for s in output.values())
    assert sum(x['moved'] for x in output['SPREAD'])==sum(x['moved'] for x in output['UNIFORM'])
    return output


def contract():
    assert assignment([[1,2],[1]], [{1:(10,0),2:(1,0)}, {1:(8,0)}])==(2,1)
    assert assignment([[],[]], [{},{}])==(-1,-1)
    obs = np.array([[t,k] for t in (1,2,3,6) for k in (1,2,3)])
    m = np.zeros((2,len(obs)))
    rows = [dict(t=t,k=1,queries=[0,1]) for t in (1,2,3,6)]
    full = plan_stream('TEST',obs,np.ones(len(obs)),m>0,m,{2:{(1,2):1.}},rows,5)
    assert [x['k'] for x in full['SPREAD']]==[1,3,2,1]
    prefix = obs[:,0]<=2
    short = plan_stream('TEST',obs[prefix],np.ones(prefix.sum()),m[:,prefix]>0,m[:,prefix],
                        {2:{(1,2):1.}},rows[:2],5)
    assert all(short[a]==full[a][:2] for a in ARMS)
    focus.contract()
    print('PASS same-frame maximum move assignment, roots, gap protection and prefix',flush=True)


def setup(key, backbone):
    line, f, c = backbone
    return value.prepare_stream(dict(line,key=key),f,c)


def plan_unit(job):
    guard = gaze.generation_guard()
    key, basis = job
    _,md,obs,base,raw,_,_,fps,books,roots,mid = setup(key,basis)
    v = key.split('/')[1]
    types,_ = typed_candidates(md['videos'][v])
    old = sorted(books['focus'].values(),key=lambda r:(r['t'],r['k']))
    plan = plan_stream(key,obs,types,base,raw,roots,old,fps)
    head = obs[:,0]<=mid
    trimmed = plan_stream(key,obs[head],types[head],base[:,head],raw[:,head],roots,
                           [r for r in old if r['t']<=mid],fps)
    assert all(trimmed[a]==[r for r in plan[a] if r['t']<=mid] for a in ARMS)
    assert len({(r['t'],r['k']) for r in old})==len(old)
    cost = {}
    for a,rows in plan.items():
        for new, prior in zip(rows,old,strict=True):
            assert (new['t'],new['source_k'],new['queries'])==(prior['t'],prior['k'],prior['queries'])
        n = sum(r['moved'] for r in rows)
        cost[a] = dict(slots=len(old), moved=n, assigned=PRICE*len(old), new_visual=PRICE*n,
            fresh=sum(r['fresh'] for r in rows), distinct_ids=len({r['k'] for r in rows}),
            distinct_pairs=len({(q,r['k']) for r in rows for q in r['queries']}))
    assert not guard
    p = OUT/'plan'/key/'sealed.json'
    write(p,dict(key=key, basis=basis, mid=mid, schedules=plan, cost=cost, prefix=True, GT_open_attempts=0))
    print('PLAN',key,cost,flush=True)
    return key,pin(p)


def plan():
    guard = gaze.generation_guard()
    a = ledger.AUDIT/'RESULT.json'
    s = ledger.focus.OUT/'confirm'/'tracking'/'before_GT.json'
    c = ledger.crop.OUT/'tracking'/'before_GT.json'
    fs,cs = map(ledger.sources,(s,c))
    rows = read(a)['units']
    jobs = [(k,[v,fs[k],cs[k]]) for k,v in sorted(rows.items()) if k[:2] in ('C2','C5')]
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(plan_unit,jobs))
    assert not guard and len(units)==8
    audits = [verify(v)['cost'] for v in units.values()]
    assert sum(x['SPREAD']['slots'] for x in audits)==1277
    write(OUT/'plan.json',dict(units=units,sources=dict(map(pin,(a,s,c,OUT/'PROTOCOL.md'))), GT_open_attempts=0))


def views_for(im, coords, track, t, obs, fps):
    times = obs[track,0]
    at = int(np.searchsorted(times,t))
    assert times[at]==t
    stride = max(1,fps//5)
    centers = []
    times_read = []
    for j in range(at,-1,-1):
        before = int(times[j])
        gap = t-before
        if at-j!=gap or gap>fps:
            break
        if gap%stride==0:
            x,y,w,h = coords[track[j]]
            centers.append([x+w/2,y+h/2])
            times_read.append(before)
    views = focus.views(im,coords[track[at]],list(reversed(centers)))
    return views['CLEAN'],views['FOCUS'],times_read


def measure(rows, meta, teacher):
    import torch

    key, target, md = meta
    v = key.split('/')[1]
    bank = md['videos'][v]
    coords = np.asarray([x.split(',')[2:6] for x in bank['lines']],float)
    obs = np.asarray(bank['observations'])
    fps = review.archive.FPS[target]
    tracks = focus.lifetime.tracks(obs)
    backend = teacher.backend
    result = []
    costs = Counter()
    parity = []
    start = perf_counter()
    for row in rows:
        if not row['moved']:
            continue
        t,k = row['t'],row['k']
        frame = Path(bank['image_root'])/f'{t:06d}.png'
        step = perf_counter()
        with Image.open(frame) as image:
            clean,foil,used = views_for(image.convert('RGB'),coords,tracks[k],t,obs,fps)
        assert max(used)==t and min(used)>=t-fps
        costs['render'] += perf_counter()-step
        q = row['queries']
        prompts = [focus.PROMPT.format(sentence=md['episodes'][i]['query_text']) for i in q]
        step = perf_counter()
        branches = [backend_code.branch_data(backend,images,prompts) for images in (clean,foil)]
        torch.cuda.synchronize()
        costs['prepare'] += perf_counter()-step
        step = perf_counter()
        probs,paid = backend_code.forward(backend,branches)
        torch.cuda.synchronize()
        costs['forward_seconds'] += perf_counter()-step
        assert paid['visual']==PRICE and len(q)==8 and len(probs)==16
        costs.update(forward=1,visual=paid['visual'],language=paid['language'],answers=len(probs))
        if len(result)<2:
            reference = backend.forward([clean]*8+[foil]*8,prompts+prompts)
            parity.extend(abs(x-y['yes_probability_fp32']) for x,y in zip(probs,reference,strict=True))
            costs.update(audit_steps=1,audit_logical_queries=len(reference),
                         audit_seconds=reference[0]['batch_forward_seconds'])
        result.append(dict(t=t,k=k,slot=row['slot'],queries=q,clean=probs[:8],foil=probs[8:],
                           clean_sha=backend_code.images_sha(clean),foil_sha=backend_code.images_sha(foil),
                           max_input_frame=t,trail=used,expense=paid))
        backend.check_versions()
    costs['wall'] = perf_counter()-start
    return result,costs,parity


def run_worker(gpu):
    import torch
    from scripts.a800_face_causal_pareto_kd import configure

    p = OUT/'plan.json'
    admit = read(OUT/'admission.json')
    assert admit['plan']==list(pin(p))
    guard = gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    teacher = backend_code.native.IncrementalTeacher(backend_code.native.cold.kd.ROOT,[],
                 OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    backend_code.packed.FP32_HEAD = True
    result = {}
    for key in admit['jobs'][gpu]:
        src = read(p)['units'][key]
        info = verify(src)
        assert not info['GT_open_attempts']
        target = gaze.PAIRS[key[:2]][1]
        md = gaze.subset_metadata(target,key.split('/')[1])
        answer = {}
        trial_order = ARMS if key.startswith('C2/') else ARMS[::-1]
        for arm in trial_order:
            rows,costs,audit = measure(info['schedules'][arm],(key,target,md),teacher)
            assert len(rows)==info['cost'][arm]['moved']
            assert costs['visual']==info['cost'][arm]['new_visual']
            answer[arm] = dict(answers=rows,cost=costs,parity=audit)
        f = OUT/'evidence'/key/'sealed.json'
        write(f,dict(key=key,plan=src,arms=answer,physical_gpu=gpu,GT_open_attempts=0))
        result[key] = pin(f)
        print('PAID',key,{a:{k:x for k,x in v['cost'].items() if k in ('forward','visual','wall')} for a,v in answer.items()},flush=True)
    report = teacher.close()
    assert report['teacher_weight_sha256']==backend_code.EXPECTED_WEIGHT_SHA
    assert report['backend_unmodified'] and not report['cache_hits'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=result,teacher=report,
          peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))


def launch():
    tick = perf_counter()
    p = OUT/'plan.json'
    plan = read(p)
    assert not plan['GT_open_attempts']
    assert all(focus.sha(f)==h for f,h in plan['sources'].items())
    snapshots = backend_code.native.cold.snapshot()
    admitted = [k for k,r in sorted(snapshots.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
                if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert admitted
    work = {k: sum(z['moved'] for z in verify(x)['cost'].values()) for k,x in plan['units'].items()}
    jobs = {g:[] for g in admitted}
    allocated = dict.fromkeys(admitted,0)
    for k in sorted(work,key=lambda k:(-work[k],k)):
        device = min(admitted,key=allocated.__getitem__)
        allocated[device] += max(work[k],1)
        jobs[device].append(k)
    queues = {k:v for k,v in jobs.items() if v}
    write(OUT/'admission.json',dict(plan=pin(p),resources=snapshots,jobs=queues,process_memory_fraction=.22))
    print('ADMITTED',allocated,queues,flush=True)

    def call(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_revisit_spread','worker',str(g)],
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,
                            stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(len(queues)) as pool:
        list(pool.map(call,queues))
    reports = [pin(OUT/f'worker_{g}.json') for g in queues]
    units = {}
    comparison = []
    totals = defaultdict(Counter)
    for p in reports:
        data = verify(p)
        assert not data['GT_open_attempts']
        units.update(data['units'])
        for k,x in data['units'].items():
            z = verify(x)
            assert z['plan']==plan['units'][k] and not z['GT_open_attempts']
            for arm,r in z['arms'].items():
                comparison.extend(r['parity'])
                totals[arm].update(r['cost'])
    assert set(units)==set(plan['units'])
    p99 = float(np.quantile(comparison,.99))
    assert p99<=.075
    assert totals['SPREAD']['visual']==totals['UNIFORM']['visual']
    write(OUT/'evidence.json',dict(units=units,reports=reports,totals=totals,parity_p99=p99,
           wall=perf_counter()-tick,GT_open_attempts=0))
    print('SEALED REAL REVISIT ANSWERS',dict(totals),p99,flush=True)


def readout(obs,base,raw,roots,attrs,fps,tape):
    where = focus.lifetime.tracks(obs)
    channels = tuple(np.zeros(len(obs),np.int8) for _ in range(3))
    links = focus.lifetime.scopes(obs,tape,roots,channels,attrs,fps)
    signs = np.zeros(base.shape,np.int8)
    for _,q,k,p,lo,hi,*_ in links:
        signs[q,where[k][lo:hi]] = review.label(p)
    native = np.where(signs!=0,signs>0,base)
    out = base.copy()
    for t,cols in gaze.by_frame(obs).items():
        direct = defaultdict(set)
        for q,k in roots.get(t,{}):
            direct[q].add(k)
        for q in np.flatnonzero(signs[:,cols].any(1)):
            lock = np.isin(obs[cols,1],list(direct[q]))
            out[q,cols] = review.atoms.transfer_count(base[q,cols],lock,signs[q,cols],base[q,cols],
                                                     raw[q,cols],obs[cols,1])
        np.testing.assert_array_equal(out[:,cols].sum(1),base[:,cols].sum(1))
    return native,out


def decode_unit(stamp):
    guard = gaze.generation_guard()
    entry = verify(stamp)
    p = verify(entry['plan'])
    key = p['key']
    d,v = key.split('/')
    f,md,obs,base,raw,attrs,_,fps,books,roots,mid = setup(key,p['basis'])
    changed = {a:{(r['t'],r['slot']):r for r in entry['arms'][a]['answers']} for a in ARMS}
    cut = obs[:,0]<=mid
    out = OUT/'tracking'/'masks'/key
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=f['pins']['BASE'])
    tasks = {'BASE':f['tasks']['BASE']}
    baseline = tasks['BASE']
    for a in ('OLD',*ARMS):
        tape = []
        if a=='OLD':
            rows0 = sorted(books['focus'].values(),key=lambda r:(r['t'],r['k']))
            rows = [dict(t=r['t'],k=r['k'],source_k=r['k'],queries=r['queries'],moved=False) for r in rows0]
        else:
            rows = p['schedules'][a]
        if a!='OLD':
            assert len(changed[a])==sum(r['moved'] for r in rows)
        for row in rows:
            t,k = row['t'],row['k']
            if row['moved']:
                fresh = changed[a][t,row['slot']]
                assert (fresh['t'],fresh['k'],fresh['queries'])==(t,k,row['queries'])
                clean = logit(np.clip(fresh['clean'],1e-6,1-1e-6))
                foil = logit(np.clip(fresh['foil'],1e-6,1-1e-6))
                scores = expit(2*clean-foil)
            else:
                b = books['focus'][t,k]
                assert b['queries']==row['queries']
                scores = focus.scores(b)['FOCUS_VCD']
            tape.extend((t,q,k,float(z)) for q,z in zip(row['queries'],scores,strict=True))
        full = readout(obs,base,raw,roots,attrs,fps,tape)
        early = readout(obs[cut],base[:,cut],raw[:,cut],roots,attrs,fps,[r for r in tape if r[0]<=mid])
        for name,x,y in zip((a,a+'_FIXED'),full,early,strict=True):
            np.testing.assert_array_equal(x[:,cut],y)
            if name=='OLD':
                past = f['tasks']['FOCUS_VCD']
                np.testing.assert_array_equal(x,official.fair.source_mask(past,f['pins']['FOCUS_VCD'],md))
                tasks[name] = past
            else:
                tasks[name] = official.compact.save_mask(out/name,md,x.ravel(),card,name,baseline)
    assert not guard
    print('SEALED',key,flush=True)
    return official.seal(out,dict(key=key,tasks=tasks,audit=dict(prefix=True,costs=p['cost'],counts={},
                                                             source=stamp,plan=entry['plan'])))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    a = OUT/'evidence.json'
    p = OUT/'plan.json'
    e = read(a)
    assert not e['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(decode_unit,e['units'].values()))
    assert not guard and len(units)==8
    write(OUT/'tracking'/'before_GT.json',dict(units=units,totals=dict(videos=8,queries=1724),
            sources=dict(map(pin,(a,p,OUT/'PROTOCOL.md'))),seconds=perf_counter()-start,GT_open_attempts=0))


def evaluate():
    ledger.canonical_oracle()
    folder = OUT/'tracking'
    r = official.evaluate(folder,methods=METHODS,expected_units=8,
                          comparisons=[('SPREAD','OLD'),('SPREAD','UNIFORM')],
                          aggregate_existing=(folder/'official_receipts.json').exists())
    m = r['metrics']['native']
    gate = all(x['SPREAD']['HOTA']>max(x[a]['HOTA'] for a in ('OLD','UNIFORM')) and
               x['SPREAD_FIXED']['HOTA']>max(x[a]['HOTA'] for a in ('OLD_FIXED','UNIFORM_FIXED'))
               for x in m.values())
    print('OFFICIAL', {d:{a:x['HOTA'] for a,x in z.items()} for d,z in m.items()},'gate',gate,flush=True)
    write(OUT/'RESULT.json',dict(result=r, gate=gate, predictions=pin(folder/'before_GT.json')))


def live_quality(stamp):
    from scripts.a800_face_proxy_risk import truth

    r = verify(stamp)
    p = verify(r['plan'])
    key = p['key']
    d,v = key.split('/')
    target = gaze.PAIRS[d][1]
    _,md,obs,base,_,_,_,_,books,_,_ = setup(key,p['basis'])
    matched = truth(md,target,v)
    where = {(int(t),int(k)): j for j,(t,k) in enumerate(obs)}
    results = {}
    for arm in ARMS:
        old_plan = {(x['t'],x['slot']):x for x in p['schedules'][arm]}
        scores = Counter()
        for sample in r['arms'][arm]['answers']:
            t,k = sample['t'],sample['k']
            parent = old_plan[t,sample['slot']]
            archive = books['focus'][t,parent['source_k']]
            assert sample['queries']==archive['queries']==parent['queries']
            old_p = focus.scores(archive)['FOCUS_VCD']
            new_p = expit(2*logit(np.clip(sample['clean'],1e-6,1-1e-6))-
                          logit(np.clip(sample['foil'],1e-6,1-1e-6)))
            a,b = where[t,parent['source_k']],where[t,k]
            for q,x,z in zip(sample['queries'],old_p,new_p,strict=True):
                ya,yb = bool(matched[q,a]),bool(matched[q,b])
                scores.update(questions=1, old_GT_positive=ya,new_GT_positive=yb,
                              separating_pair=int(ya!=yb),
                              pair_correct=(float((x>z)==ya) if x!=z else .5) if ya!=yb else 0.,
                              old_missed=int(ya and not base[q,a]),new_missed=int(yb and not base[q,b]),
                              old_recovered=int(ya and not base[q,a] and x>=.90),
                              new_recovered=int(yb and not base[q,b] and z>=.90),
                              old_false=int(not ya and base[q,a]),new_false=int(not yb and base[q,b]),
                              old_rejected_false=int(not ya and base[q,a] and x<=.10),
                              new_rejected_false=int(not yb and base[q,b] and z<=.10))
        results[arm] = scores
    return key,results


def quality():
    ledger.canonical_oracle()
    predictions = OUT/'tracking'/'before_GT.json'
    evidence = OUT/'evidence.json'
    assert read(predictions)['sources'][str(evidence)]==focus.sha(evidence)
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(live_quality,read(evidence)['units'].values()))
    out = defaultdict(lambda: defaultdict(Counter))
    for key, row in units.items():
        for a,x in row.items():
            out[key[:2]][a].update(x)
    write(OUT/'QUALITY.json',dict(offline=True,scope=pin(predictions),evidence=pin(evidence),
                                  units=units,directions=out))
    print('POST-SEAL COMPARATIVE QUALITY',dict(out),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','plan','launch','worker','generate','evaluate','quality'))
    parser.add_argument('gpu',nargs='?')
    a = parser.parse_args()
    if a.stage=='worker':
        run_worker(a.gpu)
    else:
        globals()[a.stage]()
