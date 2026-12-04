"""Measure broad causal membership under the existing object fixation budget."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from flex_uda.teacher import peripheral_foveal_views as views
from scripts import a800_face_wide_query_live as live
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_wide_shared_tape_controls import project

NAME = 'face_object_census_20261204'
MODULE = 'scripts.a800_face_object_census'
OUT = Path('/dev/shm') / NAME
PROTOCOL = live.PUBLIC / (NAME + '_PROTOCOL.md')
clock, archive, gaze, official, tree = live.clock, live.archive, live.gaze, live.clock.official, live.tree
read, write, sha = live.read, live.write, live.sha
PRIMARY = ('POINT','HOLD','PAIRED','RSI')
METHODS = (*PRIMARY,'RSI_AT_BASE','BASE_AT_RSI')
PILOT = {'C1/dancetrack0004','C3/v_00HRwkvvjtQ_c001'}
KITTI = {'C2','C5'}


def pin(path):
    return [str(path),sha(path)]


def verified(p):
    path,h = p
    path = Path(path)
    assert sha(path) == h
    return read(path)


def route_signature(text, look):
    route, tags = views.classify_semantic_cortical_route(text,look)
    return route, bool(tags['ent'] > 0) if route == 'DORSAL_EGO_KINEMATIC' else False


def select(paid, episode_types, detected_types, signatures):
    same_frame = defaultdict(set)
    for frame,q,track,*_ in paid:
        same_frame[frame,track].add(q)
    result = []
    for i,(frame,q,track,view,*_) in enumerate(paid):
        if i % 4:
            continue
        typed = detected_types[frame,track]
        if typed != episode_types[q]:
            continue
        groups = signatures[view]
        available = [j for j,(kind,route) in enumerate(zip(episode_types,groups,strict=True))
                     if kind == typed and route == groups[q] and j not in same_frame[frame,track]]
        if available:
            result.append([i,available])
    return result


def plan():
    guard = gaze.generation_guard()
    tree.contract()
    contract()
    parent = live.OUT/'plan.json'
    registration = read(parent)
    assert len(registration['units']) == 10 and not registration['GT_open_attempts']
    units, costs = {}, defaultdict(Counter)
    start = perf_counter()
    for p,h in registration['units'].items():
        old = verified((p,h))
        key = old['key']
        d,v = key.split('/')
        assert d in KITTI or key in PILOT
        z = verified(old['src'])
        target = gaze.PAIRS[d][1]
        md = gaze.subset_metadata(target,v)
        obs = np.asarray(md['videos'][v]['observations'])
        if d in KITTI:
            types = typed_candidates(md['videos'][v])[0]
            et = [intent(e['query_text'])[0] for e in md['episodes']]
        else:
            types = np.ones(len(obs),int)
            et = [1]*len(md['episodes'])
        paid = z['paid']
        track_types = dict(zip(map(tuple,obs),types,strict=True))
        signatures = {view:[route_signature(x['query_text'],view) for x in md['episodes']]
                      for view in sorted({b[3] for b in paid})}
        selected = select(paid,et,track_types,signatures)
        prefix = [r for r in paid if r[0] <= old['mid']]
        assert select(prefix,et,track_types,signatures) == [r for r in selected if r[0] < len(prefix)]
        row = dict(old,selected=selected,refs=[p,h])
        dest = OUT/'plans'/d/(v+'.json')
        write(dest,row)
        units[str(dest)] = sha(dest)
        costs[d].update(calls=old['calls'],tokens=old['tokens'],queries=old['queries'],
                        replacements=len(selected),new_queries=sum(len(q) for _,q in selected))
    assert not guard and len(units) == 10
    totals = {k:sum(r[k] for r in costs.values()) for k in ('calls','tokens','queries','replacements','new_queries')}
    write(OUT/'plan.json',dict(units=units,totals=totals,costs=costs,protocol=sha(PROTOCOL),
                               previous=pin(parent),seconds=perf_counter()-start,GT_open_attempts=0))
    print('OBJECT QUERY PLAN',dict(costs),flush=True)


def acquire(file, proof, teacher, guard):
    begin = perf_counter()
    job = verified((file,proof))
    key = job['key']
    d,v = key.split('/')
    root = OUT/'evidence'/key
    seal,payload = root/'sealed.json',root/'scores.json'
    if seal.exists():
        old = read(seal)
        assert old['plan'] == proof and old['scores'] == sha(payload) and not old['GT_open_attempts']
        return
    z,book = verified(job['src']),verified(job['book'])
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    video = md['videos'][v]
    boxes = np.array([line.split(',')[2:6] for line in video['lines']],float)
    history = []
    spec = dict(target=target,video_id=v,image_root=video['image_root'],observations=history,image_offset=0,
                extension='.jpg' if target=='SportsMOT' else '.png',
                delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    backend = teacher.backend
    cost,err,answers,checks,timing = Counter(),[],[],{},[]
    last = 0
    for i,options in job['selected']:
        prep = perf_counter()
        f,q,k,look,reference = z['paid'][i]
        through = np.searchsorted(obs[:,0],f,side='right')
        if through != last:
            history.extend(dict(frame_id=int(t),track_id=int(k0),bbox_xywh=box.tolist())
                           for (t,k0),box in zip(obs[last:through],boxes[last:through],strict=True))
            teacher.set_videos([spec])
            last = through
        key0,pictures,prompt,info = clock.prepare_for(teacher,md,v,target,f,k,look,q)
        causal = info['clip']['causal_frames']
        assert key0 == book[i]['key'] and causal == book[i]['causal_frames'] and max(causal) <= f
        size = teacher.views.frame((target,v),f)[0].size
        template = teacher.prompts['official_single']
        assert live.prompt_for(info,md['episodes'][q],size,template) == (key0,prompt)
        extra = [live.prompt_for(info,md['episodes'][j],size,template) for j in options]
        route = route_signature(md['episodes'][q]['query_text'],look)
        if route not in checks:
            kx,_,px,ci = clock.prepare_for(teacher,md,v,target,f,k,look,options[-1])
            assert extra[-1] == (kx,px) and ci['input']['visual'] == info['input']['visual']
            assert ci['clip']['causal_frames'] == causal
            checks[route] = dict(slot=i,visual_sha=info['input']['visual'],key=kx)
        cost['prepare_seconds'] += perf_counter()-prep
        packed = tree.timed(backend,'TREE',pictures,[prompt,*[p for _,p in extra]])
        assert len(packed['p']) == len(options)+1
        err.append(abs(packed['p'][0] - reference))
        if i % 64 == 0:
            audit = tree.timed(backend,'TREE',pictures,[prompt])
            cost.update(audit_forwards=1,audit_visual_tokens=audit['visual_tokens'],audit_seconds=audit['seconds'])
            assert audit['visual_tokens'] == packed['visual_tokens']
            timing.append(dict(slot=i,group=packed['seconds'],single=audit['seconds'],
                               difference=abs(packed['p'][0]-audit['p'][0])))
        cost.update(calls=1,tokens=packed['visual_tokens'],new_queries=len(options),score_seconds=packed['seconds'],
                    language_tokens=packed['language_tokens'])
        answers.append(dict(t=f,q=q,track=k,slot=i,frames=causal,probabilities=[
            [q,packed['p'][0]],*[[j,p] for j,p in zip(options,packed['p'][1:],strict=True)]]))
    assert not guard and len(answers) == len(job['selected'])
    assert cost['new_queries'] == sum(len(x[1]) for x in job['selected'])
    backend.check_versions()
    write(payload,answers)
    write(seal,dict(plan=proof,scores=sha(payload),errors=err,cost=dict(cost),checks=list(checks.values()),
                    parity_audit=timing,wall=perf_counter()-begin,peak=torch.cuda.max_memory_allocated(),
                    GT_open_attempts=0))
    print('OBJECT ANSWERS',job['key'],dict(cost),flush=True)


def side(p):
    return 1 if p >= .9 else -1 if p <= .1 else 0


def output(obs, base, paid, answers, fps, trace=None):
    results = {name:base.copy() for name in PRIMARY}
    events, roots = defaultdict(dict), defaultdict(dict)
    for t,q,k,_,p in paid:
        roots[t][q,k] = p
    for r in answers:
        for q,p in r['probabilities']:
            if q != r['q']:
                assert (q,r['track']) not in roots[r['t']]
                events[r['t']][q,r['track']] = p
    latest, confirmed, state = {}, {}, defaultdict(dict)
    totals = Counter()
    last = None
    for t,cols in gaze.by_frame(obs).items():
        where = {int(obs[j,1]):j for j in cols}
        direct = roots.get(t,{})
        fresh = events.get(t,{})
        latest = {u:r for u,r in latest.items() if u[1] in where and last == t-1 and t-r[0] < fps}
        confirmed = {u:r for u,r in confirmed.items() if u[1] in where and last == t-1 and t-r[0] < fps}
        # Compare the latest strictly earlier extra answer against the new independent root.
        feedback = []
        for pair,p in direct.items():
            if pair in latest:
                old_t,before = latest[pair]
                sign = side(before)
                if sign and t-old_t >= fps/4:
                    feedback.append((sign,pair[1],p if sign > 0 else 1-p))
                    if trace is not None:
                        trace.append((old_t,t,*pair,before,p))
            latest.pop(pair,None)
        for pair,p in direct.items():
            confirmed[pair] = (t,side(p),False)
        for pair,p in fresh.items():
            sign = side(p)
            old = confirmed.get(pair)
            repeat = bool(sign and old and old[1] == sign and (old[2] or t-old[0] >= fps/4))
            # Several nearly adjacent concordant votes are still a single observation.
            consecutive = old[0] if old and old[1] == sign and not repeat else t
            confirmed[pair] = (consecutive,sign,repeat)
            latest[pair] = (t,p)
        for pair,(at,p) in latest.items():
            q,k = pair
            sign = side(p)
            if not sign:
                continue
            idx = where[k]
            value = sign > 0
            results['HOLD'][q,idx] = value
            if at == t:
                results['POINT'][q,idx] = value
            repeat = confirmed.get(pair,(0,0,False))[2]
            if repeat:
                results['PAIRED'][q,idx] = value
            info = state[sign]
            n,y = info.get(None,(0,0.))
            n0,y0 = info.get(k,(0,0.))
            if repeat or (n-n0 >= 8 and (2+y-y0)/(4+n-n0) >= .75):
                results['RSI'][q,idx] = value
        for sign,k,r in feedback:
            info = state[sign]
            for key in (None,k):
                n,y = info.get(key,(0,0.))
                info[key] = (n+1,y+r)
            totals.update({f'{sign}_confirmations':1,f'{sign}_correct_mass':r})
        last = t
    return results,dict(totals)


def contract():
    obs = np.array([[t,1] for t in (0,1,2,3,4,6)])
    base = np.ones((2,len(obs)),bool)
    paid = [(0,0,1,'CROP',.85)]
    rows = [dict(t=t,q=0,track=1,probabilities=[[0,.8],[1,p]]) for t,p in ((0,.05),(1,.05),(3,.04))]
    a,_ = output(obs,base,paid,rows,8)
    np.testing.assert_array_equal(a['POINT'][1],[False,False,True,False,True,True])
    np.testing.assert_array_equal(a['HOLD'][1],[False,False,False,False,False,True])
    np.testing.assert_array_equal(a['PAIRED'][1],[True,True,True,False,False,True])
    prefix,_ = output(obs[:4],base[:,:4],paid,rows,8)
    for k in a:
        np.testing.assert_array_equal(a[k][:,:4],prefix[k])
    print('PASS same-frame lock, absolute thresholds, spaced confirmations and causality',flush=True)


def prediction(item):
    guard = gaze.generation_guard()
    file,digest = item
    p = Path(file)
    obs_receipt = verified((p,digest))
    d,v = p.parent.parent.name,p.parent.name
    unit = verified((OUT/'plans'/d/(v+'.json'),obs_receipt['plan']))
    z = verified(unit['src'])
    _,_,_,target,md,obs,base,raw = archive.bank(z['unit'])
    answers = verified((p.with_name('scores.json'),obs_receipt['scores']))
    old = z['paid']
    fps = archive.FPS[target]
    masks,feedback = output(obs,base,old,answers,fps)
    mid = unit['mid']
    visible = obs[:,0] <= mid
    prior,_ = output(obs[visible],base[:,visible],[r for r in old if r[0] <= mid],
                     [r for r in answers if r['t'] <= mid],fps)
    for k in masks:
        np.testing.assert_array_equal(masks[k][:,visible],prior[k])
    protect = np.zeros_like(base)
    addresses = {tuple(obs[i]):i for i in range(len(obs))}
    for t,q,k,*_ in old:
        protect[q,addresses[t,k]] = True
    # Operational order keeps membership edits while borrowing the per-frame count.
    rsi = masks['RSI']
    rank_a = operational_order(raw,rsi,obs)
    rank_b = operational_order(raw,base,obs)
    masks.update(RSI_AT_BASE=project(rank_a,base,protect,obs),
                 BASE_AT_RSI=project(rank_b,rsi,protect,obs))
    for k,mask in masks.items():
        np.testing.assert_array_equal(mask[protect],base[protect])
    src = live.OUT/'before_GT.json'
    old_seal = read(src)
    key = f'{d}/{v}'
    original = live.OUT/'predictions'/key/'sealed.json'
    x = verified((original,old_seal['units'][str(original)]))
    assert x['pins']['BASE'] == z['unit']['seal_sha256']
    assert sha(official.stamp_for(x['tasks']['HOLD'])) == x['pins']['HOLD']
    tasks = dict(BASE=z['unit']['task'],WIDE=x['tasks']['HOLD'])
    root = OUT/'predictions'/key
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=z['unit']['seal_sha256'])
    for k,mask in masks.items():
        tasks[k] = (tasks['BASE'] if np.array_equal(mask,base) else
                    official.compact.save_mask(root/k,md,mask.ravel(),card,k,tasks['BASE']))
    assert not guard
    return official.seal(root,dict(key=key,tasks=tasks,audit=dict(feedback=feedback,cost=obs_receipt['cost'],
                           delta={k:int((a!=base).sum()) for k,a in masks.items()}),inputs=digest))


def predict():
    guard = gaze.generation_guard()
    t = perf_counter()
    p = OUT/'evidence_seal.json'
    e = read(p)
    assert e['passed'] and len(e['units']) == 10 and not e['GT_open_attempts']
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(prediction,e['units'].items()))
    assert not guard and len(units) == 10
    write(OUT/'before_GT.json',dict(units=units,sources=dict([pin(p),pin(PROTOCOL)]),
                                    totals=read(OUT/'plan.json')['totals'],
                                    seconds=perf_counter()-t,GT_open_attempts=0))
    print('OBJECT ROSTERS SEALED',len(units),flush=True)


def check_feedback_unit(item):
    guard = gaze.generation_guard()
    sealed = verified(item)
    d,v = sealed['key'].split('/')
    fitting = OUT/'evidence'/d/v
    receipt = verified((fitting/'sealed.json',sealed['inputs']))
    plan_path = OUT/'plans'/d/(v+'.json')
    plan = verified((plan_path,receipt['plan']))
    z = verified(plan['src'])
    _,_,_,target,md,obs,base,_ = archive.bank(z['unit'])
    scores = verified((fitting/'scores.json',receipt['scores']))
    trace = []
    masks,stats = output(obs,base,z['paid'],scores,archive.FPS[target],trace=trace)
    for arm,bits in masks.items():
        stored = official.fair.source_mask(sealed['tasks'][arm],sealed['pins'][arm],md)
        np.testing.assert_array_equal(stored,bits)
    assert not guard
    f = OUT/'feedback_addresses'/d/(v+'.json')
    write(f,dict(key=sealed['key'],rows=trace,source=item,GT_open_attempts=0))
    return sealed['key'],stats,pin(f)


def feedback():
    guard = gaze.generation_guard()
    p = OUT/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts']
    with ProcessPoolExecutor(10) as pool:
        rows = list(pool.map(check_feedback_unit,z['units'].items()))
    assert len(rows) == 10 and not guard
    counts = defaultdict(Counter)
    for key,c,_ in rows:
        counts[key.split('/')[0]].update(c)
    write(OUT/'feedback_addresses_seal.json',dict(units={k:ref for k,_,ref in rows},
                source=pin(p),GT_open_attempts=0))
    write(OUT/'feedback_sign.json',dict(masks_identical=True,source=pin(p),
                units={k:c for k,c,_ in rows},by_direction=counts,GT_open_attempts=0))
    print('SIGNED FEEDBACK WITH BYTE-IDENTICAL MASKS',dict(counts),flush=True)


def feedback_truth():
    from scripts.a800_face_proxy_risk import truth

    p = OUT/'feedback_addresses_seal.json'
    book = read(p)
    assert not book['GT_open_attempts'] and book['source'] == pin(OUT/'before_GT.json')
    result = defaultdict(lambda:defaultdict(Counter))
    for ref in book['units'].values():
        unit = verified(ref)
        assert not unit['GT_open_attempts']
        d,v = unit['key'].split('/')
        if not unit['rows']:
            continue
        target = gaze.PAIRS[d][1]
        meta = gaze.subset_metadata(target,v)
        observed = {tuple(x):i for i,x in enumerate(meta['videos'][v]['observations'])}
        labels = truth(meta,target,v)
        for origin,t,q,k,prior,new in unit['rows']:
            assert origin < t and side(prior)
            y0 = bool(labels[q,observed[origin,k]])
            y = bool(labels[q,observed[t,k]])
            yes = side(prior) > 0
            row = result[d]['YES' if yes else 'NO']
            row.update(n=1,soft_agreement=new if yes else 1-new,hard_agreement=(new >= .5) == yes,
                       matched_anchor=yes == y0,matched_followup=yes == y,GT_switch=y0 != y,
                       agrees_but_wrong=(new >= .5) == yes and yes != y)
    write(OUT/'feedback_truth.json',dict(scope=pin(p),by_direction=result,
                shared_candidate_protocol='sealed IoU .5 one-to-one',offline_diagnostic=True))
    print('TEACHER AGREEMENT AND GT ON IDENTICAL FOLLOW-UPS',dict(result),flush=True)


def attribution(item):
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_packed_clock_reach import support

    path,h = item
    unit = verified((path,h))
    assert not unit['GT_open_attempts']
    d,v = unit['key'].split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    masks = {a:official.fair.source_mask(task,unit['pins'][a],md) for a,task in unit['tasks'].items()}
    base = masks['BASE']
    changes = {}
    for arm,bits in masks.items():
        add = bits & ~base
        drop = base & ~bits
        changes[arm] = dict(added_true=int((y & add).sum()),added_false=int((~y & add).sum()),
                            removed_true=int((y & drop).sum()),removed_false=int((~y & drop).sum()))
    receipt = OUT/'evidence'/d/v/'sealed.json'
    assert sha(receipt) == unit['inputs']
    proof = read(receipt)
    book = verified((receipt.with_name('scores.json'),proof['scores']))
    obs = md['videos'][v]['observations']
    scope_rows = [dict(r,probabilities=[(q,None,p) for q,p in r['probabilities']]) for r in book]
    plan_path = OUT/'plans'/d/(v+'.json')
    unit_date = verified((plan_path,proof['plan']))
    clock_rows = verified(unit_date['src'])['paid']
    scope = support(np.asarray(obs),base.shape,clock_rows,scope_rows,archive.FPS[target])
    lookup = {tuple(x):i for i,x in enumerate(obs)}
    observed = Counter(miss_total=int((y & ~base).sum()),miss_in_scope=int((scope & y & ~base).sum()),
                       false_total=int((~y & base).sum()),false_in_scope=int((scope & ~y & base).sum()),
                       reachable_cells=int(scope.sum()))
    for row in book:
        i = lookup[row['t'],row['track']]
        for q,p in row['probabilities']:
            if q == row['q']:
                continue
            match = bool(y[q,i])
            observed.update(answers=1,matching=match,brier_total=(p-match)**2,high_yes=p >= .9,
                            high_no=p <= .1,high_yes_true=p >= .9 and match,high_no_true=p <= .1 and not match)
    return d,v,changes,dict(observed)


def evaluate():
    t = perf_counter()
    p = OUT/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts']
    result = official.evaluate(OUT,methods=METHODS,expected_units=10,
                comparisons=[(a,'BASE') for a in (*METHODS,'WIDE')]+[(a,'WIDE') for a in PRIMARY])
    terms = result['metrics']['native']
    delta = {d:{a:round(x['HOTA']-r['WIDE']['HOTA'],9) for a,x in r.items()} for d,r in terms.items()}
    gate = all(delta[d]['RSI'] >= 1.5 and terms[d]['RSI_AT_BASE']['HOTA'] >= terms[d]['BASE']['HOTA']
               for d in KITTI) and all(delta[d]['RSI'] >= -.2 for d in ('C1','C3'))
    condition = read(OUT/'evidence_seal.json')
    feedback = defaultdict(Counter)
    for key,h in z['units'].items():
        k = verified((key,h))
        feedback[k['key'].split('/')[0]].update(k['audit']['feedback'])
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(attribution,z['units'].items()))
    outcomes = defaultdict(lambda:defaultdict(Counter))
    quality = defaultdict(Counter)
    for d,_,arms,observation in rows:
        quality[d].update(observation)
        for a,counters in arms.items():
            outcomes[d][a].update(counters)
    write(OUT/'result.json',dict(metrics=result,difference_from_WIDE=delta,admit=gate,feedback=feedback,
                                outcomes=outcomes,quality=quality,evidence=condition,seal=pin(p),
                                eval_seconds=perf_counter()-t))
    print('OBJECT ROSTER OFFICIAL',delta,gate,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('plan','launch','worker','predict','evaluate','feedback','feedback_truth','contract'))
    cli.add_argument('gpu',nargs='?')
    args = cli.parse_args()
    clock.NAME,clock.MODULE,clock.OUT,clock.PROTOCOL = NAME,MODULE,OUT,PROTOCOL
    clock.acquire = acquire
    if args.stage == 'worker':
        clock.worker(args.gpu)
    elif args.stage == 'launch':
        clock.launch(expected_units=10,exact_budget=False)
    else:
        globals()[args.stage]()
