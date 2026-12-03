"""Test fixed-cardinality exchanges with the original full-resolution evidence for both candidates."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import softmax

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, classify_semantic_cortical_route
from scripts import a800_face_active_witness_full as parent
from scripts import a800_face_causal_cold as resource
from scripts import a800_face_kitti_reference_line as probe
from scripts import a800_face_visual_credit_validation as compact
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_foreground_flow import slices, sources
from scripts.a800_face_kitti_predicate_pairs import routes
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_latest_count_identity import archive
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_boundary_comparison_20261203'
OUT = probe.OUT.with_name(NAME)
gaze, read, sha, write = archive.gaze, archive.read, archive.sha, archive.write
SELECTORS = ('GAP', 'RESIDUAL')
METHODS = ('SINGLE', 'ONE', 'TWO_ORDERS', 'RECURRENT')
MODES = ('LOCAL', 'TRACK')
OPTIONS = 'ABCD'
DIRECTIONS = ('C2', 'C5')
RELATIONAL = re.compile(r'\b(?:not|or|behind|ahead|across|faster|slower|than)\b|\b(?:left|right) of\b')


def view(query):
    return classify_semantic_cortical_route(query['query_text'], query['view'])[0]


def scope(queries):
    tags = [predicate(q['query_text']) for q in queries]
    approved = routes(queries)
    output = {}
    for i, q in enumerate(queries):
        if RELATIONAL.search(q['query_text'].lower()):
            continue
        name = q['query_id']
        family = view(q)
        if family == 'FOVEAL_CLEAN':
            continue
        parsed = parse(q['query_text'])
        tag = tags[i]
        side = 0
        if tag and tag & {'position:left', 'position:right'}:
            if not parsed or parsed[1] != 'location':
                continue
            side = -1 if parsed[0] == 'left' else 1
        if name in approved:
            _, kind, side_route, group, _ = approved[name]
            if side_route and side_route != side:
                continue
        elif tag:
            kind = 1 if 'vehicle' in tag else 2
            group = 'attribute'
        else:
            continue
        residual = tag - {'position:left','position:right'} if tag and side else None
        sibling = [j for j, x in enumerate(tags) if x == residual] if residual else []
        output[i] = (kind, side, group, family, sibling)
    return output


def geometry(meta, obs, v):
    bank = meta['videos'][v]
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']], float)
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as image:
        mid = image.width/2
    sides = np.where(boxes[:,0]+boxes[:,2] <= mid, -1, np.where(boxes[:,0] >= mid, 1, 0))
    return typed_candidates(bank)[0], sides, boxes


def pairlist(ids, current, previous, base, margin, q, siblings, used):
    inc = [i for i in range(len(ids)) if base[q,previous[i]] and (q, int(ids[i])) not in used]
    out = [i for i in range(len(ids)) if not base[q,previous[i]] and (q, int(ids[i])) not in used]
    if not inc or not out:
        return None
    options = []
    for a in inc:
        for b in out:
            span = abs(margin[q,current[a]]-margin[q,current[b]])
            advantage = max((min(margin[s,current[b]]-margin[s,current[a]],
                                 margin[s,previous[b]]-margin[s,previous[a]])
                             for s in siblings if base[s,previous[b]] and not base[s,previous[a]]),
                            default=0.)
            options.append((float(span), -float(advantage), int(ids[a]), int(ids[b])))
    gap = min(options, key=lambda r:(r[0],r[2],r[3]))
    best = min(options, key=lambda r:(r[1],r[0],r[2],r[3]))
    return gap, best if best[1] < 0 else None


def nominate(obs, base, margin, kinds, sides, paid, queries, limit):
    clock = defaultdict(list)
    qscope = scope(queries)
    for t,q,tr,v,*_ in paid:
        if t <= limit:
            clock[int(t)].append((int(q),int(tr),v))
    frames = gaze.by_frame(obs)
    prev = {}
    used = set()
    locks = set()
    matches = Counter()
    audit = Counter()
    chosen = []
    last = -10
    for f, cols in frames.items():
        if f > limit:
            break
        here = {int(obs[i,1]):i for i in cols}
        now = clock[f]
        locks.update((q,tr) for q,tr,_ in now)
        groups = Counter((kind,classify_semantic_cortical_route(queries[q]['query_text'],kind)[0])
                         for q,tr,kind in now)
        free_routes = {key for key,n in groups.items() if n >= 2}
        if free_routes:
            audit['two_slot_frames'] += 1
        if free_routes and f-last >= 5 and len(chosen) < 48:
            common = sorted(here.keys() & prev.keys())
            for _,family in free_routes:
                audit['compatible_'+family] += 1
            picked = []
            for q,(kind,side,group,route,siblings) in qscope.items():
                if (queries[q]['view'],route) not in free_routes:
                    continue
                for half in ((side,) if side else (-1,1)):
                    ids = [tr for tr in common if sides[prev[tr]] == sides[here[tr]] == half
                           and kinds[here[tr]] == kind and (q,tr) not in locks]
                    if len(ids) < 2:
                        continue
                    hit = pairlist(ids, [here[x] for x in ids], [prev[x] for x in ids], base,
                                   margin, q, siblings, used)
                    if hit:
                        gap,best = hit
                        picked.append((best is None,matches[q],best[1] if best else 0.,
                                       gap[0],q,half,group,gap,best))
            if picked:
                _,_,_,_,q,half,group,gap,best = min(picked, key=lambda row:row[:6])
                row = dict(frame=int(f), query=int(q), half=half, family=group,
                           pairs={'GAP':list(gap[2:])})
                if best:
                    row['pairs']['RESIDUAL'] = list(best[2:])
                    row['witness_increase'] = -best[1]
                chosen.append(row)
                matches[q] += 1
                for both in row['pairs'].values():
                    used.update((q,tr) for tr in both)
                last = f
                audit['proposed_'+group] += 1
        prev = here if f+1 in frames else {}
    return chosen, dict(audit)


def reordered(logits, reverse):
    p = softmax(np.asarray(logits, dtype=float))
    return p[[1,0,2,3]] if reverse else p


def independent(probs):
    a,b = probs
    return np.array([a*(1-b),(1-a)*b,a*b,(1-a)*(1-b)])


def certain(probs):
    return bool(probs[1] >= .65)


def prior_trust(history, duo):
    # A repeated physical pair is one piece of evidence.
    eligible = [agreed for ids,agreed in history.items() if not set(duo).intersection(ids)]
    return len(eligible)>=4 and (1+sum(eligible))/(2+len(eligible)) >= .60


def contract():
    ids = [2,3,5]
    base = np.array([[1,0,0,1,0,0],[0,0,1,0,0,1]],bool)
    margin = np.array([[.3,.2,.1,.3,.2,.1],[-.5,.3,1.,-.4,.3,1.]])
    gap,witness = pairlist(ids,[3,4,5],[0,1,2],base,margin,0,[1],set())
    assert gap[2:] == (2,3) and witness[2:] == (2,5)
    np.testing.assert_allclose(reordered(np.log([.8,.1,.01,.09]),True),[.1,.8,.01,.09])
    assert certain(independent([.03,.85])) and not certain(independent([.35,.85]))
    h = {(1,2):False,(3,4):True,(5,6):True,(7,8):True,(9,10):True}
    assert prior_trust(h,[1,2]) and not prior_trust(h,[1,3])
    obs = np.array([[0,2],[0,5],[1,2],[1,5],[3,2],[3,5]])
    base = np.tile([True,False],3)[None,:]
    pair = [(0,0,1,2,5)]
    a = apply(obs,base,np.ones(6),np.zeros_like(base),pair,horizon=4)
    np.testing.assert_array_equal(a,[[0,1,0,1,1,0]])
    print('PASS exact residual witness, option reversal, conservative swap, exclusive prior and gap reset',flush=True)


def register_unit(spec):
    guard = gaze.generation_guard()
    (d,v),(source,pin),job = spec
    p = Path(source)
    assert sha(p) == pin
    z = read(p)
    assert not z['GT_open_attempts']
    role, f, _, target, meta, obs, base, margins = archive.bank(z['unit'])
    assert (role,f,target)==(d,v,'KITTI-V2') and z['unit']['calls']==len(z['paid'])
    query = Path(job['case']['temporal_queries'])
    assert sha(query)==job['case']['temporal_queries_sha256']
    queries = read(query)['queries']
    assert [q['query_id'] for q in queries]==[e['expression_id'] for e in meta['episodes']]
    kinds,sides,_ = geometry(meta,obs,v)
    cut = int((obs[0,0]+obs[-1,0])//2)
    rows,audit = nominate(obs,base,margins,kinds,sides,z['paid'],queries,obs[-1,0])
    subset = obs[:,0]<=cut
    prior,_ = nominate(obs[subset],base[:,subset],margins[:,subset],kinds[subset],sides[subset],
                       z['paid'],queries,cut)
    assert prior == [a for a in rows if a['frame']<=cut] and not guard
    rec = OUT/d/v/'plan_unit.json'
    value = dict(d=d, video=v, reference=source, input=pin, query=str(query), query_sha=sha(query),
                 events=rows, cut=cut, calls=z['unit']['calls'], tokens=z['unit']['tokens'],
                 survey=audit, GT_open_attempts=0)
    if rec.exists():
        assert read(rec)==value
    else:
        write(rec,value)
    return str(rec),sha(rec)


def plan():
    guard = gaze.generation_guard()
    contract()
    cases,f = sources()
    ctx = parent.OUT/'comparison_plan.json'
    asset = read(ctx)
    assert not asset['GT_open_attempts']
    jobs = {(r['case']['pair'],r['case']['evaluated_video']):r for r in asset['rows']}
    with ProcessPoolExecutor(8) as pool:
        files = dict(pool.map(register_unit,[(k,r,jobs[k]) for k,r in cases.items()]))
    assert not guard and len(files)==8
    write(OUT/'plan.json',dict(units=files, prior=str(f), prior_sha=sha(f), inventory_sha=sha(ctx),
                              prereg_sha=sha(PUBLIC/(NAME+'_PROTOCOL.md')), GT_open_attempts=0))
    for file in files:
        u=read(Path(file))
        print(u['d'],u['video'],len(u['events']),sum('RESIDUAL' in a['pairs'] for a in u['events']),flush=True)


def compare_prompt(text, descriptions, reverse):
    cues = descriptions[::-1] if reverse else descriptions
    return ('There are two candidates in the same scene at the same time. Images 1 and 2 show candidate A '
            'from the wide red-box view and in close-up. Images 3 and 4 show candidate B the same way. '
            f'Candidate A cue: {cues[0]}. Candidate B cue: {cues[1]}. '
            f'Which candidate matches every part of "{text}"? '
            'A: only candidate A. B: only candidate B. C: both match. '
            'D: neither matches or there is insufficient evidence. Answer with one letter only.')


def compare_pixels(prepared, reverse):
    inputs = [x[1] for x in prepared]
    if reverse:
        inputs.reverse()
    return inputs[0]+inputs[1]


def compact_answer(row):
    keys = ('yes_probability','yes_logit','no_logit','visual_tokens','language_tokens','batch_forward_seconds',
            'allocated_peak_bytes','top_token','top_token_id','frozen_weight_sha256')
    return {k:row[k] for k in keys}


def acquire(unit, teacher):
    guard = gaze.generation_guard()
    d,v = unit['d'],unit['video']
    meta = gaze.subset_metadata('KITTI-V2',v)
    bank = meta['videos'][v]
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']],float)
    qfile = Path(unit['query'])
    assert sha(qfile)==unit['query_sha']
    queries = read(qfile)['queries']
    response_ids = [teacher.backend.processor.tokenizer.encode(a,add_special_tokens=False) for a in OPTIONS]
    assert all(len(x)==1 for x in response_ids)
    token_ids = [x[0] for x in response_ids]
    history = []
    spec = dict(target='KITTI-V2',video_id=v,image_root=bank['image_root'],observations=history,
                image_offset=0,extension='.png',delta=1)
    before = 0
    tape = []
    at = perf_counter()
    for row in unit['events']:
        frame = row['frame']
        stop = int(np.searchsorted(obs[:,0],frame,side='right'))
        history.extend(dict(frame_id=int(t),track_id=int(k),bbox_xywh=b.tolist())
                       for (t,k),b in zip(obs[before:stop],boxes[before:stop],strict=True))
        before = stop
        teacher.set_videos([spec])
        q = queries[row['query']]
        already = {}
        for name,tracks in row['pairs'].items():
            key = tuple(tracks)
            if key in already:
                continue
            prepared = [teacher.prepare(dict(target='KITTI-V2', video_id=v,frame_id=frame,track_id=k,
                                          query_id=q['query_id'],query_text=q['query_text'],view=q['view'])) for k in tracks]
            controls = [x[3]['clip'] for x in prepared]
            assert all(len(x[1])==2 and max(r['causal_frames'])<=frame for x,r in zip(prepared,controls,strict=True))
            info = [r.get('pos_cue') or r['ego_info']['text'] for r in controls]
            forward = teacher.backend.forward([x[1] for x in prepared],[x[2] for x in prepared])
            answers = [compact_answer(a) for a in forward]
            cost = sum(a['visual_tokens'] for a in answers)
            reverse = bool(int(probe.digest(d,v,frame,q['query_id'],*tracks),16)%2)
            orders = [reverse,not reverse]
            imgs = [compare_pixels(prepared,x) for x in orders]
            prompts = [compare_prompt(q['query_text'],info,x) for x in orders]
            logits = []

            def capture(_module,_args,_kw,output):
                logits.extend(output.logits[:,-1,token_ids].detach().float().cpu().tolist())

            hook = teacher.backend.model.register_forward_hook(capture,with_kwargs=True)
            try:
                paired = teacher.backend.forward(imgs,prompts)
            finally:
                hook.remove()
            assert len(logits)==len(paired)==2 and np.isfinite(logits).all()
            assert all(x['visual_tokens']==cost for x in paired)
            assert all(a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for a in (*answers,*paired))
            already[key] = dict(tracks=tracks,
                                controls=answers, ordered=[dict(compact_answer(x), reverse=s, logits=r,
                                                                visual=images_sha(g),prompt_sha=probe.digest(p))
                                    for x,s,r,g,p in zip(paired,orders,logits,imgs,prompts,strict=True)],
                                history=[r['causal_frames'] for r in controls], keys=[x[0] for x in prepared],
                                panel_shas=[images_sha(x[1]) for x in prepared], selector=name)
        tape.append(dict(row, measurements=list(already.values())))
    assert not guard
    return tape,perf_counter()-at


def worker(name):
    from scripts.a800_face_causal_pareto_kd import configure
    from scripts.a800_face_raw_reuse import IncrementalTeacher

    guard = gaze.generation_guard()
    configure()
    f = OUT/name/'plan_unit.json'
    listing = read(OUT/'plan.json')
    assert sha(f)==listing['units'][str(f)] and not listing['GT_open_attempts']
    u = read(f)
    assert not u['GT_open_attempts']
    t = perf_counter()
    answers=[]
    seconds=0.
    proof = {}
    if u['events']:
        teacher = IncrementalTeacher(probe.full.run.cold.kd.ROOT,[],f.with_name('unused_qa.sqlite'),pf_mode='FACE_V6')
        answers,seconds = acquire(u,teacher)
        proof = teacher.backend.seal_frozen()
        final = teacher.close()
        assert not final['cache_hits'] and proof['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA
        proof.update(final)
    out = f.with_name('answers.json')
    assert not guard and len(answers)==len(u['events'])
    write(out,answers)
    write(out.with_name('answers_seal.json'),dict(plan=sha(f), answers=sha(out), worker=os.environ['CUDA_VISIBLE_DEVICES'],
                                                 wall=perf_counter()-t, inference_wall=seconds, teacher=proof,
                                                 GT_open_attempts=0))
    print('ANSWERED',name,len(answers),flush=True)


def launch():
    guard = gaze.generation_guard()
    master = OUT/'plan.json'
    plan = read(master)
    start = perf_counter()
    pending = []
    for f,h in plan['units'].items():
        p = Path(f)
        assert sha(p)==h
        if not p.with_name('answers_seal.json').exists():
            d=read(p)
            pending.append((p.parent.relative_to(OUT).as_posix(),sum(len(u['pairs']) for u in d['events'])))
    if pending:
        snapshot = resource.snapshot()
        ready = [g for g,z in snapshot.items() if 'A800' in z['name'] and int(z['memory.free'])>=24*1024]
        ready.sort(key=lambda g:(len(snapshot[g]['jobs']),int(snapshot[g]['utilization.gpu']),
                                 -int(snapshot[g]['memory.free']),int(g)))
        assert ready
        tasks = defaultdict(list)
        for i,(job,_) in enumerate(sorted(pending,key=lambda a:-a[-1])):
            tasks[ready[i%len(ready)]].append(job)
        write(OUT/'admission.json',dict(lanes=tasks, snapshot=snapshot, plan=sha(master), memory_fraction=.14))

        def lane(work):
            gpu, units = work
            for name in units:
                with (OUT/name/'worker.log').open('a') as out:
                    subprocess.run([sys.executable,'-u','-m','scripts.a800_face_kitti_boundary_comparison',
                                    'worker',name],check=True,stdout=out,stderr=subprocess.STDOUT,
                                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))

        with ThreadPoolExecutor(len(tasks)) as pool:
            list(pool.map(lane,tasks.items()))
    pins = {}
    for f,h in plan['units'].items():
        pin = Path(f).with_name('answers_seal.json')
        r = read(pin)
        assert r['plan']==h and not r['GT_open_attempts'] and r['answers']==sha(pin.with_name('answers.json'))
        pins[str(pin)] = sha(pin)
    assert len(pins)==8 and not guard
    write(OUT/'answered_before_GT.json',dict(units=pins, plan=sha(master), wall=perf_counter()-start,
                                         GT_open_attempts=0))


def decide(answers):
    prior = defaultdict(dict)
    for row in answers:
        visible = {tuple(a['tracks']):a for a in row['measurements']}
        decisions = {}
        for arm, tracks in row['pairs'].items():
            a = visible[tuple(tracks)]
            single = independent([x['yes_probability'] for x in a['controls']])
            first,reverse = [reordered(x['logits'],x['reverse']) for x in a['ordered']]
            trust = prior_trust(prior[row['family']], tracks)
            flags = (certain(single),certain(first),certain(first) and certain(reverse),certain(first) and trust)
            decisions[arm] = dict(zip(METHODS,flags,strict=True))
        # Freeze the prior until the end of this event. The two orders are a single audit.
        for tracks,a in visible.items():
            prob = [reordered(x['logits'],x['reverse']) for x in a['ordered']]
            winners = [int(x.argmax()) for x in prob]
            agree = winners[0] < 2 and winners[0] == winners[1]
            prior[row['family']][tuple(sorted(tracks))] = agree
        yield dict(frame=row['frame'], query=row['query'], half=row['half'], pairs=row['pairs'],
                   family=row['family'], decisions=decisions)


def apply(obs, base, sides, protected, events, horizon):
    corrected = base.copy()
    index = {tuple(x):i for i,x in enumerate(obs)}
    for t,q,side,inc,out in events:
        for f in range(t,t+horizon+1):
            a,b = (index.get((f,tr)) for tr in (inc,out))
            if a is None or b is None or not base[q,a] or base[q,b] or protected[q,a] or protected[q,b]:
                break
            if sides[a]!=side or sides[b]!=side:
                break
            corrected[q,a]=False
            corrected[q,b]=True
    for cols in gaze.by_frame(obs).values():
        np.testing.assert_array_equal(base[:,cols].sum(1),corrected[:,cols].sum(1))
    np.testing.assert_array_equal(corrected[protected],base[protected])
    return corrected


def generate_one(x):
    guard = gaze.generation_guard()
    pin,h = x
    p = Path(pin)
    assert sha(p)==h
    rec = read(p)
    p0 = p.with_name('plan_unit.json')
    assert not rec['GT_open_attempts'] and sha(p0)==rec['plan']
    u = read(p0)
    archive_pin = Path(u['reference'])
    assert not u['GT_open_attempts'] and sha(archive_pin)==u['input']
    z = read(archive_pin)
    d,v,_,_,meta,obs,base,_ = archive.bank(z['unit'])
    assert (d,v)==(u['d'],u['video']) and not z['GT_open_attempts']
    _,side,_ = geometry(meta,obs,v)
    keep = lock_rows(obs,base.shape,z['paid'])
    f = p.with_name('answers.json')
    assert sha(f)==rec['answers']
    data = read(f)
    decision = list(decide(data))
    visible = obs[:,0]<=u['cut']
    prefix = list(decide([a for a in data if a['frame']<=u['cut']]))
    assert prefix==[a for a in decision if a['frame']<=u['cut']]
    card = {'unit':{'case':{'pair':d,'evaluated_video':v}},'baseline_sha':z['unit']['seal_sha256']}
    baseline = dict(z['unit']['task'],method='BASE')
    tasks = {'BASE':baseline}
    receipts = {'BASE':z['unit']['seal_sha256']}
    changed = {}
    for label in SELECTORS:
        for method in METHODS:
            events = [(r['frame'],r['query'],r['half'],*r['pairs'][label]) for r in decision
                      if r['decisions'].get(label,{}).get(method)]
            for mode in MODES:
                arm = f'{label}_{method}_{mode}'
                horizon = 0 if mode=='LOCAL' else 4
                m = apply(obs,base,side,keep,events,horizon)
                short = apply(obs[visible],base[:,visible],side[visible],keep[:,visible],
                              [e for e in events if e[0]<=u['cut']],horizon)
                np.testing.assert_array_equal(short,m[:,visible])
                changed[arm] = int((m&~base).sum())
                if changed[arm]:
                    folder = p.parent/arm
                    tasks[arm]=compact.save_mask(folder,meta,m.ravel(),card,arm,baseline)
                    receipts[arm]=sha(folder/'packed.json')
                else:
                    tasks[arm]=baseline
                    receipts[arm]=receipts['BASE']
    assert not guard
    f = p.with_name('predictions.json')
    write(f,dict(tasks=tasks,pins=receipts,swaps=changed,clock=pin,clock_sha=h,decisions=decision,
                 original_input=str(archive_pin),original_sha=u['input'],calls=u['calls'],tokens=u['tokens'],
                 GT_open_attempts=0))
    return str(f),sha(f)


def generate():
    guard = gaze.generation_guard()
    a = OUT/'answered_before_GT.json'
    master = read(a)
    assert not master['GT_open_attempts'] and master['plan']==sha(OUT/'plan.json')
    start = perf_counter()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate_one,master['units'].items()))
    assert len(units)==8 and not guard
    write(OUT/'before_GT.json',dict(units=units,observations=sha(a),wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),'prediction units and all fixed-count controls',flush=True)


def audit_unit(z):
    from scripts.a800_face_proxy_risk import truth

    t = z['tasks']['BASE']
    d,v = t['pair'],t['video']
    meta = gaze.subset_metadata('KITTI-V2',v)
    obs = np.asarray(meta['videos'][v]['observations'])
    loc = {tuple(o):i for i,o in enumerate(obs)}
    target = truth(meta,'KITTI-V2',v)
    ans = Path(z['clock'])
    r = read(ans)
    assert sha(ans)==z['clock_sha'] and not r['GT_open_attempts']
    tape = ans.with_name('answers.json')
    assert sha(tape)==r['answers']
    total = defaultdict(Counter)
    matched = defaultdict(Counter)
    physical = Counter()
    for row,decision in zip(read(tape),z['decisions'],strict=True):
        a = {tuple(x['tracks']):x for x in row['measurements']}
        for x in a.values():
            p0,p1 = [reordered(y['logits'],y['reverse']) for y in x['ordered']]
            c = x['controls']
            o = x['ordered']
            for n,cards in [('SINGLE',c),('ONE',o[:1]),('SWAPPED',o[1:])]:
                physical.update({n+'_calls':len(cards),n+'_vision':sum(y['visual_tokens'] for y in cards),
                                 n+'_language':sum(y['language_tokens'] for y in cards)})
            physical.update(single_forward=c[0]['batch_forward_seconds'],dual_order_forward=o[0]['batch_forward_seconds'],
                            pairs=1, order_consistent=int(p0.argmax()==p1.argmax()))
        for selected,tr in row['pairs'].items():
            q,f=row['query'],row['frame']
            idx=[loc[f,j] for j in tr]
            y0,y1=target[q,idx]
            positive = not y0 and y1
            negative = y0 and not y1
            count = dict(pairs=1,beneficial=int(positive),harmful=int(negative),
                         both=int(y0 and y1), neither=int(not y0 and not y1))
            total[selected].update(count)
            if 'RESIDUAL' in row['pairs']:
                matched[selected].update(count)
            for method in METHODS:
                val=decision['decisions'][selected][method]
                count = dict(proposed=int(val), correct=int(val and positive), wrong=int(val and negative),
                             neutral=int(val and y0==y1))
                total[f'{selected}_{method}'].update(count)
    return d,v,dict(total),dict(matched),dict(physical),r


def group_queries(meta):
    out={}
    for u in meta['episodes']:
        k = u['query_text'].lower()
        flags = []
        if 'left' in k or 'right' in k:
            flags.append('side')
        if any(x in k for x in ('moving','motion','parked','stationary')):
            flags.append('motion')
        if 'direction' in k:
            flags.append('heading')
        out[u['expression_id']]=flags
    return out


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    f = OUT/'before_GT.json'
    master = read(f)
    a = OUT/'answered_before_GT.json'
    assert not master['GT_open_attempts'] and sha(a)==master['observations']
    arms = ['BASE',*[f'{s}_{m}_{mode}' for s in SELECTORS for m in METHODS for mode in MODES]]
    marker = {}
    for p,h in master['units'].items():
        path = Path(p)
        assert sha(path)==h
        z=read(path)
        assert not z['GT_open_attempts'] and sha(Path(z['clock']))==z['clock_sha']
        assert sha(Path(z['original_input']))==z['original_sha']
        for name,t in z['tasks'].items():
            folder=Path(t['folder'])
            receipt=folder/('packed.json' if z['swaps'].get(name) else 'predictions_seal.json')
            assert sha(receipt)==z['pins'][name]
            compact.check_mask(folder)
        t=z['tasks']['BASE']
        marker[t['pair'],t['video']]=z
    assert len(marker)==8
    started = perf_counter()
    measurements,per_video,subsets,pins = {},{},{},{}
    with TemporaryDirectory(prefix='kit-boundary-',dir='/dev/shm') as scratch:
        tasks = {(d,v,m):compact.rehydrate(t,Path(scratch)) if z['swaps'].get(m) else t
                 for (d,v),z in marker.items() for m,t in z['tasks'].items()}
        changed = [tasks[d,v,m] for (d,v),z in marker.items() for m,n in z['swaps'].items() if n]
        official=evaluate_many(changed,max_workers=12,use_cache=False) if changed else {}
        for d in DIRECTIONS:
            vids=sorted(v for a,v in marker if a==d)
            byvid={v:group_queries(gaze.subset_metadata('KITTI-V2',v)) for v in vids}
            measurements[d],per_video[d],subsets[d]={},{},{}
            for arm in arms:
                block=[tasks[d,v,arm] for v in vids]
                measurements[d][arm],by,error=result(block)
                assert error==0.
                per_video[d][arm]={v:result([tasks[d,v,arm]])[0]['HOTA'] for v in vids}
                subsets[d][arm]=slices(block,byvid)
                for v in vids:
                    entry=compact.compact_official(tasks[d,v,arm],marker[d,v]['tasks'][arm])
                    if entry:
                        pins[entry[0]]=entry[1]
    write(OUT/'official_receipts.json',dict(source=sha(f),receipts=pins,recompute_error=0.))
    with ProcessPoolExecutor(4) as pool:
        audit = list(pool.map(audit_unit,marker.values()))
    total = {d:defaultdict(Counter) for d in DIRECTIONS}
    matched={d:defaultdict(Counter) for d in DIRECTIONS}
    resources={}
    for d,v,t,w,phy,c in audit:
        for k,r in t.items():
            total[d][k].update(r)
        for k,r in w.items():
            matched[d][k].update(r)
        z=marker[d,v]
        resources[f'{d}/{v}']=dict(cost=phy, worker=c['worker'], wall=c['wall'],teacher=c['teacher'],
                                   original_calls=z['calls'], original_tokens=z['tokens'],swaps=z['swaps'])
    gate={}
    for d in DIRECTIONS:
        def net(m):
            return total[d][m]['correct']-total[d][m]['wrong']
        s=measurements[d]
        better=all(net(k+'_ONE')>=net(k+'_SINGLE') for k in SELECTORS)
        relative=(matched[d]['RESIDUAL']['pairs']>0 and
                  matched[d]['RESIDUAL']['beneficial']>matched[d]['GAP']['beneficial'])
        gain=all(s['RESIDUAL_ONE_TRACK'][k]>max(s['BASE'][k],s['RESIDUAL_SINGLE_TRACK'][k])
                 for k in ('HOTA','AssA'))
        gate[d]=dict(quality=better, nominating=relative, tracking=gain)
    out=dict(metrics=measurements, per_video=per_video, submetrics=subsets, hypothesis=gate, matched=matched,
             local_pairs=total, resources=resources, official=official, seal=sha(f), before_GT=str(f),
             GT_open_attempts=0, evidence_wall=read(a)['wall'], generation_wall=master['wall'],
             eval_wall=perf_counter()-started, official_sha=sha(OUT/'official_receipts.json'))
    write(PUBLIC/(NAME+'.json'),out)
    report(out)
    print('RESULT',gate,{d:{a:m['HOTA'] for a,m in s.items()} for d,s in measurements.items()},flush=True)


def report(z):
    core = ('HOTA','AssA','DetA','IDF1','rows')
    audit = z['local_pairs']
    pairs = [[d,k,*(a.get(x,0) for x in ('pairs','beneficial','harmful','both','neither'))]
             for d,g in z['matched'].items() for k,a in g.items()]
    q = [[d,arm,m,*(g.get(f'{arm}_{m}',{}).get(k,0) for k in ('proposed','correct','wrong','neutral'))]
         for d,g in audit.items() for arm in SELECTORS for m in METHODS]
    rows=[[d,a,*(x[k] for k in core)] for d,g in z['metrics'].items() for a,x in g.items()]
    cost=[]
    for loc,r in z['resources'].items():
        a=r['cost']
        cost.append([loc,r['worker'],a.get('pairs',0),a.get('SINGLE_calls',0),a.get('ONE_calls',0),
                     a.get('SINGLE_vision',0),a.get('ONE_vision',0),a.get('SWAPPED_vision',0),
                     a.get('order_consistent',0),r['teacher'].get('peak_allocated_bytes',0)/1024**3,r['wall']])
    passed = all(all(g.values()) for g in z['hypothesis'].values())
    body=[
        '# KITTI 同侧候选的相对核验与因果换位',
        f"预登记的联合换位门槛{'通过' if passed else '未通过'}。覆盖两个方向各四个完整视频，保留各 862 条表达。",
        table(['方向','提名','同句同时刻','有益','有害','都真','都假'],pairs),
        table(['方向','提名','读出','阈值支持','正确换','错误换','同真值换'],q),
        table(['方向','名单',*core],rows),
        table(['方向/视频','GPU','物理对','单人调用','联合单序调用','单人 token','联合单序 token','交换顺序 token',
               '两序一致','峰值 GiB','墙钟秒'],cost),
        f"GPU 队列 {z['evidence_wall']:.2f} 秒，生成封存 {z['generation_wall']:.2f} 秒，评估 {z['eval_wall']:.2f} 秒。"
        '每对的单序比较和两次单人询问在完全相同的像素、候选和视觉 token 上执行。'
        '双序的额外费用和原方法的历史成本分别提供。所有臂预测先封存再进官方 TrackEval，重算误差 0.0，生成 GT 打开 0 次。',
        '[预登记](face_kitti_boundary_comparison_20261203_PROTOCOL.md) · [完整机器指标](face_kitti_boundary_comparison_20261203.json)'
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(body)+'\n')


def diagnose_one(entry):
    from scripts.a800_face_proxy_risk import truth

    file, pin = entry
    p = Path(file)
    assert sha(p)==pin
    z = read(p)
    assert not z['GT_open_attempts']
    source = Path(z['original_input'])
    assert sha(source)==z['original_sha']
    rec = read(source)
    d,v,_,_,meta,obs,base,_ = archive.bank(rec['unit'])
    assert z['tasks']['BASE']['pair']==d and z['tasks']['BASE']['video']==v
    lock = lock_rows(obs,base.shape,rec['paid'])
    loc = {tuple(row):i for i,row in enumerate(obs)}
    y = truth(meta,'KITTI-V2',v)
    clock = Path(z['clock'])
    assert sha(clock)==z['clock_sha']
    answers = clock.with_name('answers.json')
    assert sha(answers)==read(clock)['answers']
    groups = defaultdict(Counter)
    for row in read(answers):
        f,q = row['frame'],row['query']
        measurement = {tuple(a['tracks']):a for a in row['measurements']}
        for selector,tr in row['pairs'].items():
            ix = [loc[f,x] for x in tr]
            flag = y[q,ix]
            reachable = bool(base[q,ix[0]] and not base[q,ix[1]] and not lock[q,ix].any())
            label = 0 if flag[0] and not flag[1] else 1 if flag[1] and not flag[0] else 2 if flag.all() else 3
            strong = label < 2
            act = measurement[tuple(tr)]
            ab,ba = [reordered(a['logits'],a['reverse']) for a in act['ordered']]
            single = independent([a['yes_probability'] for a in act['controls']])
            for g in (selector,selector+'/'+row['family']):
                groups[g].update(eligible=1,distinct_residual=int(row['pairs'].get('RESIDUAL') != row['pairs']['GAP']
                                                and 'RESIDUAL' in row['pairs']),
                                 current_roles=int(reachable), direct_oracle=int(reachable and label==1),
                                 one_true=int(strong), both=int(label==2), neither=int(label==3),
                                 swap_rank_single=int(strong and (single[1]>single[0])==(label==1) and single[1]!=single[0]),
                                 swap_rank_one=int(strong and (ab[1]>ab[0])==(label==1) and ab[1]!=ab[0]),
                                 swap_rank_pooled=int(strong and ((ab[1]+ba[1])>(ab[0]+ba[0]))==(label==1)
                                                      and ab[1]+ba[1]!=ab[0]+ba[0]),
                                 both_order_other=int(ab.argmax()==ba.argmax() and ab.argmax()>=2),
                                 both_order_same_candidate=int(ab.argmax()==ba.argmax() and ab.argmax()<2),
                                 brier_single=float(np.square(single-np.eye(4)[label]).sum()),
                                 brier_one=float(np.square(ab-np.eye(4)[label]).sum()))
    return d,v,dict(groups)


def diagnose():
    before = OUT/'before_GT.json'
    official = OUT/'official_receipts.json'
    z = read(before)
    assert not z['GT_open_attempts'] and read(official)['source']==sha(before)
    result = {d:defaultdict(Counter) for d in DIRECTIONS}
    clips = {}
    with ProcessPoolExecutor(4) as pool:
        for d,v,rows in pool.map(diagnose_one,z['units'].items()):
            clips[f'{d}/{v}'] = rows
            for name,g in rows.items():
                result[d][name].update(g)
    p = PUBLIC/(NAME+'_AUDIT.json')
    values = dict(official=sha(official), prediction=sha(before), groups=result, clips=clips,
                  oracle_not_used_in_model=True)
    write(p,values)
    print({d: {k:r[k] for k in SELECTORS} for d,r in result.items()},flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('contract','plan','launch','worker','generate','evaluate','diagnose'))
    p.add_argument('name',nargs='?')
    args=p.parse_args()
    if args.step=='worker':
        worker(args.name)
    else:
        globals()[args.step]()
