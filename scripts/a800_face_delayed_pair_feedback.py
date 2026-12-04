"""Acquire frozen paired follow-up on a sealed causal slot schedule."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from flex_uda.active.query_entailment import describe
from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_same_object_conflict as prior
from scripts.a800_face_causal_cold import snapshot
from scripts.a800_face_causal_pareto_kd import ROOT, configure
from scripts.a800_face_paired_live import recording
from scripts.a800_face_raw_reuse import IncrementalTeacher
from scripts.a800_face_wide_matched_uniform_cost import image_spans

NAME = 'face_delayed_pair_feedback_20261204'
OUT = Path('/dev/shm') / NAME
PUBLIC, run, formal = prior.PUBLIC, prior.run, prior.formal
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
read, write, sha, pinned, verified = prior.read, prior.write, prior.sha, prior.pinned, prior.verified
ARMS = ('REPEAT', 'PAIR', 'SHAM')
LETTERS = 'ABCDE'
STATES = ('Matches only description 1.', 'Matches only description 2.', 'Matches both descriptions.',
          'Matches neither description.', 'There is insufficient visual evidence.')


def paired_prompt(a, b, key, image_count):
    data = sha256(key.encode()).digest()
    flipped = bool(data[1] & 1)
    inputs = (b, a) if flipped else (a, b)
    order = np.random.RandomState(int.from_bytes(data[:4], 'big')).permutation(len(LETTERS)).tolist()
    names = ' '.join(f'{code}. {STATES[i]}' for code, i in zip(LETTERS, order, strict=True))
    subject = ('Judge only the central cropped individual.' if image_count == 1 else
               'The marked object in the first image is the same individual as the close-up. Judge that individual.')
    return (f'{subject} Description 1: {inputs[0]} Description 2: {inputs[1]} {names} '
            'Choose exactly one letter A, B, C, D or E.', order, int(flipped))


def paired_result(raw, order, target):
    p = softmax(raw)[np.argsort(order)]
    return float(p[target] + p[2] + .5 * p[4]), p.tolist()


def sham_selector(texts, relation):
    tags = [describe(q) for q in texts]
    categories = ('vehicle', 'person', 'player')

    @lru_cache(None)
    def lookup(q, opposite):
        base = tags[q]
        rival = tags[opposite]
        root = next((k for k in categories if k in base), None)
        allowed = [j for j, tag in enumerate(tags) if tag and root in tag
                   and tag != base and j not in relation[q] and j not in (q, opposite)]
        return min(allowed, key=lambda j: (len(tags[j] ^ rival), j), default=None)

    return lookup


def deposit(p, observation):
    delta = p - .5
    return np.asarray([delta * (p - observation), delta**2])


def weight(sums, n, recordings):
    if n < 8 or recordings < 2:
        return 0.
    return float(np.clip(sums[0] / (1. + sums[1]), 0, 1))


def contract():
    prompt, order, q = paired_prompt('moving cars', 'stationary cars', 'mock/007', 2)
    assert 'moving cars' in prompt and 'stationary cars' in prompt and 0 <= q <= 1
    probs = np.asarray([.3, .2, .1, .15, .25])
    p, probabilities = paired_result(np.log(probs[order]), order, q)
    np.testing.assert_allclose(probabilities, probs)
    np.testing.assert_allclose(p, probs[q] + .1 + .125)
    sums = 10 * deposit(.95, .1)
    assert weight(sums, 10, 1) == 0 and weight(sums, 7, 2) == 0 and weight(sums, 10, 2) > .5
    print('PASS categorical ordering, uncertainty mass and minimum prior-recording support', flush=True)


def one_plan(item):
    guard = run.gaze.generation_guard()
    pin, registration = item
    unit = verified(pin)
    key = unit['key']
    rows = [r for r in verified(unit['observations']) if 'CONFLICT' in r[5]]
    if not rows:
        assert not guard
        return key, dict(scheduled=0, no_sham=0, events=[])
    _, source, slots = run.addresses(registration['units'][key])
    _, _, _, target, md, obs, _, _ = run.archive.bank(source['unit'])
    active = slots['ACTIVE']
    expanded = {(t, q, k): view for t, _, k, view, peers in active for q in peers}
    paid = [(t, q, k, view, None) for t, q, k, view, _ in active]
    base = {}
    for q, opposite, c, p, other, actions, family in rows:
        t, track = map(int, obs[c])
        base[t, q, track] = (opposite, c, p, other, family, expanded[t, q, track])
    released = [(t, q, k, a[-1], a[-2]) for (t, q, k), a in base.items()]
    checks, n = prior.schedule_reviews(obs, paid, released, run.archive.FPS[target])
    relation = prior.relation_axes(md['episodes'])
    sham = sham_selector([q['query_text'] for q in md['episodes']], relation)
    current = {tuple(map(int, x)): c for c, x in enumerate(obs)}
    paid_frame = defaultdict(list)
    for r in paid:
        paid_frame[r[0]].append(r)
    kept, unpaired = [], 0
    for t, slot, previous, q, track, view, family, changes in checks['VIEW_ONLY']:
        other, before, p, opposite_p, _, _ = base[previous, q, track]
        unrelated = sham(q, other)
        if unrelated is None:
            unpaired += 1
            continue
        original = paid_frame[t][slot]
        assert original[3] == view
        kept.append(dict(t=t, prior=previous, q=q, track=track, view=view, family=family, opposite=other,
                         sham=unrelated, initial=p, initial_opposite=opposite_p, before=int(before),
                         current=int(current[t, track]), old_q=original[1], old_track=original[2]))
    assert not guard and len(kept) + unpaired == len(checks['VIEW_ONLY'])
    return key, dict(events=kept, scheduled=len(checks['VIEW_ONLY']), no_sham=unpaired, proposals=n,
                     target=target, source=source['unit'])


def plan():
    guard = run.gaze.generation_guard()
    contract()
    source = prior.OUT / 'before_GT.json'
    checks = prior.OUT / 'review_capacity.json'
    registry = formal.crossed.OUT / 'registration.json'
    master = read(source)
    review = read(checks)
    records = read(registry)
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(one_plan, [(pin, records) for pin in master['units'].items()]))
    assert len(units) == 148 and not guard and not review['GT_open_attempts']
    for k, u in units.items():
        assert u['scheduled'] == review['units'][k]['arms']['VIEW_ONLY'].get('scheduled', 0)
    output = OUT / 'plan.json'
    write(output, dict(units=units, manifest=dict(map(pinned,(source, checks, registry, PROTOCOL))),
                       GT_open_attempts=0))
    print('PLANNED',sum(u['scheduled'] for u in units.values()),
          sum(len(u['events']) for u in units.values()),
          sum(bool(u['events']) for u in units.values()),flush=True)


def read_letters(backend, images, prompts, ids):
    raw = []

    def receive(_, args, kwargs, output):
        raw.extend(output.logits[:, -1, ids].detach().float().cpu().tolist())

    hook = backend.model.register_forward_hook(receive, with_kwargs=True)
    try:
        result = backend.forward(images, prompts)
    finally:
        hook.remove()
    assert len(raw) == len(result)
    return result, raw


def observe(teacher, key, row):
    import torch

    direction, v = key.split('/')
    _, _, _, target, md, obs, _, _ = run.archive.bank(row['source'])
    bank = md['videos'][v]
    boxes = [s.split(',')[2:6] for s in bank['lines']]
    history = []
    spec = dict(target=target, video_id=v, image_root=bank['image_root'], observations=history,
                image_offset=0, extension='.jpg' if target=='SportsMOT' else '.png',
                delta=3 if target=='SportsMOT' else 1)
    backend = teacher.backend
    vocabulary = [backend.processor.tokenizer.encode(a, add_special_tokens=False) for a in LETTERS]
    assert all(len(t) == 1 for t in vocabulary)
    ids = [t[0] for t in vocabulary]
    done, timing = [], defaultdict(Counter)
    sizes = {}
    began = perf_counter()
    for start in range(0, len(row['events']), 4):
        events = row['events'][start:start+4]
        visual, prompts = [], {a: [] for a in ARMS}
        addresses, bindings = [], defaultdict(list)
        for r in events:
            f, q, k, view = (r[n] for n in ('t','q','track','view'))
            limit = int(np.searchsorted(obs[:, 0], f, side='right'))
            for i in range(len(history), limit):
                a,b = map(int,obs[i])
                history.append(dict(frame_id=a, track_id=b, bbox_xywh=list(map(float,boxes[i]))))
            teacher.set_videos([spec])
            req, image, original, meta = run.clock.prepare_for(teacher, md, v, target, f, k, view, q)
            assert max(meta['clip']['causal_frames']) <= f
            _, old_images, _, _ = run.clock.prepare_for(teacher, md, v, target, f, r['old_track'], view, r['old_q'])
            old_tokens = sum(image_spans(old_images,backend.processor,sizes))
            addresses.append(dict(request=req, image_sha=images_sha(image), old_tokens=old_tokens,
                                  causal_frames=meta['clip']['causal_frames'], route=meta['clip']['route']))
            visual.append(image)
            prompts['REPEAT'].append(original)
            e = md['episodes']
            for arm, alt in (('PAIR', r['opposite']), ('SHAM', r['sham'])):
                prompt, order, idx = paired_prompt(e[q]['query_text'], e[alt]['query_text'], f'{key}/{f}/{q}/{k}', len(image))
                prompts[arm].append(prompt)
                bindings[arm].append((order,idx))
        answers = {}
        turn = (start // 4) % len(ARMS)
        for arm in (*ARMS[turn:], *ARMS[:turn]):
            clock = perf_counter()
            if arm == 'REPEAT':
                values = backend.forward(visual, prompts[arm])
                masses = [(float(i['yes_probability']), [i['yes_logit'], i['no_logit']]) for i in values]
            else:
                values, raw = read_letters(backend, visual, prompts[arm], ids)
                masses = [paired_result(z, permutation, idx) for z,(permutation,idx) in zip(raw,bindings[arm],strict=True)]
            assert all(y['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA for y in values)
            timing[arm].update(calls=len(values), visual=sum(y['visual_tokens'] for y in values),
                               language=sum(y['language_tokens'] for y in values),
                               forward=values[0]['batch_forward_seconds'], wall=perf_counter()-clock)
            answers[arm]=[dict(p=p, answer_stats=detail, visual=y['visual_tokens'],
                               top_token=y['top_token'], prompt_sha=sha256(prompt.encode()).hexdigest())
                          for (p,detail),y,prompt in zip(masses,values,prompts[arm],strict=True)]
        for j,r in enumerate(events):
            held = {arm: answers[arm][j] for arm in ARMS}
            assert len({u['visual'] for u in held.values()}) == 1
            done.append(dict(r, detail=addresses[j], answers=held))
    return done, timing, perf_counter()-began, torch.cuda.max_memory_allocated()


def worker(lane):
    guard = run.gaze.generation_guard()
    configure()
    plan_path = OUT/'plan.json'
    plan = read(plan_path)
    lane_dirs = OUT/'lanes'/lane
    lane_dirs.mkdir(parents=True, exist_ok=True)
    teacher = IncrementalTeacher(ROOT, [], lane_dirs/'cache.sqlite', pf_mode='FACE_V6')
    trails={}
    for key in read(OUT/'admission.json')['lanes'][lane]:
        folder = OUT/'answers'/key
        stamp = folder/'sealed.json'
        if stamp.is_file():
            existing = read(stamp)
            assert existing['plan'] == sha(plan_path) and existing['scores'] == sha(folder/'answers.json')
            continue
        rows, timing, wall, memory = observe(teacher, key, plan['units'][key])
        assert len(rows) == len(plan['units'][key]['events']) and not guard
        data = folder/'answers.json'
        write(data, rows)
        trails[stamp] = dict(key=key, plan=sha(plan_path), scores=sha(data), weight=EXPECTED_WEIGHT_SHA,
                             timing=timing, wall=wall, memory=memory, GT_open_attempts=0)
        print('OBSERVED',key,len(rows),flush=True)
    proof = teacher.backend.seal_frozen()
    usage = teacher.close()
    assert proof['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA and not usage['cache_hits'] and not guard
    for path, record in trails.items():
        write(path,dict(record,frozen=proof,cache_hits=0))


def launch():
    guard = run.gaze.generation_guard()
    plan_path = OUT/'plan.json'
    plan = read(plan_path)
    assert not plan['GT_open_attempts'] and all(sha(Path(p))==h for p,h in plan['manifest'].items())
    usage = snapshot()
    eligible = [g for g,u in usage.items() if 'A800' in u['name'] and int(u['memory.free'])>=24*1024]
    eligible.sort(key=lambda g: (len(usage[g]['jobs']),int(usage[g]['utilization.gpu']),-int(usage[g]['memory.free'])))
    jobs = sorted([k for k,u in plan['units'].items() if u['events']],
                  key=lambda k: (-len(plan['units'][k]['events']),k))
    lanes = {g: jobs[i::len(eligible)] for i,g in enumerate(eligible) if i<len(jobs)}
    assert lanes
    stage = OUT/'admission.json'
    write(stage,dict(lanes=lanes,snapshot=usage,plan=pinned(plan_path),GT_open_attempts=0))
    def submit(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            args = [sys.executable,'-B','-u','-m','scripts.a800_face_delayed_pair_feedback','worker',g]
            subprocess.run(args,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=log,stderr=log)
    started = perf_counter()
    with ThreadPoolExecutor(len(lanes)) as pool:
        list(pool.map(submit,lanes))
    evidence = {}
    for k in jobs:
        f = OUT/'answers'/k/'sealed.json'
        z = read(f)
        assert z['scores']==sha(f.with_name('answers.json')) and not z['GT_open_attempts']
        assert z['frozen']['final_parameter_sha256']==EXPECTED_WEIGHT_SHA and not z['cache_hits']
        evidence[k] = pinned(f)
    assert not guard
    write(OUT/'answers_seal.json',dict(evidence=evidence,plan=pinned(plan_path),admission=pinned(stage),
                                      wall=perf_counter()-started,GT_open_attempts=0))
    print('SEALED ANSWERS',len(evidence),flush=True)


def forecast():
    guard = run.gaze.generation_guard()
    answer = OUT/'answers_seal.json'
    proof = read(answer)
    assert not proof['GT_open_attempts']
    previous = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    known = defaultdict(set)
    by_video = defaultdict(list)
    start = perf_counter()
    for case,pin in proof['evidence'].items():
        stamp = verified(pin)
        folder = Path(pin[0]).parent
        assert stamp['scores'] == sha(folder/'answers.json')
        d,v = case.split('/')
        by_video[d,recording(v)].extend((case,r) for r in read(folder/'answers.json'))
    result = {}
    for (d, video), entries in sorted(by_video.items()):
        n = len(known[d])
        prior_videos = len({k[0] for k in known[d]})
        estimates = {a: weight(previous[d][a],n,prior_videos) for a in ARMS}
        ranked = sorted(entries,key=lambda u: (u[0],u[1]['t'],u[1]['q'],u[1]['track']))
        for key,row in ranked:
            result.setdefault(key,[]).append(dict(row,n_prior=n,recordings_prior=prior_videos,weights=estimates,
                updated={a:(1-estimates[a])*row['initial']+.5*estimates[a] for a in ARMS}))
        for key,row in ranked:
            tag = video, row['track']
            if tag in known[d]:
                continue
            known[d].add(tag)
            for a in ARMS:
                previous[d][a]+=deposit(row['initial'],row['answers'][a]['p'])
    p = OUT/'predictions.json'
    write(p,result)
    assert not guard
    write(OUT/'before_GT.json',dict(predictions=pinned(p),answers=pinned(answer),GT_open_attempts=0,
                                     seconds=perf_counter()-start))
    print('SEALED FORECASTS',sum(map(len,result.values())),flush=True)


def discrimination(y, p):
    result = dict(brier=float(np.mean((p-y)**2)),tp=int((y & (p>=.5)).sum()),fp=int((~y & (p>=.5)).sum()))
    n = int(y.sum())
    if 0 < n < len(y):
        ranks = rankdata(p)
        result['auroc'] = float((ranks[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
        idx = np.argsort(-p)
        last = np.r_[np.flatnonzero(p[idx][1:] != p[idx][:-1]),len(p)-1]
        tp = np.cumsum(y[idx])[last]
        result['ap'] = float((np.diff(tp,prepend=0)*tp/(last+1)).sum()/n)
    return result


def controls(data):
    y = np.asarray([r['now'] for r in data],bool)
    arms = {a: np.asarray([r['answer'][a] for r in data]) for a in ARMS}
    arms['HALF_SHRINK'] = .25+.5*arms['REPEAT']
    arms['HALF_ONLY'] = np.full(len(data),.5)
    priced = np.asarray([r['same_debit'] for r in data],bool)
    lists = defaultdict(list)
    for r in data:
        lists[r['key'],r['t'],r['q']].append(r['now'])
    return dict(all={a:discrimination(y,p) for a,p in arms.items()},
                same_debit={a:discrimination(y[priced],p[priced]) for a,p in arms.items()} if priced.any() else {},
                priced=int(priced.sum()),priced_positive=int(y[priced].sum()),
                old_visual=sum(r['old_visual'] for r in data),new_visual=sum(r['new_visual'] for r in data),
                pair_uncertain=float(np.mean([r['pair_uncertain'] for r in data])),
                pair_both=float(np.mean([r['pair_both'] for r in data])),
                mixed_same_frame_lists=sum(len(set(q))==2 for q in lists.values()))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    f = OUT/'before_GT.json'
    doc = read(f)
    assert not doc['GT_open_attempts']
    forecasted = verified(doc['predictions'])
    proof = verified(doc['answers'])
    plan = verified(proof['plan'])
    rows = defaultdict(list)
    for addr, current in forecasted.items():
        d,v = addr.split('/')
        target = plan['units'][addr]['target']
        md = run.gaze.subset_metadata(target,v)
        labels = truth(md,target,v)
        for u in current:
            now = bool(labels[u['q'],u['current']])
            past = bool(labels[u['q'],u['before']])
            rows[d].append(dict(key=addr,t=u['t'],track=u['track'],q=u['q'],now=now,past=past,
                                turn=u['n_prior']>=8 and u['recordings_prior']>=2,initial=u['initial'],
                                answer={a:u['answers'][a]['p'] for a in ARMS},forecast=u['updated'],
                                old_visual=u['detail']['old_tokens'],new_visual=u['answers']['REPEAT']['visual'],
                                pair_both=u['answers']['PAIR']['answer_stats'][2],
                                pair_uncertain=u['answers']['PAIR']['answer_stats'][4],
                                same_debit=u['detail']['old_tokens']==u['answers']['REPEAT']['visual']))
    stats={}
    def metrics(data):
        y = np.asarray([r['now'] for r in data],bool)
        p = np.asarray([r['past'] for r in data],bool)
        prior = np.asarray([r['initial'] for r in data])
        supported = np.asarray([r['turn'] for r in data],bool)
        arms = {}
        for a in ARMS:
            pred = np.asarray([r['answer'][a] for r in data])
            refined = np.asarray([r['forecast'][a] for r in data])
            arms[a] = dict(brier=float(np.mean((pred-y)**2)),
                           tp=int((y & (pred>=.5)).sum()),fp=int((~y & (pred>=.5)).sum()),
                           forecast_brier=float(np.mean((refined[supported]-p[supported])**2)) if supported.any() else None)
        return dict(n=len(data),positive=int(y.sum()),support=int(supported.sum()),arms=arms,
                    initial_brier=float(np.mean((prior[supported]-p[supported])**2)) if supported.any() else None)
    for d,data in rows.items():
        stats[d] = metrics(data)
        stats[d]['posthoc'] = controls(data)
        stats[d]['per_video'] = {v:metrics([r for r in data if r['key']==v]) for v in sorted({r['key'] for r in data})}
        if d in ('C3','C4'):
            groups = sorted({recording(r['key']) for r in data})
            if len(groups) >= 2:
                total = np.zeros((len(groups),4))
                for row in data:
                    i = groups.index(recording(row['key']))
                    total[i, 0] += 1
                    total[i, 1:] += [(row['answer'][a]-row['now'])**2 for a in ARMS]
                sample=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
                sums = total[sample].sum(1)
                stats[d]['cluster_count'] = len(groups)
                stats[d]['brier_differences_ci'] = {
                    a:np.quantile((sums[:,2]-sums[:,i])/sums[:,0],[.025,.975]).tolist()
                    for a,i in (('REPEAT',1),('SHAM',3))}
    kitti = [stats[d] for d in ('C2','C5') if d in stats]
    gate1 = (len(kitti)==2 and all(z['positive']>0 and
               all(z['arms']['PAIR']['brier']<=z['arms'][a]['brier']-.02 for a in ('REPEAT','SHAM'))
               and z['arms']['PAIR']['tp']>=z['arms']['REPEAT']['tp']-.05*z['positive'] for z in kitti))
    comparable = len(kitti)==2 and all(z['support'] for z in kitti)
    gate2 = (comparable and sum(z['support'] for z in kitti)>=30 and all(
               z['arms']['PAIR']['forecast_brier']<z['initial_brier'] for z in kitti)
             and sum(z['support']*(z['arms']['PAIR']['forecast_brier']-z['arms']['REPEAT']['forecast_brier'])
                     for z in kitti)<0)
    write(OUT/'scored.json',dict(results=stats,gates=dict(sensor=gate1,carry=gate2),predictions=pinned(f),
                                 assessment=rows))
    print('PAIR FEEDBACK',stats,gate1,gate2,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract','plan','launch','worker','forecast','evaluate'))
    parser.add_argument('lane',nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.lane)
    else:
        globals()[args.phase]()
