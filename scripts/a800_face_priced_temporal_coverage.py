"""Spend measured causal visual savings on previously unobserved physical tracks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.stats import rankdata
import torch

from scripts import a800_face_disagreement_review as review

NAME = 'face_priced_temporal_coverage_20261204'
OUT = Path('/dev/shm') / NAME
PROTOCOL = OUT / 'PROTOCOL.md'
MODULE = 'scripts.a800_face_priced_temporal_coverage'
ARMS = ('COVERAGE', 'RANDOM')
METHODS = ('COVERAGE', 'RANDOM', 'COVERAGE_FIXED', 'RANDOM_FIXED',
           'COVERAGE_ADD', 'RANDOM_ADD', 'COVERAGE_FEEDBACK', 'RANDOM_FEEDBACK')
gaze, dividend, run = review.gaze, review.native, review.run
read, write, pin, verify, sha = review.read, review.write, review.pin, review.verify, review.sha


def crop_schedule(key, obs, anchor, raw, kinds, qt, root_tracks, replies, credit, fps):
    schedule, counter = {}, Counter()
    seen = {a: set() for a in ARMS}
    age = {}
    recent = np.zeros(anchor.shape[0], dtype=bool)
    paid = 0
    previous = {}
    last_t = None
    for t, ids in gaze.by_frame(obs).items():
        cols = {int(obs[j, 1]): int(j) for j in ids}
        continuing = cols.keys() & previous.keys() if last_t == t - 1 else set()
        age = {k: (age[k] + 1 if k in continuing else 1) for k in cols}
        roots = root_tracks.get(t, set())
        for arm in ARMS:
            seen[arm].intersection_update(continuing)
            seen[arm].update(roots)
        paid += credit.get(t, 0)
        counter['release'] += credit.get(t, 0)
        if paid >= 100:
            picks = {}
            ranks = {}
            for arm in ARMS:
                eligible = [k for k, j in cols.items() if k not in seen[arm] and np.any(qt == kinds[j])]
                if not eligible:
                    break
                if arm == 'RANDOM':
                    seed = int.from_bytes(sha256(f'{key}/{t}/physical'.encode()).digest()[:4], 'big')
                    rand = np.random.RandomState(seed)
                    track = eligible[rand.randint(len(eligible))]
                    questions = rand.permutation(np.flatnonzero(qt == kinds[cols[track]]))[:4].tolist()
                else:
                    scored = []
                    for track in eligible:
                        j = cols[track]
                        kind = kinds[j]
                        if kind not in ranks:
                            js = np.flatnonzero(kinds[ids] == kind)
                            qs = np.flatnonzero(qt == kind)
                            per = (rankdata(raw[np.ix_(qs, ids[js])], axis=1, method='average') - .5) / len(js)
                            ranks[kind] = qs, {ids[i]: per[:, h] for h, i in enumerate(js)}
                        qs, per = ranks[kind]
                        before = previous.get(track) if track in continuing else None
                        missing = ~anchor[qs, before] if before is not None else np.ones(len(qs), dtype=bool)
                        score = per[j] * (.5 + .5 * missing) * (.75 + .25 * recent[qs])
                        order = np.lexsort((qs, -score))[:4]
                        novelty = 1.25 if age[track] <= fps else 1.
                        scored.append((-float(score[order].mean()) * novelty, track, qs[order].tolist()))
                    _, track, questions = min(scored)
                picks[arm] = dict(track=track, queries=questions, first_second=age[track] <= fps,
                                   first_frame=age[track] == 1)
            if len(picks) == len(ARMS):
                n = min(len(x['queries']) for x in picks.values())
                for arm in ARMS:
                    picks[arm]['queries'] = picks[arm]['queries'][:n]
                    seen[arm].add(picks[arm]['track'])
                    counter[arm + '_first_second'] += picks[arm]['first_second']
                    counter[arm + '_first_frame'] += picks[arm]['first_frame']
                schedule[int(t)] = picks
                paid -= 100
                counter.update(crops=1, questions=n, outside_release=int(t not in credit))
        for (q, _), p in replies.get(t, {}).items():
            if p >= .90:
                recent[q] = True
        previous, last_t = cols, t
    assert 100 * len(schedule) + paid == counter['release']
    counter['unspent'] = paid
    return schedule, dict(counter)


def contract():
    track = np.array([[1,1],[1,2],[2,1],[2,2],[3,1],[3,2],[5,2]])
    x = np.ones((2, 7))
    typ = np.ones(7, int)
    root = {1: {1}}
    rates = {1: 50, 2: 60, 3: 90}
    inputs = ('test', track, x.astype(bool), x, typ, np.ones(2, int), root, {}, rates, 10)
    a, c = crop_schedule(*inputs)
    assert a[2]['COVERAGE']['track'] == 2 and a[5]['RANDOM']['track'] == 2
    assert len(a) == 2 and c['unspent'] == 0
    short, _ = crop_schedule('test', track[:4], x[:,:4].astype(bool), x[:,:4], typ[:4],
                             [1,1], root, {}, rates, 10)
    assert short == {2: a[2]}
    print('PASS visual credit accumulation, fixed cohort requests, and causal prefix', flush=True)


def plan_one(args):
    key, old, verified_tokens = args
    guard = gaze.generation_guard()
    pool = verify(old)
    donor = verify(verified_tokens)
    assert key == pool['key'] == donor['key'] and not donor['GT_open_attempts']
    parent = verify(pool['composite'])
    d, v = key.split('/')
    target, md, base, _, src = review.bank(key, parent, pool['source'])
    video = md['videos'][v]
    obs = np.asarray(video['observations'])
    raw = review.atoms.margin_cube(target, gaze.PAIRS[d][0], md, v)
    queries = md['episodes']
    roots = {t: {int(r['track_id']) for r in z} for t, z in src['requests'].items()}
    replies = review.original_replies(src, md)
    if target == 'KITTI-V2':
        kinds = dividend.clock.KINDS.typed_candidates(video)[0]
        qt = np.array([dividend.clock.KINDS.intent(q['query_text'])[0] for q in queries])
    else:
        kinds, qt = np.ones(len(obs), int), np.ones(len(queries), int)
    credit = {a['frame']: a['native_visual'] - a['visual'] + 100 * len(a['first'])
              for a in verify(donor['data'])}
    assert all(n > 0 for n in credit.values())
    assert sum(credit.values()) == donor['cost'].get('duplicate_visual', 0)
    fps = review.archive.FPS[target]
    schedule, cost = crop_schedule(key, obs, base, raw, kinds, qt, roots, replies, credit, fps)
    cut = int((obs[0,0] + obs[-1,0]) // 2)
    ok = obs[:,0] <= cut
    prefix, _ = crop_schedule(key, obs[ok], base[:,ok], raw[:,ok], kinds[ok], qt, roots, replies, credit, fps)
    assert prefix == {k: r for k, r in schedule.items() if k <= cut} and not guard
    p = OUT / 'plans' / key / 'seal.json'
    write(p, dict(key=key, schedule=schedule, release=credit, cost=cost, parent=old,
                  donor=verified_tokens, mid=cut, queries=len(queries), GT_open_attempts=0))
    return key, pin(p)


def prepare():
    start = perf_counter()
    guard = gaze.generation_guard()
    previous = review.OUT / 'plan.json'
    old = read(previous)
    evidence = dividend.OUT / 'evidence.json'
    v = read(evidence)
    a, b = old['units'], v['units']
    assert set(a) == set(b) and len(a) == 148 and v['passed']
    with ProcessPoolExecutor(14) as pool:
        plan = dict(pool.map(plan_one, [(k, x, b[k]) for k, x in a.items()]))
    chosen = [k for k in plan if gaze.PAIRS[k[:2]][1] == 'KITTI-V2' or
              k.split('/')[1] in ('dancetrack0004', 'v_00HRwkvvjtQ_c001')]
    stats = defaultdict(Counter)
    assert sum(verify(x)['queries'] for x in plan.values()) == 3506
    for k, x in plan.items():
        stats[k[:2]].update(verify(x)['cost'])
    assert sum(c['release'] for c in stats.values()) == v['cost']['duplicate_visual'] and len(chosen) == 12
    assert not guard
    write(OUT / 'plan.json', dict(units=plan, pilot=chosen, protocol=pin(PROTOCOL), source=pin(previous),
                                donor=pin(evidence), cost=stats, seconds=perf_counter() - start, GT_open_attempts=0))
    print('SEALED CAUSAL TOKEN BUDGET', dict(stats), flush=True)


def perform_asset(job, teacher, guard):
    asset = verify(job)
    k = asset['key']
    path = OUT / 'evidence' / k / 'seal.json'
    if path.exists():
        x = read(path)
        assert x['source'] == list(job) and not x['GT_open_attempts']
        verify(x['data'])
        return pin(path)
    d, v = k.split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target, v)
    video = md['videos'][v]
    obs = np.asarray(video['observations'])
    boxes = np.asarray([a.split(',')[2:6] for a in video['lines']], dtype=float)
    extension = '.jpg' if target == 'SportsMOT' else '.png'
    backend = teacher.backend
    score = Counter()
    effects = []
    begin = perf_counter()
    for t, ids in gaze.by_frame(obs).items():
        a = asset['schedule'].get(str(t))
        if a is None:
            continue
        where = {int(obs[j,1]): int(j) for j in ids}
        start = perf_counter()
        file = Path(video['image_root']) / f'{t:06d}{extension}'
        with Image.open(file) as im:
            image = im.convert('RGB')
        score['render'] += perf_counter() - start
        rows = {}
        for arm in (ARMS if len(effects) % 2 == 0 else ARMS[::-1]):
            plan = a[arm]
            track = plan['track']
            start = perf_counter()
            box = boxes[where[track]]
            x, y, w, h = box
            crop = backend.upstream['crop_with_margin'](image, box, .20, None, 8)
            view = crop.resize((320,320))
            coord = f'{(x+w/2)/image.width:.3f} {(y+h/2)/image.height:.3f}'
            prompts = [teacher.prompts['official_single'].format(coord=coord, sentence=md['episodes'][q]['query_text'])
                       for q in plan['queries']]
            group = dividend.branch_data(backend, [view], prompts)
            torch.cuda.synchronize()
            score[arm+'_prepare'] += perf_counter() - start
            start = perf_counter()
            p, fee = dividend.forward(backend, [group])
            torch.cuda.synchronize()
            score[arm+'_seconds'] += perf_counter() - start
            assert len(p) == len(prompts) and fee['visual'] == 100
            score.update({arm+'_forwards':1, arm+'_visual':fee['visual'], arm+'_language':fee['language'],
                          arm+'_questions':len(prompts)})
            error = []
            if len(effects) < 4:
                start = perf_counter()
                plain = backend.forward([[view] for _ in prompts], prompts)
                torch.cuda.synchronize()
                score[arm+'_audit_seconds'] += perf_counter() - start
                score[arm+'_audit_calls'] += 1
                error = [abs(num - q['yes_probability']) for num, q in zip(p, plain, strict=True)]
            rows[arm] = dict(results=[(q, track, s) for q, s in zip(plan['queries'], p, strict=True)],
                             parity=error, input_sha=dividend.images_sha([view]), schema=plan,
                             image_file=str(file))
        effects.append(dict(t=t, arms=rows))
        backend.check_versions()
    assert len(effects) == asset['cost'].get('crops', 0) and not guard
    p = path.with_name('answers.json')
    write(p, effects)
    write(path, dict(key=k, source=job, data=pin(p), cost=score, seconds=perf_counter()-begin,
                     peak=torch.cuda.max_memory_allocated(), GT_open_attempts=0))
    return pin(path)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    p = OUT / 'plan.json'
    a = read(p)
    assignment = read(OUT / 'admission.json')
    assert assignment['plan'] == sha(p)
    instance = dividend.native.IncrementalTeacher(dividend.native.cold.kd.ROOT, [],
                    OUT / f'gpu_{gpu}.sqlite', pf_mode='FACE_V6')
    dividend.packed.FP32_HEAD = True
    units = {k: perform_asset(a['units'][k], instance, guard) for k in assignment['jobs'][gpu]}
    teacher = instance.close()
    assert teacher['teacher_weight_sha256'] == dividend.EXPECTED_WEIGHT_SHA
    assert teacher['backend_unmodified'] and not teacher['cache_hits'] and not guard
    write(OUT / f'gpu_{gpu}.json', dict(units=units, teacher=teacher, GT_open_attempts=0))


def launch():
    start = perf_counter()
    p = OUT / 'plan.json'
    a = read(p)
    assert a['protocol'] == list(pin(PROTOCOL)) and not a['GT_open_attempts']
    available = dividend.native.cold.snapshot()
    weights = {k: verify(a['units'][k])['cost'].get('crops',0) for k in a['pilot']}
    cards = [g for g,r in sorted(available.items(), key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
             if 'A800' in r['name'] and int(r['memory.free']) >= 20480]
    assert cards
    groups, n = {g: [] for g in cards}, Counter()
    for k in sorted(weights, key=lambda z: -weights[z]):
        g = min(cards, key=n.__getitem__)
        groups[g].append(k)
        n[g] += max(1, weights[k])
    write(OUT / 'admission.json', dict(snapshot=available, jobs=groups, plan=sha(p)))
    print('A800 PILOT', dict(n), weights, flush=True)

    def run_one(g):
        with (OUT / f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',g], check=True, stdout=log,
                           stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=g))

    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(run_one, cards))
    traces, score, stats = {}, Counter(), defaultdict(list)
    workers = [pin(OUT / f'gpu_{g}.json') for g in cards]
    for stamp in workers:
        for k, unit in verify(stamp)['units'].items():
            traces[k] = unit
            r = verify(unit)
            score.update(r['cost'])
            for box in verify(r['data']):
                for arm in ARMS:
                    stats[arm].extend(box['arms'][arm]['parity'])
    assert set(traces) == set(a['pilot'])
    for x in ('forwards','visual','questions'):
        assert score['COVERAGE_'+x] == score['RANDOM_'+x]
    assert score['COVERAGE_forwards'] == sum(weights.values())
    p99 = {k: float(np.quantile(v,.99)) for k,v in stats.items()}
    gate = bool(p99) and all(x <= .075 for x in p99.values())
    write(OUT / 'evidence.json', dict(units=traces, workers=workers, plan=pin(p), checks=p99,
                    gate=gate, cost=score, seconds=perf_counter()-start, GT_open_attempts=0))
    print('PAID APPEARANCE EVIDENCE SEALED', gate, p99, score, flush=True)


def model_inputs(key, plan):
    previous = verify(plan['parent'])
    sealed = verify(previous['composite'])
    target, md, base, alt, book = review.bank(key, sealed, previous['source'])
    d, v = key.split('/')
    obs = np.asarray(md['videos'][v]['observations'])
    return sealed, target, md, obs, base, alt, book


def predict_one(stamp):
    guard = gaze.generation_guard()
    record = verify(stamp)
    plan = verify(record['source'])
    k = record['key']
    sealed, target, md, obs, base, alt, book = model_inputs(k, plan)
    d,v = k.split('/')
    raw = review.atoms.margin_cube(target, gaze.PAIRS[d][0], md, v)
    roots = review.original_replies(book, md)
    fps = review.archive.FPS[target]
    results = verify(record['data'])
    frames = {x['t']:{a:row['results'] for a, row in x['arms'].items()} for x in results}
    keep = obs[:,0] <= plan['mid']
    old_frames = {t:row for t,row in frames.items() if t <= plan['mid']}

    def readings(obs, base, raw, selected):
        by_method = {}
        feedback = {}
        for arm in ARMS:
            # Use the same established readout and cross-track validation on each arm.
            tape = {t:{'GUIDED':s[arm]} for t,s in selected.items()}
            masks, _, notes = review.adjudicate(obs, base, ~base, raw, tape, roots, fps)
            by_method[arm] = masks['TEST_GUIDE']
            by_method[arm+'_FIXED'] = masks['GUIDE_FIXED']
            by_method[arm+'_ADD'] = base | masks['TEST_GUIDE']
            by_method[arm+'_FEEDBACK'] = masks['TEST_RSI']
            feedback[arm] = notes
        return by_method, feedback

    masks, diag = readings(obs, base, raw, frames)
    head, _ = readings(obs[keep], base[:,keep], raw[:,keep], old_frames)
    old, seal = sealed['tasks']['COVER_FIXED'], sealed['pins']['COVER_FIXED']
    folder = OUT/'tracking'/'masks'/k
    prefix = dict(unit=dict(case=dict(pair=d,evaluated_video=v)), baseline_sha=seal)
    tasks = {'BASE':old}
    for m in METHODS:
        x = masks[m]
        np.testing.assert_array_equal(x[:,keep], head[m])
        tasks[m] = (run.official.compact.save_mask(folder/m,md,x.ravel(),prefix,m,old)
                    if not np.array_equal(x,base) else old)
    assert not guard
    return run.official.seal(folder, dict(key=k, tasks=tasks,
              audit=dict(cost=record['cost'],counts={},past_feedback=diag,source=stamp,prefix=True)))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    a = OUT/'evidence.json'
    e = read(a)
    assert len(e['units']) == 12 and not e['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(predict_one,e['units'].values()))
    assert len(units) == 12 and not guard
    path = OUT/'tracking'/'before_GT.json'
    write(path, dict(units=units, sources=dict(map(pin, (a, PROTOCOL))), GT_open_attempts=0,
                     seconds=perf_counter()-start, totals=dict(videos=len(units))))
    print('PAID PILOT PREDICTIONS SEALED',flush=True)


def reach_one(src):
    from scripts.a800_face_proxy_risk import truth

    plan = verify(src)
    assert not plan['GT_open_attempts']
    k = plan['key']
    sealed, target, md, obs, base, other, book = model_inputs(k, plan)
    d,v = k.split('/')
    roots = review.original_replies(book, md)
    y = truth(md, target,v)
    schedule = {int(t):dict({a:[(q,r['track'],.5) for q in r['queries']] for a,r in row.items()})
                for t,row in plan['schedule'].items()}
    ttl = 10 * review.archive.FPS[target]
    live = {a:{} for a in ARMS}
    masks = {a:np.zeros_like(base) for a in ARMS}
    prev = None
    for t, cols in gaze.by_frame(obs).items():
        tracks = {int(obs[j,1]):int(j) for j in cols}
        for a in ARMS:
            live[a] = {p:at for p,at in live[a].items()
                       if prev==t-1 and t-at < ttl and p[1] in tracks and p not in roots.get(t,{})}
            for q,k,_ in schedule.get(t,{}).get(a,()):
                assert (q,k) not in roots.get(t,{})
                live[a][q,k] = t
            for q,k in live[a]:
                masks[a][q,tracks[k]] = True
        prev = t
    missed = y & ~base
    wrong = base & ~y
    counts = Counter(original_missed=int(missed.sum()), original_wrong=int(wrong.sum()),
                     both_missed=int((missed & ~other).sum()))
    for a,m in masks.items():
        counts.update({a+'_missed':int((missed & m).sum()),a+'_wrong':int((wrong & m).sum()),
                       a+'_both_missed':int((missed & ~other & m).sum()), a+'_rows':int(m.sum())})
    return d,counts


def matched_pilot(stamp):
    from scripts.a800_face_proxy_risk import truth

    item = verify(stamp)
    evidence = verify(item['audit']['source'])
    plan = verify(evidence['source'])
    key = item['key']
    _, target, md, _, base, other, _ = model_inputs(key, plan)
    y = truth(md,target,key.split('/')[1])
    counts = {}
    for a in METHODS:
        x = run.official.fair.source_mask(item['tasks'][a],item['pins'][a],md)
        gain, loss = x & ~base, ~x & base
        counts[a] = dict(gain=int((gain & y).sum()), spurious=int((gain & ~y).sum()),
                         removed=int((loss & ~y).sum()), missed=int((loss & y).sum()),
                         joint_new=int((gain & y & ~other).sum()))
    return key[:2],counts


def evaluate():
    p = OUT/'tracking'/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts'] and len(z['units']) == 12
    plan = read(OUT/'plan.json')
    evidence = read(OUT/'evidence.json')
    dst = OUT/'tracking'
    results = run.official.evaluate(dst, methods=METHODS, expected_units=12,
                       comparisons=[(a,'BASE') for a in METHODS]+[('COVERAGE','RANDOM')],
                       aggregate_existing=(dst/'official_receipts.json').exists())
    groups = results['metrics']['native']
    score = {a:float(np.mean([row[a]['HOTA'] for row in groups.values()])) for a in ('BASE',*METHODS)}
    gate = dict(numeric=evidence['gate'], paired_gain=score['COVERAGE']-score['RANDOM'],
                parent_gain=score['COVERAGE']-score['BASE'],
                kitti={k:groups[k]['COVERAGE']['HOTA']-groups[k]['BASE']['HOTA'] for k in ('C2','C5')})
    gate['passed'] = (gate['numeric'] and gate['paired_gain']>=.25 and gate['parent_gain']>=.25
                     and min(gate['kitti'].values())>=0)
    coverage = defaultdict(Counter)
    diagnosis = defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(14) as pool:
        for d,row in pool.map(reach_one, plan['units'].values()):
            coverage[d].update(row)
        for d,row in pool.map(matched_pilot, z['units'].items()):
            for a,c in row.items():
                diagnosis[d][a].update(c)
    write(OUT/'RESULT.json', dict(pilot=results, macro=score, gate=gate, coverage=coverage,
          edits=diagnosis, coverage_scope=148, pilot_scope=12, offline_uses_GT=True,
          prediction=pin(p), evidence=pin(OUT/'evidence.json')))
    print('PAID PILOT OFFICIAL',score,gate,flush=True)


if __name__=='__main__':
    cmd = ArgumentParser()
    cmd.add_argument('mode')
    cmd.add_argument('gpu',nargs='?')
    args = cmd.parse_args()
    if args.mode=='worker':
        worker(args.gpu)
    else:
        globals()[args.mode]()
