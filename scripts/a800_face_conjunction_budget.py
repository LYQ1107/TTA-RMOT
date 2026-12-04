"""Compare condition closure to whole and atom follow-ups at identical foveal sites."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

import a800_face_preserved_root_attributes as parent

OUT = Path('/dev/shm/face_conjunction_budget_20261204')
METHODS = ('WHOLE', 'ATOM', 'MIXED', 'MIXED_RSI', 'MIXED_FIXED')
gaze, official, native = parent.gaze, parent.official, parent.native
read, write, pin, verify, sha = parent.read, parent.write, parent.pin, parent.verify, parent.sha


def missing_kind(atom):
    if parent.static(atom):
        return 'static'
    if atom in parent.PRED.STATE or atom.startswith(('direction:', 'facing:')):
        return 'motion_or_heading'
    if atom.startswith('position:'):
        return 'position'
    if atom in {'player', 'goalkeeper', 'libero', 'referee', 'coach'} or atom.startswith(('team:', 'role:')):
        return 'team_or_role'
    return 'other'


def close_questions(options, risk, known, limit):
    weight, number = Counter(), Counter()
    for q, atoms in options.items():
        left = frozenset(atoms) - known
        if left and len(left) <= limit and all(map(parent.static, left)):
            weight[left] += float(risk[q])
            number[left] += 1
    if not weight:
        return ()
    words = sorted(set().union(*weight))
    candidates = []
    for size in range(1, min(limit, len(words)) + 1):
        for option in combinations(words, size):
            subsets = [frozenset(x) for k in range(1, size + 1) for x in combinations(option, k)]
            score = sum(weight[s] for s in subsets)
            count = sum(number[s] for s in subsets)
            if count:
                candidates.append((-score, -count, size, option))
    return min(candidates)[-1]


def expire(bank, live, time, hold):
    for track, queries in list(bank.items()):
        if track not in live:
            del bank[track]
        else:
            for q, (at, *_) in list(queries.items()):
                if time - at >= hold:
                    del queries[q]


def schedule(obs, base, raw, kind, qtype, requirements, roots, source, old, fps):
    history = {k: defaultdict(dict) for k in ('lock', 'ATOM', 'MIXED', 'WHOLE')}
    by_atom = defaultdict(set)
    for q, req in enumerate(requirements):
        for atom in filter(parent.static, req):
            by_atom[qtype[q], atom].add(q)
    previous = None
    earlier = {}
    plan = {}
    counts = Counter()
    for t, cols in gaze.by_frame(obs).items():
        now = {int(obs[j,1]): int(j) for j in cols}
        live = set(now) & set(earlier) if previous == t - 1 else set()
        for bank in history.values():
            expire(bank, live, t, 10 * fps)
        for q, track in roots.get(t, {}):
            history['lock'][track][q] = (t,)
        for q, track, _ in source.get(t, ()):
            history['lock'][track][q] = (t,)
        if t in old:
            record = old[t]
            track = record['k']
            col = now[track]
            assert col == record['index']
            limit = len(record['atom'])
            assert limit == len(record['whole']) and 0 < limit <= 2
            risk = .25 + .75 * np.abs((base[:, earlier[track]] if track in live else raw[:, col] > 0)
                                     - expit(np.clip(raw[:, col], -20., 20.)))
            options = {q: requirements[q] for q in np.flatnonzero(qtype == kind[col]).tolist()
                       if requirements[q] and q not in history['lock'][track]
                       and q not in history['WHOLE'][track]}
            atoms = close_questions(options, risk, set(history['MIXED'][track]), limit)
            whole = record['whole'][:limit - len(atoms)]
            assert len(atoms) + len(whole) == limit and not set(whole) & set(history['lock'][track])
            plan[t] = dict(k=track, index=col, root=record['root'], atom=list(atoms), whole=whole)
            for name, words in (('ATOM', record['atom']), ('MIXED', atoms), ('WHOLE', whole)):
                history[name][track].update(dict.fromkeys(words, (t,)))
            counts.update(sites=1, atom_slots=len(atoms), whole_slots=len(whole))

        for name in ('ATOM', 'MIXED'):
            for track, picked in history[name].items():
                col = now[track]
                related = set().union(*(by_atom[kind[col], atom] for atom in picked))
                for q in related.difference(history['lock'][track]):
                    left = set(requirements[q]).difference(picked)
                    counts[name+'_touched'] += 1
                    if left:
                        counts[name+'_incomplete'] += 1
                        for group in set(map(missing_kind, left)):
                            counts[name+'_missing_'+group] += 1
                    else:
                        counts[name+'_complete'] += 1
        previous, earlier = t, now
    return plan, counts


def contract():
    q = {0: ('car','body:red'), 1: ('car','body:red'), 2: ('car','moving'), 3: ('car','body:black')}
    assert close_questions(q, [1., .8, 10., .7], {'car'}, 1) == ('body:red',)
    assert close_questions(q, [1., .8, 10., .7], set(), 2) == ('body:red','car')
    assert close_questions({2:q[2]}, [1., .8, 10., .7], {'car'}, 2) == ()
    assert parent.sign_from(('car','moving'), {'car':(1,.96)}) == 0
    assert missing_kind('dancing') == 'motion_or_heading'
    assert missing_kind('team:red') == 'team_or_role'
    assert missing_kind('position:left') == 'position'
    print('PASS exact conjunction selection, unsupported terms, and partial evidence', flush=True)


def prepare_unit(entry):
    guard = gaze.generation_guard()
    p = verify(entry)
    key = p['key']
    d, v = key.split('/')
    _, target = gaze.PAIRS[d]
    md, obs, base, raw, kind, roots, source, fps = parent.old.inputs(p['before'], p['evidence'])
    text, requirements, _, qtype = parent.text_bank(md, target)
    old = {int(t): r for t, r in p['schedule'].items()}
    arguments = (qtype, requirements, roots, source, old, fps)
    plan, counts = schedule(obs, base, raw, kind, *arguments)
    half = obs[:,0] <= (obs[:,0].min() + obs[:,0].max()) // 2
    keep = np.flatnonzero(half)
    short, _ = schedule(obs[half], base[:,half], raw[:,half], kind[half], *arguments[:-2],
                        {t: {**r, 'index': int(np.searchsorted(keep, r['index']))}
                         for t,r in old.items() if t <= obs[half,0].max()}, fps)
    for r in short.values():
        r['index'] = int(keep[r['index']])
    assert short == {t:r for t,r in plan.items() if t <= obs[half,0].max()}
    assert counts['ATOM_touched'] >= counts['ATOM_complete'] and not guard
    f = OUT/'plan'/key/'seal.json'
    write(f, dict(key=key, parent=entry, schedule=plan, coverage=counts, queries=len(text), GT_open_attempts=0))
    return key, pin(f)


def prepare():
    begin = perf_counter()
    contract()
    p = parent.OUT/'plan.json'
    f = parent.OUT/'tracking'/'before_GT.json'
    a, b = map(read, (p, f))
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    with ProcessPoolExecutor(24) as pool:
        rows = dict(pool.map(prepare_unit, a['units'].values()))
    counts = defaultdict(Counter)
    for key, entry in rows.items():
        c = verify(entry)
        counts[key[:2]].update(c['coverage'])
        counts[key[:2]]['queries'] += c['queries']
    assert len(rows) == 148
    assert sum(x['queries'] for x in counts.values()) == 3506
    assert sum(x['sites'] for x in counts.values()) == 3622
    assert sum(x['atom_slots']+x['whole_slots'] for x in counts.values()) == 6944
    write(OUT/'plan.json', dict(units=rows, counts=counts, seconds=perf_counter()-begin,
                               sources=dict(map(pin,(p,f,OUT/'PROTOCOL.md'))), GT_open_attempts=0))
    print('SEALED CONJUNCTION PLAN', dict(counts), flush=True)


def acquire(stamp, teacher, guard):
    x = verify(stamp)
    key = x['key']
    f = OUT/'answers'/key/'seal.json'
    if f.exists():
        existing = read(f)
        assert existing['plan'] == list(stamp) and not existing['GT_open_attempts']
        verify(existing['data'])
        return pin(f)
    d, v = key.split('/')
    _, target = gaze.PAIRS[d]
    p = verify(x['parent'])
    m, obs, _, _, _, _, paid, _ = parent.old.inputs(p['before'], p['evidence'])
    video = m['videos'][v]
    frames = parent.pixel_receipts(verify(p['evidence']), target)
    queries = [q['query_text'] for q in m['episodes']]
    xywh = np.array([s.split(',')[2:6] for s in video['lines']], float)
    ext = '.jpg' if target == 'SportsMOT' else '.png'
    cost = Counter()
    rows = []
    start = perf_counter()
    backend = teacher.backend
    prompt = teacher.prompts['official_single']
    for t, entry in sorted(x['schedule'].items(),key=lambda item:int(item[0])):
        at = perf_counter()
        frame, j = int(t), entry['index']
        assert tuple(obs[j]) == (frame, entry['k'])
        with Image.open(Path(video['image_root'])/f'{frame:06d}{ext}') as image:
            rgb = image.convert('RGB')
        crop = backend.upstream['crop_with_margin'](rgb, xywh[j], .2, None, 8)
        view = (crop.resize((320,320)) if target == 'KITTI-V2'
                else crop.resize((256,256), Image.Resampling.LANCZOS))
        h = native.images_sha([view])
        assert h == frames[frame]
        x0,y0,w,h0 = xywh[j]
        center = f'{(x0+w/2)/rgb.width:.3f} {(y0+h0/2)/rgb.height:.3f}'
        subjects = [queries[q] for q in entry['root'] + entry['whole']]
        subjects.extend('the tracked object ' + parent.PRED.atomic_text(a) for a in entry['atom'])
        prompts = [prompt.format(coord=center, sentence=q) for q in subjects]
        cost['render'] += perf_counter() - at
        at = perf_counter()
        packed = native.branch_data(backend,[view],prompts)
        torch.cuda.synchronize()
        cost['prepare'] += perf_counter() - at
        at = perf_counter()
        scores, budget = native.forward(backend, [packed])
        torch.cuda.synchronize()
        cost['forward_sec'] += perf_counter() - at
        cost.update(visual=budget['visual'], text=budget['language'], forwards=1, questions=len(scores))
        num = len(entry['root'])
        split = num + len(entry['whole'])
        assert len(scores) == len(prompts)
        exact = [p_yes for q,k,p_yes in paid[frame]]
        assert entry['root'] == [q for q,k,p_yes in paid[frame]]
        rows.append(dict(t=frame, **entry, crop_sha=h, whole_scores=scores[num:split],
                         atom_scores=scores[split:], root_delta=np.abs(np.asarray(exact)-scores[:num]).tolist(),
                         root_flips=sum(parent.review.label(p) != parent.review.label(q)
                                        for p,q in zip(exact,scores[:num],strict=True))))
        backend.check_versions()
    assert not guard
    data = f.with_name('answers.json')
    write(data, rows)
    write(f, dict(key=key, plan=stamp, data=pin(data), cost=cost, wall=perf_counter()-start,
                  peak=torch.cuda.max_memory_allocated(), GT_open_attempts=0))
    return pin(f)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    src = OUT/'plan.json'
    p = read(src)
    assignment = read(OUT/'admission.json')
    assert assignment['plan'] == sha(src)
    teacher = native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                       OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    native.packed.FP32_HEAD = True
    evidence = {}
    for key in assignment['jobs'][gpu]:
        evidence[key] = acquire(p['units'][key], teacher, guard)
        print('SEALED CONJUNCTION ANSWERS', key, flush=True)
    flags = teacher.close()
    assert not guard and not flags['cache_hits'] and flags['backend_unmodified']
    assert flags['teacher_weight_sha256'] == native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{gpu}.json',dict(units=evidence, teacher=flags, GT_open_attempts=0))


def launch():
    start = perf_counter()
    src = OUT/'plan.json'
    p = read(src)
    assert not p['GT_open_attempts'] and all(sha(Path(f)) == h for f,h in p['sources'].items())
    counts = {k:verify(s)['coverage'].get('sites',0) for k,s in p['units'].items()}
    admitted = native.native.cold.snapshot()
    gpus = [g for g,r in sorted(admitted.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
            if 'A800' in r['name'] and int(r['memory.free']) >= 20480]
    assert gpus
    pairs = {g:[] for g in gpus}
    balance = Counter()
    for k,n in sorted(counts.items(),key=lambda x:-x[1]):
        if n:
            g = min(gpus,key=balance.__getitem__)
            pairs[g].append(k)
            balance[g] += n
    write(OUT/'admission.json',dict(jobs=pairs, resources=admitted, plan=sha(src)))
    print('ADMITTED A800 CARDS', dict(balance), flush=True)
    def run(gpu):
        with (OUT/f'gpu_{gpu}.log').open('a') as f:
            subprocess.run([sys.executable,'-u',__file__,'worker',gpu],check=True,stdout=f,stderr=subprocess.STDOUT,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(run,gpus))
    workers = [pin(OUT/f'worker_{g}.json') for g in gpus]
    evidence = {k:s for w in workers for k,s in verify(w)['units'].items()}
    assert set(evidence) == {k for k,v in counts.items() if v}
    costs = defaultdict(Counter)
    delta = []
    flips = 0
    peak = 0
    for k,w in evidence.items():
        f = verify(w)
        costs[k[:2]].update(f['cost'])
        peak = max(peak,f['peak'])
        for row in verify(f['data']):
            delta.extend(row['root_delta'])
            flips += row['root_flips']
    total = sum(costs.values(), Counter())
    assert total['forwards'] == 3622 and total['questions'] == 21405 and total['visual'] == 300064
    assert len(delta) == 14461
    write(OUT/'answers.json',dict(units=evidence, workers=workers, costs=costs, total=total,
                  root_p99=float(np.quantile(delta,.99)), root_flips=flips, peak=peak,
                  wall=perf_counter()-start, GT_open_attempts=0))
    print('SEALED ACTUAL CONJUNCTION ANSWERS',total,flush=True)


def readout(key, obs, base, raw, kind, qtype, requirements, text, roots, source, answers, fps, calibration):
    result = {a:base.copy() for a in METHODS if a.startswith('MIXED')}
    history = {k:defaultdict(dict) for k in ('lock','atom','whole','feedback')}
    previous, earlier = None, set()
    words = defaultdict(set)
    for q, req in enumerate(requirements):
        for atom in filter(parent.static, req):
            words[qtype[q], atom].add(q)
    notes = Counter()
    for t, cols in gaze.by_frame(obs).items():
        here = {int(obs[j,1]):int(j) for j in cols}
        live = set(here) & earlier if previous == t - 1 else set()
        for bank in history.values():
            expire(bank,live,t,10*fps)
        originals = {**roots.get(t,{}), **{(q,k):p for q,k,p in source.get(t,())}}
        for (q,k), score in originals.items():
            feedback = history['feedback'][k].pop(q,None)
            sign = parent.review.label(score)
            if feedback is not None and sign:
                at,typ,guess = feedback
                assert at < t
                if calibration.update((typ,guess),(key,k),text[q],int(guess==sign)):
                    notes['feedback'] += 1
                    notes['feedback_correct'] += int(guess==sign)
            history['lock'][k][q] = (t,)
            history['whole'][k].pop(q,None)
        if t in answers:
            row = answers[t]
            k = row['k']
            for name, ids in (('whole',row['whole']),('atom',row['atom'])):
                history[name][k].update({q:(t,p) for q,p in zip(ids,row[name+'_scores'], strict=True)})
        decisions = defaultdict(dict)
        audits = defaultdict(dict)
        for k in set(history['whole']) | set(history['atom']):
            j = here[k]
            typ = kind[j]
            atom = history['atom'][k]
            own = history['whole'][k]
            qs = set(own).union(*(words[typ,a] for a in atom))
            for q in sorted(qs.difference(history['lock'][k])):
                whole = parent.review.label(own[q][1]) if q in own else 0
                sign = whole or parent.sign_from(requirements[q],atom)
                if not sign:
                    continue
                decisions[q][j] = sign
                if whole or calibration.accept((typ,sign),(key,k),text[q]):
                    audits[q][j] = sign
                notes['whole' if whole else 'atom'] += 1
                if not whole and (t in answers and answers[t]['k']==k):
                    history['feedback'][k].setdefault(q,(t,typ,sign))
        locks = defaultdict(set)
        for k, terms in history['lock'].items():
            for q in terms:
                locks[q].add(here[k])
        for q, votes in decisions.items():
            for j,s in votes.items():
                result['MIXED'][q,j] = s>0
            for j,s in audits[q].items():
                result['MIXED_RSI'][q,j] = s>0
            all_votes = np.array([votes.get(j,0) for j in cols])
            protected = np.array([j in locks[q] for j in cols])
            y = base[q,cols]
            result['MIXED_FIXED'][q,cols] = parent.PRED.transfer_count(
                y,protected,all_votes,y,raw[q,cols],obs[cols,1])
        previous, earlier = t, set(here)
    return result, notes


def decode_unit(job, calibration):
    guard = gaze.generation_guard()
    key,entry,past,answers = job
    h = verify(entry)
    p = verify(h['parent'])
    frozen = verify(past)
    d,v = key.split('/')
    _,target = gaze.PAIRS[d]
    tasks = {a:frozen['tasks'][a] for a in ('BASE','WHOLE','ATOM')}
    folder = OUT/'tracking'/'masks'/key
    counts = {}
    if answers is not None:
        evidence = verify(answers)
        assert list(entry) == evidence['plan'] and not evidence['GT_open_attempts']
        responses = {r['t']:r for r in verify(evidence['data'])}
        md,obs,base,raw,kind,roots,source,fps = parent.old.inputs(p['before'],p['evidence'])
        text,need,_,qtype = parent.text_bank(md,target)
        half = obs[:,0] <= (obs[:,0].min()+obs[:,0].max())//2
        prior = deepcopy(calibration)
        result,counts = readout(key,obs,base,raw,kind,qtype,need,text,roots,source,responses,fps,calibration)
        prefix,_ = readout(key,obs[half],base[:,half],raw[:,half],kind[half],qtype,need,text,
                           roots,source,responses,fps,prior)
        origin = tasks['BASE']
        doc = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=frozen['pins']['BASE'])
        for name,mask in result.items():
            np.testing.assert_array_equal(mask[:,half],prefix[name])
            if name.endswith('FIXED'):
                for cols in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(mask[:,cols].sum(1),base[:,cols].sum(1))
            tasks[name] = (origin if np.array_equal(mask,base) else official.compact.save_mask(
                            folder/name,md,mask.ravel(),doc,name,origin))
    else:
        tasks.update(dict.fromkeys((m for m in METHODS if m.startswith('MIXED')),tasks['BASE']))
    assert not guard
    return official.seal(folder,dict(key=key,tasks=tasks,audit=dict(counts=counts,costs={},prefix=True,
                                                                  source=entry,answers=answers)))


def direction(jobs):
    state = parent.Calibration()
    return [decode_unit(job,state) for job in sorted(jobs)]


def decode():
    begin = perf_counter()
    plan,found = OUT/'plan.json',OUT/'answers.json'
    original = parent.OUT/'tracking'/'before_GT.json'
    p,a,old = map(read,(plan,found,original))
    assert not any(x['GT_open_attempts'] for x in (p,a,old))
    pieces = defaultdict(list)
    previous = {verify(pair)['key']:pair for pair in old['units'].items()}
    for key,entry in p['units'].items():
        pieces[key[:2]].append((key,entry,previous[key],a['units'].get(key)))
    with ProcessPoolExecutor(6) as pool:
        units = dict(pair for group in pool.map(direction,pieces.values()) for pair in group)
    assert len(units) == 148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,seconds=perf_counter()-begin,GT_open_attempts=0,
                totals=dict(videos=148,queries=3506),sources=dict(map(pin,(plan,found,original,OUT/'PROTOCOL.md')))))
    print('SEALED CONJUNCTION PREDICTIONS', len(units),flush=True)


def changes(job):
    from scripts.a800_face_proxy_risk import truth
    f = verify(job)
    d,v = f['key'].split('/')
    _,target = gaze.PAIRS[d]
    m = gaze.subset_metadata(target,v)
    gt = truth(m,target,v)
    y = official.fair.source_mask(f['tasks']['BASE'],f['pins']['BASE'],m)
    table = {}
    for name,task in f['tasks'].items():
        p = official.fair.source_mask(task,f['pins'][name],m)
        added,removed = p&~y, y&~p
        table[name] = dict(recovered=int((added&gt).sum()), lost=int((removed&gt).sum()),
                           new_false=int((added&~gt).sum()),removed_false=int((removed&~gt).sum()),
                           selected=int(p.sum()))
    return d,table


def evaluate():
    s = perf_counter()
    folder = OUT/'tracking'
    f = read(folder/'before_GT.json')
    r = official.evaluate(folder,methods=METHODS,expected_units=148,comparisons=[
        *((m,'BASE') for m in METHODS),('MIXED','WHOLE'),('MIXED','ATOM'),
        ('MIXED_RSI','MIXED'),('MIXED_FIXED','MIXED')],
        aggregate_existing=(folder/'official_receipts.json').exists())
    table = r['metrics']['native']
    h = {a:float(np.mean([k[a]['HOTA'] for k in table.values()])) for a in ('BASE',*METHODS)}
    assert abs(h['BASE']-48.09818987694035) < 1e-10
    assert abs(h['WHOLE']-48.1444773538349) < 1e-10
    assert abs(h['ATOM']-48.14281177532282) < 1e-10
    edits = defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(16) as pool:
        for dr,items in pool.map(changes,f['units'].items()):
            for k,v in items.items():
                edits[dr][k].update(v)
    counts = defaultdict(Counter)
    for u in f['units'].items():
        x = verify(u)
        counts[x['key'][:2]].update(x['audit']['counts'])
    up = h['MIXED']-h['BASE']>=.2 and all(table[d]['MIXED']['HOTA']>=table[d]['BASE']['HOTA']
         for d in ('C2','C5')) and h['MIXED']>max(h['WHOLE'],h['ATOM'])
    write(OUT/'RESULT.json',dict(result=r,means=h,edits=edits,coverage=read(OUT/'plan.json')['counts'],
          cost=read(OUT/'answers.json'),apply=counts,passed=up,seconds=perf_counter()-s,
          sources=dict(map(pin,(OUT/'plan.json',OUT/'answers.json',folder/'before_GT.json',
                                folder/'official_receipts.json',parent.OUT/'RESULT.json',OUT/'PROTOCOL.md')))))
    print('OFFICIAL CONJUNCTION',h,up,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('test','plan','launch','worker','decode','evaluate'))
    parser.add_argument('device',nargs='?')
    a = parser.parse_args()
    if a.stage == 'worker':
        worker(a.device)
    else:
        dict(test=contract,plan=prepare,launch=launch,decode=decode,evaluate=evaluate)[a.stage]()
