"""Trade a complete paid crop for a competing same-frame candidate."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import softmax
import torch

import a800_face_vehicle_motion_factor as old

OUT = Path('/dev/shm/face_paid_panel_transfer_20261204')
follow, current, native, official, gaze = old.follow, old.current, old.native, old.official, old.gaze
read, write, pin, verify, sha = old.read, old.write, old.pin, old.verify, old.sha
crop = current.parent.old.crop
ARMS = ('RANK', 'RANDOM')
METHODS = ('DEBIT', *ARMS, 'RANK_AT_BASE', 'BASE_AT_RANK')


def percentiles(scores):
    pairs = scores[:, :, None] - scores[:, None, :]
    count = scores.shape[1]
    assert count >= 2 and np.isfinite(scores).all()
    return ((pairs > 0).sum(axis=2) + .5 * ((pairs == 0).sum(axis=2) - 1)) / (count - 1)


def select(key, obs, raw, kind, roots, paid, packets, fps):
    recent = defaultdict(dict)
    found, counts = [], Counter()
    earlier, previous = set(), None
    for frame, cols in gaze.by_frame(obs).items():
        visible = {int(obs[col, 1]): int(col) for col in cols}
        live = set(visible) & earlier if previous == frame - 1 else set()
        current.expire(recent, live, frame, 2 * fps + 1)
        for q, k in roots.get(frame, {}):
            recent[k][q] = (frame,)
        if frame in packets:
            p = packets[frame]
            k = p['k']
            j = visible[k]
            assert j == p['index']
            roots_here = p['root']
            questions = set(roots_here + p['whole'])
            counts.update(tiles=1, root_slots=len(roots_here), leaf_slots=len(questions)+len(p['atom']))
            same = [int(col) for col in cols if kind[col] == kind[j]]
            same = [col for col in same if np.isfinite(raw[roots_here, col]).all()]
            if roots_here and j in same and len(same) > 1:
                ranks = percentiles(raw[np.ix_(roots_here, same)]).mean(axis=0)
                baseline = float(ranks[same.index(j)])
                options = [(float(value), int(obs[col, 1]), col) for col, value in zip(same, ranks, strict=True)
                           if col != j and not questions.intersection(recent[int(obs[col, 1])])]
                if options:
                    counts['alternative_available'] += 1
                    value, candidate, col = min(options, key=lambda x: (-x[0], x[1]))
                    if value - baseline >= .20:
                        random = min(options, key=lambda x: (sha256(f'{key}/{frame}/{x[1]}/0'.encode()).digest(), x[1]))
                        found.append(dict(frame=int(frame), original=k, original_index=j,
                                          RANK=dict(track=candidate, index=col, rank=value),
                                          RANDOM=dict(track=random[1], index=random[2], rank=random[0]),
                                          original_rank=baseline, compatible=len(options)))
                        counts.update(moved=1, moved_leaves=len(p['root'])+len(p['whole'])+len(p['atom']),
                                      distinct_controls=int(random[1] != candidate))
        for q, k, _ in paid.get(frame, ()):
            recent[k][q] = (frame,)
        if frame in packets:
            p = packets[frame]
            for q in p['whole']:
                recent[p['k']][q] = (frame,)
        earlier, previous = set(visible), frame
    return found, counts


def contract():
    test = np.array([[.3, .3, .6], [.7, .7, 0.]])
    np.testing.assert_array_equal(percentiles(test), [[.25, .25, 1.], [.75, .75, 0.]])
    obs = np.array([[t, k] for t in (0, 1, 2) for k in (1, 2, 3)])
    raw = np.tile(np.array([-.4, .1, .6]), (1, 3))
    p = {t: dict(k=1, index=t*3, root=[0], whole=[], atom=[]) for t in (0, 1, 2)}
    roots = {0: {(0, 3): .99}}
    offers, _ = select('test', obs, raw, np.ones(len(obs)), roots, {}, p, 1)
    assert [r['RANK']['track'] for r in offers] == [2, 2, 2]
    assert all(r['original'] == 1 for r in offers)
    print('PASS tied percentiles, same-frame exclusion and past-history priority', flush=True)


def plan_one(job):
    key, source = job
    guard = gaze.generation_guard()
    _, _, _, target, _, _, obs, raw, kind, roots, paid, fps, packets = follow.prev.audit.inputs(source)
    assert target == 'KITTI-V2'
    events, counts = select(key, obs, raw, kind, roots, paid, packets, fps)
    cutoff = int((obs[:, 0].min() + obs[:, 0].max()) // 2)
    keep = obs[:, 0] <= cutoff
    prefix, _ = select(key, obs[keep], raw[:, keep], kind[keep], roots, paid, packets, fps)
    assert prefix == [r for r in events if r['frame'] <= cutoff]
    assert len({x['frame'] for x in events}) == len(events) and not guard
    where = OUT / 'plans' / key / 'seal.json'
    write(where, dict(key=key, source=source, events=events, counts=counts, GT_open_attempts=0))
    return key, pin(where)


def prepare():
    start = perf_counter()
    contract()
    guard = gaze.generation_guard()
    registry = read(old.baseline)
    assert not registry['GT_open_attempts'] and len(registry['units']) == 148
    active = [(k, r) for k, r in registry['units'].items() if k[:2] in ('C2', 'C5')]
    assert len(active) == 8
    with ProcessPoolExecutor(8) as pool:
        plans = dict(pool.map(plan_one, active))
    totals, videos = defaultdict(Counter), Counter()
    for k, p in plans.items():
        stat = verify(p)['counts']
        totals[k[:2]].update(stat)
        videos[k[:2]] += bool(stat.get('moved'))
    assert totals['C2']['tiles'] == 928 and totals['C5']['tiles'] == 968 and not guard
    passed = all(totals[d]['moved'] >= 80 and videos[d] >= 2 for d in ('C2', 'C5'))
    write(OUT / 'plan.json', dict(plans=plans, totals=totals, videos=videos, passed=passed,
          GT_open_attempts=0, seconds=perf_counter()-start,
          sources=dict(map(pin, (old.baseline, OUT / 'PROTOCOL.md')))))
    print('PANEL TRANSFER SCOPE', totals, videos, passed, flush=True)


def score(stamp, teacher, guard):
    plan = verify(stamp)
    key = plan['key']
    dest = OUT / 'scores' / key / 'seal.json'
    if dest.exists():
        out = read(dest)
        assert out['plan'] == stamp and not out['GT_open_attempts']
        verify(out['data'])
        return pin(dest)
    _, _, _, target, v, md, obs, _, _, _, _, _, packets = follow.prev.audit.inputs(plan['source'])
    assert target == 'KITTI-V2'
    bank = md['videos'][v]
    boxes = np.asarray([row.split(',')[2:6] for row in bank['lines']], float)
    texts = [q['query_text'] for q in md['episodes']]
    costs = {m: Counter() for m in ARMS}
    result = []
    backend = teacher.backend
    base_prompt = teacher.prompts['official_single']
    ids = [backend.yes_id, backend.no_id]
    for i, move in enumerate(plan['events']):
        t = move['frame']
        packet = packets[t]
        roots, whole, atoms = (packet[key] for key in ('root', 'whole', 'atom'))
        queries = [texts[q] for q in roots + whole]
        queries += ['the tracked object ' + current.parent.PRED.atomic_text(atom) for atom in atoms]
        entry = dict(frame=t)
        frame = Path(bank['image_root']) / f'{t:06d}.png'
        with Image.open(frame) as image:
            rgb = image.convert('RGB')
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
            before = perf_counter()
            action = move[arm]
            j, k = action['index'], action['track']
            assert tuple(obs[j]) == (t, k)
            x, y, w, h = boxes[j]
            pix = backend.upstream['crop_with_margin'](rgb, boxes[j], .2, None, 8).resize((320, 320))
            assert pix.size == (320, 320)
            center = f'{(x+w/2)/rgb.width:.3f} {(y+h/2)/rgb.height:.3f}'
            prompts = [base_prompt.format(coord=center, sentence=q) for q in queries]
            ready = follow.share_prepare(backend, pix, prompts)
            torch.cuda.synchronize()
            costs[arm]['prepare'] += perf_counter() - before
            start = perf_counter()
            raw, charge = follow.native_rows(backend, [ready], ids)
            torch.cuda.synchronize()
            costs[arm]['forward'] += perf_counter() - start
            assert charge['vision'] == 100 and len(raw) == len(prompts) and np.isfinite(raw).all()
            p = softmax(raw.astype(float), axis=1)[:, 0].tolist()
            count = len(roots) + len(whole)
            entry[arm] = dict(t=t, k=k, index=j, root=roots, root_scores=p[:len(roots)],
                              whole=whole, whole_scores=p[len(roots):count], atom=atoms,
                              atom_scores=p[count:], logits=raw.tolist(), crop_sha=native.images_sha([pix]))
            costs[arm].update(charge)
            costs[arm].update(panels=1, leaves=len(p))
            if i == 0:
                standard = backend.forward([[pix]] * len(prompts), prompts)
                error = np.abs(np.asarray([r['yes_probability_fp32'] for r in standard]) - p)
                entry[arm]['parity'] = error.tolist()
                costs[arm].update(verification_leaves=len(standard),
                                  verification_tokens=sum(r['visual_tokens'] for r in standard))
            backend.check_versions()
        result.append(entry)
    assert not guard
    output = dest.with_name('data.json')
    write(output, result)
    write(dest, dict(plan=stamp, data=pin(output), costs=costs, active=len(result),
                     peak_bytes=torch.cuda.max_memory_allocated(), GT_open_attempts=0))
    print('PAID TRANSFERS SEALED', key, len(result), flush=True)
    return pin(dest)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    admission = read(OUT / 'admission.json')
    plans = verify(admission['plan'])['plans']
    teacher = native.native.IncrementalTeacher(native.native.cold.kd.ROOT, [],
                     OUT / f'worker_{gpu}.sqlite', pf_mode='FACE_V6')
    units = {k: score(plans[k], teacher, guard) for k in admission['jobs'][gpu]}
    info = teacher.close()
    assert not guard and not info['cache_hits'] and info['backend_unmodified']
    assert info['teacher_weight_sha256'] == native.EXPECTED_WEIGHT_SHA
    write(OUT / f'worker_{gpu}.json', dict(units=units, model=info, GT_open_attempts=0))


def acquire():
    start = perf_counter()
    reg = OUT / 'plan.json'
    plan = read(reg)
    assert plan['passed'] and not plan['GT_open_attempts'] and all(sha(Path(p)) == h for p, h in plan['sources'].items())
    requests = {k: len(verify(v)['events']) for k, v in plan['plans'].items()}
    active = [(k, v) for k, v in sorted(requests.items(), key=lambda pair: (-pair[1], pair[0])) if v]
    admission = native.native.cold.snapshot()
    ready = [k for k, v in sorted(admission.items(), key=lambda pair: (len(pair[1]['jobs']), -int(pair[1]['memory.free'])))
             if 'A800' in v['name'] and int(v['memory.free']) >= 20480][:len(active)]
    assert ready
    jobs, loads = {g: [] for g in ready}, Counter()
    for key, n in active:
        g = min(ready, key=loads.__getitem__)
        jobs[g].append(key)
        loads[g] += n
    write(OUT / 'admission.json', dict(plan=pin(reg), jobs=jobs, GPUs=ready))
    print('PAID PANEL A800 ADMISSION', jobs, flush=True)

    def one(gpu):
        with (OUT / f'worker_{gpu}.log').open('a') as log:
            subprocess.run([sys.executable, '-u', __file__, 'worker', gpu],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(len(ready)) as pool:
        list(pool.map(one, ready))
    markers = [pin(OUT / f'worker_{g}.json') for g in ready]
    units = {k: v for marker in markers for k, v in verify(marker)['units'].items()}
    assert set(units) == {k for k, _ in active}
    totals = {a: Counter() for a in ARMS}
    p99 = defaultdict(list)
    for marker in units.values():
        scores = verify(marker)
        assert not scores['GT_open_attempts']
        for a in ARMS:
            totals[a].update(scores['costs'][a])
            p99[a].extend(verify(scores['data'])[0][a]['parity'])
    for name in ('vision', 'panels', 'leaves'):
        assert totals['RANK'][name] == totals['RANDOM'][name]
    assert totals['RANK']['panels'] == sum(n for _, n in active)
    write(OUT / 'answers.json', dict(units=units, workers=markers, costs=totals,
          parity_p99={k: float(np.quantile(v, .99)) for k, v in p99.items()}, seconds=perf_counter()-start,
          plan=pin(reg), GT_open_attempts=0))
    print('ALL PAID TRANSFERS SEALED', totals, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'acquire', 'worker'))
    p.add_argument('gpu', nargs='?')
    a = p.parse_args()
    if a.stage == 'worker':
        worker(a.gpu)
    else:
        globals()[a.stage]()
