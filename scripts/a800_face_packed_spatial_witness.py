"""Read a spatial witness from an unchanged, strictly budgeted teacher forward."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
from shutil import copy2
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

import a800_face_deferred_high_resolution as original
from flex_uda.active.frozen_spatial_attention import region_weights

OUT = Path('/dev/shm/face_packed_spatial_witness_20261204')
SOURCE = Path('/dev/shm/face_deferred_high_resolution_strict_20261204')
LAYERS = (7, 13, 19, 25)
ARMS = original.ARMS
VARIANTS = ('SPATIAL', 'CONFIDENCE', 'SHUFFLED')
METHODS = ('WITHHOLD', *ARMS, *(f'{a}_{m}{suffix}' for a in ARMS for m in VARIANTS for suffix in ('', '_FIXED')))
prior = original.prior
gaze, official, ledger, pair = original.gaze, original.official, original.ledger, original.pair
backend_code = prior.backend
read, write, pin, verify = original.read, original.write, original.pin, original.verify


def geometry(boxes, dimensions, target_row):
    w, h = dimensions
    boxes = np.array(boxes, dtype=float) / np.array([w, h, w, h])
    a, b, bw, bh = boxes[target_row]
    axis = prior.precedent.axis_geometry
    x = axis(a + bw / 2, bw, True)
    y = axis(b + bh / 2, bh, True)
    boxes[:, 2:] += boxes[:, :2]
    boxes[:, (0, 2)] = np.interp(boxes[:, (0, 2)], *x)
    boxes[:, (1, 3)] = np.interp(boxes[:, (1, 3)], *y)
    return boxes


class Capture:
    def __init__(self, teacher):
        self.handles = []
        self.data = None
        self.raw = {}
        self.values = []
        layers = teacher.model.model.language_model.layers
        self.visual_code = teacher.model.config.image_token_id
        self.merge = teacher.model.config.vision_config.spatial_merge_size
        for index in LAYERS:
            attention = layers[index].self_attn
            for name, module in [('q', attention.q_norm), ('k', attention.k_norm)]:
                self.handles.append(module.register_forward_hook(self.retain(name)))
            self.handles.append(attention.register_forward_hook(self.collect, with_kwargs=True))

    def retain(self, name):
        def save(_module, _args, output):
            if self.data is not None:
                self.raw[name] = output
        return save

    def start(self, group, boxes):
        record, _, leaves, tokens = group
        ids = record['input_ids'][0]
        count, height, width = record['image_grid_thw'][0].detach().cpu().tolist()
        h, w = height // self.merge, width // self.merge
        assert count == 1 and tokens == 128 and h * w == 64
        all_visual = torch.where(ids == self.visual_code)[0]
        assert all_visual.numel() == tokens and min(leaves) > int(all_visual[-1])
        visual = all_visual[:h * w]
        assert int(visual[-1] - visual[0]) == h * w - 1
        self.data = (ids.new_tensor(leaves), visual, torch.as_tensor(region_weights(boxes, h, w), device=ids.device))
        assert not self.raw and not self.values

    def collect(self, module, _args, kwargs, _output):
        if self.data is None:
            return
        leaf, vis, area = self.data
        cos, sin = kwargs['position_embeddings']

        def rotate(name, index):
            value = self.raw.pop(name)[0, index]
            c = cos[0, index, None, :]
            s = sin[0, index, None, :]
            a, b = value.chunk(2, dim=-1)
            return (value * c + torch.cat((-b, a), dim=-1) * s).transpose(0, 1)

        q = rotate('q', leaf)
        k = rotate('k', vis)
        k = k.repeat_interleave(q.shape[0] // k.shape[0], dim=0)
        weight = ((q.float() @ k.float().transpose(-1, -2)) * module.scaling).softmax(-1)
        self.values.append((weight @ area.T).mean(0) * vis.numel())

    def finish(self):
        assert len(self.values) == len(LAYERS) and not self.raw
        density = torch.stack(self.values).mean(0).cpu().numpy()
        self.values.clear()
        self.data = None
        assert np.all(np.isfinite(density)) and np.all(density > 0)
        return density

    def close(self):
        for handle in self.handles:
            handle.remove()


def contrasts(density):
    density = np.array(density)
    competitor = density[:, 1:].max(1)
    absolute = np.log(density[:, 0]) - np.log(competitor)
    corrected = absolute - np.array([np.median(np.delete(absolute, q)) for q in range(len(absolute))])
    return absolute, corrected


def withdrawals(p, density):
    if density is None:
        return {k: [] for k in VARIANTS}
    p = np.asarray(p)
    absolute, corrected = contrasts(density)
    yes = np.flatnonzero(p >= .90)
    selected = yes[(absolute[yes] < 0) & (corrected[yes] < 0)]
    shuffled = np.roll(corrected, 1)
    return dict(SPATIAL=selected.tolist(),
                CONFIDENCE=yes[np.argsort(p[yes], kind='stable')][:len(selected)].tolist(),
                SHUFFLED=yes[np.argsort(shuffled[yes], kind='stable')][:len(selected)].tolist())


def fixed_count(obs, baseline, new, raw, roots):
    result = new.copy()
    for t, cols in gaze.by_frame(obs).items():
        before, after = baseline[:, cols], new[:, cols]
        for q in np.flatnonzero(before.sum(1) != after.sum(1)):
            ids = obs[cols, 1]
            locked = np.array([(q, k) in roots.get(t, {}) for k in ids])
            np.testing.assert_array_equal(before[q, locked], after[q, locked])
            pool = np.flatnonzero(~locked)
            k = int(before[q, pool].sum())
            revoked = before[q, pool] & ~after[q, pool]
            order = np.lexsort((ids[pool], -raw[q, cols[pool]], revoked, ~after[q, pool]))
            result[q, cols[pool]] = False
            result[q, cols[pool[order[:k]]]] = True
        np.testing.assert_array_equal(result[:, cols].sum(1), before.sum(1))
    return result


def contract():
    boxes = geometry([(0, 0, 100, 100), (30, 25, 10, 40)], (100, 100), 1)
    np.testing.assert_allclose(boxes[0], [0, 0, 1, 1])
    tensor = region_weights(boxes, 8, 8)
    np.testing.assert_allclose(tensor.sum(1), [1, 1])
    p = [.95, .91, .89]
    density = [[.5, 1.], [2., 1.], [1., 1.]]
    assert withdrawals(p, density) == dict(SPATIAL=[0], CONFIDENCE=[1], SHUFFLED=[1])
    obs = np.array([[1, 3], [1, 6], [1, 8]])
    a = np.array([[True, True, False]])
    b = np.array([[True, False, False]])
    np.testing.assert_equal(fixed_count(obs, a, b, np.array([[0., 1., 0.]]), {1: {(0, 3): 1}}),
                            [[True, False, True]])
    print('PASS remap, slot contrast, confidence-matched counts and protected root')


def live_unit(stamp, evidence, teacher, capture):
    start = perf_counter()
    p, old = verify(stamp), verify(evidence)
    assert old['plan'] == stamp
    key = p['key']
    video_id = key.split('/')[1]
    _, _, (_, md, obs, _, _, _, _, fps, _, _, _), _, _, _ = original.setup(key, p['source'])
    video = md['videos'][video_id]
    coord = np.array([line.split(',')[2:6] for line in video['lines']], dtype=float)
    tracks = pair.focus.lifetime.tracks(obs)
    types, _ = prior.typed_candidates(video)
    by_frame = gaze.by_frame(obs)
    texts = prior.texts(md)
    counters = defaultdict(Counter)
    reports = []
    for index, (slot, reference) in enumerate(zip(p['actions'], old['rows'], strict=True)):
        t, queries = slot['t'], slot['queries']
        assert all(slot[name] == reference[name] for name in ('targets', 'queries', 't'))
        with Image.open(Path(video['image_root']) / f'{t:06d}.png') as source:
            image = source.convert('RGB')
        cols = by_frame[t]
        lookup = {int(obs[j, 1]): int(j) for j in cols}
        prompts = prior.prompt(texts, queries)
        records = {}
        for arm in (ARMS if index % 2 == 0 else ARMS[::-1]):
            track = slot['targets'][arm]
            images, frames = prior.pictures(image, coord, obs, tracks, t, track, fps, False)
            assert dict(hash=backend_code.images_sha(images), frames=frames) == reference['view'][arm]
            selected = lookup[track]
            others = [j for j in cols if j != selected and types[j] == types[selected]]
            bbox = geometry(coord[[selected, *others]], image.size, 0)
            group = backend_code.branch_data(teacher.backend, images, prompts)
            torch.cuda.synchronize()
            times = {}
            available = len(others) > 0 and len(queries) > 1
            if index < 3 and available and index % 2 == 0:
                when = perf_counter()
                unhooked, old_price = backend_code.forward(teacher.backend, [group])
                torch.cuda.synchronize()
                times['standard'] = perf_counter() - when
            when = perf_counter()
            if available:
                capture.start(group, bbox)
            output, price = backend_code.forward(teacher.backend, [group])
            density = capture.finish().tolist() if available else None
            torch.cuda.synchronize()
            times['readout'] = perf_counter() - when
            assert price == reference['price'][arm]
            if index < 3 and available:
                if 'standard' not in times:
                    when = perf_counter()
                    unhooked, old_price = backend_code.forward(teacher.backend, [group])
                    torch.cuda.synchronize()
                    times['standard'] = perf_counter() - when
                assert price == old_price
                np.testing.assert_array_equal(output, unhooked)
            absolute_difference = np.abs(np.array(output) - reference['probability'][arm]).tolist()
            dropped = withdrawals(reference['probability'][arm], density)
            records[arm] = dict(tracks=[track, *(int(obs[j, 1]) for j in others)], probability=output,
                                density=density, dropped=dropped, difference=absolute_difference,
                                times=times, price=price)
            counters[arm].update(forwards=1, responses=len(queries), supported=len(queries) if available else 0,
                                 readout_seconds=times['readout'], **price)
            if 'standard' in times:
                counters[arm].update(paired=1, paired_readout=times['readout'], paired_standard=times['standard'],
                                     extra_visual=price['visual'], extra_language=price['language'])
        reports.append({'t': t, 'queries': queries, 'measured': records})
        teacher.backend.check_versions()
    dest = OUT / 'evidence' / key / 'sealed.json'
    write(dest, dict(key=key, strict=evidence, slots=reports, costs=counters, wall=perf_counter()-start,
                     GT_open_attempts=0))
    return pin(dest)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure
    guard = gaze.generation_guard()
    policy = read(OUT / 'admission.json')
    plans, evidence = verify(policy['plan']), verify(policy['source'])
    configure()
    torch.cuda.set_per_process_memory_fraction(.22, 0)
    teacher = backend_code.native.IncrementalTeacher(backend_code.native.cold.kd.ROOT, [],
                                        OUT / f'worker_{gpu}.sqlite', pf_mode='FACE_V6')
    backend_code.packed.FP32_HEAD = True
    capture = Capture(teacher.backend)
    units = {key: live_unit(plans['units'][key], evidence['units'][key], teacher, capture)
             for key in policy['jobs'][gpu]}
    capture.close()
    stats = teacher.close()
    assert stats['teacher_weight_sha256'] == backend_code.EXPECTED_WEIGHT_SHA
    assert not guard and not stats['cache_hits'] and stats['backend_unmodified']
    write(OUT / f'worker_{gpu}.json', dict(units=units, teacher=stats,
                 peak=torch.cuda.max_memory_allocated(), GT_open_attempts=0))


def live(smoke=False):
    started = perf_counter()
    plan, evidence = SOURCE / 'plan.json', SOURCE / 'evidence.json'
    admission = read(SOURCE / 'admission.json')
    # Preserve the original eight disjoint tasks while auditing current resource usage.
    state = backend_code.native.cold.snapshot()
    ready = [g for g, v in sorted(state.items(), key=lambda x: (len(x[1]['jobs']), -int(x[1]['memory.free'])))
             if 'A800' in v['name'] and int(v['memory.free']) >= 20 * 1024]
    assert ready
    cached = verify(pin(plan))
    keys = sorted(cached['units'], key=lambda k: -len(verify(cached['units'][k])['actions']))
    if smoke:
        keys = [keys[-1]]
    jobs, counts = defaultdict(list), Counter()
    for key in keys:
        gpu = min(ready, key=lambda x: counts[x])
        jobs[gpu].append(key)
        counts[gpu] += len(verify(cached['units'][key])['actions'])
    write(OUT / 'admission.json', dict(plan=pin(plan), source=pin(evidence), jobs=jobs, state=state,
                                       original_jobs=admission['jobs'], ratio=.22))

    def execute(gpu):
        with (OUT / f'gpu_{gpu}.log').open('a') as handle:
            subprocess.run([sys.executable, '-u', __file__, 'worker', str(gpu)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                           stdout=handle, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(execute, jobs))
    units, stamps = {}, []
    for g in jobs:
        stamp = pin(OUT / f'worker_{g}.json')
        worker_data = verify(stamp)
        assert not worker_data['GT_open_attempts']
        units.update(worker_data['units'])
        stamps.append(stamp)
    assert set(units) == set(keys)
    totals = defaultdict(Counter)
    divergence = defaultdict(list)
    for pointer in units.values():
        measured = verify(pointer)
        assert not measured['GT_open_attempts']
        for a in ARMS:
            totals[a].update(measured['costs'][a])
            for slot in measured['slots']:
                divergence[a].extend(slot['measured'][a]['difference'])
    q99 = {a: float(np.quantile(divergence[a], .99)) for a in ARMS}
    assert all(q <= .075 for q in q99.values())
    if not smoke:
        for a in ARMS:
            assert (totals[a]['forwards'], totals[a]['visual'], totals[a]['language'], totals[a]['responses']) == (250, 32000, 41049, 1449)
    write(OUT / ('smoke.json' if smoke else 'evidence.json'),
          dict(units=units, resources=stamps, source=pin(evidence), protocol=pin(OUT/'PROTOCOL.md'),
               cost=totals, p99=q99, wall=perf_counter()-started, GT_open_attempts=0))
    print('SEALED', q99, dict(totals), flush=True)


def generate_unit(stamp):
    guard = gaze.generation_guard()
    audit = verify(stamp)
    old = verify(audit['strict'])
    plan = verify(old['plan'])
    key = plan['key']
    _, _, (_, md, obs, base, raw, attrs, _, fps, _, roots, cut), tape, paid, _ = original.setup(key, plan['source'])
    source = verify(ledger.sources(SOURCE / 'tracking' / 'before_GT.json')[key])
    tasks = {name: source['tasks'][name] for name in ('WITHHOLD', *ARMS)}
    aliases = {
        np.packbits(official.fair.source_mask(task, source['pins'][name], md)).tobytes(): task
        for name, task in tasks.items()
    }
    tasks['BASE'] = tasks['TARGETED']
    inside = obs[:, 0] <= cut
    folder = OUT / 'tracking' / 'masks' / key
    direction, video = key.split('/')
    card = dict(unit=dict(case=dict(pair=direction, evaluated_video=video)),
                baseline_sha=source['pins']['TARGETED'])
    for arm in ARMS:
        strict = official.fair.source_mask(tasks[arm], source['pins'][arm], md)
        for method in ('ORIGINAL', *VARIANTS):
            witness = []
            for entry, new in zip(old['rows'], audit['slots'], strict=True):
                assert entry['t'] == new['t'] and entry['queries'] == new['queries']
                selected = set(new['measured'][arm]['dropped'].get(method, ()))
                witness.extend((entry['t'], q, entry['targets'][arm], .5 if k in selected else p)
                               for k, (q, p) in enumerate(zip(entry['queries'], entry['probability'][arm], strict=True)))
            slots = {row[:3] for row in witness}
            assert all(p == .5 for t, q, k, p in tape if (t, q, k) in slots)
            assert all((q, k) not in roots.get(t, {}) and (q, k) not in paid.get(t, {}) for t, q, k in slots)
            combined = [row for row in tape if row[:3] not in slots] + witness
            pred = pair.parent.readout(obs, base, raw, roots, attrs, fps, combined)[0]
            half = pair.parent.readout(obs[inside], base[:, inside], raw[:, inside], roots, attrs, fps,
                                       [row for row in combined if row[0] <= cut])[0]
            np.testing.assert_array_equal(pred[:, inside], half)
            if method == 'ORIGINAL':
                np.testing.assert_array_equal(pred, strict)
                continue
            stable = fixed_count(obs, strict, pred, raw, roots)
            stable_half = fixed_count(obs[inside], strict[:, inside], half, raw[:, inside], roots)
            np.testing.assert_array_equal(stable[:, inside], stable_half)
            for name, data in ((f'{arm}_{method}', pred), (f'{arm}_{method}_FIXED', stable)):
                bits = np.packbits(data).tobytes()
                if bits not in aliases:
                    aliases[bits] = official.compact.save_mask(folder/name, md, data.ravel(), card, name, tasks[arm])
                tasks[name] = aliases[bits]
    assert not guard
    return official.seal(folder, dict(key=key, tasks=tasks, audit=dict(source=stamp, queries=len(md['episodes']), prefix=True)))


def generate():
    p = OUT / 'evidence.json'
    data = read(p)
    assert not data['GT_open_attempts']
    started = perf_counter()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate_unit, data['units'].values()))
    assert sum(verify(x)['audit']['queries'] for x in units.items()) == 1724
    write(OUT / 'tracking' / 'before_GT.json', dict(units=units, totals=dict(videos=8, queries=1724),
          sources=dict(map(pin, (p, OUT/'PROTOCOL.md', SOURCE/'tracking'/'before_GT.json'))),
          GT_open_attempts=0, seconds=perf_counter()-started))


def repair_manifest():
    guard = gaze.generation_guard()
    folder = OUT / 'pre_alias_seals'
    current = OUT / 'tracking' / 'before_GT.json'
    master = read(current)
    assert not master['GT_open_attempts']
    copy2(current, folder / 'before_GT.json')
    units = {}
    for ref in master['units'].items():
        unit = verify(ref)
        path = Path(ref[0])
        copy2(path, folder / (unit['key'].replace('/', '_') + '.json'))
        assert 'BASE' not in unit['tasks']
        unit['tasks']['BASE'] = unit['tasks']['TARGETED']
        unit['pins']['BASE'] = unit['pins']['TARGETED']
        write(path, unit)
        updated = read(path)
        updated['tasks'].pop('BASE')
        updated['pins'].pop('BASE')
        assert updated == verify(pin(folder / (unit['key'].replace('/', '_') + '.json')))
        name, sha = pin(path)
        units[name] = sha
    assert not guard
    master['units'] = units
    write(current, master)


def diagnosis(ref):
    from scripts.a800_face_proxy_risk import truth
    sealed = verify(ref)
    audit = verify(sealed['audit']['source'])
    evidence = verify(audit['strict'])
    direction, video = audit['key'].split('/')
    target = gaze.PAIRS[direction][1]
    md = gaze.subset_metadata(target, video)
    labels = truth(md, target, video)
    index = {tuple(row): i for i, row in enumerate(md['videos'][video]['observations'])}
    stats = defaultdict(Counter)
    details = defaultdict(list)
    for record, stage in zip(evidence['rows'], audit['slots'], strict=True):
        for arm, measured in stage['measured'].items():
            track = record['targets'][arm]
            j = index[record['t'], track]
            for variant, selected in measured['dropped'].items():
                yy = [bool(labels[record['queries'][q], j]) for q in selected]
                stats[f'{arm}_{variant}'].update(rejected=len(yy), true_yes=sum(yy), false_yes=len(yy)-sum(yy))
            if measured['density'] is not None:
                a, c = contrasts(measured['density'])
                for k, p in enumerate(record['probability'][arm]):
                    if p >= .90:
                        details[arm].append([bool(labels[record['queries'][k], j]), p, float(a[k]), float(c[k])])
    edits = {}
    for arm in ARMS:
        root = official.fair.source_mask(sealed['tasks'][arm], sealed['pins'][arm], md)
        for variant in VARIANTS:
            for suffix in ('', '_FIXED'):
                name = f'{arm}_{variant}{suffix}'
                change = official.fair.source_mask(sealed['tasks'][name], sealed['pins'][name], md)
                edits[name] = [int(a.sum()) for a in (change & ~root & labels, root & ~change & labels,
                                                           change & ~root & ~labels, root & ~change & ~labels)]
    return audit['key'], dict(stats=stats, high_yes=details, edits=edits)


def evaluate():
    from scipy.stats import rankdata
    folder = OUT / 'tracking'
    ledger.canonical_oracle()
    r = official.evaluate(folder, methods=METHODS, expected_units=8,
                          aggregate_existing=(folder/'official_receipts.json').exists())
    with ProcessPoolExecutor(8) as pool:
        by_video = dict(pool.map(diagnosis, read(folder/'before_GT.json')['units'].items()))
    counts, calibration = {}, {}
    table = r['metrics']['native']
    gate = {}
    for direction, metrics in table.items():
        videos = [x for k, x in by_video.items() if k.startswith(direction + '/')]
        counts[direction] = dict()
        calibration[direction] = {}
        for arm in ARMS:
            for variant in VARIANTS:
                name = f'{arm}_{variant}'
                counts[direction][name] = {
                    k: sum(x['stats'][name][k] for x in videos) for k in ('rejected','true_yes','false_yes')
                }
            rows = np.array([x for v in videos for x in v['high_yes'].get(arm, ())])
            if rows.size:
                false = rows[:, 0] == 0
                ranks = rankdata(-rows[:, 1:], axis=0)
                n = false.sum()
                auc = (ranks[false].sum(0) - n*(n+1)/2)/(n*(len(false)-n)) if 0 < n < len(false) else [None]*3
                calibration[direction][arm] = dict(n=len(rows), false=int(n), auc=list(auc))
        h = lambda arm: metrics[arm]['HOTA']
        n = counts[direction]['TARGETED_SPATIAL']['rejected']
        gate[direction] = dict(rejected=n, original=h('TARGETED_SPATIAL')-h('TARGETED'),
                              confidence=h('TARGETED_SPATIAL')-h('TARGETED_CONFIDENCE'),
                              fixed=h('TARGETED_SPATIAL_FIXED')-h('TARGETED'))
    promote = all(x['rejected']>=20 and x['original']>0 and x['confidence']>0 and x['fixed']>=0
                  for x in gate.values()) and any(x['original']>=.10 for x in gate.values())
    write(OUT / 'RESULT.json', dict(result=r, by_video=by_video, counts=counts, calibration=calibration,
                                   checks=gate, promote=promote, predictions=pin(folder/'before_GT.json')))
    print('OFFICIAL', gate, promote, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('contract', 'smoke', 'live', 'worker', 'generate', 'repair_manifest', 'evaluate'))
    cli.add_argument('gpu', nargs='?')
    args = cli.parse_args()
    if args.stage == 'worker':
        worker(args.gpu)
    elif args.stage == 'smoke':
        live(smoke=True)
    else:
        globals()[args.stage]()
