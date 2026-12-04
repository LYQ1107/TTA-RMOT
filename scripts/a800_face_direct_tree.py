"""Acquire complete direct lists with the original K4 token cap."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

import a800_face_crop_ablation_scope as prior

m = prior.m
panel = m.panel
gaze, archive, official = prior.gaze, prior.archive, prior.official
read, write, pin, verify, sha = prior.read, prior.write, prior.pin, prior.verify, prior.sha
SOURCE, BASE = prior.SOURCE, prior.FORMAL
OUT = Path('/dev/shm/face_direct_tree_20261204')
engine = panel.clock.shared.parent.probe.full.run
SIZES = ((256, 128), *((128, 128),) * 4)
VISION = 96
COMMON = ('The first image is a wide view with the candidates A green, B orange, C blue, and D pink. '
          'Short lines indicate only earlier positions. The second image is the close-up of the requested candidate. ')
P99_LIMIT, MAX_LIMIT = .075, .15


def prompt(owner, text):
    return (COMMON + f'For candidate {m.MARKS[owner]} only, does the marked object match this description? '
            f'Description: {text}. Answer Yes or No.')


class Trie:
    def __init__(self):
        self.children = [{}]

    def insert(self, tokens):
        parent = 0
        for x in tokens:
            node = self.children[parent].get(x)
            if node is None:
                node = len(self.children)
                self.children[parent][x] = node
                self.children.append({})
            parent = node
        return parent

    def additional(self, tokens):
        parent = 0
        for i, x in enumerate(tokens):
            parent = self.children[parent].get(x)
            if parent is None:
                return len(tokens) - i
        return 0

    def layout(self):
        tokens, depths, ends, locations = [], [], [], {}

        def visit(parent, depth):
            for token, child in self.children[parent].items():
                i = len(tokens)
                locations[child] = i
                tokens.append(token)
                depths.append(depth)
                ends.append(-1)
                visit(child, depth + 1)
                ends[i] = len(tokens)

        visit(0, 0)
        return tokens, depths, ends, locations

    def __len__(self):
        return len(self.children) - 1


@lru_cache(maxsize=1)
def processor():
    from transformers import AutoProcessor
    model = engine.cold.kd.ROOT / 'assets/teacher_Qwen3-VL-2B-Instruct'
    return AutoProcessor.from_pretrained(model, local_files_only=True)


def tokenize(episodes):
    proc = processor()
    tok = proc.tokenizer
    cfg = SimpleNamespace(vision_start_token_id=tok.convert_tokens_to_ids('<|vision_start|>'),
                          image_token_id=tok.convert_tokens_to_ids(proc.image_token))
    dummy = [Image.new('RGB', size) for size in SIZES]
    tails = []
    common = None
    for j in range(4):
        by_query = []
        for e in episodes:
            chat = panel.packed.regular.joint.ref.chat(proc, dummy, prompt(j, e['query_text']))
            pieces = chat.split(proc.image_token)
            assert len(pieces) == 6
            packed = pieces[0] + ''.join(proc.image_token * n + x
                                        for n, x in zip((32, 16, 16, 16, 16), pieces[1:], strict=True))
            h, crops, suffix = m.split_tokens(tok.encode(packed, add_special_tokens=False), cfg, 4)
            if common is None:
                common = h, crops
            assert common == (h, crops)
            by_query.append(suffix)
        tails.append(by_query)
    return len(common[0]) + sum(map(len, common[1])) - VISION, tails


def schedule(rows, original, meta, target, raw, video, *, cut=None):
    overhead, tails = tokenize(meta['episodes'])
    fps = archive.FPS[target]
    if target == 'KITTI-V2':
        types = m.typed_candidates(meta['videos'][video])[0]
        compatible = defaultdict(list)
        for q, e in enumerate(meta['episodes']):
            compatible[m.intent(e['query_text'])[0]].append(q)
    else:
        types = np.zeros(raw.shape[-1], int)
        compatible = {0: list(range(len(raw)))}
    recent, result = {}, []
    for row, measured in zip(rows, original, strict=True):
        t, cols, ids = row['frame'], row['cols'], row['tracks']
        if cut is not None and t > cut:
            break
        assert all(row[k] == measured[k] for k in ('frame', 'cols', 'tracks', 'queries'))
        cap = measured['arms']['K4']['language']
        menus = [list(dict.fromkeys(qs)) for qs in row['queries']]
        tries = [Trie() for _ in menus]
        for j, qs in enumerate(menus):
            for q in qs:
                tries[j].insert(tails[j][q])
        assert overhead + sum(len(tails[j][q]) for j, qs in enumerate(row['queries']) for q in qs) == cap
        cost = overhead + sum(map(len, tries))
        original_cost = cost
        visited = set((q, k) for qs, k in zip(menus, ids, strict=True) for q in qs)
        available = compatible[types[cols[0]]]
        spread = np.ptp(raw[:, cols], axis=1)
        slots = range(4)

        def priority(q):
            new = sum((q, k) not in visited and recent.get((q, k), -fps) <= t - fps for k in ids)
            return -new, -float(spread[q]), q

        for q in sorted(available, key=priority):
            missing = [j for j in slots if q not in menus[j]]
            extra = sum(tries[j].additional(tails[j][q]) for j in missing)
            if not missing or cost + extra > cap:
                continue
            for j in missing:
                tries[j].insert(tails[j][q])
                menus[j].append(q)
                visited.add((q, ids[j]))
            cost += extra
        recent.update(dict.fromkeys(visited, t))
        assert cost == overhead + sum(map(len, tries)) <= cap
        result.append(dict(row, menu=menus, language=cost, original_language=original_cost, cap=cap,
                           frame_sha=measured['frame_sha256'], pixel_sha=measured['arms']['K4']['image_sha256']))
    return result


def prepare_unit(task):
    guard = gaze.generation_guard()
    key, planned, measured = task
    src = verify(planned)
    source = verify(measured)
    assert source['plan'] == planned and not source['GT_open_attempts']
    data = verify(source['rows'])
    meta = prior.metadata(src)
    d, v, _, target, md, _, _, raw = meta
    assert key == f'{d}/{v}'
    slots = schedule(src['rows'], data, md, target, raw, v) if data else []
    if slots:
        stop = src['prefix_cut']
        short = schedule(src['rows'], data, md, target, raw, v, cut=stop)
        assert short == [x for x in slots if x['frame'] <= stop]
    assert not guard
    output = OUT / 'plan' / key / 'sealed.json'
    write(output, dict(key=key, target=target, source=planned, previous=measured,
                       rows=slots, queries=len(md['episodes']), GT_open_attempts=0))
    return key, pin(output), dict(slots=len(slots), expressions=len(md['episodes']),
        language=sum(r['language'] for r in slots), cap=sum(r['cap'] for r in slots),
        old_tree=sum(r['original_language'] for r in slots),
        old_answers=sum(sum(map(len, r['queries'])) for r in slots),
        original_distinct=sum(sum(len(set(q)) for q in r['queries']) for r in slots),
        answers=sum(sum(map(len, r['menu'])) for r in slots))


def prepare():
    guard = gaze.generation_guard()
    plans = SOURCE / 'plan.json'
    evidence = SOURCE / 'evidence.json'
    original = read(plans)
    teachers = read(evidence)
    assert not original['GT_open_attempts'] and not teachers['GT_open_attempts']
    assert len(original['units']) == len(teachers['units']) == 148
    with ProcessPoolExecutor(12) as pool:
        done = list(pool.map(prepare_unit, ((k, p, teachers['units'][k]) for k, p in original['units'].items())))
    totals = Counter()
    for _, _, audit in done:
        totals.update(audit)
    assert totals['slots'] == 1634 and totals['expressions'] == 3506 and not guard
    write(OUT / 'plan.json', dict(units={k: p for k, p, _ in done}, counts={k: a for k, _, a in done},
                                  totals=totals, sources=list(map(pin, (plans, evidence, OUT / 'PROTOCOL.md'))),
                                  GT_open_attempts=0))
    print('SEALED PLAN', totals, flush=True)


@torch.inference_mode()
def score(backend, views, questions, owners):
    model = backend.model
    vis, enc, bind = panel.encode_panel(backend, views, questions)
    head, crops, _ = m.split_tokens(enc[0], model.config, 4)
    tries = [Trie() for _ in crops]
    tails, leaves = [], []
    for seq, j in zip(enc, owners, strict=True):
        h, c, tail = m.split_tokens(seq, model.config, 4)
        assert (head, crops) == (h, c)
        tails.append(tail)
        leaves.append(tries[j].insert(tail))
    layouts = [trie.layout() for trie in tries]
    nodes, depths, ends, coords = zip(*layouts, strict=True)
    data = bind([t for group in (head, *crops, *nodes) for t in group])
    h = len(head)
    ids = data['input_ids']
    grid = data['image_grid_thw']
    crop_pos, tree_pos = [], []
    for j, depth in enumerate(depths):
        tail = tails[owners.index(j)]
        positions, _ = model.model.get_rope_index(input_ids=ids.new_tensor(head + crops[j] + tail)[None, :],
                                                  image_grid_thw=grid[[0, j + 1]])
        stop = h + len(crops[j])
        crop_pos.append(positions[:, :, h:stop])
        tree_pos.append(positions[:, :, stop:stop + 1] + ids.new_tensor(depth)[None, None, :])
    data['position_ids'] = torch.cat([positions[:, :, :h], *crop_pos, *tree_pos], dim=2)
    permit = m.attention(h, list(map(len, crops)), list(map(len, nodes)), list(range(4)), backend.device)
    starts = np.cumsum([h + sum(map(len, crops)), *map(len, nodes)])
    for j, end in enumerate(ends):
        region = slice(starts[j], starts[j + 1])
        permit[region, region] = ancestors(end, ids.device)
    data['attention_mask'] = torch.zeros_like(permit, dtype=model.dtype).masked_fill(
        ~permit, torch.finfo(model.dtype).min)[None, None]
    loc = ids.new_tensor([starts[j] + coords[j][k] for j, k in zip(owners, leaves, strict=True)])
    hidden = model.model(**data, use_cache=False).last_hidden_state[0, loc]
    return dict(p=panel.packed.score_tokens(backend, hidden).cpu().tolist(), visual=vis,
                language=int(ids.numel() - vis))


def ancestors(ends, device):
    i = torch.arange(len(ends), device=device)
    end = torch.as_tensor(ends, device=device)
    return (i[None, :] <= i[:, None]) & (i[:, None] < end[None, :])


def contract():
    tree = Trie()
    seq = [[1, 2, 3], [1, 2, 4], [1, 5, 3], [1, 2], [1, 2, 3]]
    keys = []
    for x in seq:
        cost = tree.additional(x)
        n = len(tree)
        keys.append(tree.insert(x))
        assert len(tree) - n == cost
    nodes, depth, ends, coords = tree.layout()
    mask = ancestors(ends, 'cpu')
    for x, k in zip(seq, keys, strict=True):
        assert np.asarray(nodes)[mask[coords[k]]].tolist() == x
    assert depth == [0, 1, 2, 2, 1, 2]
    assert len(tree) == 6
    print('PASS token conservation, duplicate leaves, prefix leaves and sibling isolation', flush=True)


def labels(queries):
    return [(j, q) for j, qs in enumerate(queries) for q in qs]


def timed(fn, backend, views, ask, who):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn(backend, views, ask, who)
    torch.cuda.synchronize()
    return result, perf_counter() - start


def measure(pointer, teacher, guard, *, pilot=False):
    plan = verify(pointer)
    d, v, _, target, md, obs, _, _ = prior.metadata(verify(plan['source']))
    output = OUT / ('pilot' if pilot else 'answers') / d / v
    done = output / 'sealed.json'
    if done.exists():
        previous = verify(read(done)['rows'])
        assert len(previous) == (min(3, len(plan['rows'])) if pilot else len(plan['rows']))
        assert read(done)['plan'] == pointer
        return pin(done)
    trace = verify(verify(plan['previous'])['rows'])
    active = md['videos'][v]
    boxes = {tuple(o): tuple(map(float, line.split(',')[2:6]))
             for o, line in zip(obs, active['lines'], strict=True)}
    images = Path(active['image_root'])
    ext = '.jpg' if target == 'SportsMOT' else '.png'
    queries = [e['query_text'] for e in md['episodes']]
    model = teacher.backend
    slots = plan['rows']
    if pilot:
        pair = sorted(range(len(slots)), key=lambda i: (-sum(map(len, slots[i]['menu'])), i))[:3]
    else:
        pair = range(len(slots))
    result, costs, deviations, unshared = [], Counter(), [], []
    for i in pair:
        row, old = slots[i], trace[i]
        t = row['frame']
        frame = images / f'{t:06d}{ext}'
        assert sha(frame) == row['frame_sha']
        with Image.open(frame) as im:
            views = prior.render(im.convert('RGB'), t, row['tracks'], boxes, model)
        assert m.images_sha(views) == row['pixel_sha']
        words = labels(row['menu'])
        ask = [prompt(j, queries[q]) for j, q in words]
        who = [j for j, _ in words]
        entered = labels(row['queries'])
        if pilot:
            raw_ask = [prompt(j, queries[q]) for j, q in entered]
            raw_who = [j for j, _ in entered]
            if i % 2 == 0:
                raw, wall_0 = timed(m.score, model, views, raw_ask, raw_who)
        scored, wall = timed(score, model, views, ask, who)
        if pilot:
            if i % 2 != 0:
                raw, wall_0 = timed(m.score, model, views, raw_ask, raw_who)
            assert raw['language'] == row['cap']
            check, _ = timed(m.score, model, views, ask, who)
            unshared.extend(np.abs(np.asarray(check['p']) - scored['p']).tolist())
            costs['K4_seconds'] += wall_0
            costs['audit_forwards'] += 2
        assert scored['visual'] == VISION and scored['language'] == row['language'] <= row['cap']
        book = dict(zip(words, scored['p'], strict=True))
        deviations.extend(abs(book[j, q] - p) for j, q, p in old['arms']['K4']['answers'])
        if pilot:
            unshared.extend(abs(book[j, q] - p) for (j, q), p in zip(entered, raw['p'], strict=True))
        costs.update(slots=1, seconds=wall, language=row['language'], cap=row['cap'],
                     vision=VISION, answers=len(words), original=len(entered))
        result.append(dict(frame=t, tracks=row['tracks'], cols=row['cols'], pixel=row['pixel_sha'],
                           answers=[[j, q, p] for (j, q), p in book.items()]))
        model.check_versions()
    assert not guard
    path = output / 'rows.json'
    write(path, result)
    write(done, dict(plan=pointer, rows=pin(path), costs=costs, deviations=deviations, unshared=unshared,
                     peak=torch.cuda.max_memory_allocated(), GT_open_attempts=0))
    return pin(done)


def work(card, phase):
    from scripts.a800_face_causal_pareto_kd import configure
    guard = gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22)
    admission = read(OUT / (phase + '_admission.json'))
    plan = OUT / 'plan.json'
    assert admission['plan'] == sha(plan)
    teacher = engine.raw.IncrementalTeacher(engine.cold.kd.ROOT, [], OUT / f'{phase}_{card}.sqlite',
                                             pf_mode='FACE_V6')
    panel.packed.FP32_HEAD = True
    units = read(plan)['units']
    finished = {}
    for k in admission['jobs'][card]:
        finished[k] = measure(units[k], teacher, guard, pilot=(phase == 'pilot'))
        print(k, read(Path(finished[k][0]))['costs'], flush=True)
    status = teacher.close()
    assert status['backend_unmodified'] and status['teacher_weight_sha256'] == m.EXPECTED_WEIGHT_SHA
    assert not status['cache_hits'] and not guard
    write(OUT / f'{phase}_{card}.json', dict(units=finished, teacher=status, GT_open_attempts=0))


def launch(phase):
    guard = gaze.generation_guard()
    path = OUT / 'plan.json'
    design = read(path)
    if phase == 'pilot':
        keys = [max((k for k in design['units'] if k.startswith(d + '/')),
                    key=lambda k: design['counts'][k]['slots']) for d in gaze.PAIRS]
    else:
        assert read(OUT / 'pilot.json')['passed']
        keys = list(design['units'])
    inventory = engine.cold.snapshot()
    available = [g for g, r in sorted(inventory.items(),
                 key=lambda it: (len(it[1]['jobs']), -int(it[1]['memory.free'])))
                 if 'A800' in r['name'] and int(r['memory.free']) >= 20 * 1024]
    sizes = Counter()
    groups = {g: [] for g in available}
    for k in sorted(keys, key=lambda k: -design['counts'][k]['slots']):
        gpu = min(available, key=lambda g: (sizes[g], len(groups[g])))
        groups[gpu].append(k)
        sizes[gpu] += (min(3, design['counts'][k]['slots']) if phase == 'pilot' else design['counts'][k]['slots'])
    groups = {k: v for k, v in groups.items() if v}
    write(OUT / (phase + '_admission.json'), dict(inventory=inventory, jobs=groups, plan=sha(path)))

    def run(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        with (OUT / f'{phase}_{gpu}.log').open('w') as stream:
            subprocess.run([sys.executable, __file__, 'worker', phase, gpu], check=True, env=env,
                           stdout=stream, stderr=subprocess.STDOUT)
        return read(OUT / f'{phase}_{gpu}.json')

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        workers = dict(zip(groups, pool.map(run, groups), strict=True))
    units, errors, independent, costs = {}, [], [], Counter()
    for r in workers.values():
        assert not r['GT_open_attempts']
        for k, p in r['units'].items():
            item = verify(p)
            assert not item['GT_open_attempts']
            errors.extend(item['deviations'])
            independent.extend(item['unshared'])
            costs.update(item['costs'])
            units[k] = p
    assert set(units) == set(keys) and not guard
    checks = {name: dict(n=len(xs), p99=float(np.quantile(xs, .99)), max=max(xs))
              for name, xs in (('archive', errors), ('unshared', independent)) if xs}
    passed = all(z['p99'] <= P99_LIMIT and z['max'] <= MAX_LIMIT for z in checks.values())
    write(OUT / ('pilot.json' if phase == 'pilot' else 'evidence.json'),
          dict(units=units, checks=checks, costs=costs, passed=passed, plan=pin(path),
               elapsed=perf_counter() - start, GT_open_attempts=0))
    print(phase, checks, costs, 'passed', passed, flush=True)
    assert passed


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('op', choices=('prepare', 'contract', 'launch', 'worker'))
    cli.add_argument('phase', nargs='?', choices=('pilot', 'full'))
    cli.add_argument('gpu', nargs='?')
    a = cli.parse_args()
    {'prepare': prepare, 'contract': contract, 'launch': lambda: launch(a.phase),
     'worker': lambda: work(a.gpu, a.phase)}[a.op]()
