"""Test causal registered pixel changes at a matched visual-token budget."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
from subprocess import run
import sys
from types import SimpleNamespace
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import (
    EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, _draw_peripheral_frame,
)
from scripts.a800_face_causal_cold import snapshot
from scripts.a800_face_causal_pareto_kd import ROOT, configure
from scripts.a800_face_earlier_witness import family
from scripts.a800_face_formal_reader_crossed import OUT as FORMAL
from scripts.a800_face_kitti_epipolar_motion import fit, flow, residuals
from scripts.a800_face_kitti_reference_line import auc
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_road_motion import in_background, query_group
from scripts.a800_face_track_allocation import (
    atomic_json as write, cohort, file_sha as sha, generation_guard, read, subset_metadata,
)
from scripts.a800_face_conditional_projection import mask_from_seal

NAME = 'face_registered_motion_readout_20261204'
OUT = Path('/dev/shm') / NAME
PROTOCOL = PUBLIC / f'{NAME}_PROTOCOL.md'
ARMS = ('BASE', 'RAW', 'REGISTERED')
LAG = {'KITTI-V2': 3, 'Dance': 6, 'SportsMOT': 8}


def digest(*parts):
    return sha256('/'.join(map(str, parts)).encode()).hexdigest()


def setup(video, target):
    md = subset_metadata(target, video)
    bank = md['videos'][video]
    boxes = np.asarray([line.split(',')[2:6] for line in bank['lines']], dtype=float)
    boxes[:, 2:] += boxes[:, :2]
    frames = defaultdict(dict)
    for i, (t, track) in enumerate(bank['observations']):
        frames[t][track] = i
    return md, bank, boxes, frames


def sample(video, target, queries, frames, types, cut=None):
    groups = defaultdict(list)
    for query in queries:
        text = query['query_text']
        if target == 'KITTI-V2':
            tag, category = query_group(text)
            if tag in ('moving', 'still', 'direction'):
                groups[tag].append((query, category))
        elif target == 'Dance':
            groups['clothing'].append((query, None))
        else:
            groups[family(target, text) or 'other'].append((query, None))
    if target == 'SportsMOT':
        roles = {k: v for k, v in groups.items() if k != 'other'}
        groups = roles or groups
    edges = np.rint(np.linspace(min(frames), max(frames) + 1, 7)).astype(int)
    lag = LAG[target]
    rows = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        for t in range(int(lower), int(upper)):
            if cut is not None and t > cut:
                return rows
            old, now = frames.get(t - lag, {}), frames.get(t, {})
            live = sorted(set(old) & set(now))
            if len(live) < 2:
                continue
            for tag, options in sorted(groups.items()):
                choices = []
                for query, category in options:
                    ids = [k for k in live if category is None or types[now[k]] == category]
                    if len(ids) >= 2:
                        choices.append((digest(video, t, query['query_id']), query, ids))
                if choices:
                    _, query, ids = min(choices, key=lambda item: item[0])
                    rows.append(dict(previous=t-lag, current=t, tracks=ids, tag=tag, query=query))
            break
    return rows


def registration(previous, current, old_boxes, new_boxes):
    gray = [cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY) for im in (previous, current)]
    a, b = [cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for im in gray]
    old_boxes, new_boxes = old_boxes * .5, new_boxes * .5
    mask = np.full(a.shape, 255, dtype=np.uint8)
    h, w = a.shape
    for x0, y0, x1, y1 in old_boxes.astype(int):
        mask[max(0,y0-2):min(h,y1+3), max(0,x0-2):min(w,x1+3)] = 0
    grid = cv2.goodFeaturesToTrack(a, 300, .01, 5, mask=mask)
    if grid is None or len(grid) < 20:
        return None
    a0 = grid[:, 0]
    b0, valid = flow(a, b, a0)
    valid &= in_background(b0, new_boxes)
    valid &= ((b0 >= 0) & (b0 < [w, h])).all(axis=1)
    a0, b0 = a0[valid], b0[valid]
    if len(a0) < 20:
        return None
    matrix = fit(a0, b0, False)
    if matrix is None:
        return None
    take = np.arange(len(a0)) % 5 == 0
    error = float(np.median(residuals(a0[take], b0[take], matrix, False)))
    scale = np.diag([.5, .5, 1.])
    homography = np.linalg.solve(scale, matrix @ scale)
    warped = cv2.warpPerspective(gray[0], homography, current.size)
    valid = cv2.warpPerspective(np.ones_like(gray[0]), homography, current.size, flags=cv2.INTER_NEAREST)
    raw = gray[1].astype(float) - gray[0]
    reg = (gray[1].astype(float) - warped) * valid
    return dict(RAW=raw, REGISTERED=reg), dict(points=len(a0), held_out=int(take.sum()), error=error)


def tint(crop, local_difference, box_inside):
    yx = np.indices(local_difference.shape)
    x0, y0, x1, y1 = box_inside
    interior = (yx[1] >= x0) & (yx[1] < x1) & (yx[0] >= y0) & (yx[0] < y1)
    change = np.clip(local_difference / 64., -1., 1.) * interior
    alpha = .45 * np.abs(change)[..., None]
    color = np.where(change[..., None] >= 0, [0., 235., 255.], [255., 0., 235.])
    return Image.fromarray(np.rint(np.asarray(crop) * (1. - alpha) + color * alpha).astype(np.uint8))


def contract():
    rgb = Image.new('RGB', (8, 8), (100, 100, 100))
    zero = np.zeros((8, 8))
    assert tint(rgb, zero, (1, 1, 7, 7)).tobytes() == rgb.tobytes()
    diff = np.full((8, 8), 64.)
    a = np.asarray(tint(rgb, diff, (1, 1, 7, 7)))
    b = np.asarray(tint(rgb, -diff, (1, 1, 7, 7)))
    assert (a[[0, -1]] == 100).all() and (b[:, [0, -1]] == 100).all()
    assert a[3,3,0] < a[3,3,1] and b[3,3,0] > b[3,3,1]
    frames = {t: {1: 0, 2: 1} for t in range(50)}
    queries = [dict(query_id='a', query_text='cars moving')]
    full = sample('toy', 'KITTI-V2', queries, frames, [1, 1])
    assert full and sample('toy', 'KITTI-V2', queries, frames, [1, 1], 18) == [
        row for row in full if row['current'] <= 18]
    assert all(row['current'] - row['previous'] == 3 for row in full)
    texture = np.random.RandomState(4).randint(0, 256, (160,224,3), dtype=np.uint8)
    translated = cv2.warpAffine(texture, np.float32([[1,0,8],[0,1,4]]), (224,160))
    empty = np.empty((0,4))
    differences, support = registration(Image.fromarray(texture), Image.fromarray(translated), empty, empty)
    raw, aligned = [np.abs(differences[k][12:-12,12:-12]).mean() for k in ('RAW','REGISTERED')]
    assert aligned < .1 * raw
    print('PASS zero-difference identity, signed interior tint, causal sampling prefix and translated background',
          dict(raw=float(raw), registered=float(aligned), support=support), flush=True)


def plan():
    guard = generation_guard()
    contract()
    pins = FORMAL / 'reproduction.json'
    formal = read(pins)
    assert formal['passed'] and formal['GT_open_attempts'] == 0
    base = sorted(cohort('full'), key=lambda c: c['evaluated_video'])
    active = [c for c in base if c['pair'] == 'C2']
    for pair, anchor in (('C1','dancetrack0004'), ('C3','v_00HRwkvvjtQ_c001')):
        eligible = [c for c in base if c['pair'] == pair]
        active.append(next(c for c in eligible if c['evaluated_video'] == anchor))
        for c in eligible:
            if c['evaluated_video'].rsplit('_c', 1)[0] == anchor.rsplit('_c', 1)[0]:
                continue
            query_path = Path(c['temporal_queries'])
            assert sha(query_path) == c['temporal_queries_sha256']
            if pair == 'C1' or any(family('SportsMOT', q['query_text']) for q in read(query_path)['queries']):
                active.append(c)
                break
    assert len(active) == 8
    cases = {}
    for case in active:
        video, target, direction = (case[k] for k in ('evaluated_video', 'target', 'pair'))
        md, bank, _, frames = setup(video, target)
        queries = Path(case['temporal_queries'])
        assert sha(queries) == case['temporal_queries_sha256']
        qs = read(queries)['queries']
        assert [q['query_id'] for q in qs] == [e['expression_id'] for e in md['episodes']]
        types = typed_candidates(bank)[0] if target == 'KITTI-V2' else None
        lists = sample(video, target, qs, frames, types)
        cut = (min(frames) + max(frames)) // 2
        assert sample(video, target, qs, frames, types, cut) == [r for r in lists if r['current'] <= cut]
        formal_case = FORMAL / 'reproduction' / direction / video / 'unit.json'
        assert sha(formal_case) == formal['units'][str(formal_case)]
        donor = Path(read(formal_case)['formal_path'])
        cases[video] = dict(direction=direction, target=target, query_sha=sha(queries), lists=lists,
                            formal_path=str(donor), formal_sha=sha(donor/'predictions_seal.json'))
    assert not guard and all(c['lists'] for c in cases.values())
    write(OUT/'plan.json', dict(protocol=sha(PROTOCOL), cases=cases, GT_open_attempts=0))
    print('PLAN', {v: (len(c['lists']), sum(len(a['tracks']) for a in c['lists']))
                   for v, c in cases.items()}, flush=True)


def prompt(query):
    return ('Image 1 shows the scene now. The red box marks one candidate. Image 2 shows that candidate '
            'up close. If there are cyan or magenta highlights, they mark changes in brightness since '
            'an earlier frame (cyan brighter now, magenta darker now). They are not clothing or paint. '
            f'Does the marked object currently match "{query}"? Answer Yes or No.')


def worker(video):
    import torch

    guard = generation_guard()
    configure()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    torch.cuda.set_per_process_memory_fraction(.14)
    manifest = OUT/'plan.json'
    setup_pin = sha(manifest)
    c = read(manifest)['cases'][video]
    target = c['target']
    root = OUT/video
    root.mkdir(exist_ok=True)
    _, bank, boxes, frames = setup(video, target)
    ext = 'jpg' if target == 'SportsMOT' else 'png'
    images = Path(bank['image_root'])
    timing = {arm: defaultdict(float) for arm in ARMS}
    output, skipped = [], []
    reg_wall = 0.
    start = perf_counter()
    teacher = PeripheralFovealTeacher(ROOT, [], root/'unused_cache.sqlite', pf_mode='FACE_V6')
    upstream = teacher.backend.upstream
    current = None
    for record in c['lists']:
        t, previous = record['current'], record['previous']
        if current != t:
            current = t
            timer = perf_counter()
            with Image.open(images/f'{previous:06d}.{ext}') as im:
                old = im.convert('RGB')
            with Image.open(images/f'{t:06d}.{ext}') as im:
                now = im.convert('RGB')
            assert previous < t and old.size == now.size
            register = registration(old, now, boxes[list(frames[previous].values())],
                                    boxes[list(frames[t].values())])
            reg_wall += perf_counter() - timer
        if register is None:
            skipped.append(record)
            continue
        differences, support = register
        for begin in range(0, len(record['tracks']), 4):
            chunk = record['tracks'][begin:begin+4]
            addresses = [frames[t][k] for k in chunk]
            caption = prompt(record['query']['query_text'])
            ready = {arm: [] for arm in ARMS}
            for i in addresses:
                x0, y0, x1, y1 = boxes[i]
                rect = x0, y0, x1-x0, y1-y0
                left, top, right, bottom = upstream['xywh_to_xyxy_with_margin'](rect, now.size, .20, None, 8)
                periphery, _ = _draw_peripheral_frame(now, SimpleNamespace(bbox_xyxy=boxes[i]))
                crop = now.crop((left, top, right, bottom))
                core = (x0-left, y0-top, x1-left, y1-top)
                for arm in ARMS:
                    edit = crop if arm == 'BASE' else tint(
                        crop, differences[arm][top:bottom, left:right], core)
                    ready[arm].append([periphery, edit.resize((320,320), Image.Resampling.BICUBIC)])
            offset = (t + begin//4) % 3
            measured = {}
            for arm in (*ARMS[offset:], *ARMS[:offset]):
                clock = perf_counter()
                values = teacher.backend.forward(ready[arm], [caption]*len(chunk))
                timing[arm]['wall'] += perf_counter() - clock
                timing[arm]['forward'] += values[0]['batch_forward_seconds']
                timing[arm]['calls'] += len(chunk)
                timing[arm]['tokens'] += sum(a['visual_tokens'] for a in values)
                measured[arm] = [dict(p=a['yes_probability'], margin=a['yes_logit']-a['no_logit'],
                                      tokens=a['visual_tokens'], images=images_sha(pair))
                                 for a, pair in zip(values, ready[arm], strict=True)]
                assert all(a['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA for a in values)
            assert all(len({measured[a][i]['tokens'] for a in ARMS}) == 1 for i in range(len(chunk)))
            output.extend(dict(previous=previous, frame=t, track=k, tag=record['tag'],
                               query=record['query']['query_id'], registration=support,
                               arms={a: measured[a][i] for a in ARMS}) for i, k in enumerate(chunk))
    model = teacher.backend.seal_frozen()
    receipt = teacher.close()
    assert not guard and not receipt['cache_hits'] and model['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA
    assert len({(a['calls'], a['tokens']) for a in timing.values()}) == 1
    score = root/'answers.json'
    write(score, output)
    write(root/'sealed.json', dict(plan=setup_pin, scores=sha(score), cases=len(output), skipped=skipped,
                                  timing=timing, registration_wall=reg_wall, wall=perf_counter()-start,
                                  peak_bytes=torch.cuda.max_memory_allocated(), weight=EXPECTED_WEIGHT_SHA,
                                  gpu=os.environ['CUDA_VISIBLE_DEVICES'], GT_open_attempts=0))
    print(video, len(output), 'candidates;', len(skipped), 'lists without registration', flush=True)


def launch():
    guard = generation_guard()
    p = OUT/'plan.json'
    m = read(p)
    assert m['protocol'] == sha(PROTOCOL) and m['GT_open_attempts'] == 0
    devices = snapshot()
    cards = [g for g, x in devices.items() if 'A800' in x['name'] and int(x['memory.free']) >= 24*1024]
    cards.sort(key=lambda g: (len(devices[g]['jobs']), int(devices[g]['utilization.gpu']),
                              -int(devices[g]['memory.free']), int(g)))
    todo = [v for v in m['cases'] if not (OUT/v/'sealed.json').exists()]
    assert cards
    queues = {g: todo[i::len(cards)] for i, g in enumerate(cards) if i < len(todo)}
    write(OUT/'admission.json', dict(cards=queues, snapshot=devices, plan=sha(p)))
    def execute(card):
        for video in queues[card]:
            with (OUT/(video+'.log')).open('a') as fp:
                run([sys.executable, '-B', '-u', '-m', 'scripts.a800_face_registered_motion_readout', 'worker', video],
                    stdout=fp, stderr=fp, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=card))
    start = perf_counter()
    if queues:
        with ThreadPoolExecutor(len(queues)) as pool:
            list(pool.map(execute, queues))
    seals = {}
    for video in m['cases']:
        pin = OUT/video/'sealed.json'
        row = read(pin)
        assert row['plan'] == sha(p) and row['scores'] == sha(pin.with_name('answers.json'))
        assert row['GT_open_attempts'] == 0 and row['weight'] == EXPECTED_WEIGHT_SHA
        seals[video] = sha(pin)
    assert not guard
    write(OUT/'before_GT.json', dict(plan=sha(p), videos=seals, wall=perf_counter()-start, GT_open_attempts=0))


def metrics(lists, arm):
    y = np.concatenate([r['truth'] for r in lists])
    p = np.concatenate([r['probs'][arm] for r in lists])
    a = [auc(r['truth'], r['probs'][arm]) for r in lists if r['truth'].any() and not r['truth'].all()]
    matches = sum(int(r['truth'][np.lexsort((r['ids'], -r['probs'][arm]))[:r['k']]].sum()) for r in lists)
    positive, negative = int(y.sum()), int((~y).sum())
    return dict(lists=len(lists), mixed=len(a), rows=len(y), positives=positive,
                auc=float(np.mean(a)) if a else None, brier=float(np.square(y-p).mean()),
                recall=float((y & (p >= .5)).sum()/positive) if positive else None,
                fpr=float((~y & (p >= .5)).sum()/negative) if negative else None, hits=matches,
                formal_hits=sum(r['formal_hits'] for r in lists))


def assess():
    from scripts.a800_face_proxy_risk import truth

    seal_path = OUT/'before_GT.json'
    seal = read(seal_path)
    p = OUT/'plan.json'
    assert seal['GT_open_attempts'] == 0 and seal['plan'] == sha(p)
    cohorts, costs = defaultdict(list), {}
    for video, c in read(p)['cases'].items():
        pin = OUT/video/'sealed.json'
        assert seal['videos'][video] == sha(pin)
        costs[video] = read(pin)
        f = pin.with_name('answers.json')
        assert costs[video]['scores'] == sha(f)
        md = subset_metadata(c['target'], video)
        bank = md['videos'][video]
        lookup = {tuple(addr): i for i, addr in enumerate(bank['observations'])}
        qs = {e['expression_id']: j for j, e in enumerate(md['episodes'])}
        donor = Path(c['formal_path'])
        assert c['formal_sha'] == sha(donor/'predictions_seal.json')
        old = mask_from_seal(donor, md)
        y = truth(md, c['target'], video)
        groups = defaultdict(list)
        for r in read(f):
            groups[r['frame'], r['query']].append(r)
        for (t, query), rows in groups.items():
            k = [r['track'] for r in rows]
            indices = [lookup[t, tr] for tr in k]
            q = qs[query]
            yy, picked = y[q, indices], old[q, indices]
            result = dict(truth=yy, k=int(picked.sum()), ids=k, formal_hits=int((yy & picked).sum()),
                          probs={arm: np.array([r['arms'][arm]['p'] for r in rows]) for arm in ARMS})
            for group in (c['target'], f'{c["target"]}/{rows[0]["tag"]}', f'{c["target"]}/{video}'):
                cohorts[group].append(result)
    scores = {k: {a: metrics(rows, a) for a in ARMS} for k, rows in cohorts.items()}
    k = scores['KITTI-V2']
    gate = dict(rank=all(k['REGISTERED']['auc'] - k[a]['auc'] >= .02 for a in ('BASE','RAW')),
                brier=all(k['REGISTERED']['brier'] < k[a]['brier'] for a in ('BASE','RAW')),
                hits=all(k['REGISTERED']['hits'] > k[a]['hits'] for a in ('BASE','RAW')),
                controls=all(scores[t]['REGISTERED']['brier'] <= scores[t]['BASE']['brier'] + .01
                             for t in ('Dance','SportsMOT')))
    total = int(sum(x['timing'][a]['calls'] for x in costs.values() for a in ARMS))
    timing = [[v, x['gpu'], a, int(t['calls']), int(t['tokens']), t['forward'], t['wall'],
               x['peak_bytes']/2**30] for v, x in costs.items() for a, t in x['timing'].items()]
    write(OUT/'assessment.json', dict(gates=gate, metrics=scores, teacher_calls=total, costs=costs,
                                      seal_sha=sha(seal_path), GT_open_attempts=0))
    fields = ('lists','mixed','rows','positives','auc','brier','recall','fpr','hits','formal_hits')
    report = [
        '# 冻结双视野的因果背景配准像素差分',
        f'进入跟踪验证 {all(gate.values())}。8 段 DEV 录像，实付 {total} 次冻结教师调用。'
        f'取得合格配准并评分的名单 {sum(scores[t]["BASE"]["lists"] for t in LAG)} 个，'
        f'未通过配准验收的名单 {sum(len(r["skipped"]) for r in costs.values())} 个。'
        f'八路生成实测墙钟 {seal["wall"]:.2f} 秒，生成 GT 打开 0 次。',
        table(['范围','观察','名单','有正负','候选','匹配正例','名单 AUROC','Brier','召回','误报率',
               '固定人数命中','当前正式命中'],
              [[t,a,*[r[x] for x in fields]] for t, value in scores.items() for a, r in value.items()]),
        table(['录像','GPU','观察','调用','视觉 token','前向秒','教师墙钟秒','峰值 GiB'], timing),
        '所有结果覆盖具有历史和统一背景配准支持的候选子集。KITTI 四录像及两个对照目标均给点估计。'
        '固定人数命中保留该子集内已封存正式预测的人数。该实验独立于全量 HOTA。',
        f'[事前口径]({PROTOCOL.name}) · [收据与指标]({NAME}.json)',
    ]
    (OUT/'REPORT.md').write_text('\n\n'.join(report)+'\n')
    print('RESULT', gate, {t: scores[t] for t in LAG}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan','launch','worker','assess','contract'))
    parser.add_argument('video', nargs='?')
    args = parser.parse_args()
    if args.phase == 'worker':
        worker(args.video)
    else:
        globals()[args.phase]()
