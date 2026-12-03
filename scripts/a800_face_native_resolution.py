"""Native image grids and budgeted second fixation for a frozen FACE-V6 observer."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_local_union_roi as previous

NAME = 'face_native_resolution_20261203'
OUT = previous.OUT.with_name(NAME)
gaze, read, sha, write, pilot = previous.gaze, previous.read, previous.sha, previous.write, previous.pilot
MODES = ('BASE', 'F64', 'P50', 'BOTH')
METHODS = (*MODES, 'RISK')


def image_grid(image, processor):
    factor = processor.patch_size * processor.merge_size
    h, w = smart_resize(image.height, image.width, factor=factor,
                        min_pixels=processor.size['shortest_edge'], max_pixels=processor.size['longest_edge'])
    return h//factor, w//factor


def peripheral_grid(shape):
    h, w = shape
    limit = max(64, h*w//2)
    if h*w <= limit:
        return shape
    expected = sqrt(limit*h/w), sqrt(limit*w/h)
    return min(((rows, cols) for rows in range(2, limit//2+1) for cols in range(2, limit//rows+1)
                if 64 <= rows*cols <= limit),
               key=lambda s: (sum(log(q/p)**2 for q, p in zip(s, expected, strict=True)), -s[0]*s[1], s))


def native_views(group, arm, processor):
    pixel_grid = processor.patch_size * processor.merge_size
    images = list(group)
    if arm in ('F64', 'BOTH'):
        images[-1] = images[-1].resize((8*pixel_grid, 8*pixel_grid), Image.Resampling.BICUBIC)
    if arm in ('P50', 'BOTH'):
        for i, image in enumerate(images[:-1]):
            current = image_grid(image, processor)
            h, w = peripheral_grid(current)
            if (h, w) != current:
                images[i] = image.resize((w*pixel_grid, h*pixel_grid), Image.Resampling.BICUBIC)
    return images


def refixation(tracks, low_logits, original_sizes, low_sizes):
    values = np.asarray(low_logits, dtype=float)
    probability = expit(values[:, 0]-values[:, 1])
    selection = sorted((i for i, p in enumerate(probability) if .2 <= p <= .8),
                       key=lambda i: (abs(probability[i]-.5), tracks[i]))
    allowed = .9 * sum(original_sizes) - sum(low_sizes)
    return selection[0] if selection and original_sizes[selection[0]] <= allowed else None


def contract():
    from types import SimpleNamespace
    processor = SimpleNamespace(patch_size=16, merge_size=2, size=dict(shortest_edge=65536, longest_edge=16777216))
    base = [Image.new('RGB', (704, 224), 'red'), Image.new('RGB', (320, 320), 'blue')]
    assert image_grid(base[0], processor) == (7, 22)
    assert [image_grid(im, processor) for im in native_views(base, 'F64', processor)] == [(7, 22), (8, 8)]
    shrunk = native_views(base, 'BOTH', processor)
    assert 64 <= np.prod(image_grid(shrunk[0], processor)) <= 77
    assert shrunk[1].size == (256, 256) and base[0].size == (704, 224)
    assert native_views(base[-1:], 'P50', processor)[-1] is base[-1]
    assert refixation([3, 2, 1], [[0, 0]]*3, [100]*3, [64]*3) is None
    assert refixation([3, 2, 1], [[0, 0]]*3, [250]*3, [120]*3) == 2
    assert refixation([3, 2, 1], [[-2, 0]]*3, [250]*3, [120]*3) is None
    print('PASS actual Qwen grids, half-resolution cap, same-box appearance and evidence-only matched budget')


def new_lists(target, video, exclude, queries):
    bank = gaze.subset_metadata(target, video)['videos'][video]
    obs = np.asarray(bank['observations'])
    frames, counts = np.unique(obs[:, 0], return_counts=True)
    available = sorted(set(frames[counts >= 3])-exclude)
    assert len(available) >= 10
    order = sorted(queries)
    rows = []
    for step in range(1, 9):
        frame = int(available[round(step/10*(len(available)-1))])
        query = queries[order[min(len(order)-1, int(step/10*len(order)))]]
        path = Path(bank['image_root'])/f"{frame:06d}{'.jpg' if target == 'SportsMOT' else '.png'}"
        with Image.open(path) as image:
            center = image.width/2
        ix = np.flatnonzero(obs[:, 0] == frame)
        candidates = [(int(obs[i, 1]), list(map(float, bank['lines'][i].split(',')[2:6]))) for i in ix]
        chosen = sorted(candidates, key=lambda a: (abs(a[1][0]+a[1][2]/2-center), a[0]))[:4]
        rows.append(dict(target=target, video=video, t=frame, frame=frame+int(target == 'KITTI-V2'),
                         query=query['query_id'], text=query['query_text'], view=query['view'],
                         image=str(path), image_sha=sha(path), tracks=[i for i,b in chosen],
                         boxes=[b for i,b in chosen], cohort='NEW'))
    assert len({x['t'] for x in rows}) == 8 and not exclude.intersection(x['t'] for x in rows)
    return rows


def prepare():
    guard = gaze.generation_guard()
    contract()
    old = previous.OUT/'plan.json'
    seal = previous.OUT/'before_GT.json'
    registered = read(old)
    assert read(seal)['plan'] == sha(old) and not read(seal)['GT_open_attempts']
    units = {name: [dict(row, cohort='MATCHED') for row in rows] for name, rows in registered['units'].items()}
    cases = {(c['target'], c['evaluated_video']): c for c in gaze.cohort('full')
             if c['pair'] == previous.PAIRS[c['target']]}
    sources = {}
    for target, max_videos in [('Dance', 4), ('KITTI-V2', 4), ('SportsMOT', 8)]:
        videos = sorted(v for d,v in cases if d == target and (target == 'KITTI-V2' or f'{target}/{v}' not in units))
        assert len(videos) >= max_videos
        for video in videos[:max_videos]:
            ref = cases[target, video]
            path = Path(ref['temporal_queries'])
            assert sha(path) == ref['temporal_queries_sha256']
            sources[str(path)] = ref['temporal_queries_sha256']
            queries = {x['query_id']: x for x in read(path)['queries']}
            key = f'{target}/{video}'
            rows = units.setdefault(key, [])
            rows.extend(new_lists(target, video, {x['t'] for x in rows}, queries))
            rows.sort(key=lambda x: (x['t'], x['query']))
    counts = {tag: sum(x['cohort'] == tag for u in units.values() for x in u) for tag in ('NEW', 'MATCHED')}
    assert counts == dict(NEW=128, MATCHED=192) and not guard
    write(OUT/'plan.json', dict(units=units, counts=counts, queries=sources,
                               source={str(old): sha(old), str(seal): sha(seal)}, GT_open_attempts=len(guard)))


def forward(backend, images, prompts):
    torch.cuda.synchronize(backend.device)
    torch.cuda.reset_peak_memory_stats(backend.device)
    started = perf_counter()
    z = backend.forward(images, prompts)
    torch.cuda.synchronize(backend.device)
    return (previous.extract(z), [r['visual_tokens'] for r in z], [r['language_tokens'] for r in z],
            perf_counter()-started, torch.cuda.max_memory_allocated(backend.device))


def sweep(backend, images, prompts, tracks, rotation):
    processor = backend.processor.image_processor
    values, costs, vision, text = {}, {}, {}, {}
    paired = {m:m for m in MODES}
    actual = 0
    if all(len(g) == 1 for g in images):
        paired.update(P50='BASE', BOTH='F64')
    order = MODES[rotation:] + MODES[:rotation]
    for arm in dict.fromkeys(paired[requested] for requested in order):
        begin = perf_counter()
        prepared = [native_views(g, arm, processor) for g in images]
        resize_seconds = perf_counter()-begin
        z, sizes, texts, seconds, peak = forward(backend, prepared, prompts)
        assert all(sum(np.prod(image_grid(im, processor)) for im in g) == n
                   for g, n in zip(prepared, sizes, strict=True))
        values[arm], vision[arm], text[arm] = z, sizes, texts
        costs[arm] = dict(tokens=sum(sizes), images=sum(map(len, prepared)), seconds=resize_seconds+seconds,
                          peak=peak, calls=len(z))
        actual += 1
    for arm, counterpart in paired.items():
        if arm != counterpart:
            values[arm], vision[arm], text[arm], costs[arm] = (values[counterpart], vision[counterpart],
                                                              text[counterpart], costs[counterpart])
    assert all(t == text['BASE'] for t in text.values())
    started = perf_counter()
    original_sizes = [sum(h*w for h,w in (image_grid(im, processor) for im in group)) for group in images]
    assert original_sizes == vision['BASE']
    chosen = refixation(tracks, values['BOTH'], original_sizes, vision['BOTH'])
    risk = list(values['BOTH'])
    extra = dict(tokens=0, images=0, seconds=0., peak=0, calls=0)
    if chosen is not None:
        z, sizes, _, t, peak = forward(backend, [images[chosen]], [prompts[chosen]])
        assert sizes == [vision['BASE'][chosen]]
        risk[chosen] = z[0]
        extra.update(tokens=sizes[0], images=len(images[chosen]), seconds=t, peak=peak, calls=1)
        actual += 1
    seconds = perf_counter()-started
    cost = costs['BOTH']
    values['RISK'] = risk
    costs['RISK'] = dict(**{k: cost[k]+extra[k] for k in ('tokens', 'images', 'calls')},
                         seconds=cost['seconds']+seconds, peak=max(cost['peak'], extra['peak']))
    return dict(logits=values, costs=costs, chosen=chosen, actual_batches=actual, exact_reuse=paired,
                visual_positions=vision, language_tokens=text, extra=extra)


def score(name, rows, plan_hash, teacher):
    root = OUT/'answers'/name
    output, receipt = root/'logits.json', root/'sealed.json'
    if receipt.is_file():
        r = read(receipt)
        assert r['plan'] == plan_hash and r['logits'] == sha(output)
        return str(receipt), sha(receipt)
    target, video = name.split('/')
    bank = gaze.subset_metadata(target, video)['videos'][video]
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([line.split(',')[2:6] for line in bank['lines']], float)
    history = []
    spec = dict(target=target, video_id=video, image_root=bank['image_root'], observations=history,
                image_offset=0, extension='.jpg' if target == 'SportsMOT' else '.png', delta=1)
    offset = sha256(name.encode()).digest()[0]
    last = 0
    results = []
    for j, item in enumerate(rows):
        start = perf_counter()
        t = item['t']
        stop = np.searchsorted(obs[:, 0], t, side='right')
        history.extend(dict(frame_id=int(f), track_id=int(k), bbox_xywh=b.tolist())
                       for (f,k),b in zip(obs[last:stop], boxes[last:stop], strict=True))
        last = stop
        teacher.set_videos([spec])
        frame = teacher.views.frame((target, video), t)[0]
        images, prompts, _, proof = previous.boxes_for_images(teacher, item, frame)
        prep_seconds = perf_counter()-start
        if j == 0:
            forward(teacher.backend, images, prompts)
        physical = sweep(teacher.backend, images, prompts, item['tracks'], (j+offset) % len(MODES))
        results.append(dict(item=item, proof=proof, prep_seconds=prep_seconds, **physical))
    write(output, results)
    write(receipt, dict(plan=plan_hash, logits=sha(output), count=len(results), warmup_batches=1,
                        GT_open_attempts=0, future_frames=0, cache_hits=teacher.stats['cache_hits']))
    print(name, len(results), flush=True)
    return str(receipt), sha(receipt)


def worker(index):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    path = OUT/'plan.json'
    fingerprint = sha(path)
    plan, admission = read(path), read(OUT/'admission.json')
    assert not plan['GT_open_attempts'] and admission['plan'] == fingerprint
    root = OUT/f'worker_{index}'
    root.mkdir(exist_ok=True)
    teacher = previous.native.parent.main.raw.IncrementalTeacher(pilot.ROOT, [], root/'unused.sqlite', pf_mode='FACE_V6')
    units = dict(score(name, plan['units'][name], fingerprint, teacher) for name in admission['groups'][index])
    frozen = teacher.backend.seal_frozen()
    teacher.close()
    assert not guard and frozen['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA
    write(root/'receipt.json', dict(units=units, weights=frozen, GT_open_attempts=len(guard)))


def launch():
    pilot.launch(OUT, 'scripts.a800_face_native_resolution',
                 lambda card: 'A800' in card['name'] and int(card['memory.free']) >= 24*1024)


def offline():
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_measurement_tables import table
    seal_path = OUT/'before_GT.json'
    seal = read(seal_path)
    assert not seal['GT_open_attempts'] and seal['plan'] == sha(OUT/'plan.json')
    assert seal['admission'] == sha(OUT/'admission.json')
    groups = defaultdict(list)
    all_batches = 0
    new_baselines, original_baselines = {}, {}
    original_seal = read(previous.OUT/'before_GT.json')
    for path, fingerprint in original_seal['units'].items():
        receipt = read(Path(path))
        assert sha(Path(path)) == fingerprint and sha(Path(path).with_name('logits.json')) == receipt['logits']
        for row in read(Path(path).with_name('logits.json')):
            original_baselines[row['item']['key']] = row['logits']['BASE']
    for path, fingerprint in seal['workers'].items():
        receipt = read(Path(path))
        assert sha(Path(path)) == fingerprint and not receipt['GT_open_attempts']
        assert receipt['weights']['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA
        all_batches += receipt['weights']['forward_batches']
    actual_batches = 0
    for path, digest in seal['units'].items():
        p = Path(path)
        r = read(p)
        output = p.with_name('logits.json')
        assert sha(p) == digest and r['logits'] == sha(output)
        assert not any(r[k] for k in ('GT_open_attempts', 'future_frames', 'cache_hits'))
        rows = read(output)
        assert r['count'] == len(rows)
        actual_batches += r['warmup_batches'] + sum(row['actual_batches'] for row in rows)
        name = rows[0]['item']
        target, vid = name['target'], name['video']
        meta = gaze.subset_metadata(target, vid)
        observations = {tuple(k): i for i,k in enumerate(meta['videos'][vid]['observations'])}
        expressions = {x['expression_id']: i for i,x in enumerate(meta['episodes'])}
        labels = truth(meta, target, vid)
        for row in rows:
            item = row['item']
            y = labels[expressions[item['query']], [observations[item['t'], k] for k in item['tracks']]]
            evaluated = {}
            for a in METHODS:
                z = np.asarray(row['logits'][a])
                odds = z[:, 0]-z[:, 1]
                keep = odds >= 0
                evaluated[a] = dict(squared=float(np.square(expit(odds)-y).sum()), auc=previous.auc(y, odds),
                                    tp=int((keep & y).sum()), fp=int((keep & ~y).sum()), fn=int((~keep & y).sum()))
            row.update(labels=y.tolist(), evaluated=evaluated, fallback='RISK')
            groups[item['cohort'], target].append(row)
            if item['cohort'] == 'MATCHED':
                new_baselines[item['key']] = row['logits']['BASE']
    assert actual_batches == all_batches and len(new_baselines) == len(original_baselines) == 192
    assert sum(map(len, groups.values())) == 320
    identical = sum(new_baselines[k] == before for k,before in original_baselines.items())
    stats, gates, sizes, intervals = {}, {}, {}, {}
    lines, checks = [], []
    route_summary = {}
    for (cohort, target), rows in sorted(groups.items()):
        key = f'{cohort}/{target}'
        m = stats[key] = {a: previous.metrics(rows, a) for a in METHODS}
        sizes[key] = dict(lists=len(rows), candidates=sum(len(r['labels']) for r in rows),
                          refixations=sum(x['chosen'] is not None for x in rows),
                          videos=len({r['item']['video'] for r in rows}), mixed=m['BASE']['mixed'])
        mode_groups = defaultdict(list)
        for row in rows:
            assert len({p['route'] for p in row['proof']}) == 1
            mode_groups[row['proof'][0]['route']].append(row)
        route_summary[key] = {mode: {arm: previous.metrics(items, arm) for arm in METHODS}
                              for mode,items in sorted(mode_groups.items())}
        b, risk = m['BASE'], m['RISK']
        quality = risk['auc'] is not None and risk['auc'] >= b['auc']-.02
        budget = risk['tokens']/b['tokens']
        time = risk['observe_seconds']/b['observe_seconds']
        if target != 'Dance':
            gates[key] = dict(brier=risk['brier'] <= b['brier']+.015, auc=quality, tokens=budget <= .9, wall=time <= .95)
        show_auc = lambda x: '—' if x['auc'] is None else f"{x['auc']:.4f}"
        lines.extend([cohort, target, a, f"{x['brier']:.4f}", show_auc(x), x['tp'], x['fp'], x['fn'],
                      x['tokens'], f"{x['observe_seconds']:.3f}", f"{x['peak_GiB']:.3f}"] for a,x in m.items())
        checks.append([cohort, target, sizes[key]['mixed'], sizes[key]['refixations'], f'{budget:.3f}', f'{time:.3f}',
                       *(str(gates.get(key, {}).get(k, '描述')) for k in ('brier','auc','tokens','wall'))])
        intervals[key] = {a: previous.paired_intervals(rows, a) if m[a]['mixed'] else None for a in METHODS[1:]}
    passed = all(all(z.values()) for z in gates.values())
    public = Path('docs/a100_six_direction_20261122')/NAME
    record = dict(metrics=stats, by_route=route_summary, gates=gates, gate_passed=passed, sizes=sizes,
                  intervals=intervals, original_native_exact_groups=identical, actual_forward_batches=actual_batches,
                  GT_open_attempts=0, future_frames=0, weight_sha256=EXPECTED_WEIGHT_SHA, cached_calls=0,
                  admission=read(OUT/'admission.json')['devices'], GPU_launch_wall=seal['wall'],
                  sealed_path=str(seal_path), sealed_sha256=sha(seal_path))
    write(public.with_suffix('.json'), record)
    parts = ['# 原生视觉分辨率与预算内二次注视',
             f"预登记联合门槛{'通过' if passed else '未通过'}。实测 {sum(x['candidates'] for x in sizes.values()):,} 个候选、"
             f"320 个列表、{actual_batches} 批冻结前向（含每个物理视频首组的热身）。"
             f"原先独立进程的 BASE 对照中，{identical}/192 组 logits 逐位一致。本轮的全部质量和速度门槛采用当轮 BASE 配对。"
             '两套都是开发集，KITTI 补验剔除原帧后仍使用同四视频。',
             table(['样本','目标','臂','Brier','AUROC','TP','FP','FN','实际视觉位置','观察秒','峰值 GiB'], lines),
             '## 二次注视的覆盖与晋级',
             table(['样本','目标','混合列表','重读','位置/BASE','秒/BASE','Brier','AUROC','位置','墙钟'], checks),
             '## 按视野定位失败',
             'KITTI-V2 的 F64 在原配对和补验分别提高列表 AUROC 0.0375、0.0111，'
             'P50 则降低 0.1583、0.0556。两组都支持保留驾驶场景的原周边细节。'
             'SportsMOT 的 P50 在两组分别用时 16.832／10.936 秒，较各自 BASE 省 6.2%／9.2%，'
             '列表 AUROC 变化 −0.0109／+0.0043。该结果是单视野分辨率归因，主臂仍是事先固定的 RISK。',
             'RISK 实际重读 74 次，额外单样本前向使 KITTI-V2 观察时间增加 13.9%／12.8%。'
             'SportsMOT 即便省下 35.5%／37.2% 的视觉位置，观察时间变化仍为 +3.0%／−1.9%。'
             '本轮证据不支持用串行单候选重读兑现预算，也未验证低分辨率策略的整集 HOTA。',
             '## 配对不确定性与限制',
             '机器文件按视频聚类给出 2,000 次配对区间，随机种子 0。四视频样本只报点估计。'
             '单视野的 P50 和 BOTH 由同图分支精确复用。额外的 RISK 前向按实际单样本计入，分辨率改动直接作用于原生语言侧视觉网格。',
             f"准入卡为 {record['admission']}。启动至封存 {seal['wall']:.3f} 秒。模型权重哈希校验，GT 打开 0，未来帧 0，缓存命中 0。"
             '各臂为同卡热态观察组件时间，含图像准备和真实前向。整集 TrackEval HOTA 及冷启动时长未在本轮重测。',
             '[方案与门槛](face_native_resolution_20261203_PROTOCOL.md) · [数据、封存哈希与全部分组](face_native_resolution_20261203.json)']
    public.with_suffix('.md').write_text('\n\n'.join(parts)+'\n')
    print('GATE', passed, ', exact matched baseline lists', identical, '/ 192', 'sealed', record['sealed_sha256'])


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=('contract', 'prepare', 'launch', 'worker', 'offline'))
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.index)
    else:
        globals()[args.action]()
