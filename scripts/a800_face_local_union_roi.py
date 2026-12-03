"""Test shared frozen vision encoding for separate native candidate judgments."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import log, sqrt
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.stats import rankdata
import torch
from torch.nn.functional import grid_sample

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_parallel_ballot as panel
from scripts import a800_face_verdict_code as native
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth

NAME = 'face_local_union_roi_20261203'
OUT = native.OUT.with_name(NAME)
gaze, read, sha, write, pilot = native.gaze, native.read, native.sha, native.write, native.pilot
ARMS = ('BASE', 'LOCAL64', 'UNION')
METHODS = (*ARMS, 'FALLBACK')
PAIRS = {'Dance': 'C1', 'KITTI-V2': 'C2', 'SportsMOT': 'C3'}


def layout(bounds):
    x0, y0 = np.min(bounds[:, :2], axis=0)
    x1, y1 = np.max(bounds[:, 2:], axis=0)
    assert (bounds[:, :2] < bounds[:, 2:]).all()
    width, height = x1-x0, y1-y0
    cap = 64 * len(bounds)
    ideal = sqrt(cap * width/height), sqrt(cap * height/width)
    cols, rows = min(
        ((c, r) for r in range(2, cap//2+1) for c in range(2, cap//r+1)),
        key=lambda a: (sum(log(d/i)**2 for d, i in zip(a, ideal, strict=True)), -a[0]*a[1], a),
    )
    rois = (bounds - [x0, y0, x0, y0]) / [width, height, width, height]
    area = (rois[:, 2]-rois[:, 0]) * (rois[:, 3]-rois[:, 1]) * rows * cols
    return (int(x0), int(y0), int(x1), int(y1)), (rows, cols), rois, area


def roi_features(features, shape, roi, output):
    rows, cols = shape
    h, w = output
    x0, y0, x1, y1 = roi
    if shape == output and tuple(roi) == (0, 0, 1, 1):
        return features
    source = features.reshape(rows, cols, -1).permute(2, 0, 1).float()[None]
    y = y0 + (y1-y0) * (torch.arange(h, device=source.device)+.5)/h
    x = x0 + (x1-x0) * (torch.arange(w, device=source.device)+.5)/w
    grid = torch.stack((x.expand(h, w), y[:, None].expand(h, w)), dim=-1)[None] * 2 - 1
    sampled = grid_sample(source, grid, mode='bilinear', padding_mode='border', align_corners=False)
    return sampled.squeeze(0).permute(1, 2, 0).reshape(h*w, -1).to(features.dtype)


def image_shapes(grids, merge):
    assert all(t == 1 and h % merge == 0 and w % merge == 0 for t, h, w in grids)
    return [(h//merge, w//merge) for _, h, w in grids]


def replace_features(encoded, shapes, original_shapes, mapping):
    features, deep = encoded
    sizes = [h*w for h, w in shapes]
    assert sizes == list(map(len, features)) and len(mapping) == len(original_shapes)
    assert all(len(layer) == sum(sizes) for layer in deep)

    def remap(views):
        return tuple(roi_features(views[source], shapes[source], roi, output)
                     for (source, roi), output in zip(mapping, original_shapes, strict=True))

    return remap(features), [torch.cat(remap(layer.split(sizes))) for layer in deep]


def contract():
    bounds = np.array([[0, 0, 28, 28], [28, 0, 56, 28], [0, 28, 28, 56]])
    box, (h, w), rois, area = layout(bounds)
    assert box == (0, 0, 56, 56) and h*w <= 192 and (area >= 16).all()
    assert np.array_equal(rois[1], [.5, 0, 1, .5])
    grid = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    full = (0, 0, 1, 1)
    assert torch.equal(roi_features(grid, (4, 4), full, (4, 4)), grid)
    assert torch.equal(roi_features(grid, (4, 4), rois[1], (2, 2)).flatten(), grid[[2, 3, 6, 7], 0])
    features, levels = replace_features(((grid, grid+2), [torch.cat((grid, grid+2))+100]),
                                       [(4, 4)]*2, [(4, 4), (2, 2), (2, 2)],
                                       [(0, full), (1, rois[1]), (1, rois[0])])
    assert torch.equal(features[0], grid) and torch.equal(levels[0], torch.cat(features)+100)
    assert layout(np.array([[0, 0, 10, 10], [100, 0, 110, 10], [999, 0, 1000, 2]]))[3].min() < 16
    print('PASS fixed token cap, geometry, fallback, row-major ROI and DeepStack alignment', flush=True)


def prepare():
    guard = gaze.generation_guard()
    contract()
    seal_path = panel.OUT/'physical_seal.json'
    seal = read(seal_path)
    assert seal['plan'] == sha(panel.OUT/'plan.json') and seal['gt'] == 0
    cases = {(c['pair'], c['evaluated_video']): c for c in gaze.cohort('full')}
    sources, views, units = {}, {}, defaultdict(list)
    for file, fingerprint in seal['files'].items():
        path = Path(file)
        assert sha(path) == fingerprint
        item = read(path)['item']
        target, video = item['target'], item['video']
        direction = PAIRS[target]
        key = f'{target}/{video}'
        if key not in views:
            case = cases[direction, video]
            qfile = Path(case['temporal_queries'])
            assert sha(qfile) == case['temporal_queries_sha256']
            views[key] = {x['query_id']: x for x in read(qfile)['queries']}
            sources[str(qfile)] = case['temporal_queries_sha256']
        query = views[key][item['query']]
        assert query['query_text'] == item['text']
        assert len(item['tracks']) in (3, 4)
        units[key].append(dict(item, view=query['view']))
    for rows in units.values():
        rows.sort(key=lambda row: (row['t'], row['query']))
    rows = [x for group in units.values() for x in group]
    assert len(rows) == 192 and sum(len(x['tracks']) for x in rows) == 669
    assert len({(x['target'], x['video'], x['t']) for x in rows}) == 96
    assert len(units) == 24 and not guard
    write(OUT/'plan.json', dict(units=dict(units), input_seal={str(seal_path): sha(seal_path)},
                                queries=sources, GT_open_attempts=len(guard)))


def boxes_for_images(teacher, item, frame):
    images, prompts, bounds, proof = [], [], [], []
    t = item['t']
    for track, box in zip(item['tracks'], item['boxes'], strict=True):
        key, views, prompt, info = teacher.prepare(dict(
            target=item['target'], video_id=item['video'], frame_id=t,
            track_id=track, query_text=item['text'], query_id=item['query'], view=item['view'],
        ))
        assert info['input']['image'] == item['image_sha']
        assert np.allclose(info['input']['bbox'], (box[0], box[1], box[0]+box[2], box[1]+box[3]))
        frames = info['clip']['causal_frames']
        assert frames and max(frames) <= t
        crop = teacher.backend.upstream['xywh_to_xyxy_with_margin'](box, frame.size, .20, None, 8)
        expected = frame.crop(crop).resize(views[-1].size, Image.Resampling.BICUBIC)
        assert images_sha([expected]) == images_sha([views[-1]])
        images.append(views)
        prompts.append(prompt)
        bounds.append(crop)
        proof.append(dict(key=key, native_image_sha=images_sha(views), prompt_sha=sha256(prompt.encode()).hexdigest(),
                          frames=frames, route=info['clip']['route']))
    return images, prompts, np.array(bounds), proof


def substitutions(images, frame, geometry, arm, pixels_per_token):
    box, (rows, cols), rois, _ = geometry
    native_positions = []
    converted = []
    full = (0, 0, 1, 1)
    if arm == 'UNION':
        converted.append(frame.crop(box).resize((pixels_per_token*cols, pixels_per_token*rows),
                                                Image.Resampling.BICUBIC))
    for views, roi in zip(images, rois, strict=True):
        for peripheral in views[:-1]:
            native_positions.append((len(converted), full))
            converted.append(peripheral)
        if arm == 'UNION':
            native_positions.append((0, roi))
        else:
            native_positions.append((len(converted), full))
            converted.append(views[-1].resize((224, 224), Image.Resampling.BICUBIC))
    return converted, native_positions


def extract(answers):
    result = [[x['yes_logit'], x['no_logit']] for x in answers]
    assert np.isfinite(result).all()
    return result


@torch.inference_mode()
def measure(backend, images, prompts, frame, geometry, check_reuse, reverse):
    model = backend.model.model
    encode = model.get_image_features
    merge = model.visual.spatial_merge_size

    def sync():
        torch.cuda.synchronize(backend.device)

    def timing():
        sync()
        torch.cuda.reset_peak_memory_stats(backend.device)
        return perf_counter()

    original = []

    def tap(pixel_values, image_grid_thw):
        sync()
        processor_seconds = perf_counter() - began
        code = encode(pixel_values, image_grid_thw)
        original.append((code, processor_seconds))
        return code

    began = timing()
    with patch.object(model, 'get_image_features', tap):
        baseline = backend.forward(images, prompts)
    sync()
    baseline_seconds = perf_counter() - began
    (encoded, processor_seconds), = original
    native_input = dict(backend.last_inputs)
    grid = native_input['image_grid_thw']
    native_shapes = image_shapes(grid.tolist(), merge)
    native_token_count = sum(h*w for h, w in native_shapes)
    visual_positions = [x['visual_tokens'] for x in baseline]
    language_tokens = [x['language_tokens'] for x in baseline]
    assert sum(visual_positions) == native_token_count
    base_values = extract(baseline)
    values = {'BASE': base_values}
    costs = {'BASE': dict(tokens=native_token_count, images=len(native_shapes), seconds=baseline_seconds,
                          peak=torch.cuda.max_memory_allocated(backend.device))}

    def language_read(replacement):
        def reuse(pixel_values, image_grid_thw):
            assert pixel_values is native_input['pixel_values'] and image_grid_thw is grid
            return replacement
        backend.capture = []
        with patch.object(model, 'get_image_features', reuse):
            backend.model(**native_input)
        assert len(backend.capture) == len(baseline)
        assert [x['visual_tokens'] for x in backend.capture] == visual_positions
        assert [x['language_tokens'] for x in backend.capture] == language_tokens
        return extract(backend.capture)

    if check_reuse:
        assert language_read(encoded) == base_values
    del encoded, original
    local = ('UNION', 'LOCAL64') if reverse else ('LOCAL64', 'UNION')
    for arm in local:
        began = timing()
        pixels_per_token = merge * backend.processor.image_processor.patch_size
        converted, mapping = substitutions(images, frame, geometry, arm, pixels_per_token)
        inputs = backend.processor.image_processor(images=converted, return_tensors='pt').to(backend.device)
        shapes = image_shapes(inputs['image_grid_thw'].tolist(), merge)
        tiled = encode(inputs['pixel_values'], inputs['image_grid_thw'])
        if arm == 'UNION':
            assert shapes[0] == geometry[1] and np.prod(shapes[0]) <= len(images)*64, (shapes[0], geometry[1])
        else:
            end = np.cumsum(list(map(len, images))) - 1
            assert all(shapes[i] == (8, 8) for i in end)
        merged = replace_features(tiled, shapes, native_shapes, mapping)
        values[arm] = language_read(merged)
        sync()
        costs[arm] = dict(tokens=sum(h*w for h, w in shapes), images=len(shapes),
                          seconds=perf_counter()-began+processor_seconds,
                          peak=torch.cuda.max_memory_allocated(backend.device))
        del merged, tiled, inputs
    backend.check_versions()
    return values, costs, language_tokens, visual_positions


def score(name, rows, plan_hash, teacher):
    root = OUT/'answers'/name
    output, receipt = root/'logits.json', root/'sealed.json'
    if receipt.is_file():
        previous = read(receipt)
        assert previous['plan'] == plan_hash and sha(output) == previous['logits']
        return str(receipt), sha(receipt)
    target, video = name.split('/')
    bank = gaze.subset_metadata(target, video)['videos'][video]
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([line.split(',')[2:6] for line in bank['lines']], dtype=float)
    index = 0
    history = []
    spec = dict(target=target, video_id=video, image_root=bank['image_root'], observations=history,
                image_offset=0, extension='.jpg' if target == 'SportsMOT' else '.png', delta=1)
    results = []
    for i, item in enumerate(rows):
        started = perf_counter()
        t = item['t']
        assert item['frame'] == t + int(target == 'KITTI-V2')
        end = int(np.searchsorted(obs[:, 0], t, side='right'))
        history.extend(dict(frame_id=int(f), track_id=int(k), bbox_xywh=b.tolist())
                       for (f, k), b in zip(obs[index:end], boxes[index:end], strict=True))
        index = end
        teacher.set_videos([spec])
        frame = teacher.views.frame((target, video), t)[0]
        images, prompts, bounds, proof = boxes_for_images(teacher, item, frame)
        geometry = layout(bounds)
        preparation = perf_counter() - started
        values, costs, language, visual = measure(teacher.backend, images, prompts, frame, geometry,
                                                  check_reuse=i == 0, reverse=i % 2 == 1)
        tile_box, tile_shape, rois, areas = geometry
        results.append(dict(item=item, proof=proof, geometry=dict(bounds=bounds.tolist(), tile_box=tile_box,
                            tile_shape=tile_shape, rois=rois.tolist(), areas=areas.tolist()),
                            fallback='UNION' if areas.min() >= 16 else 'BASE', logits=values, costs=costs,
                            language_tokens=language, visual_positions=visual, prep_seconds=preparation,
                            native_reuse_exact=i == 0))
    write(output, results)
    write(receipt, dict(plan=plan_hash, logits=sha(output), groups=len(results), candidate_judgments_per_arm=sum(len(r['tracks']) for r in rows),
                        teacher_cache_hits=teacher.stats['cache_hits'], GT_open_attempts=0, future_frames=0))
    print(name, len(results), 'groups', flush=True)
    return str(receipt), sha(receipt)


def worker(index):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    path = OUT/'plan.json'
    plan, plan_hash = read(path), sha(path)
    admission = read(OUT/'admission.json')
    assert admission['plan'] == plan_hash and not plan['GT_open_attempts']
    root = OUT/f'worker_{index}'
    root.mkdir(exist_ok=True)
    teacher = native.parent.main.raw.IncrementalTeacher(pilot.ROOT, [], root/'unused.sqlite', pf_mode='FACE_V6')
    results = dict(score(name, plan['units'][name], plan_hash, teacher) for name in admission['groups'][index])
    frozen = teacher.backend.seal_frozen()
    teacher.close()
    assert not guard and frozen['frozen_parameters_unchanged'] and frozen['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA
    write(root/'receipt.json', dict(units=results, weights=frozen, GT_open_attempts=len(guard)))


def launch():
    pilot.launch(OUT, 'scripts.a800_face_local_union_roi',
                 lambda card: 'A800' in card['name'] and int(card['memory.free']) >= 24*1024)


def auc(labels, score):
    positive = labels.sum()
    negative = len(labels) - positive
    if positive and negative:
        return (rankdata(score)[labels].sum() - positive*(positive+1)/2)/(positive*negative)
    return None


def metrics(rows, arm):
    groups = [r['evaluated'][arm] for r in rows]
    mixed = [g['auc'] for g in groups if g['auc'] is not None]
    cost = {field: sum(r['costs'][r['fallback'] if arm == 'FALLBACK' else arm][field] for r in rows)
            for field in ('tokens', 'images', 'seconds')}
    peak = max(r['costs'][r['fallback'] if arm == 'FALLBACK' else arm]['peak'] for r in rows)
    return dict(brier=sum(g['squared'] for g in groups)/sum(len(r['labels']) for r in rows),
                auc=float(np.mean(mixed)) if mixed else None, mixed=len(mixed),
                **{key: sum(g[key] for g in groups) for key in ('tp', 'fp', 'fn')},
                **cost, observe_seconds=cost['seconds'] + sum(r['prep_seconds'] for r in rows),
                peak_GiB=peak/1024**3)


def paired_intervals(rows, arm):
    videos = sorted({r['item']['video'] for r in rows})
    if len(videos) <= 4:
        return None
    parts = []
    for video in videos:
        group = [r for r in rows if r['item']['video'] == video]
        squared = sum(r['evaluated'][arm]['squared']-r['evaluated']['BASE']['squared'] for r in group)
        ranked = [r['evaluated'][arm]['auc']-r['evaluated']['BASE']['auc'] for r in group
                  if r['evaluated']['BASE']['auc'] is not None]
        parts.append([squared, sum(len(r['labels']) for r in group), sum(ranked), len(ranked)])
    picks = np.random.RandomState(0).randint(len(videos), size=(2000, len(videos)))
    totals = np.array(parts)[picks].sum(axis=1)
    return dict(brier=np.percentile(totals[:, 0]/totals[:, 1], [2.5, 97.5]).tolist(),
                auc=np.percentile(totals[totals[:, 3] > 0, 2]/totals[totals[:, 3] > 0, 3],
                                  [2.5, 97.5]).tolist())


def labeled(path, digest):
    record = read(path)
    output = path.with_name('logits.json')
    assert sha(path) == digest and sha(output) == record['logits']
    assert not any(record[k] for k in ('GT_open_attempts', 'teacher_cache_hits', 'future_frames'))
    rows = read(output)
    target, vid = rows[0]['item']['target'], rows[0]['item']['video']
    meta = gaze.subset_metadata(target, vid)
    observations = {tuple(key): i for i, key in enumerate(meta['videos'][vid]['observations'])}
    expressions = {r['expression_id']: i for i, r in enumerate(meta['episodes'])}
    gt = truth(meta, target, vid)
    for r in rows:
        item = r['item']
        y = gt[expressions[item['query']], [observations[item['t'], k] for k in item['tracks']]]
        results = {}
        for arm in METHODS:
            odds = np.diff(np.asarray(r['logits'][r['fallback'] if arm == 'FALLBACK' else arm]),
                           axis=1)[:, 0] * -1
            yes = odds >= 0
            results[arm] = dict(squared=float(np.square(expit(odds)-y).sum()), auc=auc(y, odds),
                                tp=int((yes & y).sum()), fp=int((yes & ~y).sum()), fn=int((~yes & y).sum()))
        r.update(labels=y.tolist(), evaluated=results)
    return rows


def report():
    seal_path = OUT/'before_GT.json'
    seal = read(seal_path)
    assert not seal['GT_open_attempts'] and seal['plan'] == sha(OUT/'plan.json')
    assert seal['admission'] == sha(OUT/'admission.json')
    replay_batches = 0
    for path, fingerprint in seal['workers'].items():
        receipt = read(Path(path))
        assert sha(Path(path)) == fingerprint and not receipt['GT_open_attempts']
        assert receipt['weights']['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA
        replay_batches += receipt['weights']['forward_batches']
    groups = defaultdict(list)
    for path, digest in seal['units'].items():
        for r in labeled(Path(path), digest):
            groups[r['item']['target']].append(r)
    assert sum(map(len, groups.values())) == 192
    stats, gates, intervals, sizes, lines = {}, {}, {}, {}, []
    for target, rows in sorted(groups.items()):
        stats[target] = {arm: metrics(rows, arm) for arm in METHODS}
        base, combined = (stats[target][a] for a in ('BASE', 'FALLBACK'))
        sizes[target] = dict(groups=len(rows), candidates=sum(len(r['labels']) for r in rows),
                             videos=len({r['item']['video'] for r in rows}),
                             uses_union=sum(r['fallback'] == 'UNION' for r in rows),
                             native_reuse_checks=sum(r['native_reuse_exact'] for r in rows),
                             visual_positions=sum(sum(r['visual_positions']) for r in rows),
                             language_tokens=sum(sum(r['language_tokens']) for r in rows))
        if target != 'Dance':
            gates[target] = dict(brier=combined['brier'] <= base['brier']+.015,
                                 list_auc=combined['auc'] >= base['auc']-.02,
                                 tokens=combined['tokens'] <= base['tokens']*.9,
                                 wall=combined['observe_seconds'] <= base['observe_seconds']*1.1)
        intervals[target] = {arm: paired_intervals(rows, arm) for arm in METHODS if arm != 'BASE'}
        lines += [[target, arm, f"{x['brier']:.4f}", f"{x['auc']:.4f}", x['tp'], x['fp'], x['fn'],
                   x['images'], x['tokens'], f"{x['observe_seconds']:.3f}", f"{x['peak_GiB']:.3f}"]
                  for arm, x in stats[target].items()]
    gates_passed = all(all(r.values()) for r in gates.values())
    assert replay_batches == len(ARMS)*192 + 24
    total_judgments = len(ARMS)*sum(r['candidates'] for r in sizes.values())
    total_vision = sum(x[a]['tokens'] for x in stats.values() for a in ARMS)
    total_observer = sum(x[a]['observe_seconds'] for x in stats.values() for a in ARMS)
    final = dict(gates=gates, gates_passed=gates_passed, metrics=stats, sizes=sizes, intervals=intervals,
                 physical_teacher_observations=total_judgments, extra_exact_reuse_batches=24,
                 actual_language_forward_batches=replay_batches, actual_vision_tokens=total_vision,
                 arm_observer_seconds_sum=total_observer,
                 seal={str(seal_path): sha(seal_path)}, observational_wall=seal['wall'],
                 devices=read(OUT/'admission.json')['devices'], GT_open_attempts=0, future_frames=0)
    write(PUBLIC/(NAME+'.json'), final)
    blocks = ['# 多候选共享中央凹编码',
              f"联合晋级门槛{'通过' if gates_passed else '未通过'}。{sum(v['videos'] for v in sizes.values())} 段视频，192 个封存列表，669 个候选。"
              '每臂使用相同查询和原生视觉位置。HOTA 尚未在该探针计算。',
              table(['目标','策略','Brier','列表 AUROC','TP','FP','FN','编码图数','视觉塔 token','观察秒','峰值 GiB'],lines),
              '## 预注册门槛与覆盖',
              table(['目标','使用 UNION / 列表','编码 token / BASE','观察秒 / BASE','Brier','AUROC','编码','时间'], [
                  [t, f"{x['uses_union']}/{x['groups']}", f"{stats[t]['FALLBACK']['tokens']/stats[t]['BASE']['tokens']:.3f}",
                   f"{stats[t]['FALLBACK']['observe_seconds']/stats[t]['BASE']['observe_seconds']:.3f}",
                   *[str(gates.get(t, {}).get(k, '描述')) for k in ('brier','list_auc','tokens','wall')]]
                  for t,x in sizes.items()]),
              '## 视频聚类配对区间',
              '2,000 次聚类重采样，seed 0。KITTI 有四段，仅上报点估计。差值均相对于 BASE。',
              table(['目标','策略','Brier 95% 区间','列表 AUROC 95% 区间'],[
                  [t, a, *([str(np.round(c['brier'], 5).tolist()), str(np.round(c['auc'], 5).tolist())]
                           if c is not None else ['点估计', '点估计'])]
                  for t,u in intervals.items() for a,c in u.items()]),
              '## 审计与成本',
              f"设备 {', '.join(final['devices'])} 的准入见收据。启动到封存实测墙钟 {seal['wall']:.2f} 秒。"
              f"{sum(x['native_reuse_checks'] for x in sizes.values())} 组原生视觉特征复放逐位一致。"
              'GT 打开尝试 0，未来帧 0，教师参数与 SHA 不变，所有 logits 封存之后独立载入官方匹配标签。',
              f"三臂共 {total_judgments:,} 次候选判断、{total_vision:,} 个视觉塔 token。另做 24 批原样复放校验，"
              '复放只经过语言读出。三臂表中时间逐组累加，BASE 先运行，两个替换臂交替顺序，计时属于热态组件测量。',
              '观察时间包含公共原图准备、原生语言提示预处理、实际视觉塔和同步语言读出。各节覆盖、'
              '原生语言位置、完整封存 SHA 与机器数据在同名 JSON。FALLBACK 为逐组按固定坐标规则对已实测臂记账。']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(blocks)+'\n')
    print(final, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=('contract', 'prepare', 'launch', 'worker', 'report'))
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.index)
    else:
        globals()[args.action]()
