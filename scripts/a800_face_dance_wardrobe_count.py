"""Estimate causal Dance rosters from paid answers and exact wardrobe compatibility."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit, softmax

from scripts import a800_face_entry_budget as archive
from scripts.a800_face_dance_compatibility import ALL, BOTTOM, TOP
from scripts.a800_face_kitti_numeric_motion import BrierMemory
from scripts.a800_face_measurement_tables import ci, table
from scripts.a800_face_posterior_roster import take

NAME = 'face_dance_wardrobe_count_20261203'
OUT = archive.OUT.with_name(NAME)
PUBLIC = archive.full.run.PUBLIC
gaze, read, sha, write = archive.gaze, archive.read, archive.sha, archive.write
DIRECTIONS = ('C1', 'C6')
ARMS = ('INDEPENDENT', 'GRAMMAR', 'PERMUTED', 'FUSED', 'FUSED_COUNT_AT_BASE', 'FUSED_RANK_AT_BASE')
METHODS = ('BASE', *ARMS)


def wardrobe(queries):
    """Enumerate distinct sets of descriptions that one person's outfit can satisfy."""
    top_colors, bottom_colors, descriptions = {'other'}, {'other'}, []
    for text in queries:
        whole, upper, lower = ALL.search(text), TOP.search(text), BOTTOM.search(text)
        if whole:
            top = bottom = whole[1].lower().replace('grey', 'gray')
            shirt, garment = False, None
        else:
            if not (upper and lower):
                raise ValueError(f'Unrecognized Dance attire description: {text!r}')
            top, bottom = (m[1].lower().replace('grey', 'gray') for m in (upper, lower))
            shirt = upper[0].split(maxsplit=1)[1].lower() != 'shirt'
            garment = 'skirt' if lower[0].lower().endswith('skirt') else 'pants'
        top_colors.add(top)
        bottom_colors.add(bottom)
        descriptions.append((top, bottom, shirt, garment))
    states = [[up == top and down == bottom and (not tshirt or shirt)
               and (garment is None or lower == garment)
               for top, bottom, tshirt, garment in descriptions]
              for up in sorted(top_colors) for down in sorted(bottom_colors)
              for shirt in (False, True) for lower in ('pants', 'skirt', 'other')]
    matrix = np.unique(np.asarray(states, dtype=bool), axis=0)
    assert (~matrix.any(1)).sum() == 1 and matrix.any(0).all()
    return matrix


def grammar_posterior(evidence, matrix, enabled):
    active = np.unique(matrix & enabled[None, :], axis=0)
    active = active[active.any(1)]
    if not len(active):
        return np.zeros_like(evidence)
    score = (active @ evidence) / active.sum(1)[:, None] - np.log(len(active))
    weights = softmax(np.vstack((np.zeros((1, evidence.shape[1])), score)), axis=0)
    return active.T @ weights[1:]


def replay(obs, base, margin, paid, matrix, inspect=None):
    frames = gaze.by_frame(obs)
    requests = defaultdict(list)
    for frame, query, track, _, probability in paid:
        requests[frame].append((query, int(track), probability))
    assert set(requests) <= frames.keys()
    tracks, columns = np.unique(obs[:, 1], return_inverse=True)
    latest = np.zeros((len(base), len(tracks)))
    history = np.full(latest.shape, np.nan)
    last_visible = np.full(len(tracks), -2, dtype=int)
    memory = BrierMemory()
    permutation = np.random.RandomState(0).permutation(len(base))
    placebo = matrix[:, permutation]
    enabled_all = np.ones(len(base), bool)
    masks = {name: np.empty_like(base) for name in ARMS}
    forecast = np.zeros(5)

    for frame, rows in frames.items():
        old, raw = base[:, rows], margin[:, rows]
        ids, cols = obs[rows, 1], columns[rows]
        history[:, cols[last_visible[cols] != frame - 1]] = np.nan
        prior = np.where(old, np.log(3.), -np.log(3.)) + np.log(2.) * np.clip(raw, -1., 1.)
        prior = np.where(np.isfinite(history[:, cols]), history[:, cols], prior)
        weight = memory.weight(ids)[0]
        if inspect is not None:
            inspect(frame, prior.copy(), weight.copy())
        if frame in requests:
            location = {int(track): j for j, track in enumerate(ids)}
            independent = expit(prior)
            joint = grammar_posterior(prior, matrix, enabled_all)
            null = grammar_posterior(prior, placebo, enabled_all)
            for q, track, reply in requests[frame]:
                j = location[track]
                assert 0. <= reply <= 1.
                local, state, control = independent[q, j], joint[q, j], null[q, j]
                if memory.observe(q, track, 0, local, state, reply):
                    mixed = local + weight[j] * (state - local)
                    forecast += [1., *((np.array([local, state, control, mixed]) - reply)**2)]
                probability = logit(np.clip(reply, .01, .99))
                prior[q, j] = history[q, cols[j]] = probability
                latest[q, cols[j]] = reply

        enabled = (latest > .5).any(1)
        local = expit(prior) * enabled[:, None]
        joint = grammar_posterior(prior, matrix, enabled)
        control = grammar_posterior(prior, placebo, enabled)
        mixed = local + weight * (joint - local)
        for name, probability in zip(ARMS[:4], (local, joint, control, mixed), strict=True):
            count = np.floor(probability.sum(1) + .5).astype(int)
            masks[name][:, rows] = take(probability, old, count, ids)
        count = masks['FUSED'][:, rows].sum(1)
        base_order = raw + (np.ptp(raw, axis=1, keepdims=True) + 1.) * old
        masks['FUSED_COUNT_AT_BASE'][:, rows] = take(base_order, old, count, ids)
        masks['FUSED_RANK_AT_BASE'][:, rows] = take(mixed, old, old.sum(1), ids)
        last_visible[cols] = frame
    return masks, forecast


def contract():
    queries = ['white T-shirt and black pants', 'white shirt and black pants',
               'white T-shirt and black skirt', 'person dressed all in purple']
    matrix = wardrobe(queries)
    assert any(np.array_equal(row, [1, 1, 0, 0]) for row in matrix)
    assert any(np.array_equal(row, [0, 1, 0, 0]) for row in matrix)
    assert any(np.array_equal(row, [0, 0, 1, 0]) for row in matrix)
    assert not (matrix[:, 0] & matrix[:, 2]).any()
    evidence = np.array([[2.], [1.], [0.], [-1.]])
    marginal = grammar_posterior(evidence, matrix, np.array([True, False, False, False]))
    np.testing.assert_allclose(marginal[:, 0], [expit(2.), 0., 0., 0.])
    marginal = grammar_posterior(evidence, matrix, np.ones(4, bool))
    assert marginal[0, 0] <= marginal[1, 0]
    assert marginal[0, 0] + marginal[2, 0] <= 1.
    obs = np.array([[1, 1], [1, 2], [2, 1], [2, 2], [4, 1], [4, 2]])
    base = np.tile([True, False, True, False, True, False], (4, 1))
    margin = np.zeros(base.shape)
    paid = [(1, 0, 1, 'CROP', .99), (1, 0, 2, 'CROP', .01), (4, 0, 1, 'CROP', .01)]
    seen = {}
    masks, forecast = replay(obs, base, margin, paid, matrix,
                             lambda f, x, w: seen.update({f: (x, w)}))
    assert forecast[0] == 2
    np.testing.assert_allclose(seen[1][1], [.5, .5])
    np.testing.assert_allclose(seen[2][0][0], logit([.99, .01]))
    np.testing.assert_allclose(seen[4][0][0], np.log([3., 1/3.]))
    assert masks['INDEPENDENT'][0].tolist() == [True, False, True, False, False, False]
    np.testing.assert_array_equal(masks['FUSED_RANK_AT_BASE'].sum(1), base.sum(1))
    np.testing.assert_array_equal(masks['FUSED_COUNT_AT_BASE'].sum(1), masks['FUSED'].sum(1))
    shorter, _ = replay(obs[:4], base[:, :4], margin[:, :4], paid[:2], matrix)
    for name in ARMS:
        np.testing.assert_array_equal(shorter[name], masks[name][:, :4])
    print('PASS wardrobe overlap, unknown, visible-run reset, pre-answer scoring and causal counts', flush=True)


def run_unit(entry):
    guard = gaze.generation_guard()
    name, digest = entry
    path = Path(name)
    assert sha(path) == digest
    desc = read(path)
    unit, paid = desc['unit'], desc['paid']
    assert not desc['GT_open_attempts'] and len(paid) == unit['calls']
    d, v, model, target, md, obs, base, margin = archive.bank(unit)
    assert target == 'Dance' and d in DIRECTIONS and np.isfinite(margin).all()
    queries = [q['query_text'] for q in md['episodes']]
    matrix = wardrobe(queries)
    masks, forecast = replay(obs, base, margin, paid, matrix)
    frames = sorted(set(obs[:, 0]))
    cut = frames[len(frames) // 2]
    prefix = obs[:, 0] <= cut
    shorter, _ = replay(obs[prefix], base[:, prefix], margin[:, prefix],
                        [r for r in paid if r[0] <= cut], matrix)
    folder = OUT/d/v
    paths, pins = {}, {}
    for arm, mask in masks.items():
        np.testing.assert_array_equal(mask[:, prefix], shorter[arm])
        gaze.seal_mask(folder/arm, md, mask.ravel(), target=target, model=model, method=arm,
                       GT_open_attempts=0, extra=dict(input_plan_sha256=digest, causal_prefix=True))
        paths[arm] = dict(pair=d, video=v, method=arm, folder=str(folder/arm))
        pins[arm] = sha(folder/arm/'predictions_seal.json')
    assert not guard
    output = folder/'unit.json'
    write(output, dict(direction=d, video=v, prior=unit, inputs={name:digest}, tasks=paths, seals=pins,
                       cut=int(cut), forecast=forecast.tolist(), states=len(matrix), GT_open_attempts=0))
    return str(output), sha(output)


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    contract()
    source = archive.OUT/'before_GT.json'
    checked = read(source)
    assert len(checked['plans']) == 148 and not checked['GT_open_attempts']
    for path, digest in (checked['source'] | checked['margin_hashes']).items():
        assert sha(Path(path)) == digest
    subset = {p:digest for p,digest in checked['plans'].items() if Path(p).parent.name in DIRECTIONS}
    assert len(subset) == 50
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(run_unit, subset.items()))
    tally = {d: defaultdict(int) for d in DIRECTIONS}
    for path in units:
        record = read(Path(path))
        for key in ('episodes', 'calls', 'tokens'):
            tally[record['direction']][key] += record['prior'][key]
    assert all(z == dict(episodes=425, calls=883, tokens=88300) for z in tally.values()) and not guard
    write(OUT/'before_GT.json', dict(units=units, input_sha=sha(source), totals=tally,
                                  GT_open_attempts=0, new_calls=0, GPU_hours=0, seconds=perf_counter()-start))
    print('SEALED', len(units)*len(ARMS), 'prediction sets, 50 complete paired videos', flush=True)


def diagnostics(unit):
    from scripts.a800_face_dance_scene_switch_report import label_presence

    d, v = unit['direction'], unit['video']
    _, _, _, _, md, obs, base, _ = archive.bank(unit['prior'])
    present, per_frame, labels = label_presence(md, v)
    frames = gaze.by_frame(obs)
    timeline = sorted(set(frames).union(*(z.keys() for z in per_frame)))
    gt_k = np.array([[len(g.get(frame, ())) for frame in timeline] for g in per_frame])
    has_candidate = [(j, frames[frame]) for j, frame in enumerate(timeline) if frame in frames]
    out = {}
    for arm in METHODS:
        mask = base if arm == 'BASE' else gaze.mask_from_seal(Path(unit['tasks'][arm]['folder']), md)
        output_k = np.zeros_like(gt_k)
        for j, ix in has_candidate:
            output_k[:, j] = mask[:, ix].sum(1)
        added, dropped = mask & ~base, base & ~mask
        out[arm] = dict(
            candidate_matches=int((mask & labels).sum()), added_match=int((added & labels).sum()),
            lost_match=int((dropped & labels).sum()), empty_rows=int(mask[~present].sum()),
            count_l1=int(np.abs(output_k - gt_k).sum()), frames=int(gt_k.size),
            positive_count_l1=int(np.abs(output_k - gt_k)[gt_k > 0].sum()),
            positive_frames=int((gt_k > 0).sum()),
        )
    return d, v, out


def rejection_scope(obs, queries, paid):
    """Return the causal coverage gate and whether it has ever opened for each row."""
    requests = defaultdict(list)
    for frame, query, track, _, reply in paid:
        requests[frame].append((query, track, reply))
    positive = [set() for _ in range(queries)]
    opened = np.zeros((queries, len(obs)), bool)
    previously = np.zeros_like(opened)
    past = np.zeros(queries, bool)
    for frame, rows in gaze.by_frame(obs).items():
        for query, track, reply in requests[frame]:
            if reply > .5:
                positive[query].add(track)
            else:
                positive[query].discard(track)
        active = np.array([bool(ids) for ids in positive])
        past |= active
        opened[:, rows], previously[:, rows] = active[:, None], past[:, None]
    return opened, previously


def rejection_unit(unit):
    from scripts.a800_face_dance_scene_switch_report import label_presence

    _, v, _, _, md, obs, base, _ = archive.bank(unit['prior'])
    path, digest = next(iter(unit['inputs'].items()))
    assert sha(Path(path)) == digest
    paid = read(Path(path))['paid']
    opened, previously = rejection_scope(obs, len(base), paid)
    present, _, truth = label_presence(md, v)
    out = {}
    for name in ARMS[:4]:
        folder = Path(unit['tasks'][name]['folder'])
        assert sha(folder/'predictions_seal.json') == unit['seals'][name]
        gaze.verify_predictions(folder)
        mask = gaze.mask_from_seal(folder, md)
        assert not (mask & ~opened).any()
        lost = base & truth & ~mask
        out[name] = dict(
            prior_to_first_yes=int((lost & ~previously).sum()),
            after_gate_closed=int((lost & previously & ~opened).sum()),
            while_gate_open=int((lost & opened).sum()),
            all_lost=int(lost.sum()),
            base_empty_rows_when_closed=int((base & ~opened)[~present].sum()),
            open_candidate_query_count=int(opened.sum()),
        )
    return unit['direction'], v, out


def attribute():
    start = perf_counter()
    manifest = OUT/'before_GT.json'
    seal = read(manifest)
    assert not seal['GT_open_attempts']
    data = read(PUBLIC/(NAME+'.json'))
    official = OUT/'official_receipts.json'
    assert data['prediction_master'] == sha(manifest)
    assert data['official_receipt_sha256'] == sha(official)
    assert len(read(official)['receipts']) == 300
    units = []
    for path, digest in seal['units'].items():
        assert sha(Path(path)) == digest
        units.append(read(Path(path)))
    with ProcessPoolExecutor(10) as pool:
        unit_scope = {(d,v): z for d,v,z in pool.map(rejection_unit, units)}
    scopes = {}
    for d in DIRECTIONS:
        scopes[d] = {}
        for arm in ARMS[:4]:
            subset = [z[arm] for (direction, _), z in unit_scope.items() if direction == d]
            total = {k: sum(row[k] for row in subset) for k in subset[0]}
            assert total['all_lost'] == data['events'][d][arm]['lost_match']
            assert total['all_lost'] == sum(total[key] for key in
                                           ('prior_to_first_yes','after_gate_closed','while_gate_open'))
            scopes[d][arm] = total
    write(OUT/'gate_attribution.json', {d:{v:z for (key,v),z in unit_scope.items() if key == d}
                                      for d in DIRECTIONS})
    data['gate_attribution'] = scopes
    data['gate_attribution_sha256'] = sha(OUT/'gate_attribution.json')
    data['gate_attribution_seconds'] = perf_counter()-start
    write(PUBLIC/(NAME+'.json'), data)
    report(data)
    print('PASS sealed offline attribution', scopes, flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    start = perf_counter()
    master = OUT/'before_GT.json'
    seal = read(master)
    assert not seal['GT_open_attempts'] and seal['input_sha'] == sha(archive.OUT/'before_GT.json')
    units, tasks = [], []
    for filename, digest in seal['units'].items():
        path = Path(filename)
        assert sha(path) == digest
        unit = read(path)
        assert not unit['GT_open_attempts']
        units.append(unit)
        for arm, task in unit['tasks'].items():
            folder = Path(task['folder'])
            assert sha(folder/'predictions_seal.json') == unit['seals'][arm]
            gaze.verify_predictions(folder)
            tasks.append(task)
    assert len(units) == 50 and len(tasks) == 300
    receipts = evaluate_many(tasks, max_workers=16, use_cache=False)
    with ProcessPoolExecutor(10) as pool:
        detail = {(d,v): z for d,v,z in pool.map(diagnostics, units)}

    ref = read(PUBLIC/'face_latest_count_identity_20261203.json')
    scores, clusters, events, forecasts = {}, {}, {}, {}
    max_error = 0.
    for d in DIRECTIONS:
        cases = [u for u in units if u['direction'] == d]
        assert len(cases) == 25
        scores[d], events[d], by_video = {}, {}, defaultdict(dict)
        forecasts[d] = np.sum([u['forecast'] for u in cases], axis=0).tolist()
        for method in METHODS:
            work = [dict(u['prior']['task'], method='BASE') if method == 'BASE' else u['tasks'][method]
                    for u in cases]
            values, per_video, error = result(work)
            max_error = max(error, max_error)
            scores[d][method] = values
            for video, array in per_video.items():
                by_video[video][method] = array
            values = [detail[d, u['video']][method] for u in cases]
            events[d][method] = {k:sum(row[k] for row in values) for k in values[0]}
        assert scores[d]['BASE']['HOTA'] == ref['metrics'][d]['BASE']['HOTA']
        assert scores[d]['FUSED_COUNT_AT_BASE']['rows'] == scores[d]['FUSED']['rows']
        assert scores[d]['FUSED_RANK_AT_BASE']['rows'] == scores[d]['BASE']['rows']
        clusters[d] = {f'{a}-{b}':archive.intervals(by_video, a, b, False)
                       for a,b in ([(name, 'BASE') for name in ARMS] +
                                   [('FUSED', 'INDEPENDENT'), ('FUSED', 'PERMUTED'),
                                    ('GRAMMAR', 'PERMUTED')])}
    gates = {d: dict(positive_ci=clusters[d]['FUSED-BASE']['ci95'][0] > 0.,
                     better_than_independent=clusters[d]['FUSED-INDEPENDENT']['delta'] > 0.,
                     better_than_permuted=clusters[d]['FUSED-PERMUTED']['delta'] > 0.,
                     rank_at_base=clusters[d]['FUSED_RANK_AT_BASE-BASE']['delta'] >= 0.)
             for d in DIRECTIONS}
    pins = {}
    for task in tasks:
        folder = Path(task['folder'])
        completion = folder/'official_completion.json'
        record = read(completion)
        assert record['status'] == 'PASS'
        assert record['prediction_seal_sha256'] == sha(folder/'predictions_seal.json')
        assert record['detailed_sha256'] == sha(folder/'results/pedestrian_detailed.csv')
        pins[str(completion)] = sha(completion)
    assert max_error == 0.
    write(OUT/'official_receipts.json', dict(master=sha(master), receipts=pins))
    write(OUT/'offline_units.json', {d:{v:row for (key,v),row in detail.items() if key == d}
                                   for d in DIRECTIONS})
    data = dict(metrics=scores, paired=clusters, events=events, brier=forecasts, gates=gates,
                pass_gate=all(all(v.values()) for v in gates.values()),
                generation=seal['seconds'], evaluation=perf_counter()-start, totals=seal['totals'],
                official=receipts, official_recompute_max_error=max_error, GT_open_attempts=0,
                new_calls=0, GPU_hours=0, prediction_master=sha(master),
                official_receipt_sha256=sha(OUT/'official_receipts.json'),
                offline_units_sha256=sha(OUT/'offline_units.json'),
                output_directory=str(OUT))
    write(PUBLIC/(NAME+'.json'), data)
    report(data)
    print({d: {name:round(row['HOTA'], 6) for name,row in scores[d].items()} for d in DIRECTIONS},
          'GATES', gates, flush=True)


def format_pair(pair):
    return f'{pair["delta"]:+.3f} {ci(pair["ci95"])}'


def report(data):
    metrics = ('HOTA', 'DetA', 'AssA', 'IDF1', 'TP50', 'FP50', 'FN50', 'rows')
    lines = [
        '# Dance 服装属性联合人数诊断',
        '双方各覆盖完整 25 视频、425 表达，复用正式 BASE 和同一原始答复。'
        + ('满足本轮预注册门槛。' if data['pass_gate'] else '未满足本轮预注册门槛，保留正式 BASE。'),
        '## 官评与人数归因',
        table(['方向', '方案', *metrics, '较 BASE 的 HOTA 及 95% CI'],
              [[d, a, *[data['metrics'][d][a][k] for k in metrics],
                format_pair(data['paired'][d][a+'-BASE']) if a != 'BASE' else '—']
               for d in DIRECTIONS for a in METHODS]),
        table(['方向', '方案', '平均人数绝对误差', '有 GT 帧误差', '空表达行',
               '固定候选匹配行', '新增匹配', '丢失匹配'],
              [[d, a, z['count_l1']/z['frames'], z['positive_count_l1']/z['positive_frames'],
                z['empty_rows'], z['candidate_matches'], z['added_match'], z['lost_match']]
               for d in DIRECTIONS for a, z in data['events'][d].items()]),
        '人数误差覆盖出现候选或该视频出现官评目标的帧，空表达定义为整条表达没有官评类别 1、mark 非零的 GT。'
        '固定候选匹配采用离线逐帧 IoU 匹配，表中的 TP50 使用官方分配。',
        '## 语义负对照和教师预报',
        table(['方向', '对照', '成对 HOTA 差值与 95% CI'],
              [[d, a, format_pair(z)] for d in DIRECTIONS for a,z in data['paired'][d].items() if not a.endswith('-BASE')]),
        table(['方向', '首次答复数', '独立 Brier', '服装 Brier', '置换 Brier', '融合 Brier'],
              [[d, int(z[0]), *[v/z[0] for v in z[1:]]] for d,z in data['brier'].items()]),
        table(['方向', '增益下界 > 0', '胜独立', '胜置换', '固定原人数排序不退化'],
              [[d, *['通过' if z else '未过' for z in data['gates'][d].values()]] for d in DIRECTIONS]),
        '以 25 个物理录像做成对自举，各方向 2,000 次，seed 0。'
        '候选、框和 ID 沿用原协议，50 个运行单元通过逐行前缀一致验证。',
        '## 成本与边界',
        f'每方向 883 次已封存的调用、88,300 输入 token。新增教师调用 0，GPU 小时 0。'
        f'预测阶段耗时 {data["generation"]:.2f} 秒，独立评测与归因耗时 {data["evaluation"]:.2f} 秒。'
        '生成 GT 打开次数 0，300 套封存结果经独立官评，聚合复算误差 0。',
        '全部样本是已用于研发的 DEV。试验针对固定采集后的读出，速度与方差分析仍沿用正式组合各自的完整报告。',
        f'预测与官方收据存于 `{OUT}`。',
    ]
    if 'gate_attribution' in data:
        lines.extend([
            '## 封存后的门控归因',
            table(['方向', '方案', '首次 Yes 前丢失', '开过门后关闭时丢失', '开门时丢失',
                   '全部丢失的真匹配', '门关闭时 BASE 的空表达行'],
                  [[d, a, *(z[k] for k in ('prior_to_first_yes', 'after_gate_closed', 'while_gate_open',
                                           'all_lost', 'base_empty_rows_when_closed'))]
                   for d, row in data['gate_attribution'].items() for a,z in row.items()]),
            '这是固定候选匹配行的分解。在门已打开时丢失的部分仍可能由人数变化和同帧选人共同造成。'
            '固定 BASE 人数的单独官评两向均精确复现 BASE，支持本次退化主要发生在人数读出。'
            '在已经开门的地址才出现真匹配损失，两向甚至没有原 BASE 空表达行因关闭这道门被删除。'
            '实际服装结构对置换的 HOTA 差值分别约 +.104 和 −.050，Brier 几乎相同。'
            '这不支持用当前整句教师答复作为服装状态的独立测量。',
            '核心超参、因果前缀规则和评价门槛照预登记执行。'
            '首轮脚本完成官方评测并保存机器结果，Markdown 渲染的区间参数类型错误已在独立渲染阶段修复。'
            '后加门控拆分只读取已封存预测和 GT，不改变正式比较、预测或晋级判据。',
        ])
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('contract', 'generate', 'evaluate', 'attribute', 'report'))
    stage = parser.parse_args().stage
    if stage == 'report':
        report(read(PUBLIC/(NAME+'.json')))
    else:
        globals()[stage]()
