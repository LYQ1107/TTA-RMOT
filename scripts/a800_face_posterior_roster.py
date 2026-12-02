"""Decode a causal roster from the already paid FACE teacher probabilities."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_entry_budget as archive
from scripts.a800_face_measurement_tables import table

NAME = 'face_posterior_roster_20261203'
OUT = archive.OUT.with_name(NAME+'_verified')
PUBLIC = archive.full.run.PUBLIC
gaze, read, sha, write = archive.gaze, archive.read, archive.sha, archive.write
ARMS = ('HOLD', 'POOLED', 'POOLED_AT_BASE', 'BASE_AT_POOLED')
FORECASTS = ('BASE_PRIOR', 'HOLD', 'POOLED')


def take(probability, old, count, tracks):
    order = np.lexsort((np.broadcast_to(tracks, old.shape), ~old, -probability), axis=1)
    chosen = np.zeros_like(old)
    np.put_along_axis(chosen, order, np.arange(old.shape[1]) < count[:, None], axis=1)
    return chosen


def estimated_count(old, probability, prior):
    change = (probability - prior).sum(axis=1)
    rounded = np.sign(change) * np.floor(np.abs(change) + .5)
    return np.clip(old.sum(axis=1) + rounded, 0, old.shape[1]).astype(int)


def replay(obs, base, margin, paid, fps, inspect=None):
    by_frame = gaze.by_frame(obs)
    requests = defaultdict(list)
    for frame, q, track, _, probability in paid:
        requests[frame].append((q, track, probability))
    assert set(requests) <= by_frame.keys()
    tracks, columns = np.unique(obs[:, 1], return_inverse=True)
    n_queries = len(base)
    last_visible = np.full(len(tracks), -2, dtype=np.int32)
    last_answer = np.full((n_queries, len(tracks)), -1, dtype=np.int32)
    answer_prob = np.zeros_like(last_answer, dtype=float)
    video_mass, video_sum = np.zeros(4), np.zeros(4)
    query_mass, query_sum = np.zeros((n_queries, 4)), np.zeros((n_queries, 4))
    forecast = np.zeros((2, 4))
    changed = {name: np.zeros(4, dtype=np.int64) for name in ARMS}
    masks = {name: np.empty_like(base) for name in ARMS}

    for t, rows in by_frame.items():
        old, raw = base[:, rows], margin[:, rows]
        ids = obs[rows, 1]
        cols = columns[rows]
        last_answer[:, cols[last_visible[cols] != t-1]] = -1
        history = last_answer[:, cols]
        has_history = history >= 0
        weight = np.where(has_history, np.exp2(-(t - history) / fps), 0.)
        prior = expit(np.where(old, np.log(3.), -np.log(3.)) + np.log(2.) * np.clip(raw, -1., 1.))
        bucket = 2 * old + (raw > 0)
        video_bias = video_sum / (32. + video_mass)
        bias = (query_sum + 8. * video_bias) / (8. + query_mass)
        pooled_prior = np.clip(prior + np.clip(np.take_along_axis(bias, bucket, axis=1), -.20, .20), .01, .99)
        held = (1. - weight) * prior + weight * answer_prob[:, cols]
        pooled = (1. - weight) * pooled_prior + weight * answer_prob[:, cols]
        if inspect is not None:
            inspect(t, ids, prior, held, pooled)

        if t in requests:
            locations = {int(track): col for col, track in enumerate(ids)}
            qs, js, answers = zip(*((q, locations[track], p) for q, track, p in requests[t]))
            qs, js, answers = np.array(qs), np.array(js), np.array(answers, dtype=float)
            assert np.isfinite(answers).all() and np.logical_and(answers >= 0., answers <= 1.).all()
            probs = np.column_stack([p[qs, js] for p in (prior, held, pooled)])
            losses = np.column_stack((np.ones(len(qs)), (probs - answers[:, None])**2))
            forecast[0] += losses.sum(axis=0)
            forecast[1] += losses[~has_history[qs, js]].sum(axis=0)
            p = np.clip(answers, .05, .95)
            held[qs, js] = pooled[qs, js] = p
            last_answer[qs, cols[js]], answer_prob[qs, cols[js]] = t, p
            bins = bucket[qs, js]
            residuals = answers - prior[qs, js]
            np.add.at(video_mass, bins, 1.)
            np.add.at(video_sum, bins, residuals)
            np.add.at(query_mass, (qs, bins), 1.)
            np.add.at(query_sum, (qs, bins), residuals)

        old_count = old.sum(axis=1)
        pooled_count = estimated_count(old, pooled, prior)
        roster_order = raw + (np.ptp(raw, axis=1, keepdims=True) + 1.) * old
        selected = {
            'HOLD':take(held, old, estimated_count(old, held, prior), ids),
            'POOLED':take(pooled, old, pooled_count, ids),
            'POOLED_AT_BASE':take(pooled, old, old_count, ids),
            'BASE_AT_POOLED':take(roster_order, old, pooled_count, ids),
        }
        for name, mask in selected.items():
            added, removed = mask & ~old, old & ~mask
            changed[name] += [int(x.sum()) for x in (added, removed, added.any(1) | removed.any(1),
                                                    mask.sum(1) != old_count)]
            masks[name][:, rows] = mask
        last_visible[cols] = t
    return masks, changed, forecast


def contract():
    obs = np.array([[0, 3], [0, 1], [1, 3], [1, 1], [3, 3], [3, 1]])
    base = np.array([[True, False]*3])
    margin = np.zeros_like(base, dtype=float)
    masks, _, _ = replay(obs, base, margin, [], 10)
    for mask in masks.values():
        np.testing.assert_array_equal(mask, base)
    calls = [(0, 0, 3, 'CROP', .05), (0, 0, 1, 'CROP', .95), (1, 0, 3, 'CROP', .10)]
    masks, changed, forecasts = replay(obs, base, margin, calls, 10)
    np.testing.assert_array_equal(masks['HOLD'], [[False, True, False, True, True, False]])
    np.testing.assert_array_equal(masks['POOLED_AT_BASE'].sum(), base.sum())
    assert (changed['POOLED_AT_BASE'][3] == 0
            and changed['POOLED'][3] == changed['BASE_AT_POOLED'][3])
    assert forecasts[0, 0] == 3 and forecasts[1, 0] == 2
    np.testing.assert_allclose(forecasts[1, 1:], [.98] * 3)
    top = take(np.array([[3., 5., .2]]), np.ones((1, 3), bool), np.array([1]), np.array([1, 2, 3]))
    np.testing.assert_array_equal(top, [[False, True, False]])
    truncated, _, _ = replay(obs[:4], base[:, :4], margin[:, :4], calls, 10)
    for name, mask in truncated.items():
        np.testing.assert_array_equal(masks[name][:, :4], mask)
    print('PASS zero evidence, causal prefix, missing-ID reset, fixed counts, pre-answer scoring', flush=True)


def run_unit(entry):
    name, digest = entry
    path = Path(name)
    assert sha(path) == digest
    desc = read(path)
    unit, paid = desc['unit'], desc['paid']
    assert not desc['GT_open_attempts'] and len(paid) == unit['calls']
    d, v, model, target, md, obs, base, margin = archive.bank(unit)
    assert np.isfinite(margin).all()
    fps = archive.FPS[target]
    masks, changes, forecast = replay(obs, base, margin, paid, fps)
    cut = sorted(set(obs[:, 0]))[len(set(obs[:, 0])) // 2]
    prefix = obs[:, 0] <= cut
    subset = [r for r in paid if r[0] <= cut]
    shorter, _, _ = replay(obs[prefix], base[:, prefix], margin[:, prefix], subset, fps)
    folder = OUT/d/v
    paths, pins = {}, {}
    for arm, mask in masks.items():
        np.testing.assert_array_equal(mask[:, prefix], shorter[arm])
        gaze.seal_mask(folder/arm, md, mask.ravel(), target=target, model=model, method=arm,
                       GT_open_attempts=0, extra=dict(input_plan_sha256=digest, strict_incremental_prefix=True))
        paths[arm] = dict(pair=d, video=v, method=arm, folder=str(folder/arm))
        pins[arm] = sha(folder/arm/'predictions_seal.json')
    assert not changes['POOLED_AT_BASE'][3]
    np.testing.assert_array_equal(masks['POOLED'].sum(), masks['BASE_AT_POOLED'].sum())
    path = folder/'unit.json'
    write(path, dict(direction=d, video=v, prior=unit, inputs=digest, tasks=paths,
                     seals=pins, cut=int(cut), changes={k: val.tolist() for k, val in changes.items()},
                     forecast=forecast.tolist(), GT_open_attempts=0))
    return str(path), sha(path)


def generate():
    guard = gaze.generation_guard()
    start = perf_counter()
    contract()
    source = archive.OUT/'before_GT.json'
    checked = read(source)
    assert len(checked['plans']) == 148 and not checked['GT_open_attempts']
    assert all(sha(Path(ref)) == pin for ref, pin in checked['source'].items())
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(run_unit, checked['plans'].items()))
    assert not guard and len(units) == 148
    totals = {k: sum(read(Path(p))['prior'][k] for p in units) for k in ('episodes','calls','tokens')}
    assert totals == dict(episodes=3506, calls=14038, tokens=2422554)
    receipt = dict(units=units, inputs=sha(source), totals=totals, GT_open_attempts=len(guard),
                   new_calls=0, GPU_hours=0, seconds=perf_counter()-start)
    write(OUT/'before_GT.json', receipt)
    print('SEALED', len(units)*len(ARMS), 'new sets with exact half-prefix checks', flush=True)


def unit_evidence(unit):
    from scripts.a800_face_proxy_risk import truth

    d, v = unit['direction'], unit['video']
    _, _, _, target, md, _, base, _ = archive.bank(unit['prior'])
    labels = truth(md, target, v)
    evidence = {}
    for name, task in unit['tasks'].items():
        found = gaze.mask_from_seal(Path(task['folder']), md)
        added, removed = found & ~base, base & ~found
        evidence[name] = [int(x.sum()) for x in
                          (added & labels, added & ~labels, removed & labels, removed & ~labels)]
    return d, v, evidence


def verify_predictions(units):
    tasks = []
    for unit in units:
        assert not unit['GT_open_attempts']
        for arm, task in unit['tasks'].items():
            folder = Path(task['folder'])
            assert sha(folder/'predictions_seal.json') == unit['seals'][arm]
            gaze.verify_predictions(folder)
            tasks.append(task)
    assert len(tasks) == 148 * len(ARMS)
    return tasks


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    source = OUT/'before_GT.json'
    seal = read(source)
    assert not seal['GT_open_attempts'] and seal['inputs'] == sha(archive.OUT/'before_GT.json')
    units = []
    for path, digest in seal['units'].items():
        assert sha(Path(path)) == digest
        units.append(read(Path(path)))
    tasks = verify_predictions(units)
    receipts = evaluate_many(tasks, max_workers=20, use_cache=False)
    with ProcessPoolExecutor(12) as pool:
        paired_rows = {(d,v): rows for d,v,rows in pool.map(unit_evidence, units)}
    reference = read(PUBLIC/'face_latest_count_identity_20261203.json')
    metrics, paired, edits, changes, calibration = {}, {}, {}, {}, {}
    for d, (_, target) in gaze.PAIRS.items():
        cases = [unit for unit in units if unit['direction'] == d]
        base_tasks = [dict(unit['prior']['task'], method='BASE') for unit in cases]
        score = {}
        by_video = defaultdict(dict)
        for name in ('BASE', *ARMS):
            values = base_tasks if name == 'BASE' else [unit['tasks'][name] for unit in cases]
            score[name], by_unit, error = result(values)
            assert error == 0
            for video, array in by_unit.items():
                key = archive.recording(video) if target == 'SportsMOT' else video
                by_video[key][name] = by_video[key].get(name, 0.) + array
        assert score['BASE']['HOTA'] == reference['metrics'][d]['BASE']['HOTA']
        metrics[d] = score
        comparisons = [(arm, 'BASE') for arm in ARMS] + [('POOLED', 'HOLD'),
                        ('POOLED', 'POOLED_AT_BASE'), ('POOLED', 'BASE_AT_POOLED')]
        paired[d] = {f'{a}-{b}':archive.intervals(by_video, a, b, target=='KITTI-V2')
                     for a,b in comparisons}
        edits[d] = {arm:np.sum([paired_rows[d,u['video']][arm] for u in cases], axis=0).tolist() for arm in ARMS}
        changes[d] = {arm:np.sum([u['changes'][arm] for u in cases], axis=0).tolist() for arm in ARMS}
        calibration[d] = np.sum([u['forecast'] for u in cases], axis=0).tolist()
    aggregate = {a:{k:mean(row[a][k] for row in metrics.values()) for k in ('HOTA','AssA')}
                 for a in ('BASE', *ARMS)}
    total_forecast = np.sum(list(calibration.values()), axis=0)
    improvement = aggregate['POOLED']['HOTA'] - aggregate['BASE']['HOTA']
    assoc_diff = aggregate['POOLED']['AssA'] - aggregate['BASE']['AssA']
    positive = sum(row['POOLED']['HOTA'] > row['BASE']['HOTA'] for row in metrics.values())
    shortlist_brier = total_forecast[1,1:] / total_forecast[1,0]
    gates = dict(macro=improvement >= .40, positive=positive >= 4, association=assoc_diff >= -.20,
                 unseen_brier=bool(shortlist_brier[2] < min(shortlist_brier[:2])))
    pins = {}
    for task in tasks:
        folder = Path(task['folder'])
        completion = folder/'official_completion.json'
        seen = read(completion)
        assert seen['status'] == 'PASS'
        assert seen['prediction_seal_sha256'] == sha(folder/'predictions_seal.json')
        assert seen['detailed_sha256'] == sha(folder/'results/pedestrian_detailed.csv')
        pins[str(completion)] = sha(completion)
    write(OUT/'official_receipts.json', dict(seal=sha(source), receipts=pins))
    data = dict(seal=sha(source), official_sha=sha(OUT/'official_receipts.json'), inputs=seal['inputs'],
                totals=seal['totals'], generation_seconds=seal['seconds'], GT_open_attempts=0,
                new_calls=0, GPU_hours=0, metrics=metrics, aggregate=aggregate, paired=paired,
                edits=edits, changes=changes, calibration=calibration, brier_totals=total_forecast.tolist(),
                official=receipts, official_recompute_max_error=0., reference=reference['single_box_reference'],
                gates=gates, pass_gate=all(gates.values()))
    write(PUBLIC/(NAME+'.json'), data)
    report(data)
    print('MACRO', aggregate, 'GATES', gates, flush=True)


def report(data):
    score, macro = data['metrics'], data['aggregate']
    diff = macro['POOLED']['HOTA'] - macro['BASE']['HOTA']
    positives = sum(row['POOLED']['HOTA'] > row['BASE']['HOTA'] for row in score.values())
    phase = '通过本轮门槛，待实际实时复测' if data['pass_gate'] else '未通过本轮门槛，保留原正式名单'
    metrics = ('HOTA','DetA','AssA','IDF1','DetRe','TP50','FP50','FN50','rows')
    calibration_rows = dict(data['calibration'], overall=data['brier_totals'])
    single = sum(r['single'] for r in data['reference'].values()) / len(score)
    lines = [
        '# 已付费视觉反馈的联合人数与成员更新',
        f'全 148 方向–视频、3,506 条表达。POOLED 相对既有名单 {diff:+.6f} HOTA，'
        f'严格正向 {positives}/6。{phase}。正式基线为 {macro["BASE"]["HOTA"]:.6f}；'
        '各方向以同一固定候选和同一教师账本比较。',
        table(['方案','六向宏 HOTA','较 BASE','较满额单框','宏 AssA'],
              [[a, v['HOTA'], v['HOTA']-macro['BASE']['HOTA'], v['HOTA']-single, v['AssA']]
               for a,v in macro.items()]),
        table(['方向','方案',*metrics],
              [[d,a,*[v[k] for k in metrics]] for d,direction in score.items() for a,v in direction.items()]),
        '## 人数和排序的独立诊断',
        table(['方向','方案','新增行','删除行','名单改变的帧–句','人数改变的帧–句',
               '新增匹配','新增未匹配','删除匹配','删除未匹配'],
              [[d,a,*data['changes'][d][a],*data['edits'][d][a]] for d in score for a in ARMS]),
        '候选行的匹配依据官评封存后读取的固定候选匹配，正式 TP50 使用官方分配。',
        table(['方向','对比','HOTA差','95% 区间'],
              [[d,a,v['delta'],v['ci95']] for d,row in data['paired'].items() for a,v in row.items()]),
        'Dance/Sports 以原视频为单位成对自举 2,000 次，种子 0；KITTI 仅报点估计。',
        '## 看下一次付费答复之前的预测',
        table(['方向','轨迹历史条件','样本','原先验 Brier','HOLD Brier','POOLED Brier'],
              [[d,kind,int(n),*[f'{x/n:.6f}' if n else 'NA' for x in s]]
               for d,row in calibration_rows.items() for kind,(n,*s) in zip(('全已问','无连续已问'),row)]),
        'Brier 以已封存教师软概率为靶值。主动抽样仍会造成可见性偏差，且教师概率自身会出错。'
        '已问位置上的前向校正不能替代实际名单质量。',
        table(['预先固定门槛','是否通过'], [[k,v] for k,v in data['gates'].items()]),
        '## 成本、封存与因果范围',
        f'原账本 14,038 次、2,422,554 个视觉 token。新教师前向与 GPU 小时均为 0。'
        f'生成封存 {data["generation_seconds"]:.2f} 秒，官评墙钟 {data["official"].get("total_wall_seconds", 0):.2f} 秒。'
        '这两个 CPU 阶段不代表 A800 冷启动端到端时间。生成 GT 打开尝试数为 0，官评精确复算最大误差为 0.0。'
        '148 单元均逐臂通过真实中途前缀检查。继承原封存名单与源分数的时间口径，当前修改只消费已到达的答复。全部为 DEV。',
        '早期实现用裁剪后的先验排序作为 BASE_AT_POOLED，对照比较时可能丢失原 margin 的严格顺序。'
        '已补齐未截断的原排序并重新生成、封存与官评。表内只用修正后的输出。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器指标与封存摘要]({NAME}.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['contract', 'generate', 'evaluate'])
    globals()[parser.parse_args().phase]()
