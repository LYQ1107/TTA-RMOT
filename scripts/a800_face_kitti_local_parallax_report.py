"""Evaluate sealed KITTI local-parallax predictions and compare matched support."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from flex_uda.a100.fast_evaluation_reuse import evaluate_many
from scripts import a800_face_kitti_local_parallax as local
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth

gaze, read, sha, write = local.gaze, local.read, local.sha, local.write


def slice_map(text):
    group, kind = local.road.query_group(text)
    labels = []
    if kind:
        labels.append({1: 'car', 2: 'pedestrian'}[kind])
    if group in ('moving', 'still'):
        labels.extend(('motion', group))
        location = local.parse(text)
        if location and location[1] == 'location':
            labels.append('motion_side')
    return labels


def quantify(z):
    d, v = (z['tasks']['BASE'][k] for k in ('pair', 'video'))
    meta = gaze.subset_metadata('KITTI-V2', v)
    bank = meta['videos'][v]
    obs = np.asarray(bank['observations'])
    types = local.road.typed_candidates(bank)[0]
    y = truth(meta, 'KITTI-V2', v)
    record, digest = next(iter(z['sensor'].items()))
    pin = Path(record)
    assert sha(pin) == digest
    data = pin.with_name('flows.npz')
    assert sha(data) == read(pin)['file']
    with np.load(data) as observed:
        score = observed['score']
        np.testing.assert_array_equal(obs, observed['obs'])
    semantic = [local.road.query_group(q['query_text']) for q in meta['episodes']]
    frame = list(gaze.by_frame(obs).values())
    view = np.isfinite(score).all(0)
    auc = defaultdict(list)
    for q, (state, kind) in enumerate(semantic):
        if state not in ('moving', 'still') or kind not in (1, 2):
            continue
        sign = 1 if state == 'moving' else -1
        for ix in frame:
            cols = ix[view[ix] & (types[ix] == kind)]
            if len(cols) < 2:
                continue
            compared = local.road.compare(y[q, cols], sign * score[:, cols])
            if compared is not None:
                auc[state].append(compared)
    base = gaze.mask_from_seal(Path(z['tasks']['BASE']['folder']), meta)
    differences = {}
    for arm in local.ARMS:
        selected = gaze.mask_from_seal(Path(z['tasks'][arm]['folder']), meta)
        added = selected & ~base
        removed = base & ~selected
        differences[arm] = [int(x.sum()) for x in (added, removed, added & y, removed & y)]
    return d, v, {k: dict(n=len(a), sum=np.sum(a, axis=0).tolist()) for k, a in auc.items()}, differences


def evaluate():
    before = local.OUT / 'before_GT.json'
    z = read(before)
    assert not z['GT_open_attempts'] and len(z['units']) == 8 and len(z['sensors']) == 4
    assert all(sha(Path(p)) == h for p, h in (z['units'] | z['sensors']).items())
    primary = read(PUBLIC / 'face_latest_count_identity_20261203.json')
    wardrobe = read(PUBLIC / 'face_dance_dual_readout_20261203.json')
    tracking = defaultdict(list)
    units = []
    for file in z['units']:
        row = read(Path(file))
        assert not row['GT_open_attempts']
        assert all(sha(Path(p)) == h for p, h in (row['ledger'] | row['sensor']).items())
        for a, task in row['tasks'].items():
            folder = Path(task['folder'])
            assert sha(folder / 'predictions_seal.json') == row['receipts'][a]
            gaze.verify_predictions(folder)
        tracking[row['tasks']['BASE']['pair']].append(row)
        units.append(row)
    jobs = [row['tasks'][a] for row in units for a in local.ARMS]
    assert len(jobs) == 40
    start = perf_counter()
    official = evaluate_many(jobs, max_workers=16, use_cache=False)
    receipts = {}
    for task in jobs:
        file = Path(task['folder']) / 'official_completion.json'
        row = read(file)
        assert row['status'] == 'PASS'
        assert row['prediction_seal_sha256'] == sha(file.parent / 'predictions_seal.json')
        assert row['detailed_sha256'] == sha(file.parent / 'results/pedestrian_detailed.csv')
        receipts[str(file)] = sha(file)
    receipt = local.OUT / 'official_receipts.json'
    write(receipt, dict(source=sha(before), receipts=receipts))
    with ProcessPoolExecutor(8) as pool:
        evidence = list(pool.map(quantify, units))
    videos = sorted({r['tasks']['BASE']['video'] for r in units})
    queries = {v: {e['expression_id']: slice_map(e['query_text'])
                   for e in gaze.subset_metadata('KITTI-V2', v)['episodes']} for v in videos}
    scores, slices, gate = {}, {}, {}
    rows, subgroup, training = [], [], []
    for d, jobs in sorted(tracking.items()):
        assert len(jobs) == 4 and sum(j['calls'] for j in jobs) == 5228
        scores[d], slices[d] = {}, {}
        for name in ('BASE', *local.ARMS):
            ts = [j['tasks'][name] for j in jobs]
            m, v, error = result(ts)
            assert error == 0 and len(v) == 4
            scores[d][name] = m
            rows.append([d, name, *[m[k] for k in ('HOTA', 'AssA', 'DetA', 'IDF1', 'TP50', 'FP50')]])
            sliced = local.foreground.slices(ts, queries)
            slices[d][name] = sliced
            subgroup.append([d, name, *[sliced[k]['HOTA'] for k in
                                       ('moving', 'still', 'motion_side', 'car', 'pedestrian')]])
        values = scores[d]
        assert values['BASE']['HOTA'] == primary['metrics'][d]['BASE']['HOTA']
        m = values['ONLINE_BLEND']
        s = slices[d]
        gate[d] = dict(hota=m['HOTA'] > values['BASE']['HOTA'],
                       association=m['AssA'] >= values['BASE']['AssA'],
                       motion=s['ONLINE_BLEND']['motion']['HOTA'] >
                       max(s[k]['motion']['HOTA'] for k in ('BASE', 'GLOBAL', 'FIXED_BLEND')))
        for row in sorted(jobs, key=lambda x: x['tasks']['BASE']['video']):
            stats = row['stats']
            n = sum(stats.get(k, 0) for k in ('held_out_1', 'held_out_2'))
            training.append([d, row['tasks']['BASE']['video'], row['supported_queries'],
                             stats.get('eligible_lists', 0), n,
                             stats.get('fixed_brier', 0) / n if n else '—',
                             stats.get('online_brier', 0) / n if n else '—'])
    physical = [read(Path(p)) for p in sorted(z['sensors'])]
    auc_rows = []
    for state in ('moving', 'still'):
        vals = [a[state] for d, v, a, e in evidence if d == 'C2' and state in a]
        n = sum(x['n'] for x in vals)
        totals = np.sum([x['sum'] for x in vals], axis=0) if n else []
        auc_rows.append([state, n, *(totals / n).tolist()] if n else [state, 0, '—', '—', '—'])
    deltas, composition = [], {}
    for d in sorted(primary['metrics']):
        old = primary['metrics'][d]['BASE']['HOTA']
        reference = primary['single_box_reference'][d]
        alternate = wardrobe['scores'][d]['RSI_ANY']['HOTA'] if d in ('C1', 'C6') else old
        local_value = scores[d]['ONLINE_BLEND']['HOTA'] if d in scores else alternate
        deltas.append([d, reference['single'], old, old - reference['single'],
                       local_value, local_value - reference['single'], reference['calls'], reference['tokens']])
        composition[d] = dict(single=reference['single'], formal=old, conditional=local_value)
    totals = [mean(row[k] for row in deltas) for k in range(1, 6)]
    deltas.append(['六向等权', *totals, sum(r[-2] for r in deltas), sum(r[-1] for r in deltas)])
    write(PUBLIC / (local.NAME + '.json'), dict(source=sha(before), receipts=sha(receipt), official=official,
          scores=scores, slices=slices, gates=gate, sensors=physical, evidence=evidence,
          composition=composition, six_direction=totals, generation_seconds=z['seconds'],
          official_and_analysis_seconds=perf_counter() - start, GT_open_attempts=0,
          original_calls=10456, new_calls=0, new_GPU=0, recompute_error=0.))
    (PUBLIC / (local.NAME + '.md')).write_text('\n\n'.join((
        '# KITTI 局部视差补偿的同人数与因果验证',
        f'两向晋级判据为 {gate}。C2/C5 各四个完整 DEV 视频、862 条表达。'
        '每向复用 5,228 次既有双视野问答，全部变体逐帧逐句人数相同。'
        '原已付费同一 ID 在答复后得到保护，包括该 ID 返回的帧。'
        '全量四个传感器和八个读出均通过半视频前缀复核，生成 GT 打开 0 次。',
        table(['方向', '读出', 'HOTA', 'AssA', 'DetA', 'IDF1', 'TP50', 'FP50'], rows),
        table(['方向', '读出', '运动', '静止', '方位动静合取', '车辆', '行人'], subgroup),
        table(['谓词', '含正确与错误候选的同支持列表', '全局脚点 AUROC', '局部脚点 AUROC', '局部双证据 AUROC'],
              auc_rows),
        table(['方向', '视频', '合格句', '可重排名单', '前缀校准 ID', '固定 Brier', '前缀 Brier'], training),
        table(['视频', '观测', '两段共同支持', '原图测量秒', '连同前缀复核秒'], [
            [r['video'], r['rows'], r['valid'], r['seconds'], r['checked_seconds']] for r in physical]),
        table(['方向', '历史满额单框', '正式 F25', '正式增益', '条件替换', '条件增益', '原视觉调用', '原视觉 token'], deltas),
        '条件列将 C1/C6 替换为已封存 Dance 双读出，C2/C5 替换为本次 ONLINE_BLEND，'
        'C3/C4 保留正式 F25。KITTI 的 CPU 额外测量秒数单列。其它方向的时间沿用对应已测版本。'
        '新增教师与 GPU 调用为 0，40 份新预测独立官评，精确复算误差 0。',
        '[原图端到端计时总表](face_pcd_refresh_speed_gate_20261202.md) · '
        '[Dance 最新原图计时](face_dance_latest_cold_20261203.md) · '
        '[预登记](face_kitti_local_parallax_20261203_PROTOCOL.md)',
    )) + '\n')
    print('RESULT', gate, {d: round(x['ONLINE_BLEND']['HOTA'] - x['BASE']['HOTA'], 6)
                           for d, x in scores.items()}, flush=True)


if __name__ == '__main__':
    evaluate()
