"""Measure cardinality from two stratified causal teacher fixations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_kitti_change_refixation as replay
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_stratified_count_20261203'
OUT = replay.OUT.with_name(NAME)
REPORT = common.PUBLIC / NAME
PROTOCOL = common.PUBLIC / (NAME + '_PROTOCOL.md')
DIRECTIONS = ('C2', 'C5')
TARGET = 'KITTI-V2'
ARMS = ('SOURCE', 'FOCUS', 'STRAT_DIRECT', 'STRAT_HT', 'RECURSIVE')
archive = common.archive
read, write, sha, gaze = replay.read, replay.write, replay.sha, replay.gaze


def round_count(value, n):
    return int(np.clip(np.floor(value + .5), 0, n))


def proposal(key, tracks, margins):
    """Use a fixed split and sample one identity uniformly within each area."""
    order = np.lexsort((tracks, -margins))
    ids = np.asarray(tracks)[order]
    p = expit(np.asarray(margins, dtype=np.float64)[order])
    split = min(len(ids) - 1, max(1, round_count(p.sum(), len(ids))))
    strata = (ids[:split], ids[split:])
    samples = []
    for k, group in enumerate(strata):
        seed = int.from_bytes(sha256(f'{key}/{k}'.encode()).digest()[:4], 'big')
        samples.append(int(np.random.RandomState(seed).choice(group)))
    return ids.tolist(), p.tolist(), samples, [len(group) for group in strata]


def select(video, obs, margins, queries, paid):
    panels = []
    questions = set()
    ledger = defaultdict(list)
    by_frame = gaze.by_frame(obs)
    for frame, q, track, view, p in paid:
        ledger[frame, q].append((track, view))
    for (f, q), refs in sorted(ledger.items()):
        if q in questions or len(refs) != 2:
            continue
        tracks = [int(t) for t, _ in refs]
        cols = by_frame[f]
        ids = obs[cols, 1]
        if len(ids) < 4 or len(set(tracks)) != 2:
            continue
        query = queries[q]
        key = f'{video}/{f}/{query["query_id"]}'
        if sha256(key.encode()).digest()[0] >= 64:
            continue
        assert set(tracks).issubset(ids)
        assert refs[0][1] == refs[1][1] == query['view'], (refs, query)
        order, p, pick, sizes = proposal(key, ids, margins[q, cols])
        panels.append(dict(frame=f, query=query, side='count', tracks=sorted(set(tracks + pick)),
                           focus=tracks, sampled=pick, sizes=sizes, ranks=order, source=p,
                           propensity=[1 / n for n in sizes]))
        questions.add(q)
        if len(panels) == 48:
            break
    return panels


def estimate(row, teacher, history):
    source = dict(zip(row['ranks'], row['source'], strict=True))
    totals = Counter()
    mu = sum(source.values())
    for arm in ARMS:
        totals[arm] = mu
    for t in row['focus']:
        totals['FOCUS'] += teacher[t] - source[t]
    held = set(row['sampled'])
    amendments = []
    for k, (t, n) in enumerate(zip(row['sampled'], row['sizes'], strict=True)):
        resid = teacher[t] - source[t]
        pool = [v for other, v in history[k].items() if other not in held]
        past = sum(pool) / len(pool) if pool else 0.
        totals['STRAT_DIRECT'] += resid
        totals['STRAT_HT'] += n * resid
        totals['RECURSIVE'] += n * ((resid + 4 * past) / 5)
        amendments.append((k, t, resid))
    counts = {k: round_count(v, len(source)) for k, v in totals.items()}
    return counts, dict(totals), amendments


def contract():
    ids = np.array([9, 4, 7, 8])
    order, p, pick, sizes = proposal('unit', ids, np.zeros(4))
    assert order == [4, 7, 8, 9] and sizes == [2, 2]
    assert pick[0] in order[:2] and pick[1] in order[2:]
    assert proposal('unit', ids[::-1], np.zeros(4)) == (order, p, pick, sizes)
    row = dict(ranks=order, source=p, focus=pick, sampled=pick, sizes=sizes)
    answers = {k: 1. for k in pick}
    prior = [{pick[0]: -.5, 33: .5}, {pick[1]: -.5}]
    counts, raw, updates = estimate(row, answers, prior)
    assert counts == dict(SOURCE=2, FOCUS=3, STRAT_DIRECT=3, STRAT_HT=4, RECURSIVE=3)
    assert abs(raw['RECURSIVE'] - 3.2) < 1e-12 and len(updates) == 2
    print('PASS stable ties and sampling, held identities, exact soft count and rounding', flush=True)


def plan():
    guard = gaze.generation_guard()
    contract()
    parent = common.oracle_archive.OUT / 'before_GT.json'
    source = read(parent)
    assert not source['GT_open_attempts']
    all_cases = {}
    for name, h in sorted(source['plans'].items()):
        fp = Path(name)
        if fp.parent.name not in DIRECTIONS:
            continue
        assert sha(fp) == h
        u = read(fp)
        assert not u['GT_open_attempts']
        d, v, _, target, md, obs, _, margins = archive.bank(u['unit'])
        assert target == TARGET
        case = archive.full.independent.primary.case_table()[d, v]
        qpath = Path(case['temporal_queries'])
        assert sha(qpath) == case['temporal_queries_sha256']
        queries = read(qpath)['queries']
        assert [q['query_id'] for q in queries] == [r['expression_id'] for r in md['episodes']]
        rows = select(v, obs, margins, queries, u['paid'])
        cut = int(u['cut'])
        partial = obs[:, 0] <= cut
        early = select(v, obs[partial], margins[:, partial], queries, [r for r in u['paid'] if r[0] <= cut])
        assert early == [row for row in rows if row['frame'] <= cut]
        all_cases[f'{d}/{v}'] = dict(lists=rows, refs={str(fp): h, str(qpath): sha(qpath)}, parent=u['unit'])
    assert len(all_cases) == 8 and all(x['lists'] for x in all_cases.values()) and not guard
    main = OUT / 'plan.json'
    write(main, dict(cases=all_cases, prereg=sha(PROTOCOL), parent=sha(parent), GT_open_attempts=0))
    for d in DIRECTIONS:
        write(OUT / d / 'plan.json', dict(cases={k.split('/')[1]: v for k, v in all_cases.items()
                                                 if k.startswith(d + '/')},
                                         plan=sha(main), GT_open_attempts=0))
    print({k: len(v['lists']) for k, v in all_cases.items()}, flush=True)


def worker(direction, video):
    replay.PROBE.worker(video, output=OUT / direction, arms=('REQUERY',),
                        variant=lambda _, row, images, p: (images, p), native_routes=True)


def launch():
    assert read(OUT / 'plan.json')['prereg'] == sha(PROTOCOL)
    with patch.multiple(replay, OUT=OUT, MODULE='scripts.' + Path(__file__).stem):
        replay.launch()


def estimate_unit(rows, teacher_rows, cap=None):
    history = [{}, {}]
    pending = []
    last_frame = None
    estimates = []
    table_by_addr = {(r['frame_id'], r['query_id'], r['track_id']): r for r in teacher_rows}
    for row in rows:
        f, q = row['frame'], row['query']['query_id']
        if cap is not None and f > cap:
            break
        if f != last_frame:
            for k, track, resid in pending:
                history[k].setdefault(track, resid)
            last_frame, pending = f, []
        evidence = {t: table_by_addr[f, q, t] for t in row['tracks']}
        assert all(max(r['causal_frames']) <= f for r in evidence.values())
        obs = {t: r['arms']['REQUERY'] for t, r in evidence.items()}
        tokens = [sum(obs[t]['tokens'] for t in row[key]) for key in ('focus', 'sampled')]
        equal = tokens[0] == tokens[1]
        counts, raw, updates = estimate(row, {t: r['prob'] for t, r in obs.items()}, history)
        if equal:
            pending.extend(updates)
        estimates.append(dict(frame=f, query=q, counts=counts, raw=raw, tokens=tokens,
                              rank=row['ranks'], matched_budget=equal,
                              support=[len(s) for s in history], teacher={t: r['prob'] for t, r in obs.items()}))
    return estimates


def seal():
    guard = gaze.generation_guard()
    p = OUT / 'plan.json'
    main = read(p)
    replies = OUT / 'before_GT.json'
    collection = read(replies)
    assert collection['plan'] == sha(p) and not collection['GT_open_attempts']
    record = {}
    for name, h in sorted(collection['pins'].items()):
        file = Path(name)
        assert sha(file) == h
        unit = '/'.join(file.parts[-3:-1])
        a = read(file)
        answers = file.with_name('scores.json')
        assert a['scores_sha'] == sha(answers) and not a['GT_open_attempts']
        assert not a['teacher']['cache_hits'] and a['teacher']['backend_unmodified']
        entries = read(answers)
        rows = main['cases'][unit]['lists']
        count = estimate_unit(rows, entries)
        assert len(count) == len(rows) and count
        checkpoint = count[len(count)//2]['frame']
        assert estimate_unit(rows, entries, checkpoint) == [r for r in count if r['frame'] <= checkpoint]
        record[unit] = dict(results=count, receipt=h, gpu=a['physical_gpu'], teacher=a['teacher'],
                            costs=a['costs']['REQUERY'], wall=a['wall_seconds'])
    assert len(record) == 8 and not guard
    write(OUT / 'counts_before_GT.json', dict(units=record, prereg=sha(PROTOCOL),
                                              plan=sha(p), responses=sha(replies), GT_open_attempts=0))
    print('SEALED', sum(len(x['results']) for x in record.values()), flush=True)


def stats(rows):
    c = Counter()
    sums = defaultdict(float)
    for labels, parent, estimate_row in rows:
        g = int(labels.sum())
        amounts = dict(estimate_row['counts'], FORMAL=int(parent.sum()))
        for arm, n in amounts.items():
            true = int((parent & labels).sum()) if arm == 'FORMAL' else int(labels[:n].sum())
            c[arm] += 1
            sums[arm, 'mae'] += abs(n - g)
            sums[arm, 'bias'] += n - g
            sums[arm, 'exact'] += n == g
            sums[arm, 'f1'] += (2 * true / (n + g)) if n + g else 1.
    return {k: dict(n=v, **{m: sums[k, m]/v for m in ('mae', 'bias', 'exact', 'f1')})
            for k, v in c.items()}


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    pin = OUT / 'counts_before_GT.json'
    z = read(pin)
    p = OUT / 'plan.json'
    main = read(p)
    assert z['plan'] == sha(p) and z['prereg'] == sha(PROTOCOL) and not z['GT_open_attempts']
    assert z['responses'] == sha(OUT / 'before_GT.json')
    by_scope = defaultdict(list)
    costs, excluded = [], []
    token_totals = Counter()
    calibration = defaultdict(list)
    for key, u in sorted(z['units'].items()):
        d, v = key.split('/')
        r = archive.bank(main['cases'][key]['parent'])
        _, _, _, _, md, obs, formal, _ = r
        y = truth(md, TARGET, v)
        index = {tuple(s): i for i, s in enumerate(obs)}
        queries = {e['expression_id']: i for i, e in enumerate(md['episodes'])}
        for a, row in zip(u['results'], main['cases'][key]['lists'], strict=True):
            assert (a['frame'], a['query']) == (row['frame'], row['query']['query_id'])
            if not a['matched_budget']:
                excluded.append(dict(unit=key, frame=a['frame'], query=a['query'], tokens=a['tokens']))
                continue
            ids = [index[a['frame'], t] for t in a['rank']]
            q = queries[a['query']]
            values = y[q, ids], formal[q, ids], a
            scope = 'present' if values[0].any() else 'empty'
            for part in ('all', v, scope):
                by_scope[d, part].append(values)
            labels = dict(zip(a['rank'], values[0], strict=True))
            for k, t in enumerate(row['sampled']):
                calibration[d, k].append((float(labels[t]), a['teacher'][str(t)]))
            token_totals[d, 'FOCUS'] += a['tokens'][0]
            token_totals[d, 'STRATIFIED'] += a['tokens'][1]
        costs.append([d, v, u['gpu'], len(u['results']), u['costs']['samples'], u['costs']['tokens'],
                      u['costs']['forward'], u['wall'], u['teacher']['peak_allocated_bytes']/1024**3])
    groups = {d: {scope: stats(items) for (key, scope), items in by_scope.items() if key == d} for d in DIRECTIONS}
    deltas, gates = {}, {}
    for d in DIRECTIONS:
        arms = groups[d]['all']
        deltas[d] = [arms['RECURSIVE'][m] - arms['FOCUS'][m] for m in ('mae', 'f1')]
        gates[d] = deltas[d][0] <= -.10 and deltas[d][1] >= 0
    diagnostics = [
        [d, '源模型高分组' if k == 0 else '源模型低分组', len(pairs),
         sum(y for y, _ in pairs) / len(pairs), sum(p for _, p in pairs) / len(pairs),
         sum(p - y for y, p in pairs) / len(pairs)]
        for (d, k), pairs in sorted(calibration.items())
    ]
    wall = read(OUT / 'before_GT.json')['seconds']
    report = [
        '# KITTI 同费分层抽查的人数验证',
        f'晋级 {all(gates.values())}，C2/C5 的 RECURSIVE 人数 MAE 相对 FOCUS '
        f'{deltas["C2"][0]:+.4f}/{deltas["C5"][0]:+.4f}。'
        f'预算不匹配的名单 {len(excluded)} 个。四个物理视频为 DEV，报告点估计。',
        table(['方向', '切面', '估计', '名单', 'MAE', '平均偏差', '人数全对', '前缀 F1'],
              [[d, scope, name, *[m[k] for k in ('n', 'mae', 'bias', 'exact', 'f1')]]
               for d, slices in groups.items() for scope, results in slices.items() for name, m in results.items()]),
        table(['方向', '分层', '抽中数', '实际匹配比例', '教师平均肯定概率', '概率偏差'],
              diagnostics),
        table(['方向', '视频', 'A800', '名单', '实际前向', '视觉 token', '前向秒', '分片秒', '峰值 GiB'], costs),
        table(['方向', '部署臂', '相同名单的逻辑视觉 token'],
              [[d, arm, n] for (d, arm), n in sorted(token_totals.items())]),
        f'生成墙钟 {wall:.2f} 秒。两种探针在每个名单各有两次逻辑调用，共享地址只生成一次。'
        '冻结检查点 SHA 已核对。生成 GT 打开、未来帧、缓存命中均为 0。'
        '人数估计与前缀在读取 GT 前独立封存，本轮没有新跟踪 HOTA。',
        'STRAT_HT 估计的是教师软答复在候选列表上的总量。教师的肯定概率在本抽样池中存在正偏，'
        '扩大其覆盖会增加人数估计偏差。RECURSIVE 从更早帧继承此偏差；两向固定排序 F1 均下降。'
        '后续若继续这类人数估计，需要独立的老师误差校验信号。'
        '设计参照有限总体差值估计。 [Model Assisted Survey Sampling](https://link.springer.com/book/9780387406206)',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(report) + '\n', encoding='utf-8')
    write(REPORT.with_suffix('.json'), dict(groups=groups, deltas=deltas, gates=gates, costs=costs,
          excluded=excluded, sampled_calibration=diagnostics, counts_seal=sha(pin), generation_wall=wall, GT_open_attempts=0,
          matched_budget={d: {a: token_totals[d, a] for a in ('FOCUS', 'STRATIFIED')} for d in DIRECTIONS}))
    print(deltas, gates, len(excluded), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=('contract', 'plan', 'launch', 'worker', 'seal', 'evaluate'))
    parser.add_argument('direction', nargs='?')
    parser.add_argument('video', nargs='?')
    args = parser.parse_args()
    worker(args.direction, args.video) if args.phase == 'worker' else globals()[args.phase]()
