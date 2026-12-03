"""Compare causal garment evidence with and without a same-frame appearance graph."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import re

import numpy as np
from scipy.special import expit

from flex_uda.active.foveated_closed_form_core import _V4_COLOR_MAP
from flex_uda.active.query_entailment import describe
from scripts import a800_face_chromatic as chroma
from scripts import a800_face_kitti_paid_heading_rank as reference
from scripts import a800_face_sports_uniform_affinity as affinity
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_crossfit import direct_cells, protected_projection
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_sports_garment_graph_20261203'
OUT = reference.OUT.with_name(NAME)
gaze, read, sha, write = reference.gaze, reference.read, reference.sha, reference.write
TARGET = 'SportsMOT'
DIRECTIONS = ('C3', 'C4')
BASE_ARMS = ('POINT', 'GRAPH', 'ADAPT')
ARMS = (*BASE_ARMS, 'ADAPT_AT_PARENT', 'PARENT_AT_ADAPT')


def rules(texts):
    parsed = {}
    for q, text in enumerate(texts):
        tags = describe(text)
        if not tags or 'player' not in tags:
            continue
        words = re.findall(r'[a-z]+', text.lower().replace('gray', 'grey').replace('t-shirt', 'tshirt'))
        clauses = []
        for i, w in enumerate(words):
            if w not in _V4_COLOR_MAP:
                continue
            next_word = words[i + 1] if i + 1 < len(words) else ''
            region = (1,) if next_word in ('shorts', 'pants', 'jeans', 'skirt') else (
                (0,) if next_word in ('shirt', 'tshirt', 'jersey', 'coat', 'jacket') else (0, 1))
            clauses.append((_V4_COLOR_MAP[w], region))
        clauses = tuple(dict.fromkeys(clauses))
        if not 1 <= len(clauses) <= 2:
            continue
        partial = bool(tags & {'libero', 'goalkeeper'} or any(a.startswith('team:') for a in tags))
        parsed[q] = clauses, partial
    return parsed


def color_parts(hist):
    front = (hist[:, :2, :9] + .5) / (hist[:, :2, 10:11] + 4.5)
    back = (hist[:, 3, :9] + .5) / (hist[:, 3, 10:11] + 4.5)
    signal = np.maximum(front - .60 * back[:, None, :], 0)
    valid = (hist[:, (0, 1, 3), 10] >= 16).all(1)
    return signal / signal.sum(2, keepdims=True), valid


def cue(regions, clauses):
    conditions = [regions[:, zones, color].max(1) for color, zones in clauses]
    return np.min(conditions, axis=0)


def neighbors(features):
    """Mutual top-three same-frame links, with no diagonal contribution."""
    n = len(features)
    if n < 2:
        return np.zeros((n, n))
    appearance = np.sqrt(features).reshape(n, -1)
    square = np.square(appearance[:, None, :] - appearance[None, :, :]).sum(2) / 2
    np.fill_diagonal(square, np.inf)
    rank = np.argsort(np.argsort(square, axis=1, kind='stable'), axis=1, kind='stable')
    valid = (rank < 3) & (rank.T < 3) & (square <= .12)
    return np.where(valid, np.exp(-square / .12), 0.)


def decode(obs, base, margin, fixed, history, index, times, routed, paid):
    predictions = {arm: base.copy() for arm in BASE_ARMS}
    native = expit(margin)
    continuous = np.where(base, .5 + .5 * native, .5 * native)
    parent = operational_order(margin, base, obs)
    adjusted = continuous.copy()
    mix = affinity.Mixing()
    observed_parts = {}
    last = None
    state = {}
    first = set()
    counts = Counter()
    for frame, cols in sorted(gaze.by_frame(obs).items()):
        tracks = obs[cols, 1]
        past = state if last == frame - 1 else {}
        state = {}
        last = frame
        candidates, measurements = [], []
        for i, t in enumerate(tracks):
            birth, recent = past.get(t, (frame, deque(maxlen=3)))
            state[t] = birth, recent
            column = cols[i]
            stamp = int(times[column])
            assert stamp <= frame
            measurement = index[column]
            if stamp >= birth and (not recent or recent[-1][0] != stamp):
                if measurement not in observed_parts:
                    values, valid = color_parts(history[measurement:measurement + 1])
                    observed_parts[measurement] = values[0] if valid[0] else None
                appearance = observed_parts[measurement]
                if appearance is not None:
                    recent.append((stamp, appearance))
            eligible = [x for f, x in recent if frame - f <= 25]
            if eligible:
                candidates.append(i)
                measurements.append(np.mean(eligible, axis=0))
        if not measurements or not routed:
            continue
        ids = cols[candidates]
        active = tracks[candidates]
        regions = np.asarray(measurements)
        network = neighbors(regions)
        total = network.sum(1)
        counts.update(frames=1, candidates=len(ids), with_peers=int((total > 0).sum()))
        local = {int(t): i for i, t in enumerate(active)}
        audit = {}
        for q, (clauses, partial) in routed.items():
            z = cue(regions, clauses)
            point = expit(12 * (z - (.24 if len(clauses) == 1 else .14)))
            # A peer may supply a full conjunction, never separate parts of another subject.
            peer = (network @ point + point) / (total + 1)
            x = continuous[q, ids]
            live_point, live_peer = (np.minimum(x, point), np.minimum(x, peer)) if partial else (point, peer)
            family = (len(clauses), partial)
            w = np.array([mix.coefficient(family, int(tr)) for tr in active])
            adaptive = x + w * (live_peer - x)
            for arm, value in zip(BASE_ARMS, ((x + live_point) / 2, (x + live_peer) / 2, adaptive), strict=True):
                keep = fixed[q, ids] | (value == .5)
                predictions[arm][q, ids] = np.where(keep, base[q, ids], value > .5)
            adjusted[q, ids] = adaptive
            # Original paid answers may be visible in the parent mask at this frame.
            # Use the frozen native score, so the forecast is independent of the current answer.
            y = native[q, ids]
            g = np.minimum(y, peer) if partial else peer
            audit[q] = family, y, g, y + w * (g - y)
        for q, tr, p in paid.get(frame, ()):
            if q not in audit or tr not in local or (q, tr) in first:
                continue
            first.add((q, tr))
            j = local[tr]
            family, x, y, z = audit[q]
            counts.update(paid=1, prior_error=float((x[j] - p)**2),
                          graph_error=float((y[j] - p)**2), adaptive_error=float((z[j] - p)**2))
            mix.add(family, tr, x[j], y[j], p)
    preferred = operational_order(adjusted, predictions['ADAPT'], obs)
    predictions['ADAPT_AT_PARENT'] = protected_projection(obs, preferred, base, fixed)
    predictions['PARENT_AT_ADAPT'] = protected_projection(obs, parent, predictions['ADAPT'], fixed)
    return predictions, counts


def read_inputs(job):
    c = job['case']
    d, v = c['pair'], c['evaluated_video']
    folder = Path(job['formal']['folder'])
    seal = folder/'predictions_seal.json'
    book = Path(job['book'])
    assert sha(seal) == job['formal_sha'] and not read(seal)['GT_open_attempts']
    assert sha(book) == job['inputs'][str(book)]
    md = gaze.subset_metadata(TARGET, v)
    reader = chroma.Reader(dict(target=TARGET, evaluated_video=v))
    obs = np.asarray(md['videos'][v]['observations'])
    assert np.array_equal(reader.obs, obs)
    ids = {e['expression_id']: i for i, e in enumerate(md['episodes'])}
    bank = gaze.margin_bank(TARGET, gaze.PAIRS[d][0])
    all_seq = [s for s in gaze.metadata(TARGET)['episodes'] if s['video_id'] == v]
    assert [s['expression_id'] for s in all_seq] == list(ids)
    margin = np.stack([bank[s['start']:s['stop']] for s in all_seq])
    base = gaze.mask_from_seal(folder, md)
    paid, traces = defaultdict(list), defaultdict(list)
    for e in read(book):
        t, q, k, p = e['frame_id'], ids[e['query_id']], e['track_id'], e['probability']
        assert max(e['causal_frames']) <= t
        paid[t].append((q, k, p))
        traces[q, k].append((t, p))
    assert sum(map(len, paid.values())) == job['calls']
    fixed = direct_cells(obs, len(ids), traces)
    return md, reader, obs, margin, base, fixed, paid


def source():
    file = reference.heading.parent.source.official_parent.OUT/'comparison_plan.json'
    z = read(file)
    assert not z['GT_open_attempts']
    rows = [j for j in z['rows'] if j['case']['pair'] in DIRECTIONS]
    assert len(rows) == 90
    return file, rows


def unit(job):
    guard = gaze.generation_guard()
    d, v = (job['case'][x] for x in ('pair', 'evaluated_video'))
    target = OUT/d/v
    receipt = target/'sealed.json'
    md, reader, obs, margin, base, fixed, paid = read_inputs(job)
    names = list(md['episodes'])
    scope = rules([e['query_text'] for e in names])
    pins = dict(parent=job['formal_sha'], book=job['inputs'][job['book']], chromatic=reader.sha)
    if receipt.is_file():
        z = read(receipt)
        assert z['inputs'] == pins and not z['GT_open_attempts']
        return str(receipt), sha(receipt)
    t = perf_counter()
    tasks = {'BASE': dict(job['formal'], method='BASE')}
    files = {'BASE': job['formal_sha']}
    counts, changes, routed = Counter(), {}, []
    if scope:
        times = reader.times[reader.index]
        routed = [names[q]['expression_id'] for q in scope]
        outputs, counts = decode(obs, base, margin, fixed, reader.hist, reader.index, times, scope, paid)
        short = obs[:, 0] <= (obs[:, 0].min() + obs[:, 0].max()) // 2
        partial, _ = decode(obs[short], base[:, short], margin[:, short], fixed[:, short], reader.hist,
                            reader.index[short], times[short], scope, paid)
        untouched = sorted(set(range(len(names))) - scope.keys())
        for arm, x in outputs.items():
            np.testing.assert_array_equal(x[:, short], partial[arm])
            np.testing.assert_array_equal(x[fixed], base[fixed])
            np.testing.assert_array_equal(x[untouched], base[untouched])
            changes[arm] = [int((x & ~base).sum()), int((base & ~x).sum())]
            if not np.array_equal(x, base):
                dest = target/arm
                gaze.seal_mask(dest, md, x.ravel(), target=TARGET, model=gaze.PAIRS[d][0],
                               method=arm, GT_open_attempts=0)
                tasks[arm] = dict(pair=d, video=v, method=arm, folder=str(dest))
                files[arm] = sha(dest/'predictions_seal.json')
    for arm in ARMS:
        if arm not in tasks:
            tasks[arm], files[arm] = dict(tasks['BASE'], method=arm), files['BASE']
    assert not guard
    write(receipt, dict(tasks=tasks, files=files, inputs=pins, routed=routed, stats=counts, edits=changes,
                        elapsed=perf_counter()-t, episodes=len(names), calls=job['calls'], GT_open_attempts=0))
    return str(receipt), sha(receipt)


def contract():
    route = rules(['player in blue clothes and white shorts', 'left-side team player in blue', 'goalkeeper'])
    assert set(route) == {0, 1} and route[0][0][1][1] == (1,) and route[1][1]
    hist = np.zeros((4, 4, 11))
    blue, white = _V4_COLOR_MAP['blue'], _V4_COLOR_MAP['white']
    assert blue != white
    hist[:, :, 10] = 81
    hist[:, 3, _V4_COLOR_MAP['green']] = 81
    hist[:2, 0, blue] = 81
    hist[:2, 1, white] = 81
    hist[2:, 0, white] = 81
    hist[2:, 1, blue] = 81
    features, valid = color_parts(hist)
    assert valid.all()
    z = cue(features, route[0][0])
    assert np.min(z[:2]) > .9 and np.max(z[2:]) < .01
    edges = neighbors(features)
    assert edges[0, 1] > 0 and edges[0, 2] == 0 and not np.any(edges.diagonal())
    obs = np.array([(f, i) for f in range(3) for i in range(4)])
    base = np.tile([[False, False, True, True]], (1, 3))
    margin = np.zeros_like(base, dtype=float)
    fixed = np.zeros_like(base)
    fixed[0, 2] = True
    h = np.tile(np.arange(4), 3)
    times = np.repeat(np.arange(3), 4)
    sub, paid = {0: route[0]}, {1: [(0, 0, .83)]}
    masks, _ = decode(obs, base, margin, fixed, hist, h, times, sub, paid)
    assert masks['ADAPT'][0, 2] and masks['ADAPT'][0, 0]
    np.testing.assert_array_equal(masks['ADAPT_AT_PARENT'].reshape(-1, 4).sum(1), base.reshape(-1, 4).sum(1))
    prefix, _ = decode(obs[:8], base[:, :8], margin[:, :8], fixed[:, :8], hist, h[:8], times[:8], sub, paid)
    assert all(np.array_equal(x[:, :8], prefix[a]) for a, x in masks.items())
    print('PASS lexical conjunction, part reversal, within-frame edges, protected count and causal prefix', flush=True)


def generate():
    guard = gaze.generation_guard()
    contract()
    upstream, jobs = source()
    start = perf_counter()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit, jobs))
    assert len(units) == 90 and not guard
    write(OUT/'before_GT.json', dict(source=sha(upstream), units=units, elapsed=perf_counter()-start, GT_open_attempts=0))
    print('SEALED', len(units), flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_local_evidence_report import intervals
    from scripts.a800_face_paired_live import recording

    path = OUT/'before_GT.json'
    master = read(path)
    assert not master['GT_open_attempts'] and master['source'] == sha(source()[0])
    evaluated, units = [], []
    for f, h in master['units'].items():
        pin = Path(f)
        assert sha(pin) == h
        r = read(pin)
        assert not r['GT_open_attempts']
        for arm, t in r['tasks'].items():
            p = Path(t['folder'])
            assert sha(p/'predictions_seal.json') == r['files'][arm]
            if r['files'][arm] != r['files']['BASE']:
                gaze.verify_predictions(p)
                evaluated.append(t)
        units.append(r)
    score = evaluate_many(evaluated, max_workers=16, use_cache=False) if evaluated else {}
    receipts = {}
    for t in evaluated:
        p = Path(t['folder'])
        f = p/'official_completion.json'
        r = read(f)
        assert r['status'] == 'PASS' and r['prediction_seal_sha256'] == sha(p/'predictions_seal.json')
        assert r['detailed_sha256'] == sha(p/'results/pedestrian_detailed.csv')
        receipts[str(f)] = sha(f)
    write(OUT/'official_receipts.json', dict(source=sha(path), receipts=receipts))

    fields = ('HOTA', 'DetA', 'AssA', 'IDF1', 'DetRe', 'TP50', 'FP50', 'rows')
    comparisons = [('POINT', 'BASE'), ('GRAPH', 'POINT'), ('ADAPT', 'GRAPH'), ('ADAPT', 'BASE'),
                   ('ADAPT_AT_PARENT', 'BASE'), ('ADAPT', 'PARENT_AT_ADAPT')]
    records, rows, tests, costs = {}, [], [], []
    for d in DIRECTIONS:
        block = [u for u in units if u['tasks']['BASE']['pair'] == d]
        assert len(block) == 45 and sum(u['episodes'] for u in block) == 466 and sum(u['calls'] for u in block) == 908
        scores = {}
        by_clip = defaultdict(dict)
        by_recording = defaultdict(lambda: defaultdict(lambda: np.zeros((2, 19))))
        exact_error = 0.
        for arm in ('BASE', *ARMS):
            scores[arm], per, error = result([u['tasks'][arm] for u in block])
            assert error == 0 and len(per) == 45
            exact_error = max(error, exact_error)
            for v, value in per.items():
                by_clip[v][arm] = value
                by_recording[recording(v)][arm] += value
            rows.append([d, arm, *[scores[arm][k] for k in fields]])
        paired = {}
        for a, b in comparisons:
            ci = intervals(by_recording, a, b, False)
            np.testing.assert_allclose(ci['delta'], scores[a]['HOTA'] - scores[b]['HOTA'], atol=1e-10)
            paired[f'{a}-{b}'] = ci
            tests.append([d, a, b, ci['delta'], *ci['ci95']])
        trace = Counter()
        for u in block:
            trace.update(u['stats'])
        scope = sum(len(u['routed']) for u in block)
        seconds = sum(u['elapsed'] for u in block)
        costs.append([d, scope, trace['with_peers'], trace['paid'], seconds])
        gates = dict(hota=paired['ADAPT-BASE']['delta'] > 0, interval=paired['ADAPT-BASE']['ci95'][0] > 0,
                     ranking=paired['ADAPT_AT_PARENT-BASE']['delta'] > 0)
        records[d] = dict(scores=scores, paired=paired, events=dict(trace), gates=gates, routed=scope,
                          physical_videos=len(by_recording), exact_error=exact_error, generation_seconds=seconds,
                          by_clip={v: {a: s.tolist() for a, s in arm.items()} for v, arm in by_clip.items()})

    formal = read(PUBLIC/'face_latest_count_identity_20261203.json')
    dance = read(PUBLIC/'face_dance_dual_readout_20261203.json')
    original = {}
    for d, h in formal['metrics'].items():
        original[d] = dance['scores'][d]['RSI_ANY']['HOTA'] if d in ('C1', 'C6') else h['BASE']['HOTA']
    for d in DIRECTIONS:
        assert abs(original[d] - records[d]['scores']['BASE']['HOTA']) < 1e-9
    old = {d: v['single'] for d, v in formal['single_box_reference'].items()}
    candidate = {d: records[d]['scores']['ADAPT']['HOTA'] if d in DIRECTIONS else value
                 for d, value in original.items()}
    report_rows = [[d, old[d], original[d], candidate[d], candidate[d] - old[d]]
                   for d in sorted(original)]
    values = np.array([r[1:] for r in report_rows]).mean(0)
    report_rows.append(['六向均值', *values])
    passed = all(all(v['gates'].values()) for v in records.values())
    write(PUBLIC/f'{NAME}.json', dict(seal=sha(path), official=sha(OUT/'official_receipts.json'),
          results=records, scoring=score, independent_predictions=len(receipts), new_teacher=0, new_GPU=0,
          promotion=passed, six_way_diagnostic=report_rows, generation_wall=master['elapsed']))
    (PUBLIC/f'{NAME}.md').write_text('\n\n'.join((
        '# SportsMOT 服装部位与同场邻接实测',
        f'每向 45 个 DEV 片段、466 个表达、原 908 次付费问答。独立官评 {len(receipts)} 套新预测。'
        f'两向晋级门槛为 {passed}。生成 GT 打开为 0，每向的每种完整汇总复算差为 0.0。'
        '没有新教师或 GPU 前向。',
        table(['方向', '读出', *fields], rows),
        table(['方向', '读出', '参照', '差值', '95% 下界', '95% 上界'], tests),
        table(['方向', '颜色约束表达', '有近邻的候选帧次', '独立历史付费反馈', 'CPU 累计秒'], costs),
        table(['方向', '历史满额单框', '本轮之前的条件组合', '本轮条件组合', '相对满额单框'],
              report_rows),
        '六向表仅作条件组合。C1/C6 是此前双读出，C2/C5 是既有正式读出，C3/C4 用本轮 ADAPT。'
        '两向采用同一原封存预算，每向 170,000／148,088 视觉 token。新增计算不含原图冷启动测时。'
        '配对区间在原始录像级聚类重采样 2,000 次，种子 0。'
        '预测先封存再评测。所有录像仍属 DEV。',
        '[预登记](face_sports_garment_graph_20261203_PROTOCOL.md)',
    ))+'\n', encoding='utf-8')
    print({d: {a: s['HOTA'] for a, s in row['scores'].items()} for d, row in records.items()}, flush=True)


def verify_unit(job):
    guard = gaze.generation_guard()
    d, v = (job['case'][k] for k in ('pair', 'evaluated_video'))
    marker = OUT/d/v/'sealed.json'
    pin = read(marker)
    assert not pin['GT_open_attempts']
    md, reader, obs, margin, base, fixed, paid = read_inputs(job)
    route = rules([e['query_text'] for e in md['episodes']])
    times = reader.times[reader.index]
    outputs, _ = decode(obs, base, margin, fixed, reader.hist, reader.index, times, route, paid)
    for arm, result in outputs.items():
        folder = Path(pin['tasks'][arm]['folder'])
        assert sha(folder/'predictions_seal.json') == pin['files'][arm]
        np.testing.assert_array_equal(result, gaze.mask_from_seal(folder, md))
    assert not guard
    return str(marker), sha(marker)


def verify_streaming():
    guard = gaze.generation_guard()
    contract()
    source_file, jobs = source()
    sealed_file = OUT/'before_GT.json'
    sealed = read(sealed_file)
    assert sealed['source'] == sha(source_file)
    begin = perf_counter()
    with ProcessPoolExecutor(8) as pool:
        tested = dict(pool.map(verify_unit, jobs))
    assert not guard and tested == sealed['units']
    receipt = dict(source=sha(sealed_file), verified_units=len(tested), verified_methods=len(ARMS),
                   all_masks_identical=True, GT_open_attempts=0, wall=perf_counter()-begin)
    write(OUT/'demand_only_parity.json', receipt)
    write(PUBLIC/f'{NAME}_PARITY.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('contract', 'generate', 'evaluate', 'verify_streaming'))
    globals()[ap.parse_args().phase]()
