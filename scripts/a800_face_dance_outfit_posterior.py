"""Exact causal outfit hypotheses for fixed-count Dance identity ranking."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_dance_compatibility as wardrobe
from scripts import a800_face_dance_order_release as order
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_outfit_posterior_20261203'
OUT = order.OUT.with_name(NAME)
PUBLIC = common.PUBLIC
gaze, read, sha, write = order.gaze, order.read, order.sha, order.write
ARMS = ('IND', 'FIXED', 'FEEDBACK', 'SHAM')
COMPARISONS = order.COMPARISONS


def subsets(graph):
    """Enumerate compatible simultaneous queries for one physical identity."""
    allowed = [()]
    for q, edges in enumerate(graph):
        allowed += [(*members, q) for members in allowed if not any(edges[r] for r in members)]
    matrix = np.zeros((len(allowed), len(graph)))
    for i, members in enumerate(allowed):
        matrix[i, list(members)] = 1
    return matrix


def project(logits, states):
    scores = states @ logits
    weights = np.exp(scores - scores.max(axis=0, keepdims=True))
    return (states.T @ weights) / weights.sum(axis=0)


def causal_rank(obs, source, roster, actions, graph, sham):
    if not graph.any():
        compatible = None
    else:
        compatible = subsets(graph), subsets(sham)
    ranks = {arm: np.empty_like(source) for arm in ARMS}
    old_ids = {}
    frame_before = None
    bought = set()
    trust = np.zeros(2)
    totals = defaultdict(float)
    for frame, index in gaze.by_frame(obs).items():
        index = index[np.argsort(obs[index, 1], kind='stable')]
        ids = obs[index, 1]
        count = len(ids)
        raw_rank = -(source[:, index] + (2 * count) * ~roster[:, index])
        np.testing.assert_array_equal(np.sort(raw_rank, axis=1),
                                      np.broadcast_to(np.arange(count), raw_rank.shape))
        raw = 1 - 2 * raw_rank / max(1, count - 1) - np.log(count)
        now = raw.copy()
        if frame != (frame_before + 1 if frame_before is not None else None):
            old_ids = {}
        shared = [(j, old_ids[tr]) for j, tr in enumerate(ids) if tr in old_ids]
        if shared:
            new, previous = np.asarray(shared).T
            now[:, new] = .5 * (now[:, new] + old_raw[:, previous])
        independent = expit(now)
        if compatible is None:
            structural = wrong = independent
        else:
            structural, wrong = (project(now, states) for states in compatible)
        w, sw = expit(trust)
        models = (independent, .5 * (independent + structural),
                  (1 - w) * independent + w * structural,
                  (1 - sw) * independent + sw * wrong)
        for arm, score in zip(ARMS, models, strict=True):
            # Candidate IDs are already in order. Stable sort therefore prefers the smaller ID.
            ranking = np.argsort(-score, axis=1, kind='stable')
            ranks[arm][:, index] = -np.argsort(ranking, axis=1)
            totals[f'{arm}_leaders_changed'] += np.count_nonzero(ranking[:, 0] != raw_rank.argmin(1))

        advance = np.zeros(2)
        for q, tr, teacher, _ in actions.get(frame, ()):
            key = (q, tr)
            if key not in bought and tr in old_ids:
                j = old_ids[tr]
                b, p, control, fused = old_probs[:, q, j]
                losses = (np.asarray([b, p, control]) - teacher) ** 2
                advance += 4 * (losses[0] - losses[1:])
                totals['prequential_events'] += 1
                for name, loss in zip(('independent', 'structured', 'sham'), losses, strict=True):
                    totals[f'{name}_brier_sum'] += loss
                totals['feedback_brier_sum'] += (fused - teacher) ** 2
            bought.add(key)
        trust = np.clip(trust + advance, -np.log(9), np.log(9))
        totals['frames'] += 1
        totals['structure_weight_sum'] += w
        old_ids = {tr: j for j, tr in enumerate(ids)}
        old_raw, old_probs = raw, np.stack((independent, structural, wrong, models[2]))
        frame_before = frame
    return ranks, dict(totals, active_sets=len(compatible[0]) if compatible is not None else 2**len(graph),
                       last_weight=expit(trust).tolist())


def contract():
    graph = np.array([[False, True, False], [True, False, False], [False]*3])
    states = subsets(graph)
    assert len(states) == 6
    p = project(np.zeros((3, 1)), states).ravel()
    np.testing.assert_allclose(p, [1/3, 1/3, .5])
    values = np.array([[-3., 3.], [2., -2.], [-.25, .25]])
    np.testing.assert_allclose(project(values, subsets(np.zeros_like(graph))), expit(values))
    p = project(values, states)
    assert np.all(p[0] + p[1] <= 1)
    np.testing.assert_allclose(p[2], expit(values[2]))
    obs = np.array([[f, t] for f in (1, 2, 3, 5) for t in (1, 4)])
    raw = np.array([[0, -1]*4, [-1, 0]*4, [0, -1]*4])
    roster = raw == 0
    source = raw - 4 * ~roster
    events = {2: [(0, 1, .9, None), (0, 1, .9, None)], 5: [(1, 4, 1., None)]}
    full, audit = causal_rank(obs, source, roster, events, graph, graph)
    assert audit['prequential_events'] == 1
    before, _ = causal_rank(obs[:4], source[:, :4], roster[:, :4], {}, graph, graph)
    for arm in ARMS:
        np.testing.assert_array_equal(before[arm], full[arm][:, :4])
    np.testing.assert_array_equal(full['FEEDBACK'], full['SHAM'])
    print('PASS exact graph marginals, unchanged independent model, first-answer credit and causal prefix', flush=True)


def apply_one(item):
    guard = gaze.generation_guard()
    name, pin = item
    src = Path(name)
    u = read(src)
    assert sha(src) == pin and not u['GT_open_attempts']
    d, v = (u['old']['P'][a] for a in ('pair', 'video'))
    case = independent.primary.case_table()[d, v]
    targets = Path(case['temporal_queries'])
    assert sha(targets) == case['temporal_queries_sha256']
    target = order.gaze.PAIRS[d][1]
    assert target == 'Dance'
    base = OUT / 'native' / d / v
    stamp = base / 'sealed.json'
    if stamp.exists():
        saved = read(stamp)
        assert saved['source'] == {name: pin, str(targets): sha(targets)} and not saved['GT_open_attempts']
        assert all(sha(common.stamp_for(task)) == saved['pins'][k] for k, task in saved['tasks'].items())
        return str(stamp), sha(stamp)
    md = gaze.subset_metadata(target, v)
    obs = np.asarray(md['videos'][v]['observations'])
    queries = read(targets)['queries']
    assert [q['query_id'] for q in queries] == [x['expression_id'] for x in md['episodes']]
    graph, sham, colors = wardrobe.graph([q['query_text'] for q in queries])
    actions, cost = order.action_inputs(u, md)
    rank_file = src.parent / 'rank.npz'
    assert sha(rank_file) == u['data']
    start = perf_counter()
    n = obs[:, 0] <= (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    by_frame = tuple(gaze.by_frame(obs).values())
    rosters = {k: gaze.mask_from_seal(Path(u['old'][k]['folder']), md) for k in order.SOURCES}
    refs = {f'{a}_AT_{a}': u['old'][a] for a in order.SOURCES} | u['tasks']
    assert all(order.task_pin(u['tasks'][key]) == h for key, h in u['receipts'].items())
    tasks = {f'H100_{tag}': r for tag, r in refs.items()}
    tasks['BASE'] = refs['P_AT_P']
    audit = dict(graph_edges=int(graph.sum()) // 2, colors=colors, by_source={})
    detail = {}
    card = dict(unit=dict(case=case), baseline_sha=sha(common.stamp_for(tasks['BASE'])))
    with np.load(rank_file) as archive:
        for a in order.SOURCES:
            ranks, stats = causal_rank(obs, archive[a], rosters[a], actions[a], graph, sham)
            prefix, _ = causal_rank(obs[n], archive[a][:, n], rosters[a][:, n], actions[a], graph, sham)
            audit['by_source'][a] = stats
            for arm, r in ranks.items():
                np.testing.assert_array_equal(r[:, n], prefix[arm])
                for x, b in COMPARISONS:
                    if a != x:
                        continue
                    tag = f'{a}_AT_{b}'
                    name_arm = f'{arm}_{tag}'
                    ref = refs[tag]
                    old = gaze.mask_from_seal(Path(ref['folder']), md)
                    new = order.order.fair.project_framewise(r, rosters[b], obs)
                    for cols in by_frame:
                        np.testing.assert_array_equal(old[:, cols].sum(1), new[:, cols].sum(1))
                    changes = int(np.count_nonzero(old != new))
                    detail[name_arm] = changes
                    tasks[name_arm] = (common.compact.save_mask(base / name_arm, md, new.ravel(), card,
                                                               name_arm, ref) if changes else ref)
    assert not guard and len(queries) == 17
    audit.update(changed_rows=detail, seconds=perf_counter() - start)
    result = common.seal(base, dict(key=f'{d}/{v}', source={name: pin, str(targets): sha(targets)},
                                    tasks=tasks, audit=audit, cost=cost, expressions=len(queries)))
    print('SEALED', d, v, f'{audit["seconds"]:.1f}s', flush=True)
    return result


def generate():
    contract()
    guard = gaze.generation_guard()
    source, old = order.order.references(order.slices.PARENT)
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(apply_one, sorted(old['units'].items())))
    assert len(units) == 50 and not guard
    write(OUT / 'before_GT.json', dict(units=units, sources={str(source): sha(source)},
                                       totals=dict(units=50, expressions=850, visual_calls=1766),
                                       seconds=perf_counter() - start, GT_open_attempts=0))
    print('SEALED', len(units), flush=True)


def pairs():
    interest = [(f'{a}_{x}_AT_{z}', f'H100_{x}_AT_{z}') for a in ARMS for x, z in COMPARISONS]
    for b in order.CONTROLS:
        interest.extend((f'{a}_{x}_AT_{z}', f'{a}_{y}_AT_{z}') for a in ('H100', *ARMS)
                        for x, y, z in (('P', b, b), ('P', b, 'P')))
    interest.extend((f'FEEDBACK_P_AT_{b}', f'{a}_P_AT_{b}') for a in ('FIXED', 'SHAM') for b in order.SOURCES)
    return interest


def paid_coverage(obs, events, graph):
    starts, previous, by_track = {}, set(), {}
    evidence, pairs = set(), set()
    comparisons = concordant = contradictory = 0
    last = None
    for f, ix in gaze.by_frame(obs).items():
        if last is None or f != last + 1:
            previous = set()
        tracks = set(obs[ix,1])
        for tr in tracks - previous:
            starts[tr] = f
            by_track[tr] = {}
        for q,tr,value,_ in events.get(f, ()):
            for other, (old, probability) in by_track[tr].items():
                if q == other or f-old > 20:
                    continue
                a,b = sorted((q,other))
                key = (tr, starts[tr], a, b)
                if key in evidence:
                    continue
                evidence.add(key)
                pairs.add((a,b))
                comparisons += 1
                if value >= .8 and probability >= .8:
                    if graph[a,b]:
                        contradictory += 1
                    else:
                        concordant += 1
        for q,tr,value,_ in events.get(f, ()):
            by_track[tr][q] = (f,value)
        previous, last = tracks, f
    return dict(pairs=sorted(pairs), relations=comparisons, conflicting_both_yes=contradictory,
                compatible_both_yes=concordant)


def assignment_diagnostic(item):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_proxy_risk import truth
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps

    filename, digest = item
    f = Path(filename)
    assert sha(f) == digest
    unit = read(f)
    d, v = unit['key'].split('/')
    case = independent.primary.case_table()[d, v]
    cue = Path(case['temporal_queries'])
    assert sha(cue) == unit['source'][str(cue)]
    queries = read(cue)['queries']
    graph, _, _ = wardrobe.graph([q['query_text'] for q in queries])
    major, minor = np.nonzero(np.triu(graph, k=1))
    metadata = gaze.subset_metadata('Dance', v)
    labels = truth(metadata, 'Dance', v)
    obs = np.asarray(metadata['videos'][v]['observations'])
    ids = {tuple(row): i for i, row in enumerate(obs)}
    prior = np.asarray([ids.get((t-1, k), -1) for t, k in obs])
    adjacent = (prior >= 0) & labels & labels[:, prior]
    pairs = labels.sum(axis=0)
    conflict_rows = labels[major] & labels[minor]
    stats = dict(matched_query_pairs=int(np.sum(pairs*(pairs-1)//2)),
                 conflicting_matched_pairs=int(np.count_nonzero(conflict_rows)), same_exact_gt=0,
                 different_or_shifted_gt=0, different_gt_id=0, cross_gt_iou_at_50=0)
    conflicts = {}
    if conflict_rows.any():
        frames = gaze.by_frame(obs)
        geometry = np.array([line.split(',')[:6] for line in metadata['videos'][v]['lines']], float)
        np.testing.assert_array_equal(geometry[:, :2], obs)
        rectangles = geometry[:, 2:6]
        rectangles[:, 2:] += rectangles[:, :2]
        active, points = np.nonzero(conflict_rows)
        used = sorted(set(major[active]) | set(minor[active]))
        trajectories = {q: load_eval_gt(gt_root('Dance'), v, queries[q]['query_id']) for q in used}
        mapping = {}
        for at in np.unique(obs[points,0]):
            ix = frames[at]
            for q in used:
                objects = trajectories[q].get(at, ())
                selected = matched_pairs(overlaps(rectangles[ix], [box for _,box in objects]), list(range(len(ix))))
                for j,k in selected.items():
                    identifier, box = objects[k]
                    mapping[q,ix[j]] = (identifier, tuple(box))
        for row,j in zip(active,points,strict=True):
            q,k = major[row], minor[row]
            lhs,rhs = mapping[q,j], mapping[k,j]
            same = lhs == rhs
            key = queries[q]['query_id']+' | '+queries[k]['query_id']
            pair = conflicts.setdefault(key, dict(same_exact_gt=0, different_or_shifted_gt=0))
            column = 'same_exact_gt' if same else 'different_or_shifted_gt'
            pair[column] += 1
            stats[column] += 1
            stats['different_gt_id'] += lhs[0] != rhs[0]
            stats['cross_gt_iou_at_50'] += bool(overlaps([lhs[1]], [rhs[1]])[0,0] >= .5)
    arms = {}
    for b in order.SOURCES:
        previous = None
        for arm in ('H100', *ARMS):
            tag = f'{arm}_P_AT_{b}'
            task = unit['tasks'][tag]
            mask = common.fair.source_mask(task, unit['pins'][tag], metadata)
            broken = adjacent & mask[:, prior] & ~mask
            edits = dict(conflicting_pairs=int(np.count_nonzero(mask[major] & mask[minor])),
                         interrupted_matches=int(np.count_nonzero(broken)),
                         selected_matches=int(np.count_nonzero(mask & labels)))
            if previous is None:
                previous = broken
            else:
                edits.update(repaired=int(np.count_nonzero(previous & mask[:, prior] & mask)),
                             lost_origin=int(np.count_nonzero(previous & ~mask[:, prior])),
                             introduced=int(np.count_nonzero(broken & ~previous)))
            arms[tag] = edits
    origin, = [Path(path) for path in unit['source'] if Path(path).name == 'sealed.json']
    assert sha(origin) == unit['source'][str(origin)]
    events, _ = order.action_inputs(read(origin), metadata)
    coverage = {arm: paid_coverage(obs, events[arm], graph) for arm in order.SOURCES}
    return f'{d}/{v}', dict(same_observation=stats, conflicting_query_pairs=conflicts, arms=arms,
                          paid_coverage=coverage)


def diagnostics():
    from collections import Counter

    seal = OUT/'before_GT.json'
    master = read(seal)
    official = read(OUT/'official_receipts.json')
    assert official['predictions'] == sha(seal) and official['exact_recompute_error'] == 0.0
    assert not master['GT_open_attempts'] and len(master['units']) == 50
    with ProcessPoolExecutor(8) as pool:
        records = dict(pool.map(assignment_diagnostic, master['units'].items()))
    summaries = defaultdict(lambda: defaultdict(Counter))
    support = {}
    for key, z in records.items():
        d = key.split('/')[0]
        summaries[d]['MATCHED'].update(z['same_observation'])
        for arm, stats in z['arms'].items():
            summaries[d][arm].update(stats)
    for d in summaries:
        support[d] = {}
        for arm in order.SOURCES:
            z = [v['paid_coverage'][arm] for key,v in records.items() if key.startswith(d+'/')]
            support[d][arm] = dict(same_run_relations=sum(x['relations'] for x in z),
                                   unique_query_pairs=len({tuple(p) for x in z for p in x['pairs']}),
                                   conflicting_both_yes=sum(x['conflicting_both_yes'] for x in z),
                                   compatible_both_yes=sum(x['compatible_both_yes'] for x in z))
    write(PUBLIC/(NAME+'_ASSOCIATION.json'), dict(source=sha(seal), summaries=summaries,
                                                  paid_coverage=support, videos=records))
    print('ASSOCIATION', {d: {a: dict(z[a]) for a in ('MATCHED', 'H100_P_AT_P', 'FEEDBACK_P_AT_P')}
                          for d,z in summaries.items()}, flush=True)


def evaluate():
    compare = pairs()
    # The fixed-count contrasts are defined above, so do not compute unmatched base-row contrasts.
    r = common.evaluate(out=OUT, methods=(), expected_units=50, comparisons=compare)
    metrics = r['metrics']['native']
    tests = {}
    rows, tradeoff, audits = [], [], []
    for d, scores in metrics.items():
        for arm in ('H100', *ARMS):
            for x, z in COMPARISONS:
                key = f'{arm}_{x}_AT_{z}'
                rows.append([d, key, *[scores[key][k] for k in ('HOTA','DetA','AssA','IDF1','rows')]])
        native = scores['FEEDBACK_P_AT_P']['HOTA'] >= scores['H100_P_AT_P']['HOTA']
        fixed = []
        rank = []
        for control in order.CONTROLS:
            x = scores[f'FEEDBACK_P_AT_{control}']
            y = scores[f'H100_P_AT_{control}']
            fixed.append(x['HOTA'] > y['HOTA'] and x['AssA'] >= y['AssA'])
            rank.extend((x['HOTA'] > scores[f'FEEDBACK_{control}_AT_{control}']['HOTA'],
                         scores['FEEDBACK_P_AT_P']['HOTA'] > scores[f'FEEDBACK_{control}_AT_P']['HOTA']))
        tests[d] = dict(native=native, fixed=all(fixed), reciprocal=all(rank))
        for a, b in compare:
            if a.startswith('FEEDBACK') or (a.startswith('H100_P') and b.startswith('H100_')):
                gap = scores[a]['HOTA'] - scores[b]['HOTA']
                assoc = scores[a]['AssA'] - scores[b]['AssA']
                tradeoff.append([d, a, b, gap, assoc, ci(r['intervals'][d]['intervals'][a+'-'+b])])
        for name in order.SOURCES:
            z = [entry['by_source'][name] for key, entry in r['audits'].items() if key.startswith(f'native/{d}/')]
            n = sum(row.get('prequential_events', 0) for row in z)
            loss = [sum(row.get(k+'_brier_sum', 0) for row in z)/n if n else None
                    for k in ('independent','structured','feedback','sham')]
            audits.append([d, name, n, *loss, mean(x['last_weight'][0] for x in z)])
    r.update(gates=tests, promoted=all(all(g.values()) for g in tests.values()))
    write(PUBLIC / (NAME + '.json'), r)
    report = ['# Dance 同轨服装后验的全量身份排序',
              f'晋级 {r["promoted"]}。两向全部 50 个方向–视频和 850 查询均完成封存后官方复评。生成 GT 打开为 0，新增 VLM、GPU 或训练为 0。',
              table(['方向','身份读出和人数','HOTA','DetA','AssA','IDF1','行数'], rows),
              table(['方向','方法','参照','HOTA 差','AssA 差','95% 视频区间'], tradeoff),
              table(['方向','分数','前序首次反馈','独立 Brier','结构 Brier','反馈 Brier','错配 Brier','视频终点均权'], audits),
              table(['方向','原生不降','固定人数改善','双向优于控制'],
                    [[d, *z.values()] for d,z in tests.items()]),
              f'回放墙钟 {r["generated_seconds"]:.2f} 秒，评测 {r["eval_seconds"]:.2f} 秒。官方精确复算误差 0.0。',
              f'[预注册]({NAME}_PROTOCOL.md) · [结果、配对区间与收据]({NAME}.json)']
    (PUBLIC / (NAME + '.md')).write_text('\n\n'.join(report) + '\n')
    print('RESULT', tests, {d: {a: m[f'{a}_P_AT_P']['HOTA'] for a in ('H100', *ARMS)}
                            for d,m in metrics.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract','generate','evaluate','diagnostics'))
    globals()[parser.parse_args().phase]()
