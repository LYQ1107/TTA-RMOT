"""Isolate the value of a physical nomination address under the inherited clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import re

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from flex_uda.a100.runtime import ROOT, relocate
from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_colour_constancy import VETO, frame_index, parse as colour_rules, read_features
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_deferred_gaze import intervention, result
from scripts.a800_face_disagreement_gaze import absolute_side, geometry
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_road_motion import OUT as ROAD, query_group
from scripts.a800_face_spatial_factor import parse as spatial_rule
from scripts.a800_face_team_side_diagnostic import OUT as TEAM
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, seal_mask, subset_metadata,
)

NAME = 'face_physical_nomination_20261202'
OUT = CLOCK.parent / NAME
ARMS = ('DONOR', 'SOURCE', 'PHYSICAL', 'PHYSICAL_POS', 'SHAM')


def descriptors(text, target):
    if set(re.findall(r'[a-z]+', text.lower())) & VETO:
        return ()
    colour, _ = colour_rules(text)
    rules = [('color', colour)] if colour else []
    if target == 'SportsMOT' and (position := spatial_rule(text)) and position[1] == 'team':
        rules.append(('team', 1 if position[0] == 'right' else -1))
    if target == 'KITTI-V2':
        if query_group(text)[0] in ('moving', 'still'):
            rules.append(('motion', text))
        if side := absolute_side(text):
            rules.append(('side', side))
    return tuple(rules)


def measure(rules, cols, physical):
    color, team, road, horizontal = physical
    features = []
    for family, value in rules:
        if family == 'color':
            score = np.stack([color[cols, zone, key] for zone, key in value]).min(0)
        elif family == 'team':
            score = .5 + .5 * np.clip(value * team[cols], -1, 1)
        elif family == 'side':
            score = .5 + .5 * value * horizontal[cols]
        else:
            evidence = geometry(value, cols, road, horizontal)
            score = np.full(len(cols), np.nan)
            if evidence is not None and evidence[0] == 'motion':
                score[np.searchsorted(cols, evidence[1])] = .5 + .5 * evidence[2]
        features.append(score)
    return np.stack(features).min(0)


def plan(actions, obs, margin, rules, wanted, track_types, physical):
    frames = frame_index(obs)
    by_frame = defaultdict(list)
    for frame, q, track, view in actions:
        by_frame[frame].append((q, track, view))
    previously_paid = set()
    trace = []
    for frame, batch in sorted(by_frame.items()):
        reserved = {(q, track) for q, track, _ in batch}
        assert len(reserved) == len(batch)
        issued = {arm: set() for arm in ARMS[1:]}
        for q, donor, view in batch:
            arms = dict.fromkeys(ARMS, donor)
            family = '+'.join(name for name, _ in rules[q]) or 'unobservable'
            frame_ids = frames[frame]
            poolsize = 0
            if rules[q]:
                eligible = [i for i in frame_ids
                            if (wanted[q] == 0 or track_types[i] == wanted[q])
                            and (q, int(obs[i, 1])) not in reserved | previously_paid]
                cols = np.asarray(eligible, dtype=int)
                if len(cols) >= 2:
                    raw = measure(rules[q], cols, physical)
                    good = np.isfinite(raw)
                    cols, raw = cols[good], raw[good]
                    poolsize = len(cols)
                    if len(cols) >= 2 and np.ptp(raw) > 1e-8:
                        tracks = obs[cols, 1]
                        physical_order = np.argsort(tracks)
                        swapped = np.empty_like(raw)
                        swapped[physical_order] = np.roll(raw[physical_order], 1)
                        scores = margin[q, cols]
                        for arm, priority in (('SOURCE', scores), ('PHYSICAL', raw),
                                              ('PHYSICAL_POS', raw), ('SHAM', swapped)):
                            for i in np.lexsort((tracks, -priority)):
                                candidate = int(tracks[i])
                                if arm == 'PHYSICAL_POS' and scores[i] <= 0:
                                    continue
                                if (q, candidate) not in issued[arm]:
                                    issued[arm].add((q, candidate))
                                    arms[arm] = candidate
                                    break
            trace.append(dict(frame=frame, q=q, view=view, family=family, pool=poolsize, category=int(wanted[q]), tracks=arms))
        previously_paid.update(reserved)
    return trace


def contract():
    obs = np.array([[f, t] for f in (0, 1) for t in (10, 20, 30)])
    margin = np.array([[.2, .5, -.9, .2, .5, -.9]])
    c = np.zeros((6, 3, 9))
    c[:, 0, 4] = [.1, .2, .9, .1, .2, .9]
    actions = [(0, 0, 10, 'f'), (1, 0, 10, 'f')]
    kinds = [descriptors('people in blue shirts', 'Dance')]
    other = (None, None, None)
    result = plan(actions, obs, margin, kinds, [0], np.zeros(6), (c, *other))
    assert result[0]['tracks'] == dict(DONOR=10, SOURCE=20, PHYSICAL=30, PHYSICAL_POS=20, SHAM=20)
    assert plan(actions[:1], obs[:3], margin[:, :3], kinds, [0], np.zeros(3), (c[:3], *other)) == result[:1]
    assert not descriptors('people not in blue shirts', 'Dance')
    assert descriptors('right-side team players', 'SportsMOT') == (('team', 1),)
    assert descriptors('cars left of a truck', 'KITTI-V2') == ()
    print('negative source, true/sham evidence, positive control, ambiguity and exact prefix checks passed')


def load_signal(root, keys, video, filename, hash_key, outer, receipt_name):
    outer_doc = read(root / 'before_GT.json')
    pin = root / video / receipt_name
    assert outer_doc['gt'] == 0 and outer_doc[outer][str(pin)] == file_sha(pin)
    seal = read(pin)
    data = pin.with_name(filename)
    assert seal['gt'] == 0 and seal[hash_key] == file_sha(data)
    with np.load(data) as archive:
        return [archive[k] for k in keys], file_sha(pin)


def prepare_unit(item):
    case, name, digest = item
    guard = generation_guard()
    start = perf_counter()
    source = Path(name)
    assert file_sha(source) == digest
    old = read(source)
    d, v, target = old['direction'], old['video'], case['target']
    assert old['GT_open_attempts'] == 0
    md = subset_metadata(target, v)
    bank = md['videos'][v]
    qids = {q['expression_id']: i for i, q in enumerate(md['episodes'])}
    candidates = np.asarray(bank['observations'], dtype=int)
    cutoff = int((candidates[:, 0].min() + candidates[:, 0].max()) // 2)
    early = candidates[:, 0] <= cutoff
    qpath = Path(case['temporal_queries'])
    assert file_sha(qpath) == case['temporal_queries_sha256']
    queries = read(qpath)['queries']
    assert [q['query_id'] for q in queries] == list(qids)
    texts = [q['query_text'] for q in queries]
    rules = [descriptors(t, target) for t in texts]
    archive = Path(old['journal'])
    assert old['journal_sha'] == file_sha(archive)
    events = [(a['frame_id'], qids[a['query_id']], a['track_id'], a['view']) for a in read(archive)]
    assert len(events) == old['calls']
    color, _, pixel = read_features(target, v, candidates, cutoff)
    types, wanted = np.zeros(len(candidates), dtype=int), np.zeros(len(qids), dtype=int)
    team = road = horizontal = None
    sources = dict(clock=digest, queries=file_sha(qpath), pixels=pixel, parent=old['parent_sha'])
    if target == 'SportsMOT':
        (team,), sources['team'] = load_signal(TEAM, ['prefix'], v, 'signals.npz', 'data', 'outputs', 'sealed.json')
        assert team.shape == (len(candidates),)
    if target == 'KITTI-V2':
        (road, road_obs, road_types), sources['road'] = load_signal(
            ROAD, ['scores', 'obs', 'types'], v, 'evidence.npz', 'sha', 'pins', 'seal.json')
        types, _ = typed_candidates(bank)
        np.testing.assert_array_equal(road_obs, candidates)
        np.testing.assert_array_equal(road_types, types)
        wanted = [intent(t)[0] for t in texts]
        first = int(candidates[:, 0].min())
        with Image.open(Path(bank['image_root']) / f'{first:06d}.png') as image:
            width = image.width
        boxes = np.array([s.split(',')[2:6] for s in bank['lines']], float)
        horizontal = np.clip(2 * (boxes[:, 0] + .5 * boxes[:, 2]) / width - 1, -1, 1)
    margins = native_scores(d, v, md)
    assert margins.shape == (len(qids), len(candidates)) and np.isfinite(margins).all()
    sources['margin_array'] = sha256(margins.tobytes()).hexdigest()
    data = (color[-1], team, road, horizontal)
    prefix_data = tuple(None if a is None else a[..., early] if i == 2 else a[early]
                        for i, a in enumerate(data))
    trace = plan(events, candidates, margins, rules, wanted, types, data)
    prefix = plan([a for a in events if a[0] <= cutoff], candidates[early], margins[:, early],
                  rules, wanted, types[early], prefix_data)
    assert prefix == [s for s in trace if s['frame'] <= cutoff]
    assert len(trace) == old['calls'] and not guard
    dest = OUT / 'plans' / d / (v + '.json')
    atomic_json(dest, dict(GT_open_attempts=0, prefix=True, case=case, source=[name, digest], inputs=sources,
                           slots=trace, wall=perf_counter()-start))
    return str(dest), file_sha(dest), len(qids), len(events)


def prepare():
    guard = generation_guard()
    start = perf_counter()
    path = CLOCK / 'before_GT.json'
    pinned = read(path)
    assert pinned['GT_open_attempts'] == 0
    records = read(ROOT / 'results/multidomain_generality/margin_paths.json')['files']
    margins = {}
    for direction, (model, target) in PAIRS.items():
        r = next(r for r in records if (r['model'], r['target'], r['coverage']) == (model, target, 'complete'))
        f = relocate(r['path'])
        assert file_sha(f) == r['sha256']
        margins[direction] = dict(path=str(f), sha=r['sha256'])
    cases = {(c['pair'], c['evaluated_video']): c for c in cohort('full')}
    inputs = []
    for name, digest in pinned['units'].items():
        receipt = read(Path(name))
        case = cases[receipt['direction'], receipt['video']]
        inputs.append((case, name, digest))
    with ProcessPoolExecutor(10) as pool:
        plans = list(pool.map(prepare_unit, inputs))
    assert len(plans) == 148 and sum(z[2] for z in plans) == 3506 and sum(z[3] for z in plans) == 14038
    assert not guard
    atomic_json(OUT / 'before_GT.json', dict(GT_open_attempts=0, wall=perf_counter()-start,
                clock=file_sha(path), margins=margins, units=148, queries=3506, slots=14038, plans={p: h for p, h, *_ in plans}))
    print('all 148 direction-video plans, 3506 expressions, and 14038 slots sealed', flush=True)


def oracle_unit(item):
    from scripts.a800_face_proxy_risk import truth

    path, digest = item
    assert file_sha(Path(path)) == digest
    p = read(Path(path))
    assert not p['GT_open_attempts'] and p['prefix']
    provider, pinned = p['source']
    assert file_sha(Path(provider)) == pinned
    original = read(Path(provider))
    d, v = original['direction'], original['video']
    model, target, md, _, obs, base, _, _ = load_unit(d, v, original['parent'])
    assert file_sha(Path(original['parent']['folder']) / 'predictions_seal.json') == original['parent_sha']
    y = truth(md, target, v)
    slots = p['slots']
    index = {(int(f), int(track)): i for i, (f, track) in enumerate(obs)}
    paid = {(z['q'], z['tracks']['DONOR']) for z in slots}
    dest = OUT / 'oracle' / d / v
    pin = dest / 'sealed.json'
    if pin.exists():
        data = read(pin)
        assert data['plan'] == digest and data['oracle_uses_GT']
        return str(pin), file_sha(pin)
    ttl = round(2.4 * FPS[target])
    stats = {}
    tasks = []
    q = np.array([z['q'] for z in slots], dtype=int)
    donor_id = [z['tracks']['DONOR'] for z in slots]
    donor_col = [index[z['frame'], t] for z, t in zip(slots, donor_id, strict=True)]
    donor_true = y[q, donor_col]
    families = {name: np.array([a['family'] == name for a in slots], dtype=bool)
                for name in sorted({a['family'] for a in slots})}
    if target == 'Dance':
        from scripts.a100_mechanism_offline import gt_root
        from scripts.analyze_pf_full_offline import load_eval_gt

        gt = gt_root(target)
        present = np.array([bool(load_eval_gt(gt, v, e['expression_id'])) for e in md['episodes']])
        slices = {'present': present[q], 'empty': ~present[q]}
    elif target == 'KITTI-V2':
        categories = np.array([a['category'] for a in slots])
        slices = {n: categories == i for i, n in enumerate(('other', 'vehicle', 'pedestrian'))}
    else:
        roles = re.compile(r'\b(?:libero|goalkeeper|referee)\b', re.I)
        queries = read(Path(p['case']['temporal_queries']))['queries']
        specialist = np.array([bool(roles.search(q['query_text'])) for q in queries])
        slices = {'specialist': specialist[q], 'other': ~specialist[q]}
    for arm in ARMS:
        ids = [z['tracks'][arm] for z in slots]
        cols = [index[z['frame'], t] for z, t in zip(slots, ids, strict=True)]
        actions = [[z['frame'], z['q'], t] for z, t in zip(slots, ids, strict=True)]
        positive = y[q, cols]
        new = np.asarray(ids) != np.asarray(donor_id)
        never = np.array([(z['q'], t) not in paid for z, t in zip(slots, ids, strict=True)], dtype=bool)
        roster, cover = intervention(base, obs, actions, positive, ttl)
        prefix = obs[:, 0] <= (obs[:, 0].min() + obs[:, 0].max()) // 2
        limit = np.count_nonzero(prefix[cols])
        early, _ = intervention(base[:, prefix], obs[prefix], actions[:limit], positive[:limit], ttl)
        np.testing.assert_array_equal(early, roster[:, prefix])
        touched = cover & y & ~base
        _, novel_cover = intervention(base, obs, [a for a, n in zip(actions, never, strict=True) if n],
                                      positive[never], ttl)
        stats[arm] = dict(
            slots=len(slots), replacements=int(new.sum()), current_true=int(positive.sum()),
            incoming_true=int((new & positive).sum()), donated_true=int((new & donor_true).sum()),
            never_asked=int(never.sum()), never_asked_true=int((never & positive).sum()),
            current_missed=int(np.count_nonzero(positive & ~base[q, cols])),
            span_missed=int(touched.sum()), novel_span_missed=int((touched & novel_cover).sum()),
            parent_missed=int((y & ~base).sum()), recovered=int((roster & ~base & y).sum()),
            lost=int((~roster & base & y).sum()), false_added=int((roster & ~base & ~y).sum()),
            false_removed=int((~roster & base & ~y).sum()),
        )
        for grouping, members in (('families', families), ('slices', slices)):
            stats[arm][grouping] = {
                label: dict(slots=int(z.sum()), replacements=int((z&new).sum()),
                            incoming_true=int((z&new&positive).sum()), donated_true=int((z&new&donor_true).sum()),
                            never_asked_true=int((z&never&positive).sum()))
                for label, z in members.items()
            }
        folder = dest / arm
        method = arm + '_PERFECT'
        seal_mask(folder, md, roster.ravel(), target=target, model=model, method=method,
                  status='SEALED_ORACLE_AFTER_GT', GT_open_attempts=len(md['episodes']),
                  extra=dict(offline_oracle_uses_GT=True, schedule_sha256=digest))
        tasks.append(dict(pair=d, video=v, method=method, folder=str(folder)))
    atomic_json(pin, dict(plan=digest, pair=d, video=v, tasks=tasks, stats=stats, parent=original['parent'],
                          oracle_uses_GT=True))
    return str(pin), file_sha(pin)


def oracle():
    path = OUT / 'before_GT.json'
    consent = read(path)
    assert not consent['GT_open_attempts'] and len(consent['plans']) == 148
    start = perf_counter()
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(oracle_unit, consent['plans'].items()))
    atomic_json(OUT / 'before_eval.json', dict(seal=file_sha(path), units=units, oracle_uses_GT=True,
                                               wall=perf_counter()-start))
    print('740 candidate oracle outputs sealed before official evaluation', flush=True)


def report():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    pin = OUT / 'before_eval.json'
    oracle_seal = read(pin)
    plan_seal = OUT / 'before_GT.json'
    assert oracle_seal['seal'] == file_sha(plan_seal) and oracle_seal['oracle_uses_GT']
    units = []
    for name, digest in oracle_seal['units'].items():
        path = Path(name)
        assert file_sha(path) == digest
        units.append(read(path))
    tasks = [t for r in units for t in r['tasks']]
    assert len(tasks) == 740
    start = perf_counter()
    with ProcessPoolExecutor(14) as pool:
        complete = list(pool.map(oracle_evaluate, tasks))
    official = {str(p): file_sha(Path(p) / 'official_completion.json') for p in complete}
    atomic_json(OUT / 'official.json', dict(units=official, seal=file_sha(pin), wall=perf_counter()-start))
    by_direction, counts, effects = {}, {}, {}
    physical = []
    metrics = ('HOTA', 'DetA', 'AssA', 'DetRe', 'IDF1', 'IDSW', 'rows', 'TP50', 'FP50')
    error_max = 0
    for d, (_, target) in PAIRS.items():
        records = [r for r in units if r['pair'] == d]
        grouped = defaultdict(dict)
        by_direction[d], counts[d] = {}, {}
        for arm in ('PARENT', *ARMS):
            t = [r['parent'] if arm == 'PARENT' else next(a for a in r['tasks'] if a['method'] == arm+'_PERFECT')
                 for r in records]
            numbers, contributions, error = result(t)
            error_max = max(error, error_max)
            by_direction[d][arm] = numbers
            for name, weighted in contributions.items():
                key = name.rsplit('_c', 1)[0] if target == 'SportsMOT' else name
                grouped[key][arm] = grouped[key].get(arm, np.zeros((2, 19))) + weighted
            if arm != 'PARENT':
                total = Counter()
                groups = {name: defaultdict(Counter) for name in ('families', 'slices')}
                for r in records:
                    for key, value in r['stats'][arm].items():
                        if key in groups:
                            for label, row in value.items():
                                groups[key][label].update(row)
                        else:
                            total[key] += value
                counts[d][arm] = dict(total, **groups)
                physical.append([d, arm, *[total[k] for k in COUNT_FIELDS],
                                 total['incoming_true']-total['donated_true']])
        effects[d] = {k: intervals(grouped, 'PHYSICAL', k, target == 'KITTI-V2') for k in ARMS if k != 'PHYSICAL'}
    macro = {arm: float(np.mean([by_direction[d][arm]['HOTA'] for d in PAIRS])) for arm in ('PARENT', *ARMS)}
    gate = {arm: dict(coverage_wins=sum(counts[d]['PHYSICAL']['span_missed'] > counts[d][arm]['span_missed']
                 for d in PAIRS), delta=macro['PHYSICAL']-macro[arm]) for arm in ('SOURCE', 'DONOR')}
    passed = all(a['coverage_wins'] >= 4 and a['delta'] >= .3 for a in gate.values())
    output = dict(gate=gate, passed=passed, target_GT_use='isolated oracle diagnostics', GPU=0, new_calls=0,
                  plans=file_sha(plan_seal), oracle=file_sha(pin), official=file_sha(OUT/'official.json'),
                  macro=macro, metrics=by_direction, scope=counts, intervals=effects, max_error=error_max,
                  seconds=dict(plan=read(plan_seal)['wall'], oracle=oracle_seal['wall'],
                               official=read(OUT/'official.json')['wall']),
                  per_video=[dict(pair=r['pair'], video=r['video'], stats=r['stats']) for r in units])
    atomic_json(PUBLIC / (NAME+'.json'), output)
    sections = [
        '# 固定调用时钟下的独立物理提名',
        f'全 148 个方向–视频、3,506 条表达。全部 14,038 槽保持原视频、时刻、句子与视图类型。'
        f'所有 GT-free 计划通过独立前缀对齐且先封存。新增教师和 GPU 均为 0。晋级通过：{passed}。',
        table(['比较项', '漏选覆盖更高的方向数', '六向 ORACLE HOTA 差'],
              [[arm, z['coverage_wins'], z['delta']] for arm, z in gate.items()]),
        '## 完美当前回答的官方 TrackEval',
        '各臂只在实际查询当帧知道该候选的匹配真值。读出沿可见的同一轨迹延续最多 2.4 秒。'
        '这些是离线诊断。父方法保持已封存实际结果，场景中尚未取得新教师答复。',
        table(['方向', '方法', *metrics],
              [[d, arm, *[v[k] for k in metrics]] for d, arms in by_direction.items() for arm, v in arms.items()]),
        table(['方法', '六向宏平均 HOTA'], [[arm, z] for arm, z in macro.items()]),
        '## 实际可触及的真漏选与捐出的旧槽',
        table(['方向', '方法', *COUNT_FIELDS, '新真－捐出真'], physical),
        table(['方向', '属性', '原槽数', '实际替换', '新增真匹配', '捐出真匹配', '原流从未问的真匹配'],
              [[d, family, *z.values()] for d, arms in counts.items()
               for family, z in arms['PHYSICAL']['families'].items()]),
        table(['方向', '切面', '原槽数', '实际替换', '新增真匹配', '捐出真匹配', '原流从未问的真匹配'],
              [[d, label, *z.values()] for d, arms in counts.items()
               for label, z in arms['PHYSICAL']['slices'].items()]),
        '## 按视频聚类成对差与成本',
        table(['方向', 'PHYSICAL 减去', '差和区间'],
              [[d, arm, str(vals)] for d, e in effects.items() for arm, vals in e.items()]),
        f'计划、完美回答构造、官方评测墙钟分别为 {output["seconds"]["plan"]:.2f} / '
        f'{output["seconds"]["oracle"]:.2f} / {output["seconds"]["official"]:.2f} 秒。'
        f'官方 HOTA 独立复算最大差 {error_max:.12g}。真实替换视觉 token 与冷启动尚无本方法实测。',
        '[预登记](face_physical_nomination_protocol_20261202.md) · [机器表](face_physical_nomination_20261202.json)',
    ]
    (PUBLIC / (NAME+'.md')).write_text('\n\n'.join(sections) + '\n')
    print(gate, macro, passed, flush=True)


COUNT_FIELDS = ('slots', 'replacements', 'current_true', 'incoming_true', 'donated_true', 'never_asked',
                'never_asked_true', 'current_missed', 'span_missed', 'novel_span_missed',
                'parent_missed', 'recovered', 'lost', 'false_added', 'false_removed')


if __name__ == '__main__':
    arg = ArgumentParser()
    arg.add_argument('phase', choices=('contract', 'prepare', 'oracle', 'report'))
    globals()[arg.parse_args().phase]()
