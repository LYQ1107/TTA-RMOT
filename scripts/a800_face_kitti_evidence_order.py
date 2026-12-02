"""Compare KITTI candidate ordering at fixed counts with current fact and scope evidence."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_add_persistence as persistence
from scripts import a800_face_kitti_compound_fair as baseline
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_evidence_order_20261203'
OUT = baseline.OUT.with_name(NAME)
full, fair, compound = baseline.full, baseline.fair, baseline.compound
gaze, read, sha, write = full.gaze, full.read, full.sha, full.write
ARMS = ('FACT', 'CUES', 'COMBINED', 'FLIPPED')
POOL = 'NEAR_FACE_POOLED'
RANK = 'MAIN_AT_' + POOL
ZERO = 'MAIN'


def facts(texts, half_base, side, kinds, moving):
    evidence = np.zeros(half_base.shape, np.int8)
    typed = np.isin(kinds, (1, 2))
    for q, (kind, desired) in enumerate(compound.half.scope(texts)):
        if kind:
            negative = (side == -desired) | (typed & (kinds != kind))
            positive = (side == desired) & (kinds == kind)
            evidence[q] = positive.astype(np.int8) - negative.astype(np.int8)
    for q, (kind, desired, siblings, stationary, vehicle_motion) in compound.clauses(texts).items():
        known_motion = moving if stationary else np.zeros_like(moving)
        negative = (side == -desired) | (typed & (kinds != kind)) | known_motion
        enough = half_base[siblings].all(0) if siblings else np.zeros_like(moving)
        positive = ~negative & (side == desired) & (kinds == kind) & (enough | (moving & vehicle_motion))
        evidence[q] = positive.astype(np.int8) - negative.astype(np.int8)
    return evidence


def rank_masks(obs, anchor, score, factual, cues, locked):
    out = {name: anchor.copy() for name in ARMS}
    for ix in gaze.by_frame(obs).values():
        applicable = ~(locked[:, ix].all(1) | anchor[:, ix].all(1) | (~anchor[:, ix]).all(1))
        qs = np.flatnonzero(applicable)
        if not len(qs):
            continue
        rect = np.ix_(qs, ix)
        active = anchor[rect]
        fixed = locked[rect]
        ordering = score[rect]
        fact = factual[rect]
        vote = cues[rect]
        size = (active & ~fixed).sum(1)
        for name, f, v in zip(ARMS, (fact, 0, fact, -fact), (0, vote, vote, vote), strict=True):
            shape = active.shape
            rank = np.lexsort((np.broadcast_to(ix, shape), -ordering, ~active,
                               -np.broadcast_to(v, shape), -np.broadcast_to(f, shape), fixed), axis=1)
            chosen = np.zeros_like(active)
            np.put_along_axis(chosen, rank, np.arange(len(ix))[None, :] < size[:, None], axis=1)
            selected = np.where(fixed, active, chosen)
            np.testing.assert_array_equal(selected.sum(1), active.sum(1))
            out[name][rect] = selected
    return out


def contract():
    obs = np.array([[1, 3], [1, 4], [1, 9], [2, 3], [2, 4], [2, 9]])
    anchor = np.array([[True, False, True, False, True, False]])
    locked = np.array([[True, False, False, False, False, False]])
    fact = np.array([[-1, 1, 0, 0, -1, 1]])
    cues = np.array([[0, 2, 1, 2, 1, 0]])
    score = np.arange(6)[None, :]
    ranks = rank_masks(obs, anchor, score, fact, cues, locked)
    np.testing.assert_array_equal(ranks['COMBINED'], [[True, True, False, False, False, True]])
    np.testing.assert_array_equal(ranks['FLIPPED'], anchor)
    for mask in rank_masks(obs, anchor, score, fact*0, cues*0, locked).values():
        np.testing.assert_array_equal(mask, anchor)
    observed = facts(['cars on the left', 'white cars on the right', 'white cars'], np.ones_like(np.tile(anchor, (3, 1))),
                     np.array([-1, 0, 1, -1, 0, 1]), np.array([1, 0, 1, 1, 2, 1]), np.zeros(6, bool))
    np.testing.assert_array_equal(observed[:2], [[1, 0, -1, 1, -1, -1], [-1, 0, 1, -1, -1, 1]])
    print('PASS factual direction, unknown states, protected citations and exact counts', flush=True)


def prepare_one(args):
    registered, previous, parent, projection_pins, half_pins, kd_pins, offer = args
    guard = gaze.generation_guard()
    start = perf_counter()
    d, v = previous['address']
    root = OUT/d/v
    persistence.BOOK = 'P'
    md, obs, _, supports, _, score, _, _, _, _, _, digest = persistence.inputs(registered, separate_support=True)
    direct, fold = supports
    ids = {e['expression_id']: i for i, e in enumerate(md['episodes'])}
    texts = [e['query_text'] for e in md['episodes']]
    side, kinds, moving, motion = compound.witnesses(v, md['videos'][v], obs)

    def stored(task, pins):
        folder = Path(task['folder'])
        assert sha(folder/'predictions_seal.json') == pins[str(folder)]
        return gaze.mask_from_seal(folder, md)

    reference = {a['method']: a for a in (*previous['tasks'], *previous['refs'])}
    chosen = {key: stored(reference[key], projection_pins) for key in (ZERO, RANK, POOL)}
    half = stored(parent['parent'], half_pins)
    src = full.independent.OUT/'units'/d/v/'sealed.json'
    original = read(src)
    book = Path(original['book'])
    assert sha(book) == original['answers_sha'] == digest and not original['GT_open_attempts']
    main_paid = fair.paid_mask(read(book), obs, ids)
    expected, _ = compound.decode(half, main_paid, side, kinds, moving, compound.clauses(texts))
    np.testing.assert_array_equal(expected['FACTOR'], chosen[ZERO])
    tag = offer['views']['FACE']['tag']
    other = baseline.budget.kd.OUT/'units'/tag/d/v
    assert sha(other/'sealed.json') == kd_pins[str(other)]
    control = read(other/'sealed.json')
    receipt = control['outputs']['FACE']
    replies = other/'FACE'/'answers.json'
    assert sha(replies) == receipt['answers_sha'] and not control['GT_open_attempts']
    control_paid = fair.paid_mask(read(replies), obs, ids, control=True)
    protected = main_paid | control_paid
    factual = facts(texts, half, side, kinds, moving)
    cues = direct.astype(np.int8) + fold.astype(np.int8)
    # A prefix cut leaves geometric facts and anchored order unchanged for emitted frames.
    limit = obs[:, 0] <= (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    preview_facts = facts(texts, half[:, limit], side[limit], kinds[limit], moving[limit])
    np.testing.assert_array_equal(preview_facts, factual[:, limit])
    tasks = []
    for suffix, mask, locked in (('', chosen[ZERO], main_paid), ('_AT_POOL', chosen[RANK], protected)):
        edits = rank_masks(obs, mask, score, factual, cues, locked)
        short = rank_masks(obs[limit], mask[:, limit], score[:, limit], preview_facts, cues[:, limit], locked[:, limit])
        for name, z in edits.items():
            np.testing.assert_array_equal(z[:, limit], short[name])
            np.testing.assert_array_equal(z[locked], mask[locked])
            assert not guard
            label = name + suffix
            tasks.append(full.publish_prediction(root/label, md, z, d, label))
    trace = root/'cues.npz'
    np.savez_compressed(trace, facts=factual, cues=cues, protected=protected, support=direct.astype(np.int8)+2*fold)
    assert not guard
    pins = {}
    for t in tasks:
        folder = Path(t['folder'])
        gaze.verify_predictions(folder)
        pins[str(folder)] = sha(folder/'predictions_seal.json')
    return dict(address=[d, v], tasks=tasks, references={a: reference[a] for a in (ZERO, RANK, POOL, POOL+'_AT_MAIN')},
                pins=pins, trace=sha(trace), motion=motion, prefix_checks=len(tasks),
                calls=original['calls'], seconds=perf_counter()-start, GT_open_attempts=0)


def generate():
    guard = gaze.generation_guard()
    contract()
    base = baseline.OUT/'before_GT.json'
    old = read(base)
    assert all(sha(Path(p)) == h for p, h in old['sources'].items()) and not old['GT_open_attempts']
    halves = read(compound.half.OUT/'before_GT.json')
    factors = read(compound.OUT/'before_GT.json')
    offers = read(baseline.budget.OUT/'before_score.json')
    kd = read(baseline.budget.kd.OUT/'before_GT.json')
    assert not any(a['GT_open_attempts'] for a in (halves, factors, offers, kd))
    formula = {(u['parent']['pair'], u['parent']['video']): u for u in factors['units']}
    offer = {(u['direction'], u['video']): u for u in offers['units']}
    registered = {(x['unit']['case']['pair'], x['unit']['case']['evaluated_video']): x
                  for x in persistence.joint.fixed.registration()}
    pins = {**old['pins'], **factors['pins']}
    pairs = ((tuple(u['address']), u) for u in old['units'])
    jobs = [(registered[k], u, formula[k], pins, halves['pins'], kd['units'], offer[k]) for k, u in pairs]
    with ProcessPoolExecutor(8) as pool:
        result = list(pool.map(prepare_one, jobs))
    tasks = [t for u in result for t in u['tasks']]
    pins = {f: h for u in result for f, h in u['pins'].items()}
    assert len(result) == 8 and len(tasks) == len(pins) == 64 and not guard
    write(OUT/'before_GT.json', dict(units=result, predictions=pins, tasks=tasks, parent=sha(base), GT_open_attempts=0))
    print('SEALED 64 KITTI masks before GT', flush=True)


def diagnostic(unit):
    from scripts.a800_face_proxy_risk import truth

    d, v = unit['address']
    md = gaze.subset_metadata('KITTI-V2', v)
    y = truth(md, 'KITTI-V2', v)
    path = OUT/d/v/'cues.npz'
    assert sha(path) == unit['trace']
    with np.load(path) as z:
        factual, support, paid = (z[k] for k in ('facts', 'support', 'protected'))
    parent, ranked, pool = (gaze.mask_from_seal(Path(unit['references'][k]['folder']), md) for k in (ZERO, RANK, POOL))
    # Count errors and the cases uniquely selected by the pooled control.
    channels = [ranked & ~y, ~ranked & y, pool & ~y & ~ranked, pool & y & ~ranked]
    code = ((support.astype(int)*3 + factual + 1)*2 + paid)*2 + parent
    tallies = np.stack([np.bincount(code[g], minlength=48) for g in channels])
    changes = {}
    for t in unit['tasks']:
        changed = gaze.mask_from_seal(Path(t['folder']), md)
        before = ranked if t['method'].endswith('_AT_POOL') else parent
        add, drop = changed & ~before, before & ~changed
        changes[t['method']] = [int(x.sum()) for x in (add & y, add & ~y, drop & y, drop & ~y)]
    return dict(error_counts=tallies.reshape(4,4,3,2,2).tolist(), changes=changes)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    path = OUT/'before_GT.json'
    data = read(path)
    base = baseline.OUT/'before_GT.json'
    assert data['parent'] == sha(base) and not data['GT_open_attempts']
    assert all(sha(Path(p)/'predictions_seal.json') == h for p, h in data['predictions'].items())
    old = read(base)
    assert all(sha(Path(p)) == h for p, h in old['sources'].items())
    pins = {**old['pins'], **read(compound.OUT/'before_GT.json')['pins']}
    for unit in data['units']:
        assert all(sha(Path(t['folder'])/'predictions_seal.json') == pins[t['folder']] for t in unit['references'].values())
    official = evaluate_many(data['tasks'], max_workers=22, use_cache=False)
    assert official['evaluated_tasks'] == 64 and not official['cache_hits']
    with ProcessPoolExecutor(8) as pool:
        units = dict(zip(('/'.join(u['address']) for u in data['units']), pool.map(diagnostic, data['units']), strict=True))
    groups = defaultdict(lambda: defaultdict(list))
    for u in data['units']:
        for t in (*u['references'].values(), *u['tasks']):
            groups[t['pair']][t['method']].append(t)
    deltas, metrics, rows, summaries, errors = {}, {}, [], [], []
    for d, arms in sorted(groups.items()):
        metrics[d] = values = {}
        selected = [v for k, v in units.items() if k.startswith(d+'/')]
        totals = np.asarray([v['error_counts'] for v in selected]).sum(0)
        for j, name in enumerate(('P@O误选','P@O漏选','仅池化选中且为误选','仅池化选中且为真')):
            x = totals[j]
            errors.append([d,name,int(x.sum()),*x.sum(axis=(1,2,3)).tolist(),*x.sum(axis=(0,2,3)).tolist(),
                           int(x[:,:,1,:].sum()),int(x[:,:,:,1].sum())])
        for label, tasks in arms.items():
            result, _, err = full.run.cold.result(tasks)
            assert len(tasks) == 4 and err == 0
            values[label] = result
            rows.append([d,label,*[result[k] for k in ('HOTA','DetA','AssA','DetRe','TP50','FP50')]])
            if label in selected[0]['changes']:
                n = np.asarray([u['changes'][label] for u in selected]).sum(0)
                summaries.append([d,label,*n.tolist()])
        h = {k: v['HOTA'] for k, v in values.items()}
        deltas[d] = dict(native=h['COMBINED']-h[ZERO], at_pool=h['COMBINED_AT_POOL']-h[RANK],
                         actual_vs_pool=h['COMBINED_AT_POOL']-h[POOL],
                         over_flipped=h['COMBINED']-h['FLIPPED'],
                         over_flipped_pool=h['COMBINED_AT_POOL']-h['FLIPPED_AT_POOL'])
    passed = all(min(v[k] for k in ('native','at_pool','over_flipped','over_flipped_pool')) > 0 for v in deltas.values())
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'), dict(seal=sha(path), official=official, deltas=deltas, metrics=metrics, units=units,
                                      passed=passed, GT_open_attempts=0, prefix_checks=sum(u['prefix_checks'] for u in data['units'])))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 固定人数的证据排序和错漏',
        'C2、C5 各覆盖四个 KITTI 视频。64 份预测先封存再无缓存官评，HOTA 复算误差为 0.0。'
        '64 个几何和排序前缀、固定逐帧逐句人数与已付费后续行均通过。生成 GT、额外 GPU 与教师调用均为 0。',
        f"复评门槛{'通过' if passed else '未通过'}。",
        table(['方向','COMBINED 原生差','COMBINED 固定池化人数差','较池化差','原生较反向证据','固定人数较反向证据'],
              [[d,*v.values()] for d,v in deltas.items()]),
        table(['方向','读出','HOTA','DetA','AssA','DetRe','TP50','FP50'],rows),
        table(['方向','预测集合','行数','两路均不支持','仅直接','仅留出','两路都支持','物理反证','证据未定','物理正证','受保护','主原生已选'],errors),
        'P@O 漏选包含该帧没有池化名额的匹配候选。仅池化选中子集可用于定位两方法在相同人数下的实际竞争。'
        '此处真候选按封存的一对一匹配定义，与 TrackEval 重新匹配所得 TP50 的计数可能不同。',
        table(['方向','读出','新选真候选','新选误选','去掉真候选','去掉误选'],summaries),
        f"归档生成 {sum(u['seconds'] for u in data['units']):.3f} 进程秒，官评 {official['total_wall_seconds']:.3f} 秒。全部为开发数据。",
        f'[预登记]({NAME}_PROTOCOL.md) · [原同信息对照]({baseline.NAME}.md)'
    ))+'\n', encoding='utf-8')
    print(deltas, passed, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('phase', choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().phase]()
