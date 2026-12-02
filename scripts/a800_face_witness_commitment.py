"""Test the causal scope and identity of writes induced by frozen-teacher retiming."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_active_witness_full as source
from scripts.a800_face_measurement_tables import table

NAME = 'face_witness_commitment_20261203'
OUT = source.OUT.with_name(NAME)
PUBLIC = source.pilot.PUBLIC
gaze, read, sha, write = source.gaze, source.read, source.sha, source.write
ARMS = {'SCOPE': 'WITNESS1', 'SWAP': 'WITNESS1', 'OVERLAY': 'FORMAL', 'FORMAL_SWAP': 'FORMAL'}
SCOPES = ('cross_pair', 'withdrawn', 'answered')


def swaps(roster, effect, signs, score, tracks):
    """Pair high-margin additions with low-margin removals at exactly fixed count."""
    proposal = roster.copy()
    compatible = (effect != 0) & ((effect > 0) != roster) & (signs != -effect)
    for q in np.flatnonzero(compatible.any(axis=1)):
        add = np.flatnonzero(compatible[q] & (effect[q] > 0))
        remove = np.flatnonzero(compatible[q] & (effect[q] < 0))
        backed_add = signs[q, add] > 0
        backed_remove = signs[q, remove] < 0
        add = add[np.lexsort((tracks[add], -score[q, add], ~backed_add))]
        remove = remove[np.lexsort((tracks[remove], score[q, remove], ~backed_remove))]
        n = min(len(add), len(remove))
        pairs = (signs[q, add[:n]] > 0) | (signs[q, remove[:n]] < 0)
        proposal[q, add[:n][pairs]] = True
        proposal[q, remove[:n][pairs]] = False
    assert np.array_equal(roster.sum(1), proposal.sum(1))
    return proposal


def replay(obs, fixed, active, formal, margin, events):
    """A query-track proof is readable only after the reply and during visibility."""
    tracks, columns = np.unique(obs[:, 1], return_inverse=True)
    used = {int(t): i for i, t in enumerate(tracks)}
    last = np.full(len(tracks), -2, dtype=int)
    kind = np.zeros((len(fixed), len(tracks)), dtype=np.uint8)
    sign = np.zeros_like(kind, dtype=np.int8)
    scope = np.zeros_like(fixed, dtype=np.uint8)
    masks = {name: (fixed if base == 'WITNESS1' else formal).copy() for name, base in ARMS.items()}
    for frame, ix in gaze.by_frame(obs).items():
        t = int(frame)
        cols = columns[ix]
        reset = cols[last[cols] != t - 1]
        kind[:, reset] = 0
        sign[:, reset] = 0
        scope[:, ix] = kind[:, cols]
        base = fixed[:, ix]
        other = active[:, ix]
        anchor = formal[:, ix]
        effect = other.astype(np.int8) - base
        masks['SCOPE'][:, ix] = np.where(kind[:, cols] > 0, other, base)
        masks['OVERLAY'][:, ix] = np.where(effect != 0, other, anchor)
        if effect.any():
            signs = sign[:, cols]
            masks['SWAP'][:, ix] = swaps(base, effect, signs, margin[:, ix], tracks[cols])
            masks['FORMAL_SWAP'][:, ix] = swaps(anchor, effect, signs, margin[:, ix], tracks[cols])
        last[cols] = t
        for q, track, answer in events.get(t, ()):
            col = used[track]
            assert last[col] == t
            if answer is None:
                kind[q, col] = max(kind[q, col], 1)
            else:
                kind[q, col] = 2
                sign[q, col] = 1 if answer >= .8 else -1 if answer <= .2 else 0
    return masks, scope


def contract():
    obs = np.array([[0, 10], [0, 20], [1, 10], [1, 20], [3, 10], [3, 20]])
    base = np.array([[True, False] * 3])
    events = {0: [(0, 20, .9), (0, 10, None)], 3: [(0, 10, .1)]}
    streams = (base, ~base, base, np.zeros_like(base, dtype=float))
    masks, scope = replay(obs, *streams, events)
    np.testing.assert_array_equal(scope, [[0, 0, 1, 2, 0, 0]])
    np.testing.assert_array_equal(masks['SWAP'], [[True, False, False, True, True, False]])
    np.testing.assert_array_equal(masks['SCOPE'], masks['FORMAL_SWAP'])
    short, join = replay(obs[:4], *(a[:, :4] for a in streams), {0: events[0]})
    assert all(np.array_equal(short[a], masks[a][:, :4]) for a in ARMS)
    np.testing.assert_array_equal(join, scope[:, :4])
    # A large native margin cannot overrule direct contrary evidence.
    roster = np.array([[True, False, False, False]])
    effect = np.array([[-1, 1, 1, 1]])
    sign = np.array([[0, -1, 1, 1]])
    result = swaps(roster, effect, sign, np.array([[.1, 1., .5, .5]]), np.array([1, 2, 4, 3]))
    np.testing.assert_array_equal(result, [[False, False, False, True]])
    # Formal agreement with a positive proposal cannot create an extra removal.
    np.testing.assert_array_equal(swaps(result, effect, sign, np.zeros_like(sign), np.arange(4)),
                                  [[False, False, False, True]])
    print('PASS previous reply only, visibility reset, signed exclusions, same count, tie and prefix', flush=True)


def prepared():
    from flex_uda.a100.runtime import ROOT, relocate

    guard = gaze.generation_guard()
    margins = read(ROOT/'results/multidomain_generality/margin_paths.json')
    scores = {}
    for d, (model, target) in gaze.PAIRS.items():
        item = next(r for r in margins['files'] if r['target'] == target and r['model'] == model
                    and r['coverage'] == 'complete')
        file = relocate(item['path'])
        assert sha(file) == item['sha256']
        scores[d] = dict(path=str(file), sha256=item['sha256'])
    master = source.OUT/'comparison_master.json'
    previous = read(master)
    proof = read(PUBLIC/(source.NAME+'_COMPARISON.json'))
    assert proof['seal'] == sha(master) and previous['records'] == 296 and not previous['GT_open_attempts']
    oldplan = source.OUT/'comparison_plan.json'
    assert sha(oldplan) == previous['plan']
    roster = {(old['case']['pair'], old['case']['evaluated_video']): old for old in read(oldplan)['rows']}
    inputs = {}
    for file, digest in previous['units'].items():
        path = Path(file)
        assert sha(path) == digest
        task = read(path)['task']
        inputs.setdefault((task['pair'], task['video']), {})[task['method']] = [file, digest]
    assert set(inputs) == set(roster) and len(roster) == 148 and not guard
    rows = [dict(pair=d, video=v, providers=inputs[d, v], formal=r['formal'],
                 formal_sha=r['formal_sha'], episodes=r['episodes']) for (d, v), r in sorted(roster.items())]
    assert sum(row['episodes'] for row in rows) == 3506
    path = OUT/'plan.json'
    plan = dict(source=sha(master), protocol=sha(PUBLIC/(NAME+'_PROTOCOL.md')), scores=scores, rows=rows, GT_open_attempts=0)
    if path.exists():
        assert read(path) == plan
    else:
        write(path, plan)
    return plan


def masks_at(job, meta):
    base = {}
    for arm, (file, h) in job['providers'].items():
        path = Path(file)
        rec = read(path)
        assert sha(path) == h and not rec['GT_open_attempts']
        assert all(sha(path.parent/k) == v for k, v in rec['files'].items())
        base[arm] = gaze.mask_from_seal(Path(rec['task']['folder']), meta)
    path = Path(job['formal']['folder'])
    assert sha(path/'predictions_seal.json') == job['formal_sha']
    base['FORMAL'] = gaze.mask_from_seal(path, meta)
    return base


def journal(job, meta):
    path = Path(job['providers']['RETIME'][0]).parent
    qids = {q['expression_id']: i for i, q in enumerate(meta['episodes'])}
    events = defaultdict(list)
    for ticket in read(path/'tickets.json'):
        withdrawn = ticket['request']
        t = ticket['released']
        assert t == withdrawn['frame_id']
        events[t].append((qids[withdrawn['query_id']], withdrawn['track_id'], None))
    for item in read(path/'fresh.json'):
        request = item['request']
        events[request['frame_id']].append((qids[request['query_id']], request['track_id'], item['probability']))
    return events


def generate_unit(job):
    guard = gaze.generation_guard()
    d, video = job['pair'], job['video']
    model, target = gaze.PAIRS[d]
    output = OUT/'videos'/d/video
    path = output/'sealed.json'
    registration = sha(OUT/'plan.json')
    if path.exists():
        proof = read(path)
        assert proof['registration'] == registration and not proof['GT_open_attempts']
        assert all(sha(output/f) == h for f, h in proof['files'].items())
        return str(path), sha(path)
    meta = gaze.subset_metadata(target, video)
    obs = np.asarray(meta['videos'][video]['observations'])
    base = masks_at(job, meta)
    events = journal(job, meta)
    reference_ep = [e for e in gaze.metadata(target)['episodes'] if e['video_id'] == video]
    assert [e['expression_id'] for e in reference_ep] == [e['expression_id'] for e in meta['episodes']]
    assert len(reference_ep) == job['episodes']
    bank = gaze.margin_bank(target, model)
    m = np.stack([bank[e['start']:e['stop']] for e in reference_ep])
    assert m.shape == base['WITNESS1'].shape
    streams = (base['WITNESS1'], base['RETIME'], base['FORMAL'], m)
    arms, scope = replay(obs, *streams, events)
    cutoff = int((obs[0, 0]+obs[-1, 0])//2)
    prefix = obs[:, 0] <= cutoff
    short, scope_short = replay(obs[prefix], *(a[:, prefix] for a in streams),
                                {t: v for t, v in events.items() if t <= cutoff})
    assert all(np.array_equal(arms[a][:, prefix], short[a]) for a in ARMS)
    np.testing.assert_array_equal(scope[:, prefix], scope_short)
    output.mkdir(parents=True, exist_ok=True)
    f = output/'scope.npz'
    np.savez_compressed(f, categories=scope)
    assert not guard
    tasks, files, changes = {}, {f.name: sha(f)}, {}
    for name, value in arms.items():
        folder = output/name
        gaze.seal_mask(folder, meta, value.ravel(), target=target, model=model, method=name, GT_open_attempts=0)
        gaze.verify_predictions(folder)
        seal = folder/'predictions_seal.json'
        files[str(seal.relative_to(output))] = sha(seal)
        tasks[name] = dict(pair=d, video=video, method=name, folder=str(folder))
        delta = value.astype(np.int8)-base[ARMS[name]]
        sums = np.stack([delta[:, i].sum(1) for i in gaze.by_frame(obs).values()])
        changes[name] = dict(added=int((delta > 0).sum()), removed=int((delta < 0).sum()),
                             counts_changed=int(np.count_nonzero(sums)))
        if name.endswith('SWAP'):
            assert changes[name]['counts_changed'] == 0
    assert not guard
    write(path, dict(registration=registration, tasks=tasks, files=files, changes=changes,
                     episodes=job['episodes'], GT_open_attempts=0))
    return str(path), sha(path)


def generate():
    plan = prepared()
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_unit, plan['rows']))
    assert len(units) == 148
    write(OUT/'before_GT.json', dict(plan=sha(OUT/'plan.json'), units=units, GT_open_attempts=0,
                                     parallel_seconds=perf_counter()-start))
    print('SEALED 592 prediction folders', flush=True)


def attribution(job, receipt):
    from scripts.a800_face_proxy_risk import truth

    _, target = gaze.PAIRS[job['pair']]
    video = job['video']
    meta = gaze.subset_metadata(target, video)
    base = masks_at(job, meta)
    with np.load(receipt.parent/'scope.npz') as data:
        scope = data['categories']
    labels = truth(meta, target, video)
    added = base['RETIME'] & ~base['WITNESS1']
    removed = ~base['RETIME'] & base['WITNESS1']
    return {label: dict(true_added=int((inside & added & labels).sum()),
                        false_added=int((inside & added & ~labels).sum()),
                        true_removed=int((inside & removed & labels).sum()),
                        false_removed=int((inside & removed & ~labels).sum()))
            for index, label in enumerate(SCOPES) for inside in [scope == index]}


def evaluate():
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_local_evidence_report import intervals
    from scripts.a800_face_paired_live import recording
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    plan = OUT/'plan.json'
    mark = OUT/'before_GT.json'
    master = read(mark)
    assert not master['GT_open_attempts'] and sha(plan) == master['plan'] and len(master['units']) == 148
    tasks = []
    units = []
    for job in read(plan)['rows']:
        path = OUT/'videos'/job['pair']/job['video']/'sealed.json'
        rec = read(path)
        assert sha(path) == master['units'][str(path)] and not rec['GT_open_attempts']
        assert all(sha(path.parent/f) == h for f, h in rec['files'].items())
        tasks.extend(rec['tasks'].values())
        units.append((job, path, rec))

    official_path = OUT/'official.json'
    if not official_path.exists():
        results = evaluate_many(tasks, max_workers=22, use_cache=False)
        assert results['evaluated_tasks'] == 592 and results['cache_hits'] == 0
        write(official_path, dict(seal=sha(mark), official=results))
    official = read(official_path)
    assert official['seal'] == sha(mark)

    metric, stats, changes = {}, {}, {}
    counts = defaultdict(lambda: defaultdict(Counter))
    for d, (_, target) in gaze.PAIRS.items():
        arm_tasks = defaultdict(list)
        edits = defaultdict(Counter)
        for job, path, rec in units:
            if job['pair'] != d:
                continue
            for label, value in attribution(job, path).items():
                counts[d][label].update(value)
            for name, t in rec['tasks'].items():
                arm_tasks[name].append(t)
                edits[name].update(rec['changes'][name])
            for name, (file, _) in job['providers'].items():
                arm_tasks[name].append(read(Path(file))['task'])
            arm_tasks['FORMAL'].append(job['formal'])
        metric[d] = {}
        clusters = defaultdict(dict)
        for name, settings in arm_tasks.items():
            metric[d][name], video_values, error = result(settings)
            assert error == 0
            for video, value in video_values.items():
                key = recording(video) if target == 'SportsMOT' else video
                clusters[key][name] = clusters[key].get(name, 0) + value
        stats[d] = {a: intervals(clusters, a, b, target == 'KITTI-V2') for a, b in ARMS.items()}
        changes[d] = edits
    macro = {arm: float(np.mean([m[arm]['HOTA'] for m in metric.values()])) for arm in metric['C1']}
    for name in ('WITNESS1', 'RETIME', 'FORMAL'):
        prior = read(PUBLIC/(source.NAME+'_COMPARISON.json'))
        assert abs(prior['macro'][name]-macro[name]) < 1e-9
    deltas = [s['FORMAL_SWAP']['delta'] for s in stats.values()]
    advance = bool(macro['FORMAL_SWAP']-macro['FORMAL'] >= .10 and min(deltas) >= -.10
                   and all(stats[d]['FORMAL_SWAP']['delta'] > 0 for d in ('C3', 'C4')))
    report = PUBLIC/NAME
    write(report.with_suffix('.json'), dict(source=sha(mark), official=official['official'], metrics=metric,
        macro=macro, effects=stats, changes=changes, attribution=counts, advance=advance,
        GT_open_attempts=0, replay_wall=master['parallel_seconds'], new_teacher_calls=0))
    report.with_suffix('.md').write_text(
        '# 主动见证写入范围与身份交换\n\n'
        f'全六方向 148 单元、3,506 条表达。592 套预测封存后官评，HOTA 复算误差为 0.0。'
        f'生成 GT 打开 0 次。已有两臂答复复用，新 GPU 前向为 0。并行重放 {master["parallel_seconds"]:.2f} 秒。'
        '本轮是官方 Val 上的 DEV 诊断。\n\n'
        +table(['方案', '六向宏 HOTA'], list(macro.items()))+'\n\n'
        +table(['方向', '方案', 'HOTA', 'DetA', 'AssA', 'IDF1', 'TP50', 'FP50', '较锚 HOTA', '95% 区间'],
            [[d, a, *[m[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50')],
              stats[d].get(a, {}).get('delta'), stats[d].get(a, {}).get('ci95')]
             for d, models in metric.items() for a, m in models.items()])+'\n\n'
        +table(['方向','方案','新增行','删除行','改变人数的帧句'],
            [[d, a, val['added'], val['removed'], val['counts_changed']]
             for d, group in changes.items() for a, val in group.items()])+'\n\n'
        +table(['方向','仅相对固定时钟','正确新增','错误新增','错误删除','正确删除'],
            [[d, label, val['true_added'], val['false_added'], val['true_removed'], val['false_removed']]
             for d, group in counts.items() for label, val in group.items()])+'\n\n'
        +f'进入额外同预算实测的预登记门槛为 {advance}。原事件账本与正式组合继续单列。\n\n'
        +f'[预登记]({NAME}_PROTOCOL.md) · [实测原答复]({source.NAME}_COMPARISON.md)\n',
        encoding='utf-8')
    print(macro, advance, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().phase]()
