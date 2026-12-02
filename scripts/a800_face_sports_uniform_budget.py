"""Evaluate the registered jersey readout on the sealed SportsMOT budget grid."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_sports_uniform_partition as partition
from scripts.a800_face_causal_pareto import OUT as PARETO, TAGS
from scripts.a800_face_measurement_tables import table

NAME = 'face_sports_uniform_budget_20261202'
OUT = partition.OUT.with_name(NAME)
REPORT = partition.REPORT.with_name(NAME)
gaze, read, write, sha = partition.gaze, partition.read, partition.write, partition.sha
sports = partition.workflow.sports


def replay_video(job):
    guard = gaze.generation_guard()
    video, items = job
    meta = gaze.subset_metadata(partition.TARGET, video)
    ids = {episode['expression_id']: i for i, episode in enumerate(meta['episodes'])}
    rules = partition.parsed([episode['query_text'] for episode in meta['episodes']])
    obs = np.asarray(meta['videos'][video]['observations'])
    measured = partition.chroma.Reader(dict(target=partition.TARGET, evaluated_video=video))
    np.testing.assert_array_equal(measured.obs, obs)
    times = measured.times[measured.index]
    assert (times <= obs[:, 0]).all()
    rows = []
    for task, parent_sha in items:
        direction, budget = task['pair'], task['method']
        parent = PARETO / 'units' / budget / direction / video
        pin = parent / 'sealed.json'
        old = read(pin)
        assert sha(pin) == parent_sha and old['task'] == task and not old['GT_open_attempts']
        assert not old['reference'] and sha(parent / 'actions.json') == old['book']
        path = OUT / 'units' / budget / direction / video
        marker = path / 'sealed.json'
        if marker.exists():
            reused = read(marker)
            assert reused['parent_sha'] == parent_sha and reused['colour_sha'] == measured.sha
            rows.append((str(marker), sha(marker)))
            continue
        base = gaze.mask_from_seal(Path(task['folder']), meta)
        history = defaultdict(list)
        answers = read(parent / 'actions.json')
        assert len(answers) == old['calls']
        for answer in answers:
            f = answer['frame_id']
            assert max(answer['causal_frames']) <= f
            history[ids[answer['query_id']], answer['track_id']].append((f,answer['probability']))
        fixed = sports.direct_cells(obs, len(ids), history)
        after, _ = partition.replay(obs, base, fixed, None, measured.hist, measured.index,
                                    times, None, rules, scene_only=True)
        np.testing.assert_array_equal(after[fixed], base[fixed])
        added, removed = int((after & ~base).sum()), int((base & ~after).sum())
        final = task
        if added or removed:
            folder = path / 'predictions'
            gaze.seal_mask(folder, meta, after.ravel(), target=partition.TARGET, model=gaze.PAIRS[direction][0],
                           method=budget+'_JERSEY', GT_open_attempts=len(guard))
            gaze.verify_predictions(folder)
            final = dict(task, method=budget+'_JERSEY', folder=str(folder))
        assert not guard
        write(marker, dict(parent=task, task=final, parent_sha=parent_sha, colour_sha=measured.sha,
              calls=old['calls'], tokens=old['cost']['tokens'], added=added, removed=removed,
              GT_open_attempts=0))
        rows.append((str(marker), sha(marker)))
    assert not guard and len(rows) == 8
    return rows


def generate():
    guard = gaze.generation_guard()
    source = PARETO / 'before_GT.json'
    data = read(source)
    assert not data['GT_open_attempts'] and len(data['tasks']) == 740
    grouped = defaultdict(list)
    for task in data['tasks']:
        direction, video, budget = task['pair'], task['video'], task['method']
        if direction in partition.SPORTS and budget != 'F25':
            path = PARETO / 'units' / budget / direction / video
            grouped[video].append((task, data['units'][str(path)]))
    assert len(grouped) == 45
    with ProcessPoolExecutor(max_workers=6) as pool:
        units = {path: pin for group in pool.map(replay_video, sorted(grouped.items())) for path,pin in group}
    tasks = [row['task'] for path in units if (row := read(Path(path)))['task'] != row['parent']]
    assert not guard and len(units) == 360
    write(OUT / 'before_GT.json', dict(source_sha=sha(source), units=units, tasks=tasks, GT_open_attempts=0))
    print(len(units), 'units checked,', len(tasks), 'changed masks sealed', flush=True)


def clustered(by_video):
    sums = defaultdict(lambda: np.zeros((2, 19)))
    for video, weights in by_video.items():
        sums[sports.recording(video)] += weights
    return np.stack([sums[key] for key in sorted(sums)])


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    start = OUT / 'before_GT.json'
    sealed = read(start)
    assert sealed['source_sha'] == sha(PARETO / 'before_GT.json') and not sealed['GT_open_attempts']
    groups = defaultdict(list)
    for name, pin in sealed['units'].items():
        path = Path(name)
        assert sha(path) == pin
        row = read(path)
        assert not row['GT_open_attempts']
        groups[row['parent']['pair'],row['parent']['method']].append(row)
    official_path = OUT / 'official.json'
    published = REPORT.with_suffix('.json')
    if official_path.exists():
        provenance = read(official_path)
        assert provenance['seal'] == sha(start)
        official = provenance['official']
    elif published.exists():
        old = read(published)
        assert old['seal'] == sha(start)
        official = old['official']
    else:
        official = evaluate_many(sealed['tasks'], max_workers=16, use_cache=False)
    assert official['evaluated_tasks'] == len(sealed['tasks']) and not official['cache_hits']
    for task in sealed['tasks']:
        folder = Path(task['folder'])
        result = read(folder / 'official_completion.json')
        assert result['prediction_seal_sha256'] == sha(folder / 'predictions_seal.json')
        assert result['detailed_sha256'] == sha(folder / 'results/pedestrian_detailed.csv')
        assert not result['official_episode_reuse']['cached']
    write(official_path, dict(seal=sha(start), official=official))
    original = read(partition.REPORT.with_suffix('.json'))
    fair_path = REPORT.with_name('face_sports_uniform_fair_20261202.json')
    fair_costs = read(fair_path)['costs']
    results = {}
    lines = []
    for direction in partition.SPORTS:
        results[direction] = {}
        for budget in TAGS:
            if budget == 'F25':
                kept = original['metrics'][direction]
                totals = Counter(fair_costs[direction]['P'])
                ledger = original['units'][direction]
                totals.update(added=sum(x['arms']['SCENE_SET']['added'] for x in ledger),
                              removed=sum(x['arms']['SCENE_SET']['dropped'] for x in ledger))
                base, revised = kept['full']['PARENT'], kept['full']['SCENE_SET']
                ci = kept['interval']['SCENE_SET']
            else:
                group = groups[direction,budget]
                assert len(group) == 45
                base, by_base, base_error = sports.result([x['parent'] for x in group])
                revised, by_revised, revised_error = sports.result([x['task'] for x in group])
                assert base_error == revised_error == 0
                a, b = clustered(by_base), clustered(by_revised)
                assert len(a) == len(b) == 13
                draw = np.random.RandomState(0).randint(len(a), size=(2000, len(a)))
                diff = sports.hota(b[draw].sum(1)) - sports.hota(a[draw].sum(1))
                ci = np.quantile(diff,[.025,.975]).tolist()
                totals = Counter()
                for x in group:
                    totals.update({key:x[key] for key in ('calls','tokens','added','removed')})
            delta = revised['HOTA'] - base['HOTA']
            results[direction][budget] = dict(parent=base, jersey=revised, interval=ci, delta=delta, totals=totals)
            lines.append([direction,budget,totals['calls'],totals['tokens'],base['HOTA'],revised['HOTA'],delta,
                          f'[{ci[0]:+.4f}, {ci[1]:+.4f}]',revised['DetA'],revised['AssA'],revised['IDF1'],
                          totals['added'],totals['removed']])
    write(REPORT.with_suffix('.json'),dict(results=results, seal=sha(start), official=official,
          F25_reference_sha256=sha(partition.REPORT.with_suffix('.json')),
          F25_cost_sha256=sha(fair_path), new_GPU=0, new_teacher=0))
    f10 = []
    for direction, budgets in results.items():
        low, standard = budgets['F10'], budgets['F25']
        f10.append([direction, low['totals']['calls'] / standard['totals']['calls'],
                    low['totals']['tokens'] / standard['totals']['tokens'],
                    low['jersey']['HOTA'] - standard['parent']['HOTA']])
    REPORT.with_suffix('.md').write_text('\n\n'.join((
        '# SportsMOT 相对队服读出的预算曲线',
        '同一方向、同一预算下复用已封存问答，新增调用为 0。'
        'F25 引用此前独立复评的 90 个单元。其余费用点共 360 个单元，覆盖全部 45 个剪辑和两方向。'
        '配对区间按 13 个原始录像聚类。新增预测在评测前封存，官评聚合误差为 0.0。',
        table(['方向','预算','已付费调用','视觉 token','原 HOTA','队服 HOTA','差值','95% CI','DetA','AssA','IDF1','增行','减行'],lines),
        table(['方向','F10/F25 调用比例','F10/F25 视觉 token 比例','增强 F10 较原 F25 HOTA'],f10),
        '两方向的 EARLY 和 F25 实际调用相同，HOTA 也相同。在这两个方向没有观察到早停节省。',
        '这是固定问答下的 DEV 解码复评。同信息强对照的全 SportsMOT 复评对应 F25。'
        ' [强对照](face_sports_uniform_fair_20261202.md)',
        f'[事前登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print([(r[:7]) for r in lines], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('step', choices=('generate','evaluate'))
    globals()[parser.parse_args().step]()
