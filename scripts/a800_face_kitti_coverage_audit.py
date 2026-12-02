"""Locate missed KITTI candidate evidence against sealed paid clocks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_complementary_side as side
from scripts import a800_face_kitti_joint_clock as joint
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_observable_clock import blocks

NAME = 'face_kitti_coverage_audit_20261202'
OUT = joint.OUT.with_name(NAME)
REPORT = joint.REPORT.with_name(NAME)
gaze, read, write, sha = joint.gaze, joint.read, joint.write, joint.sha
BOOKS = ('P', 'STATIC', 'FEEDBACK')
BINS = ('before_route', 'unasked', 'no_only', 'yes_seen')


def coverage(obs, routes, clock, asked, yes, missed, true, source_margin):
    available = np.zeros_like(missed)
    paid = np.zeros_like(missed)
    positive = np.zeros_like(missed)
    selected_source = source_margin > 0
    for q, route in enumerate(routes):
        available[q] = np.isin(obs[:, 0], sorted(clock[route]))
    paid[tuple(asked.T)] = True
    positive[tuple(asked[yes].T)] = True
    assert (available[paid]).all()
    account = Counter(all_missed=int(missed.sum()), slot_missed=int((missed & available).sum()),
                      slot_missed_source_positive=int((missed & available & selected_source).sum()))
    run_rows = Counter(calls=len(asked))
    for ix in blocks(obs)[0]:
        a = np.logical_or.accumulate(available[:, ix], axis=1)
        b = np.logical_or.accumulate(paid[:, ix], axis=1)
        c = np.logical_or.accumulate(positive[:, ix], axis=1)
        m = missed[:, ix]
        account['before_route'] += int((m & ~a).sum())
        account['unasked'] += int((m & a & ~b).sum())
        account['no_only'] += int((m & b & ~c).sum())
        account['yes_seen'] += int((m & c).sum())
        eligible = (m & a).any(axis=1)
        target = true[:, ix]
        asked_here = paid[:, ix]
        true_selected = asked_here & target
        counts = asked_here.cumsum(axis=1)
        run_rows['missed_runs'] += int(m.any(axis=1).sum())
        run_rows['eligible_runs'] += int(eligible.sum())
        run_rows['eligible_runs_asked'] += int((eligible & asked_here.any(axis=1)).sum())
        run_rows['runs_queried'] += int(asked_here.any(axis=1).sum())
        run_rows['runs_queried_positive_now'] += int(true_selected.any(axis=1).sum())
        run_rows['first_asks_true'] += int((true_selected & (counts == 1)).sum())
        run_rows['later_asks_true'] += int((true_selected & (counts > 1)).sum())
        run_rows['first_asks_missed'] += int((true_selected & m & (counts == 1)).sum())
        run_rows['later_asks_missed'] += int((true_selected & m & (counts > 1)).sum())
    assert account['all_missed'] == sum(account[k] for k in BINS)
    return dict(rows=account, runs=run_rows)


def contract():
    obs = np.array([[1, 7], [2, 7], [3, 7], [4, 7], [6, 7], [6, 9]])
    yes = np.array([False, True])
    asked = np.array([[0, 2], [0, 3]])
    v = np.ones((1, len(obs)), dtype=bool)
    t = coverage(obs, ['r'], {'r': {2, 3, 4, 6}}, asked, yes, v, v, v)
    assert [t['rows'][k] for k in BINS] == [1, 3, 1, 1]
    assert t['runs']['runs_queried'] == t['runs']['first_asks_missed'] == t['runs']['later_asks_missed'] == 1
    print('PASS inclusive clock, late answers, gap reset and total conservation', flush=True)


def prepare():
    guard = gaze.generation_guard()
    live_file = joint.OUT/'before_GT.json'
    side_file = side.OUT/'before_GT.json'
    live, parents = read(live_file), read(side_file)
    assert not live['GT_open_attempts'] and not parents['GT_open_attempts']
    jobs = []
    for row in joint.fixed.registration():
        base, book, _, _, _, _ = joint.input_for(row)
        case = row['unit']['case']
        d, v = case['pair'], case['evaluated_video']
        unit = side.OUT/'ORIGINAL'/d/v
        seal = unit/'sealed.json'
        assert sha(seal) == parents['units'][str(unit)]
        target = next(r for r in read(seal)['tasks'] if r['method'] == 'ORIGINAL_SIDE')
        paths = {'P': (str(book), base['answers_sha'])}
        for a in BOOKS[1:]:
            folder = joint.OUT/'units'/d/v/a
            receipt = folder/'sealed.json'
            assert sha(receipt) == live['units'][str(folder)]
            s = read(receipt)
            assert not s['GT_open_attempts'] and s['calls'] == base['calls']
            paths[a] = (str(folder/'actions.json'), s['actions'])
        assert all(sha(Path(p)) == h for p, h in paths.values())
        task = dict(target, prediction_manifest=sha(Path(target['folder'])/'predictions_seal.json'))
        jobs.append(dict(parent=row, books=paths, task=task))
    assert len(jobs) == 8 and not guard
    write(OUT/'before_GT.json', dict(units=jobs, paths={str(p): sha(p) for p in (live_file,side_file)},
                                 GT_open_attempts=0))


def diagnose(job):
    from scripts.a800_face_proxy_risk import truth

    row = job['parent']
    _, _, original, md, obs, setup = joint.input_for(row)
    case = row['unit']['case']
    pair, video = case['pair'], case['evaluated_video']
    task = job['task']
    folder = Path(task['folder'])
    assert sha(folder/'predictions_seal.json') == task['prediction_manifest']
    target = truth(md, 'KITTI-V2', video)
    pred = gaze.mask_from_seal(folder, md)
    missed = target & ~pred
    lookup = {(int(f), int(t)): i for i, (f,t) in enumerate(obs)}
    queries = {r['expression_id']: i for i,r in enumerate(md['episodes'])}
    margin = gaze.margin_bank('KITTI-V2', gaze.PAIRS[pair][0])
    full = [q for q in gaze.metadata('KITTI-V2')['episodes'] if q['video_id'] == video]
    assert list(queries) == [q['expression_id'] for q in full]
    source = np.stack([margin[q['start']:q['stop']] for q in full])
    assert source.shape == target.shape
    clock = defaultdict(set)
    for f, slots in setup['clock'].items():
        for route, _, _ in slots:
            clock[route].add(f)
    result = {}
    addresses = []
    replies = []
    for method in BOOKS:
        path, pin = job['books'][method]
        assert sha(Path(path)) == pin
        actions = read(Path(path))
        assert [p['frame_id'] for p in actions] == [p['frame_id'] for p in original]
        a = np.array([(queries[p['query_id']], lookup[p['frame_id'],p['track_id']]) for p in actions])
        y = np.array([p['probability'] > .5 for p in actions])
        result[method] = coverage(obs, setup['routes'], clock, a, y, missed, target, source)
        addresses.extend(map(tuple,a))
        replies.extend(y)
    # A shared cell can have opposite answers in separate cold batches.
    positive = {a for a,y in zip(addresses,replies,strict=True) if y}
    union = np.array(sorted(set(addresses)))
    yes = np.array([tuple(a) in positive for a in union])
    result['UNION'] = coverage(obs, setup['routes'], clock, union, yes, missed, target, source)
    print(pair,video,'missed',int(missed.sum()),flush=True)
    return f'{pair}/{video}', result


def report():
    start = perf_counter()
    path = OUT/'before_GT.json'
    manifest = read(path)
    assert not manifest['GT_open_attempts'] and len(manifest['units']) == 8
    with ProcessPoolExecutor(4) as pool:
        units = dict(pool.map(diagnose,manifest['units']))
    scope = defaultdict(lambda: defaultdict(lambda: dict(rows=Counter(), runs=Counter())))
    for unit, books in units.items():
        for book, value in books.items():
            for key in value:
                scope[unit.split('/')[0]][book][key].update(value[key])
    rows, run_rows = [], []
    for d in sorted(scope):
        for a in (*BOOKS,'UNION'):
            o,r = (scope[d][a][k] for k in ('rows','runs'))
            rows.append([d,a,o['all_missed'], *[f"{100*o[k]/o['all_missed']:.2f}%" for k in BINS],
                         o['slot_missed'], o['slot_missed_source_positive']])
            run_rows.append([d,a,*[r[k] for k in ('calls','runs_queried','eligible_runs','eligible_runs_asked',
                           'runs_queried_positive_now','first_asks_true','later_asks_true',
                           'first_asks_missed','later_asks_missed')]])
    elapsed = perf_counter()-start
    write(REPORT.with_suffix('.json'), dict(inputs=manifest, seal=sha(path), units=units,
          directions=scope, elapsed_seconds=elapsed, new_teacher_calls=0, new_GPU_calls=0,
          postseal_offline_candidate_GT=True))
    doc = '# KITTI 漏选的付费证据覆盖\n\n'
    doc += ('仅在预先封存的两方向四视频预测上读取一对一匹配标签。'
            '按帧逐行区分未到本路由的付费时刻、可提问却尚未问本句本 ID、仅曾获 No、曾获 Yes。'
            '计入当前帧的回答。连续轨迹有缺帧就清空状态。UNION 合并三套实际付费地址，'
            '同地址至少一个 Yes 即算有肯定证据。它的预算大于单臂，仅用于诊断。'
            '候选未覆盖的 GT 不计入本分母。\n\n')
    doc += table(['方向','账本','匹配候选漏选','路由尚无付费帧','有机会未问','只获 No','曾获 Yes',
                  '付费帧漏选','其中源 margin>0'],rows)
    doc += '\n\n'+table(['方向','账本','调用','已问句×连续轨迹','可付费的漏选片段','其中已提问',
                           '问到真目标的片段','首问真目标','重问真目标','首问命中漏选','重问命中漏选'],run_rows)
    doc += (f'\n\n数据均为 DEV。漏选以已封存的原址双路加方位结果计算。'
            f'无新预测、GPU 或教师。诊断用时 {elapsed:.2f}s。 [事前口径]({NAME}_PROTOCOL.md)\n')
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','report'))
    globals()[parser.parse_args().phase]()
