"""Fit adequate uniform controls at a sealed Dance observation budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_dance_factored_fair as fair
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_dance_f15_same_prompt_20261203'
OUT = fair.OUT.with_name(NAME)
TAG = 'F15'
BUDGETS = ('F10', 'F15', 'F20', 'EARLY')
curve, kd, dual, gaze = fair.curve, fair.kd, fair.dual, fair.gaze
read, sha, write = fair.read, fair.sha, fair.write


def identity(case):
    return case['pair'], case['evaluated_video']


def verify_book(unit, pin):
    path = Path(pin['path'])
    assert sha(path) == pin['sha256']
    z = read(path)
    assert not z['GT_open_attempts'] and z['tag'] == TAG
    assert identity(unit['case']) == tuple(z['tasks'][0][key] for key in ('pair', 'video'))
    assert all(sha(path.parent / f) == h for f, h in z['files'].items())
    return z


def preflight():
    guard = gaze.generation_guard()
    cases, source = dual.live.harness()
    old = curve.OUT / 'before_GT.json'
    data = read(old)
    assert not data['GT_open_attempts']
    approved = []
    for unit in cases:
        d, v = identity(unit['case'])
        pin = curve.OUT / TAG / d / v / 'dual_sealed.json'
        ref = dict(path=str(pin), sha256=data['units'][str(pin)])
        z = verify_book(unit, ref)
        cap, side = z['calls'], z['cost'].get('side_calls', 0)
        meta = gaze.subset_metadata('Dance', v)
        obs = np.asarray(meta['videos'][v]['observations'])
        nq = len(meta['episodes'])
        schedule = kd.make_schedule(nq, cap, TAG)
        uniform = fair.UniformTeacher.__new__(fair.UniformTeacher)
        uniform.set_cap(cap, side)
        uniform.usage = Counter()
        for _, ix in kd.batches_of(obs):
            tracks = obs[ix, 1]
            calls = [dict(track_id=int(tracks[k])) for _, k in schedule.step(tracks)]
            if calls:
                uniform.usage['side_calls'] += len(uniform.side_indices({}, calls))
                uniform.usage['calls'] += len(calls)
        assert (uniform.usage['calls'], uniform.usage['side_calls']) == (cap, side), (d, v, uniform.usage)
        approved.append(dict(ref, calls=cap, side=side, rows=len(obs), pair=d, video=v))
    assert len(approved) == 50 and not guard
    out = dict(units=approved, reference={str(old): sha(old)}, source=source, GT_open_attempts=0)
    return out


def run_unit(unit, ref, teacher):
    guard = gaze.generation_guard()
    case = unit['case']
    d, v = identity(case)
    root = OUT / 'units' / d / v
    seal = root / 'sealed.json'
    if seal.exists():
        z = read(seal)
        assert z['reference'] == ref and not z['GT_open_attempts']
        assert all(sha(root / p) == h for p, h in z['files'].items())
        return str(seal), sha(seal)
    z = verify_book(unit, ref)
    path = Path(ref['path'])
    actions, batches = [read(path.parent / f) for f in ('dual_actions.json', 'dual_batches.json')]
    meta = gaze.subset_metadata('Dance', v)
    root.mkdir(parents=True, exist_ok=True)
    audit = v in ('dancetrack0004', 'dancetrack0097')
    scores, masks, actual, cost, info = fair.score_controls(case, TAG, ref['calls'], ref['side'], teacher, meta, audit)
    assert cost.get('side_calls', 0) == ref['side']
    primary = z['tasks'][0]
    assert primary['method'] == 'RSI_ANY'
    deployed = gaze.mask_from_seal(Path(primary['folder']), meta)
    _, replayed, _, state, _ = dual.consume(case, root, None, meta, journal=actions, batches=batches,
                                          tag=TAG, record_order=True)
    np.testing.assert_array_equal(deployed, replayed['RSI_ANY'])
    obs = info['obs']
    rank = fair.order_at_own_count(state['order'], deployed, obs)
    for name, base in zip(fair.WITH_SIDE, fair.PLAIN, strict=True):
        control_rank = fair.order_at_own_count(scores[base], masks[name], obs)
        masks[f'P_AT_{name}'] = fair.project_framewise(rank, masks[name], obs)
        masks[f'{name}_AT_P'] = fair.project_framewise(control_rank, deployed, obs)
    write(root / 'answers.json', actual)
    write(root / 'batches.json', teacher.batches)
    files = ['answers.json', 'batches.json']
    tasks = []
    for name, mask in masks.items():
        dest = root / name
        gaze.seal_mask(dest, meta, mask.ravel(), target='Dance', model=gaze.PAIRS[d][0], method=name,
                       GT_open_attempts=0)
        tasks.append(dict(pair=d, video=v, method=name, folder=str(dest)))
        files.append(f'{name}/predictions_seal.json')
    assert not guard
    write(seal, dict(tasks=tasks, primary=primary, reference=ref, steps=info['steps'], feature_dim=9352,
          appearance=info['appearance_sha'], cost=cost, prefix=audit, GT_open_attempts=0,
          files={p: sha(root / p) for p in files}))
    print('SEALED', d, v, ref['calls'], ref['side'], flush=True)
    return str(seal), sha(seal)


def worker(index):
    guard = gaze.generation_guard()
    kd.configure()
    cases, source = dual.live.harness()
    plan = read(OUT / 'admission.json')
    assert plan['source'] == source and not plan['GT_open_attempts']
    teacher = fair.UniformTeacher(OUT / f'worker_{index}.sqlite')
    start = perf_counter()
    units = dict(run_unit(cases[i], plan['units'][i], teacher) for i in plan['shards'][index])
    teacher.hook.remove()
    model = teacher.client.close()
    assert not guard and model['backend_unmodified'] and not model['cache_hits']
    write(OUT / f'worker_{index}.json', dict(units=units, model=model,
          seconds=perf_counter() - start, GT_open_attempts=0))


def launch(exclude=()):
    guard = gaze.generation_guard()
    path = OUT / 'admission.json'
    cards, inventory = dual.parts.admit()
    reserved = set(exclude) | ({'0'} if TAG == 'F15' else set())
    if not path.exists():
        base = preflight()
        cards = [g for g in cards if g not in reserved]
        assert cards
        loads = [0] * len(cards)
        shards = [[] for _ in cards]
        for i, z in sorted(enumerate(base['units']), key=lambda item: -item[1]['rows']):
            on = int(np.argmin(loads))
            shards[on].append(i)
            loads[on] += z['rows']
        write(path, dict(base, cards=cards, shards=shards, inventory=inventory))
    plan = read(path)
    jobs = [(i, g) for i, g in enumerate(plan['cards']) if not (OUT / f'worker_{i}.json').exists()]
    assert all(g in cards and g not in reserved for _, g in jobs)
    start = perf_counter()

    def run(job):
        i, gpu = job
        with (OUT / f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable, '-u', '-m', 'scripts.a800_face_dance_f15_same_prompt',
                            'worker', str(i), '--tag', TAG], stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), check=True)

    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run, jobs))
    units, workers = {}, {}
    for i in range(len(plan['cards'])):
        f = OUT / f'worker_{i}.json'
        z = read(f)
        assert not z['GT_open_attempts'] and not z['model']['cache_hits']
        units.update(z['units'])
        workers[str(f)] = sha(f)
    assert not guard and len(units) == 50
    write(OUT / 'before_GT.json', dict(units=units, workers=workers, admission=sha(path),
          elapsed=perf_counter() - start, GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    path = OUT / 'before_GT.json'
    sealed = read(path)
    assert not sealed['GT_open_attempts'] and sha(OUT / 'admission.json') == sealed['admission']
    assert all(sha(Path(p)) == h for p, h in (sealed['units'] | sealed['workers']).items())
    tasks, runs = [], defaultdict(list)
    for pin in map(Path, sealed['units']):
        z = read(pin)
        assert z['steps'] == 4800 and z['feature_dim'] == 9352 and not z['GT_open_attempts']
        assert all(sha(pin.parent / p) == h for p, h in z['files'].items())
        tasks.extend(z['tasks'])
        runs[z['primary']['pair']].append(z)
    assert len(tasks) == 400
    evaluate_many(tasks, max_workers=20, use_cache=False)
    receipts = {}
    for t in tasks:
        file = Path(t['folder']) / 'official_completion.json'
        z = read(file)
        assert z['status'] == 'PASS' and z['prediction_seal_sha256'] == sha(file.parent / 'predictions_seal.json')
        assert z['detailed_sha256'] == sha(file.parent / 'results/pedestrian_detailed.csv')
        receipts[str(file)] = sha(file)
    write(OUT / 'official_receipts.json', dict(source=sha(path), receipts=receipts))
    rows, paired, costs = [], [], []
    records = {}
    for d, run in sorted(runs.items()):
        buckets = defaultdict(list)
        for z in run:
            for task in (*z['tasks'], z['primary']):
                buckets[task['method']].append(task)
        per, metrics = defaultdict(dict), {}
        for label, labels in buckets.items():
            m, each, error = result(labels)
            assert error == 0 and len(each) == 25
            metrics[label] = m
            for key, value in each.items():
                per[key][label] = value
            rows.append([d, label, *[m[k] for k in ('HOTA', 'DetA', 'AssA', 'IDF1', 'rows')]])
        compare = [('RSI_ANY', k) for k in (*fair.PLAIN, *fair.WITH_SIDE)]
        for k in fair.WITH_SIDE:
            compare += [(f'P_AT_{k}', k), ('RSI_ANY', f'{k}_AT_P')]
        effects = {}
        for a, b in compare:
            z = dual.parent.archive.intervals(per, a, b, False)
            effects[f'{a} minus {b}'] = z
            paired.append([d, a, b, z['delta'], ci(z['ci95'])])
        source = [read(Path(z['reference']['path'])) for z in run]
        totals = [sum(z['reference'][k] for z in run) for k in ('calls', 'side')]
        wall = [sum(z['wall'] for z in source), sum(z['cost']['wall'] for z in run)]
        costs.append([d, *totals, 100 * totals[0], *wall])
        records[d] = dict(metrics=metrics, paired=effects, cost=costs[-1])
    write(PUBLIC / f'{NAME}.json', dict(seal=sha(path), official=sha(OUT / 'official_receipts.json'),
          records=records, parallel_wall_seconds=sealed['elapsed']))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        f'# Dance {TAG} 同提示等预算的足量控制',
        '两方向各 25 个完整 DEV 视频。逐录像匹配冻结教师的视觉编码和旁证调用。普通控制使用 9,352 维和 4,800 步。',
        table(['方向', '预测', 'HOTA', 'DetA', 'AssA', 'IDF1', '预测行数'], rows),
        table(['方向', '方法', '参照', 'HOTA 差', '95% 视频区间'], paired),
        table(['方向', '视觉编码', '旁证', '视觉 token', '主方法秒', '控制秒'], costs),
        f'从已封存特征起算的并行拟合墙钟为 {sealed["elapsed"]:.2f} 秒。生成 GT 打开 0 次。'
        '400 份新预测独立官评并精确复算。既有主方法保留原封存。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    )) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight', 'worker', 'launch', 'report'))
    parser.add_argument('index', nargs='?', type=int)
    parser.add_argument('--tag', choices=BUDGETS, default='F15')
    parser.add_argument('--reserve', nargs='*', default=())
    args = parser.parse_args()
    TAG = args.tag
    NAME = f'face_dance_{TAG.lower()}_same_prompt_20261203'
    OUT = fair.OUT.with_name(NAME)
    if args.action == 'worker':
        worker(args.index)
    elif args.action == 'preflight':
        z = preflight()
        print('PASS', len(z['units']), sum(u['calls'] for u in z['units']), sum(u['side'] for u in z['units']))
    elif args.action == 'launch':
        launch(args.reserve)
    else:
        globals()[args.action]()
