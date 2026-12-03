"""Build a query-independent, causal vehicle-heading bank with frozen FACE views."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import softmax

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_kitti_categorical_clause as categorical
from scripts import a800_face_kitti_reference_line as probe
from scripts import a800_face_kitti_tracker_type as tracker
from scripts import a800_face_kitti_vehicle_heading as heading
from scripts.a800_face_latest_count_identity import choose
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows

NAME = 'face_kitti_track_heading_bank_20261204'
MODULE = 'scripts.a800_face_kitti_track_heading_bank'
OUT = Path('/dev/shm') / NAME
PUBLIC = common.PUBLIC
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
TARGET = 'KITTI-V2'
gaze, archive, read, sha, write = common.gaze, common.archive, common.read, common.sha, common.write
READOUTS = ('DIRECTION', 'FACING')
METHODS = (*READOUTS, 'RECURSIVE', 'RECURSIVE_AT_BASE', 'BASE_AT_RECURSIVE')
FOCUS = dict(query_id='vehicle-heading-bank', query_text='vehicles driving in the opposite direction', view='CROP')
PERIOD = 10


def anchors(obs, types):
    latest = {}
    for frame, cols in gaze.by_frame(obs).items():
        picked = []
        for j in cols[types[cols] == 1]:
            track = int(obs[j, 1])
            last, start = latest.get(track, (-2, frame))
            if frame != last + 1:
                start = frame
            latest[track] = frame, start
            if (frame - start) % PERIOD == 0:
                picked.append(track)
        if picked:
            yield dict(frame=int(frame), tracks=picked, query=FOCUS, side=0)


def permutation(frame, track):
    return categorical.permutation(frame, f'fixed-vehicle-{track}')


def render(arm, row, images, original, info, teacher):
    if arm == 'DIRECTION':
        states = ('driving toward the camera vehicle in the opposite direction',
                  'driving in the same direction as the camera vehicle',
                  'parked, side-on, or the direction of travel cannot be determined')
    else:
        states = ('its front grille or headlights face the camera',
                  'its rear trunk or taillights face the camera',
                  'side-on or neither the front nor the rear can be identified')
    statements = (*states, 'the boxed object is not a motor vehicle')
    order = permutation(row['frame'], info['track_id'])
    choices = ' '.join(f'{k}. {statements[j]}.' for k, j in zip(categorical.LETTERS, order, strict=True))
    return images, f'{categorical.HEADER} Choose the one observation best supported. {choices} Answer with one letter only.'


def teacher_book(rows):
    result = {}
    for row in rows:
        t, k = row['frame_id'], row['track_id']
        assert max(row['causal_frames']) <= t and (t, k) not in result
        a, b = (row['arms'][label] for label in READOUTS)
        assert a['visual'] == b['visual'] and a['tokens'] == b['tokens']
        order = permutation(t, k)
        result[t, k] = softmax([a['logits'], b['logits']], axis=-1)[:, np.argsort(order)]
    return result


def states(obs, types, answers):
    recent, audits = {}, Counter()
    latest = np.zeros((2, 4, len(obs)))
    mean = np.zeros_like(latest)
    observed = np.zeros(len(obs), bool)
    for j, (t, k) in enumerate(obs):
        if types[j] != 1:
            continue
        if k in recent and recent[k][0] + 1 != t:
            del recent[k]
        measurement = answers.get((t, k))
        if measurement is not None:
            if k in recent:
                _, f, last, history, mass = recent[k]
                mass *= 2. ** (-(t - f) / PERIOD)
                history = (mass * history + measurement) / (1. + mass)
            else:
                history, mass = measurement, 0.
            recent[k] = t, t, measurement, history, 1. + mass
            audits['answers'] += 1
        if k in recent:
            _, f, last, history, mass = recent[k]
            latest[:, :, j] = last
            mean[:, :, j] = history
            observed[j] = True
            recent[k] = t, f, last, history, mass
    audits['vehicle_observations'] = int((types == 1).sum())
    audits['covered_observations'] = int(observed.sum())
    audits['disagreements'] = int((observed & (latest[0, :2].max(0) >= .7) &
                                   (latest[1, :2].max(0) >= .7) &
                                   (latest[0, :2].argmax(0) != latest[1, :2].argmax(0))).sum())
    return dict(DIRECTION=latest[0] >= .8, FACING=latest[1] >= .8,
                RECURSIVE=(mean >= .7).all(0)), dict(audits)


def decode(obs, base, margins, types, answers, routes, lock):
    signals, audit = states(obs, types, answers)
    resolved = {n: base.copy() for n in METHODS}
    if not routes:
        return resolved, audit
    q = np.fromiter(routes, int)
    wanted = np.asarray([routes[j][0] for j in q])
    simple = np.asarray([routes[j][1] == 'vehicle' for j in q])[:, None]
    permitted = (~lock[q]) & (types == 1)
    old, raw = base[q], margins[q]
    for name, signal in signals.items():
        negative = permitted & signal[1 - wanted]
        positive = permitted & signal[wanted]
        add = simple & positive & (raw > 0.)
        resolved[name][q] = (old & ~negative) | add
        if name == 'RECURSIVE':
            for cols in gaze.by_frame(obs).values():
                sel = np.ix_(q, cols)
                initial = old[:, cols]
                free = permitted[:, cols]
                margin = raw[:, cols]
                additions = (positive & (old | add))[:, cols]
                priority = .1 * np.tanh(margin) + initial
                move = 2. * additions.astype(float) - 2. * negative[:, cols]
                current = resolved[name][sel]
                resolved['RECURSIVE_AT_BASE'][sel] = choose(priority + move, initial, free, (initial & free).sum(1))
                resolved['BASE_AT_RECURSIVE'][sel] = choose(priority, initial, free, (current & free).sum(1))
    return resolved, audit


def contract():
    obs = np.array([(t, k) for t in (0, 1, 3) for k in (1, 2, 3)])
    types = np.tile([1, 1, 2], 3)
    assert [(x['frame'], x['tracks']) for x in anchors(obs, types)] == [(0, [1, 2]), (3, [1, 2])]
    p = np.array([.97, .01, .01, .01])
    n = p[[1, 0, 2, 3]]
    same, opposite, disagree = np.stack((n, n)), np.stack((p, p)), np.stack((n, p))
    answers = {(0, 1): opposite, (0, 2): same, (3, 2): disagree}
    old = np.tile([True, False, False], (1, 3))
    margins = np.ones_like(old, float)
    locks = np.zeros_like(old)
    locks[0, 3] = True
    routes = {0: (1, 'vehicle')}
    output, audit = decode(obs, old, margins, types, answers, routes, locks)
    assert audit['covered_observations'] == 5 and audit['disagreements'] == 1
    np.testing.assert_array_equal(output['RECURSIVE'][0], [0, 1, 0, 1, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(output['RECURSIVE_AT_BASE'][0], [0, 1, 0, 1, 0, 0, 1, 0, 0])
    early, _ = decode(obs[:6], old[:, :6], margins[:, :6], types[:6], answers, routes, locks[:, :6])
    assert all(np.array_equal(mask[:, :6], early[arm]) for arm, mask in output.items())
    print('PASS scheduled samples, segment reset, disagreement abstention, protected rows, prefix and quotas', flush=True)


def plan():
    guard = gaze.generation_guard()
    contract()
    baseline = archive.OUT / 'before_GT.json'
    saved = read(baseline)
    assert not saved['GT_open_attempts']
    assert all(sha(Path(f)) == h for f, h in saved['margin_hashes'].items())
    parents = {f: h for f, h in saved['plans'].items() if Path(f).parent.name in ('C2', 'C5')}
    cases = {}
    for v in sorted({Path(f).stem for f in parents}):
        bank = gaze.subset_metadata(TARGET, v)['videos'][v]
        obs = np.asarray(bank['observations'])
        types = tracker.typed_candidates(bank)[0]
        cases[v] = dict(lists=list(anchors(obs, types)))
    assert len(cases) == 4 and len(parents) == 8 and not guard
    write(OUT / 'plan.json', dict(cases=cases, parents=parents, GT_open_attempts=0,
                                sources={str(baseline): sha(baseline), str(PROTOCOL): sha(PROTOCOL)}))
    print('CALLS PER ARM', {v: sum(len(r['tracks']) for r in c['lists']) for v, c in cases.items()}, flush=True)


def unit(item):
    f, digest = item
    guard = gaze.generation_guard()
    path = Path(f)
    old = read(path)
    assert sha(path) == digest and not old['GT_open_attempts']
    d, v, _, _, meta, obs, base, margins = archive.bank(old['unit'])
    folder = OUT / v
    evidence = read(folder / 'sealed.json')
    assert sha(folder / 'scores.json') == evidence['scores_sha'] and not evidence['GT_open_attempts']
    book = teacher_book(read(folder / 'scores.json'))
    types = tracker.typed_candidates(meta['videos'][v])[0]
    labels = [heading.scope(e['query_text']) for e in meta['episodes']]
    routes = {q: s for q, s in enumerate(labels) if s is not None}
    lock = lock_rows(obs, base.shape, old['paid'])
    outputs, audit = decode(obs, base, margins, types, book, routes, lock)
    stop = int(obs[-1, 0] + obs[0, 0]) // 2
    sel = obs[:, 0] <= stop
    short, _ = decode(obs[sel], base[:, sel], margins[:, sel], types[sel],
                      {k: value for k, value in book.items() if k[0] <= stop}, routes, lock[:, sel])
    parent = old['unit']['task']
    tasks = {'BASE': parent}
    dest = OUT / 'native' / d / v
    card = dict(unit=dict(case=dict(pair=d, evaluated_video=v)), baseline_sha=old['unit']['seal_sha256'])
    for kind, mask in outputs.items():
        np.testing.assert_array_equal(mask[:, sel], short[kind])
        np.testing.assert_array_equal(mask[lock], base[lock])
        tasks[kind] = parent if np.array_equal(mask, base) else common.compact.save_mask(
            dest / kind, meta, mask.ravel(), card, kind, parent)
    for cols in gaze.by_frame(obs).values():
        np.testing.assert_array_equal(outputs['RECURSIVE_AT_BASE'][:, cols].sum(1), base[:, cols].sum(1))
        np.testing.assert_array_equal(outputs['BASE_AT_RECURSIVE'][:, cols].sum(1), outputs['RECURSIVE'][:, cols].sum(1))
    assert not guard
    return common.seal(dest, dict(key=f'{d}/{v}', tasks=tasks, audit=dict(audit, routed=len(routes), prefix_end=stop),
                                 calls=old['unit']['calls'], tokens=old['unit']['tokens'], queries=len(labels)))


def generate():
    started = perf_counter()
    guard = gaze.generation_guard()
    p = OUT / 'plan.json'
    q = OUT / 'before_GT.json'
    teacher = read(q)
    case = read(p)
    assert teacher['plan'] == sha(p) and not teacher['GT_open_attempts']
    source = {}
    for v, h in teacher['pins'].items():
        pin = OUT / v / 'sealed.json'
        assert sha(pin) == h
        source[str(pin)] = h
        source[str(pin.with_name('scores.json'))] = read(pin)['scores_sha']
    write(OUT / 'teacher_seal.json', teacher)
    with ProcessPoolExecutor(max_workers=8) as pool:
        predictions = dict(pool.map(unit, case['parents'].items()))
    totals = Counter()
    for path in predictions:
        r = read(Path(path))
        totals.update({k: r[k] for k in ('calls', 'tokens', 'queries')})
    assert len(predictions) == 8 and not guard
    assert totals == dict(calls=10456, tokens=1927866, queries=1724)
    write(q, dict(units=predictions, sources=dict(case['sources'], **source, **{str(p): sha(p)}),
                  totals=dict(totals), seconds=perf_counter() - started, GT_open_attempts=0))
    print('SEALED', len(predictions), dict(totals), flush=True)


def evaluate():
    report = common.evaluate(OUT, methods=METHODS, expected_units=8)
    a = report['metrics']['native']
    checks = {d: [m['RECURSIVE']['HOTA'] - m['BASE']['HOTA'] >= .25,
                  m['RECURSIVE_AT_BASE']['HOTA'] > m['BASE']['HOTA']] for d, m in a.items()}
    teachers = {v: read(OUT / v / 'sealed.json') for v in read(OUT / 'teacher_seal.json')['pins']}
    count = sum(s['rows'] for s in teachers.values())
    report.update(teacher_new_calls=count * len(READOUTS), teachers=teachers, checks=checks,
                  continue_to_budget_matched=all(all(x) for x in checks.values()),
                  admission=read(OUT / 'admission.json'), run_root=str(OUT))
    write(PUBLIC / (NAME + '.json'), report)
    arms = ('BASE', *METHODS)
    headers = ('方向', '方法', 'HOTA', '对正式 F25', 'DetA', 'AssA', 'IDF1', '行数', '增真／删真／增假／删假')
    rows = []
    for d, values in a.items():
        for arm in arms:
            stats = values[arm]
            edits = [edits[arm] for key, edits in report['fixed_match_edits'].items() if key.startswith(f'native/{d}/') and arm in edits]
            rows.append([d, arm, stats['HOTA'], stats['HOTA'] - values['BASE']['HOTA'], stats['DetA'],
                         stats['AssA'], stats['IDF1'], stats['rows'], '／'.join(map(str, map(sum, zip(*edits)))) if edits else '—'])
    costs = [[v, s['physical_gpu'], s['rows'], s['costs']['DIRECTION']['tokens'],
              s['costs']['DIRECTION']['forward'], s['costs']['FACING']['forward'], s['wall_seconds']]
             for v, s in teachers.items()]
    gain = mean(a[d]['RECURSIVE']['HOTA'] - a[d]['BASE']['HOTA'] for d in a)
    with (PUBLIC / (NAME + '.md')).open('w') as f:
        f.write('\n\n'.join([
            '# 四段 KITTI 因果逐轨迹朝向证据库',
            f"组合方案在 C2/C5 的 HOTA 平均变化为 {gain:+.6f}。进入预算匹配复验的判据结果为 {report['continue_to_budget_matched']}。",
            table(headers, rows),
            '## 新调用与实测成本',
            table(['视频','GPU','每臂调用','每臂视觉 token','方向前向秒','朝向前向秒','双臂墙钟秒'], costs),
            f"原两方向共引用 10,456 次已付费问答。新增 {count * len(READOUTS):,} 次冻结教师调用，缓存命中 0。"
            f"KITTI 四个视频仅报告点估计。生成、半视频截断复演和官方评测分开执行，生成 GT 打开 0、未来帧 0、官方复算误差 0.0。"
            f"生成预测耗时 {report['generated_seconds']:.3f} 秒，官方评测与差分统计 {report['eval_seconds']:.3f} 秒。",
            f'[预登记]({PROTOCOL.name}) · [机器记录及逐视频子集]({NAME}.json)',
        ]) + '\n')
    print('RESULT', {d: {k: round(v['HOTA'], 6) for k, v in m.items()} for d, m in a.items()}, checks, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('contract', 'plan', 'launch', 'worker', 'generate', 'evaluate'))
    parser.add_argument('video', nargs='?')
    args = parser.parse_args()
    if args.stage == 'launch':
        probe.launch(output=OUT, module=MODULE)
    elif args.stage == 'worker':
        probe.worker(args.video, output=OUT, arms=READOUTS, render=render, observe=categorical.observe)
    else:
        globals()[args.stage]()
