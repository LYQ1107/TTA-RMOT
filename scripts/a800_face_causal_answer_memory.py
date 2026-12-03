"""Replay prior paid Qwen responses on continuous identities at fixed counts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_causal_association_gain as causal

NAME = 'face_causal_answer_memory_20261203'
METHODS = ('SOURCE', 'ANSWER', 'RECURSIVE')
gaze, archive = causal.gaze, causal.archive
read, write, sha = causal.read, causal.write, causal.sha


def replay(obs, base, margin, lock, book, fps):
    tracks, inverse = np.unique(obs[:, 1], return_inverse=True)
    by_frame = gaze.by_frame(obs)
    events = defaultdict(list)
    for frame, q, track, _, y in book:
        events[frame].append((q, track, y))
    output = {arm: np.empty_like(base) for arm in METHODS}
    stats = Counter()
    last_seen = np.full(len(tracks), -2)
    segment_start = np.zeros(len(tracks), int)
    bank_shape = (len(base), len(tracks))
    last_answer_at = np.full(bank_shape, -2)
    bank_teacher = np.zeros(bank_shape)
    bank_source = np.zeros(bank_shape)
    calibrator = causal.ProbabilityCalibration()
    feedback = causal.ProperMixture()

    for frame, columns in by_frame.items():
        columns = columns[np.argsort(obs[columns, 1], kind='stable')]
        ids = inverse[columns]
        current = {int(tr): j for j, tr in enumerate(obs[columns, 1])}
        segment_start[ids] = np.where(last_seen[ids] == frame - 1, segment_start[ids], frame)
        last_seen[ids] = frame
        roster = base[:, columns]
        protected = lock[:, columns]
        available = ~protected
        n = (roster & available).sum(1)
        raw = margin[:, columns]
        anchor = expit(np.where(roster, .55, -.55) + .35 * np.tanh(raw))
        source = expit(raw.astype(float))
        calibrated = calibrator.probability(source)
        prior_answer_time = last_answer_at[:, ids]
        has_answer = prior_answer_time >= segment_start[ids]
        reliability = np.where(has_answer, 2. ** (-(frame - prior_answer_time) / fps), 0.)
        replacement_allowed = (n > 0) & (n < available.sum(1))
        at_boundary = has_answer & available & replacement_allowed[:, None]
        stats.update(observations=roster.size, continuous_answer=int(has_answer.sum()),
                     reachable_rows=int(at_boundary.sum()),
                     reachable_lists=int(at_boundary.any(1).sum()),
                     replaceable_lists=int(replacement_allowed.sum()))
        old_teacher = bank_teacher[:, ids]
        conflict = at_boundary & ((roster & (old_teacher < .5)) | (~roster & (old_teacher > .5)))
        stats.update(conflicting_rows=int(conflict.sum()), conflicting_lists=int(conflict.any(1).sum()))
        for arm in METHODS:
            old = bank_source[:, ids] if arm == 'SOURCE' else old_teacher
            weight = feedback.weight if arm == 'RECURSIVE' else .5
            score = anchor + weight * reliability * (old - anchor) + 1e-9 * roster
            selected = causal.oracle_archive.choose(score, roster, available, n)
            assert np.array_equal(selected[protected], roster[protected])
            np.testing.assert_array_equal(selected.sum(1), roster.sum(1))
            output[arm][:, columns] = selected
            stats[arm] += int((roster != selected).sum())
        for q, track, answer in events.get(frame, ()):
            j = current[track]
            i = ids[j]
            if has_answer[q, j]:
                feedback.observe(calibrated[q, j], old_teacher[q, j], answer)
                stats['feedback_updates'] += 1
            if prior_answer_time[q, j] < 0:
                calibrator.observe(source[q, j], answer)
            bank_teacher[q, i] = answer
            bank_source[q, i] = calibrated[q, j]
            last_answer_at[q, i] = frame
    return output, dict(stats, final_trust=feedback.weight)


def paid_frame_lock(obs, shape, book):
    positions = {tuple(row[:2]): j for j, row in enumerate(obs)}
    mask = np.zeros(shape, dtype=bool)
    for frame, q, track, *_ in book:
        mask[q, positions[frame, track]] = True
    return mask


def contract():
    obs = np.array([[0, 1], [0, 2], [1, 1], [1, 2], [3, 1], [3, 2]])
    base = np.array([[1, 0, 1, 0, 1, 0]], dtype=bool)
    score = np.zeros_like(base, dtype=float)
    locked = np.zeros_like(base)
    book = [[0, 0, 1, 'CROP', 0.], [0, 0, 2, 'CROP', 1.], [1, 0, 1, 'CROP', 1.]]
    result, stats = replay(obs, base, score, locked, book, 10)
    np.testing.assert_array_equal(result['ANSWER'], [[1, 0, 0, 1, 1, 0]])
    np.testing.assert_array_equal(result['SOURCE'], base)
    assert stats['feedback_updates'] == 1 and stats['reachable_rows'] == 2
    short, _ = replay(obs[:4], base[:, :4], score[:, :4], locked[:, :4], book, 10)
    for arm in METHODS:
        np.testing.assert_array_equal(result[arm][:, :4], short[arm])
    locked[0, 2] = True
    result, _ = replay(obs, base, score, locked, book, 10)
    np.testing.assert_array_equal(result['ANSWER'], base)
    frame_lock = paid_frame_lock(obs, base.shape, book)
    np.testing.assert_array_equal(frame_lock, [[1, 1, 1, 0, 0, 0]])
    assert (frame_lock <= causal.lock_rows(obs, base.shape, book)).all()
    print('PASS independent historical evidence, current-frame order, gap reset, lock and prefix', flush=True)


def generate_one(item, out, lock_mode, coverage_only=False):
    guard = gaze.generation_guard()
    file, pin = item
    assert sha(Path(file)) == pin
    plan = read(Path(file))
    assert not plan['GT_open_attempts']
    unit = plan['unit']
    d, v, _, target, metadata, obs, base, margin = archive.bank(unit)
    old = unit['task']
    path = out / 'native' / d / v
    book = plan['paid']
    lock_fn = causal.lock_rows if lock_mode == 'suffix' else paid_frame_lock
    lock = lock_fn(obs, base.shape, book)
    result, stats = replay(obs, base, margin, lock, book, archive.FPS[target])
    if coverage_only:
        assert not guard
        return f'{d}/{v}', stats
    prefix = obs[:, 0] <= (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    short, _ = replay(obs[prefix], base[:, prefix], margin[:, prefix], lock[:, prefix], book, archive.FPS[target])
    tasks = {'BASE': old}
    card = dict(unit=dict(case=dict(pair=d, evaluated_video=v)), baseline_sha=pin)
    for arm, mask in result.items():
        np.testing.assert_array_equal(mask[:, prefix], short[arm])
        tasks[arm] = old if np.array_equal(mask, base) else causal.compact.save_mask(
            path / arm, metadata, mask.ravel(), card, arm, old)
    assert not guard
    return causal.seal(path, dict(key=f'{d}/{v}', audit=stats, tasks=tasks, source=pin,
                                 lock_mode=lock_mode, queries=len(metadata['episodes']), calls=unit['calls'],
                                 tokens=unit['tokens']))


def generate(out, lock_mode):
    guard = gaze.generation_guard()
    start = perf_counter()
    contract()
    source = archive.OUT / 'before_GT.json'
    before = read(source)
    assert not before['GT_open_attempts']
    assert all(sha(Path(v)) == h for v, h in before['margin_hashes'].items())
    with ProcessPoolExecutor(12) as pool:
        worker = partial(generate_one, out=out, lock_mode=lock_mode)
        units = dict(pool.map(worker, before['plans'].items()))
    totals = Counter()
    for path in units:
        row = read(Path(path))
        totals.update({k: row[k] for k in ('queries', 'calls', 'tokens')})
    assert len(units) == 148 and dict(totals) == dict(queries=3506, calls=14038, tokens=2422554) and not guard
    write(out / 'before_GT.json', dict(units=units, sources={str(source): sha(source)}, lock_mode=lock_mode,
                                      seconds=perf_counter()-start, totals=dict(totals), GT_open_attempts=0))
    print('SEALED', len(units), dict(totals), flush=True)


def diagnose(out, lock_mode):
    """Measure disagreement on the original inputs after sealing the score comparison."""
    guard = gaze.generation_guard()
    seal = out / 'before_GT.json'
    master = read(seal)
    source_path, source_hash = next(iter(master['sources'].items()))
    source = Path(source_path)
    assert sha(source) == source_hash
    before = read(source)
    assert all(sha(Path(v)) == h for v, h in before['margin_hashes'].items())
    worker = partial(generate_one, out=out, lock_mode=lock_mode, coverage_only=True)
    with ProcessPoolExecutor(12) as pool:
        stats = dict(pool.map(worker, before['plans'].items()))
    for path, digest in master['units'].items():
        path = Path(path)
        assert sha(path) == digest
        u = read(path)
        assert all(stats[u['key']][k] == n for k, n in u['audit'].items())
    assert not guard
    summary = defaultdict(Counter)
    fields = ('reachable_rows', 'reachable_lists', 'conflicting_rows', 'conflicting_lists')
    for key, row in stats.items():
        summary[key.split('/')[0]].update({k: row[k] for k in fields})
    write(causal.PUBLIC / f'{out.name}_CONFLICT.json',
          dict(seal=sha(seal), GT_open_attempts=0, groups=dict(summary),
               per_video={k: {name: v[name] for name in fields} for k, v in stats.items()}))
    print(dict(summary), flush=True)


def evaluate(out):
    lock_mode = read(out / 'before_GT.json').get('lock_mode', 'suffix')
    result = causal.evaluate(out=out, methods=METHODS, expected_units=148)
    groups = result['metrics']['native']
    fields = ('HOTA', 'DetA', 'AssA', 'IDF1')
    macro = {a: {k: mean(row[a][k] for row in groups.values()) for k in fields} for a in ('BASE', *METHODS)}
    coverage = defaultdict(Counter)
    for key, data in result['audits'].items():
        coverage[key.split('/')[1]].update({k: v for k, v in data.items() if k != 'final_trust'})
    delta = {d: v['RECURSIVE']['HOTA'] - v['BASE']['HOTA'] for d, v in groups.items()}
    gate = (macro['RECURSIVE']['HOTA'] - macro['BASE']['HOTA'] >= .2
            and macro['RECURSIVE']['AssA'] > macro['BASE']['AssA']
            and sum(v > 0 for v in delta.values()) >= 4)
    result.update(macro=macro, gate=gate, coverage=dict(coverage), recursive_HOTA_delta=delta, lock_mode=lock_mode)
    write(causal.PUBLIC / f'{out.name}.json', result)
    table = causal.fair.table
    metrics = [[d, a, *[row[a][k] for k in fields]] for d, row in {**groups, '均值': macro}.items() for a in macro]
    support = ('observations', 'continuous_answer', 'replaceable_lists', 'reachable_lists',
               'reachable_rows', 'feedback_updates', *METHODS)
    sections = ['# 真实教师记忆的固定人数回放',
                f'准入结果 {gate}。覆盖 148 个方向–视频、3,506 条表达，新增教师调用 0 次。',
                table(['方向', '版本', *fields], metrics),
                table(['方向', '观测', '连续有历史答复的观测', '可换名单', '可及名单',
                       '可及观测', '在线复核', '源历史行变更', '真答复行变更', '递归行变更'],
                      [[d, *[z[k] for k in support]] for d, z in sorted(coverage.items())]),
                f"生成 {result['generated_seconds']:.2f} 秒，独立官评与归因 {result['eval_seconds']:.2f} 秒。",
                f'所有方法保持原每帧每句人数。保护模式 {lock_mode}。生成进程 GT 打开为 0，前缀一致。',
                f'[实验规程]({out.name}_PROTOCOL.md) · [精确指标、配对区间及观测变动]({out.name}.json)']
    (causal.PUBLIC / f'{out.name}.md').write_text('\n\n'.join(sections) + '\n')
    print('FINAL', gate, macro, delta, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('generate', 'evaluate', 'contract', 'diagnose'))
    parser.add_argument('--lock-mode', choices=('suffix', 'frame'), default='suffix')
    args = parser.parse_args()
    if args.phase == 'contract':
        contract()
    else:
        name = NAME if args.lock_mode == 'suffix' else NAME.replace('_2026', '_frame_lock_2026')
        out = causal.OUT.with_name(name)
        if args.phase == 'generate':
            generate(out, args.lock_mode)
        elif args.phase == 'evaluate':
            evaluate(out)
        else:
            diagnose(out, args.lock_mode)
