"""Test one-sided, causal geometry and a bounded roster recovery rule."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts import a800_face_kitti_epipolar_rerank as original

epi, swap, gaze = original.epi, original.swap, original.gaze
read, write, sha = original.read, original.write, original.sha
NAME = 'face_kitti_motion_witness_20261202'
OUT = epi.OUT.with_name(NAME)
REPORT = original.PUBLIC / NAME
DIRECTIONS = ('C2', 'C5')
ARMS = ('H_RANK', 'F_RANK', 'H_RECOVER', 'F_RECOVER')
MAX_ANSWER_AGE = 10


def roster(obs, pred, order, supported, confirmed, types, moving, paid):
    outputs = {name: pred.copy() for name in ARMS}
    latest = defaultdict(dict)
    counts = Counter()
    for frame, ix in gaze.by_frame(obs).items():
        for q, track, probability in paid.get(frame, ()):
            latest[q][track] = frame, probability
        tracks = obs[ix, 1]
        for q, category in moving.items():
            valid = (types[ix] == category) & supported[ix]
            untouched = valid & ~np.isin(tracks, list(latest[q]))
            candidates = ix[untouched]
            k = int(pred[q, candidates].sum())
            fresh_yes = np.fromiter(
                (frame - at <= MAX_ANSWER_AGE and score > .5
                 for at, score in (latest[q].get(tr, (-100, 0.)) for tr in tracks)),
                dtype=bool, count=len(tracks))
            for geom, rank_arm, recover_arm in zip(confirmed, ARMS[:2], ARMS[2:], strict=True):
                order_ix = np.lexsort((candidates, -order[q, candidates], ~geom[candidates]))
                selected = candidates[order_ix[:k]]
                for arm in (rank_arm, recover_arm):
                    outputs[arm][q, candidates] = False
                    outputs[arm][q, selected] = True
                counts[rank_arm + '_exchanges'] += int((~pred[q, selected]).sum())
                if pred[q, ix].any():
                    continue
                eligible = ix[valid & geom[ix] & fresh_yes]
                if len(eligible):
                    best = eligible[np.lexsort((eligible, -order[q, eligible]))[0]]
                    outputs[recover_arm][q, best] = True
                    counts[recover_arm + '_added'] += 1
    return outputs, dict(counts)


def contract():
    obs = np.array([[f, i] for f in (1, 2, 3, 12, 14) for i in (4, 9)])
    pred = np.array([[True, False, True, False, False, False, False, False, False, False]])
    order = np.tile([2., 1.], 5)[None]
    confirmed = np.tile([False, True], 5)
    paid = {2: [(0, 9, .7)], 3: [(0, 9, .6)], 14: [(0, 9, .45)]}
    args = (pred, order, np.ones(10, bool), np.stack([~confirmed, confirmed]),
            np.full(10, 'car'), {0: 'car'}, paid)
    outputs, counts = roster(obs, *args)
    np.testing.assert_array_equal(outputs['F_RANK'],
                                  [[False, True, True, False, False, False, False, False, False, False]])
    expected = outputs['F_RANK'].copy()
    expected[0, [5, 7]] = True
    np.testing.assert_array_equal(outputs['F_RECOVER'], expected)
    assert counts['F_RECOVER_added'] == 2 and counts['F_RANK_exchanges'] == 1
    ledger = {(0, 9): [(f, probability) for f, replies in paid.items()
                       for _, _, probability in replies]}
    columns = {i: np.flatnonzero(obs[:, 1] == i) for i in (4, 9)}
    masks, protected = gaze.live_masks(pred, obs, ledger, columns)
    parent = np.where(protected, masks['LAST'], pred)
    parent_args = (parent, *args[1:])
    closed, _ = roster(obs, *parent_args)
    np.testing.assert_array_equal(closed['F_RECOVER'], closed['F_RANK'])
    print('PASS protected edits, reply expiry, No override and parent protection closure', flush=True)


def evidence(case):
    guard = gaze.generation_guard()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    start = perf_counter()
    video = case['evaluated_video']
    bank = epi.prior.subset_metadata(epi.LABEL, video)['videos'][video]
    obs = np.asarray(bank['observations'])
    box = np.array([line.split(',')[2:6] for line in bank['lines']], dtype=float)
    box[:, 2:] += box[:, :2]
    images = Path(bank['image_root'])
    end = int(obs[:, 0].max())
    cut = (int(obs[:, 0].min()) + end) // 2
    signal, _, confirmed = epi.measure(obs, box, images, end, witness=True)
    cv2.setRNGSeed(0)
    early_signal, _, early_confirmed = epi.measure(obs, box, images, cut, witness=True)
    keep = obs[:, 0] <= cut
    np.testing.assert_array_equal(signal[:, keep], early_signal[:, keep])
    np.testing.assert_array_equal(confirmed[:, keep], early_confirmed[:, keep])
    folder = OUT / 'evidence' / video
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'evidence.npz').open('wb') as stream:
        np.savez_compressed(stream, obs=obs, signal=signal, confirmed=confirmed,
                            types=epi.prior.typed_candidates(bank)[0])
    p = folder / 'sealed.json'
    assert not guard
    write(p, dict(sha256=sha(folder / 'evidence.npz'), prefix_end=cut, GT_open_attempts=0,
                  geometry_rows=int(np.isfinite(signal).all(axis=0).sum()),
                  confirmed_rows=confirmed.sum(axis=1).tolist(), seconds=perf_counter()-start))
    print(video, read(p), flush=True)
    return video, (str(p), sha(p))


def generate_unit(args):
    unit, parent_pin, measure = args
    guard = gaze.generation_guard()
    start = perf_counter()
    case = unit['case']
    d, v = case['pair'], case['evaluated_video']
    receipt, pin = measure
    receipt = Path(receipt)
    root = OUT / 'units' / d / v
    existing = root / 'sealed.json'
    if existing.exists():
        known = read(existing)
        assert known['parent_sha256'] == parent_pin and known['evidence_sha256'] == pin
        for task in known['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        assert not guard
        return str(root), sha(existing)
    assert sha(receipt) == pin
    r = read(receipt)
    evidence_file = receipt.with_name('evidence.npz')
    assert sha(evidence_file) == r['sha256'] and not r['GT_open_attempts']
    swap.OUT = OUT / 'scratch'
    md, obs, order, pred, source, calls = swap.reference_order(unit, 'F25', parent_pin, independent=True)
    with np.load(evidence_file) as z:
        np.testing.assert_array_equal(obs, z['obs'])
        supported = np.isfinite(z['signal']).all(axis=0)
        confirmed, types = z['confirmed'], z['types']
    qfile = Path(case['temporal_queries'])
    assert sha(qfile) == case['temporal_queries_sha256']
    queries = read(qfile)['queries']
    ids = {u['expression_id']: i for i, u in enumerate(md['episodes'])}
    assert list(ids) == [q['query_id'] for q in queries]
    moving = {}
    for q in queries:
        tag, category = epi.prior.query_group(q['query_text'])
        if tag == 'moving':
            moving[ids[q['query_id']]] = category
    parent = read(swap.INDEPENDENT / 'units' / d / v / 'sealed.json')
    paid = swap.main.events(read(Path(parent["book"])), ids)
    full, changes = roster(obs, pred, order, supported, confirmed, types, moving, paid)
    cut = obs[:, 0] <= r['prefix_end']
    prefix, _ = roster(obs[cut], pred[:, cut], order[:, cut], supported[cut],
                       confirmed[:, cut], types[cut], moving, paid)
    tasks = []
    unaffected = sorted(set(range(len(pred))) - moving.keys())
    for arm, output in full.items():
        np.testing.assert_array_equal(output[:, cut], prefix[arm])
        np.testing.assert_array_equal(output[unaffected], pred[unaffected])
        for ix in gaze.by_frame(obs).values():
            diff = output[:, ix].sum(axis=1) - pred[:, ix].sum(axis=1)
            if arm.endswith('_RANK'):
                assert (diff == 0).all()
            else:
                assert np.all((diff == 0) | ((diff == 1) & ~pred[:, ix].any(axis=1)))
        folder = root / arm
        gaze.seal_mask(folder, md, output.ravel(), target=epi.LABEL, model=gaze.PAIRS[d][0],
                       method=arm, GT_open_attempts=len(guard))
        gaze.verify_predictions(folder)
        tasks.append(dict(pair=d, video=v, method=arm, folder=str(folder)))
    assert not guard
    write(existing, dict(tasks=tasks, original=dict(source, method='P'), calls=calls,
                         changes=changes, GT_open_attempts=0, parent_sha256=parent_pin,
                         evidence_sha256=pin, seconds=perf_counter()-start))
    print(d, v, changes, flush=True)
    return str(root), sha(existing)


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    base = swap.INDEPENDENT / 'before_GT.json'
    p = read(base)
    assert not p['GT_open_attempts']
    plan = [u for u in read(swap.main.OUT / 'plan.json')['units'] if u['case']['pair'] in DIRECTIONS]
    assert len(plan) == 8
    with ProcessPoolExecutor(4) as pool:
        motion = dict(pool.map(evidence, [u['case'] for u in plan if u['case']['pair'] == 'C2']))
    jobs = []
    for u in plan:
        case = u['case']
        d, v = case['pair'], case['evaluated_video']
        jobs.append((u, p['units'][str(swap.INDEPENDENT / 'units' / d / v)], motion[v]))
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate_unit, jobs))
    tasks = [t for directory in units for t in read(Path(directory) / 'sealed.json')['tasks']]
    assert len(motion) == 4 and len(units) == 8 and len(tasks) == 32 and not guard
    write(OUT / 'before_GT.json', dict(units=units, tasks=tasks, motion=motion, parent=sha(base),
                                      plan=sha(swap.main.OUT / 'plan.json'), GT_open_attempts=0,
                                      generation_wall_seconds=perf_counter()-start))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    start = perf_counter()
    path = OUT / 'before_GT.json'
    manifest = read(path)
    assert not manifest['GT_open_attempts'] and sha(swap.main.OUT / 'plan.json') == manifest['plan']
    assert sha(swap.INDEPENDENT / 'before_GT.json') == manifest['parent']
    official = gaze.official_part(path, OUT / 'official.json')['official']
    hota = original.HOTA({'PRINT_CONFIG': False})
    all_units = read(swap.main.OUT / 'plan.json')['units']
    scores, edits, matches, passed = {}, {}, {}, {}
    rows = []
    for d in DIRECTIONS:
        labels = original.slice_labels(all_units, d)
        methods = defaultdict(list)
        edits[d] = Counter()
        matches[d] = {arm: Counter() for arm in ARMS}
        for directory, pin in manifest['units'].items():
            root = Path(directory)
            if root.parent.name != d:
                continue
            p = root / 'sealed.json'
            assert sha(p) == pin
            unit = read(p)
            assert not unit['GT_open_attempts']
            edits[d].update(unit['changes'])
            edits[d]['reused_teacher_calls'] += unit['calls']
            md = gaze.subset_metadata(epi.LABEL, root.name)
            previous = gaze.mask_from_seal(Path(unit['original']['folder']), md)
            gt = truth(md, epi.LABEL, root.name)
            for task in unit['tasks']:
                mask = gaze.mask_from_seal(Path(task['folder']), md)
                added, removed = mask & ~previous, previous & ~mask
                matches[d][task['method']].update(
                    added_match=int((added & gt).sum()), added_unmatched=int((added & ~gt).sum()),
                    removed_match=int((removed & gt).sum()), removed_unmatched=int((removed & ~gt).sum()))
            for task in [unit['original'], *unit['tasks']]:
                methods[task['method']].append(task)
        front = defaultdict(dict)
        for arm, tasks in methods.items():
            assert len(tasks) == 4
            result, _, error = original.result(tasks)
            assert error <= 1e-9
            front['ALL'][arm] = result['HOTA']
            slices = defaultdict(dict)
            for task in tasks:
                folder = Path(task['folder'])
                table = folder / 'results' / 'pedestrian_detailed.csv'
                evaluated = read(folder / 'official_completion.json')
                assert sha(table) == evaluated['detailed_sha256']
                with table.open() as stream:
                    for row in csv.DictReader(stream):
                        seq = row['seq']
                        for label in ('moving', 'still'):
                            if label in labels.get(seq, ()):
                                assert seq not in slices[label]
                                slices[label][seq] = original.unpack(row, hota)
            for label, seqs in slices.items():
                assert len(seqs) == 95
                front[label][arm] = float(hota.combine_sequences(seqs)['HOTA'].mean()*100)
        scores[d] = front
        assert len(set(front['still'].values())) == 1
        passed[d] = all(front[l]['F_RECOVER'] > max(front[l][a] for a in ('P', 'H_RECOVER', 'F_RANK'))
                        for l in ('ALL', 'moving'))
        for label in ('ALL', 'moving', 'still'):
            vals = front[label]
            rows.append([d, label, *[f'{vals[x]:.6f}' for x in ('P', *ARMS)],
                         f"{vals['F_RECOVER']-vals['P']:+.6f}"])
    # Preserve motion support and timing besides metrics.
    support = {v: read(Path(p)) for v, (p, _) in manifest['motion'].items()}
    same_recovery = {d: all(edits[d].get(arm + '_added', 0) == 0 for arm in ARMS[2:])
                     for d in DIRECTIONS}
    report = dict(seal=str(path), seal_sha256=sha(path), scores=scores, edits=edits, matches=matches,
                  support=support, official=official, passed=passed, new_teacher_calls=0, gpu_calls=0,
                  parent_protection_closure=same_recovery,
                  generation_wall_seconds=manifest['generation_wall_seconds'],
                  evaluation_wall_seconds=perf_counter()-start, GT_open_attempts=0)
    write(REPORT.with_suffix('.json'), report)
    content = '# KITTI 单侧运动证据与名单恢复\n\n'
    content += original.table(['方向', '切面', 'F25', *ARMS, 'F_RECOVER−F25'], rows)
    content += '\n\n' + original.table(
        ['方向', '单应替换行', '极线替换行', '单应补行', '极线补行', '复用教师调用'],
        [[d, *(edits[d].get(k, 0) for k in ('H_RANK_exchanges', 'F_RANK_exchanges',
                                           'H_RECOVER_added', 'F_RECOVER_added', 'reused_teacher_calls'))]
         for d in DIRECTIONS])
    content += ('\n\n' + original.table(
        ['视频', '三分数同有效候选', '单应运动证据', '极线运动证据'],
        [[v, r['geometry_rows'], *r['confirmed_rows']] for v, r in sorted(support.items())]))
    content += ('\n\n' + original.table(
        ['方向', '方法', '新增匹配', '新增未匹配', '删除匹配', '删除未匹配'],
        [[d, arm, *(row[k] for k in ('added_match', 'added_unmatched',
                                     'removed_match', 'removed_unmatched'))]
         for d in DIRECTIONS for arm, row in matches[d].items()]))
    content += '\n\n增删使用完整候选的一对一匹配标签作事后诊断。'
    if all(same_recovery.values()):
        content += ('\n\n恢复两臂与各自排序臂的名单相同。父方法的 LAST 已让同句同 ID 的'
                    '最新肯定答案持续生效，TYPE_GENERIC 也保留受保护成员。'
                    '所以可见的近期肯定和父名单为空互斥。初版合成检查只覆盖可修改的'
                    '任意名单，现已用真实父解码逻辑加入这一闭合性检查。')
    content += f"\n\n晋级门槛{'通过' if all(passed.values()) else '未通过'}。"
    content += '两方向各四个视频，报告点估计。静止表达逐元素保持原预测。'
    content += (f"生成用时 {report['generation_wall_seconds']:.1f}s，"
                f"独立评测用时 {report['evaluation_wall_seconds']:.1f}s。"
                '零新教师调用、零 GPU 推理，生成进程访问 GT 次数为零。\n\n')
    content += f'[预登记]({NAME}_PROTOCOL.md) · [机器记录]({NAME}.json)\n'
    REPORT.with_suffix('.md').write_text(content, encoding='utf-8')
    print(rows, edits, passed, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().phase]()
