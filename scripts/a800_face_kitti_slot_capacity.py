"""Separate track addresses from query allocation at the independent F25 clock."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_nomination_only as fixed
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_fixed_clock_matching import matching
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_observable_clock import blocks, by_frame, hold, truth_gains

NAME = 'face_kitti_slot_capacity_20261202'
OUT = fixed.OUT.with_name(NAME)
REPORT = fixed.primary.PUBLIC / NAME
gaze, read, write, sha = fixed.gaze, fixed.read, fixed.write, fixed.sha
ARMS = ('ORIGINAL_ADDRESS', 'SAME_QUERY', 'SAME_FRAME')


def allocate(gains, obs, run_ids, n_runs, slots, arm):
    frames = by_frame(obs)
    entries = {}
    for f, q, tr in slots:
        key = (f,) if arm == 'SAME_FRAME' else (f, q) if arm == 'SAME_QUERY' else (f, q, tr)
        if key in entries:
            continue
        cols = frames[f]
        if arm == 'SAME_FRAME':
            rows, visible = np.nonzero(gains[:, cols] > 0)
            cols = cols[visible]
        else:
            if arm == 'ORIGINAL_ADDRESS':
                cols = cols[obs[cols, 1] == tr]
                assert len(cols) == 1
            cols = cols[gains[q, cols] > 0]
            rows = np.full(len(cols), q, dtype=int)
        keys = rows*n_runs + run_ids[cols]
        entries[key] = (keys, gains[rows, cols], rows, cols)
    keys = [(f,) if arm == 'SAME_FRAME' else (f, q) if arm == 'SAME_QUERY' else (f, q, tr)
            for f, q, tr in slots]
    sets = [entries[key] for key in keys]
    chosen = matching([(group, weights) for group, weights, _, _ in sets], len(gains)*n_runs)
    addresses = []
    total = 0
    for slot, identity in chosen:
        group, weights, rows, cols = sets[slot]
        where, = np.flatnonzero(group == identity)
        addresses.append((rows[where], cols[where]))
        total += int(weights[where])
    return np.asarray(addresses, dtype=int).reshape(-1, 2), total


def contract():
    obs = np.array([[1, 7], [1, 8], [2, 7], [2, 8], [4, 8]])
    paths, run_ids, _ = blocks(obs)
    p = np.zeros((2, len(obs)), bool)
    y = np.array([[False, True, False, False, True],
                  [True, False, True, False, False]])
    _, gain, _ = truth_gains(p, y, paths)
    slots = [(1, 0, 7), (1, 0, 7), (4, 0, 8)]
    answer = []
    for arm in ARMS:
        picked, reduction = allocate(gain, obs, run_ids, len(paths), slots, arm)
        actual, _ = hold(p, picked, y[tuple(picked.T)], paths, run_ids, obs)
        assert (p != y).sum() - (actual != y).sum() == reduction
        answer.append(reduction)
    assert answer == [1, 1, 3]
    print('PASS fixed query constraints, at-most-one purchase per query/continuous track, current answers',
          flush=True)


def plan():
    guard = gaze.generation_guard()
    files = []
    for job in fixed.registration():
        case = job['unit']['case']
        ref = Path(job['reference'])/'sealed.json'
        pin = job['reference_sha256']
        assert sha(ref)==pin
        r = read(ref)
        book = Path(r['book'])
        assert sha(book)==r['answers_sha'] and not r['GT_open_attempts']
        md = gaze.subset_metadata('KITTI-V2', case['evaluated_video'])
        keys = {r['expression_id']: i for i, r in enumerate(md['episodes'])}
        events = fixed.primary.events(read(book), keys)
        slots = [(f, q, tr) for f, rows in sorted(events.items()) for q, tr, _ in rows]
        assert len(slots)==len(set(slots))==r['calls']
        files.append(dict(case=case, reference=str(ref), parent_pin=pin, slots=slots,
                          book_sha=sha(book), parent=dict(r['task'], method='P')))
    assert len(files)==8 and not guard
    write(OUT/'before_GT.json', dict(units=files, GT_open_attempts=0))


def diagnose(project):
    from scripts.a800_face_proxy_risk import truth

    case = project['case']
    d, v = case['pair'], case['evaluated_video']
    home = OUT/'units'/d/v
    marker = home/'sealed.json'
    if marker.exists():
        r = read(marker)
        assert r['parent_pin']==project['parent_pin']
        return str(marker),sha(marker)
    assert sha(Path(project['reference']))==project['parent_pin']
    md = gaze.subset_metadata('KITTI-V2',v)
    obs = np.asarray(md['videos'][v]['observations'])
    parent = gaze.mask_from_seal(Path(project['parent']['folder']),md)
    y = truth(md,'KITTI-V2',v)
    runs, run_ids, _ = blocks(obs)
    _, gain, _ = truth_gains(parent,y,runs)
    rows = {}
    for arm in ARMS:
        addresses,reduction = allocate(gain,obs,run_ids,len(runs),project['slots'],arm)
        out, covered = hold(parent,addresses,y[tuple(addresses.T)],runs,run_ids,obs)
        assert len(addresses)<=len(project['slots'])
        assert reduction==int((parent!=y).sum()-(out!=y).sum())
        destination = home/arm
        gaze.seal_mask(destination,md,out.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],method=arm,
                       status='SEALED_ORACLE_AFTER_GT', GT_open_attempts=len(md['episodes']),
                       extra=dict(offline_oracle_uses_GT=True,
                                  truth_source='complete one-to-one candidate match', truth_reads=len(md['episodes'])))
        rows[arm] = dict(task=dict(pair=d,video=v,method=arm,folder=str(destination)), reduction=reduction,
                         selected=len(addresses), covered=int(covered.sum()),
                         added_gt=int((out & ~parent & y).sum()), lost_gt=int((~out & parent & y).sum()),
                         added_unmatched=int((out & ~parent & ~y).sum()),
                         removed_unmatched=int((~out & parent & ~y).sum()))
    assert list(r['reduction'] for r in rows.values())==sorted(r['reduction'] for r in rows.values())
    write(marker, dict(parent=project['parent'], parent_pin=project['parent_pin'], stats=rows,
                       slots=len(project['slots']), offline_oracle_uses_GT=True))
    print(d,v,[x['reduction'] for x in rows.values()],flush=True)
    return str(marker),sha(marker)


def evaluate():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start = perf_counter()
    sealed = OUT/'before_GT.json'
    incoming = read(sealed)
    assert len(incoming['units'])==8 and not incoming['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        files = dict(pool.map(diagnose,incoming['units']))
    rows = [read(Path(p)) for p in files]
    tasks = [r['task'] for unit in rows for r in unit['stats'].values()]
    assert len(tasks)==24
    write(OUT/'oracle_seal.json', dict(source=sha(sealed), units=files, tasks=tasks))
    with ProcessPoolExecutor(12) as pool:
        assert len(list(pool.map(oracle_evaluate,tasks)))==24
    group = defaultdict(lambda: defaultdict(list))
    data = {}
    for u in rows:
        group[u['parent']['pair']]['P'].append(u['parent'])
        for a,r in u['stats'].items():
            group[u['parent']['pair']][a].append(r['task'])
    for d, part in group.items():
        arms = {}
        for a, jobs in part.items():
            stats,_,error = result(jobs)
            assert len(jobs)==4 and error<=1e-9
            if a!='P':
                counts = [u['stats'][a] for u in rows if u['parent']['pair']==d]
                stats.update({k:sum(r[k] for r in counts) for k in
                              ('reduction','selected','covered','added_gt','lost_gt','added_unmatched','removed_unmatched')})
            arms[a] = stats
        data[d] = arms
    elapsed = perf_counter()-start
    write(REPORT.with_suffix('.json'), dict(results=data, oracle_seal=sha(OUT/'oracle_seal.json'),
          original_slots={d:sum(u['slots'] for u in rows if u['parent']['pair']==d) for d in data},
          GPU_calls=0, new_teacher_calls=0, seconds=elapsed))
    lines = [[d,a,f"{arms[a]['HOTA']:.4f}",f"{arms[a]['HOTA']-arms['P']['HOTA']:+.4f}",
              *[arms[a].get(k,'—') for k in ('reduction','selected','added_gt','lost_gt','added_unmatched','removed_unmatched')]]
             for d,arms in sorted(data.items()) for a in ('P',*ARMS)]
    doc = '# KITTI 原付费时钟的选句与选轨迹容量\n\n'
    doc += ('【ORACLE，仅诊断】复用独立 F25 每个方向 5,228 个原时刻与候选全集。'
            '三个构造从原址、固定原句换轨迹、同帧同时换句和轨迹逐级放宽。'
            '当前完美回答只沿同一连续段持有，每个句–连续段最多买一次。'
            '离线最大权匹配用整个连续段的净行改变量选择地址。保留父方法的其他真实证据并允许完美改写，'
            '故它量化的是乐观容量。构造优化成员错误，表中 HOTA 是官方评测值。\n\n')
    doc += table(['方向','方案','HOTA','差','净减成员错误','使用槽','新增匹配','丢失匹配','新增未匹配','删未匹配'],lines)
    doc += f'\n\n单独的 GT 进程在无 GT 时钟封存后运行，24 套诊断预测完成官方评测。零新 GPU／教师，处理用时 {elapsed:.1f}s。\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    print(lines,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract','plan','evaluate'))
    globals()[parser.parse_args().phase]()
