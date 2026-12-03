"""Screen broader causal cross-query selection on the existing fixation clock."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_packed_clock_full as clock
from scripts import a800_face_packed_clock_reach as reach
from scripts.a800_face_latest_count_identity import visible_age

NAME = 'face_coverage_priority_20261204'
OUT = Path('/dev/shm') / NAME
PROTOCOL = clock.PUBLIC / (NAME + '_PROTOCOL.md')
read, write, sha = clock.read, clock.write, clock.sha


def candidates(obs, raw, base, book, budgets, compatibility, names, types, ttl):
    frames = clock.gaze.by_frame(obs)
    age = visible_age(obs)
    paid = defaultdict(set)
    for t, q, track, *_ in book:
        paid[t].add((q, track))
    history = deque()
    recent = Counter()
    seen = {}
    rows = []
    last_frame = None
    for slot, ((t, q, track, view, _), capacity) in enumerate(zip(book, budgets, strict=True)):
        while history and history[0][0] <= t - ttl:
            _, past_query = history.popleft()
            recent[past_query] -= 1
        seen[q, track] = t
        if not capacity:
            continue
        if last_frame != t:
            columns = frames[t]
            row_index = {int(obs[j, 1]): int(j) for j in columns}
            ranks = {}
            last_frame = t
        column = row_index[track]
        kind = types[column]
        if kind not in ranks:
            peers = columns[types[columns] == kind]
            ranks[kind] = peers, (rankdata(raw[:, peers], axis=1, method='average') - .5) / len(peers)
        peers, rank = ranks[kind]
        current = rank[:, np.searchsorted(peers, column)]
        risk = np.where(base[:, column], 1 - current, current)
        start = max(t - ttl + 1, t - int(age[column]))
        options = [
            other for other in compatibility[view, kind, q]
            if (other, track) not in paid[t] and seen.get((other, track), -ttl - 1) < start
        ]
        options.sort(key=lambda other: (-risk[other] / np.sqrt(1 + recent[other]), names[other]))
        for other in options[:capacity]:
            seen[other, track] = t
            recent[other] += 1
            history.append((t, other))
            rows.append(dict(t=t, q=q, track=track, slot=slot, probabilities=[[other, None, None]]))
    return rows


def contract():
    obs = np.array([[t, k] for t in (0, 1, 2, 3) for k in (1, 2)])
    book = [(t, 0, 1, 'CROP', .5) for t in (0, 1, 2, 3)]
    raw = np.tile([[.7, .3]], (3, 4))
    base = np.zeros_like(raw, dtype=bool)
    options = {('CROP', 1, 0): [0, 1, 2]}
    rules = ['x', 'b', 'a']
    capacity = [1, 1, 1, 0]
    got = candidates(obs, raw, base, book, capacity, options, rules, np.ones(len(obs), int), 2)
    assert [r['probabilities'][0][0] for r in got] == [2, 1, 2]
    assert got[:2] == candidates(obs[:4], raw[:, :4], base[:, :4], book[:2],
                                  capacity[:2], options, rules, np.ones(4, int), 2)
    print('PASS stable ties, causal horizon, new-query capacity and prefix repeatability', flush=True)


def plan_unit(item):
    guard = clock.gaze.generation_guard()
    _, _, prior, source = reach.inputs(*item)
    d, v, _, target, metadata, obs, base, raw = clock.archive.bank(source['unit'])
    texts = [q['query_text'] for q in metadata['episodes']]
    names = [q['expression_id'] for q in metadata['episodes']]
    book = source['paid']
    types = (clock.KINDS.typed_candidates(metadata['videos'][v])[0]
             if target == 'KITTI-V2' else np.ones(len(obs), int))
    compatible = {}
    for view in {r[3] for r in book}:
        families = [clock.shared.query_family(text, view) for text in texts]
        by_route = defaultdict(list)
        for i, (kind, route, _) in enumerate(families):
            by_route[kind if target == 'KITTI-V2' else 1, route].append(i)
        for kind in np.unique(types):
            for q, (_, route, _) in enumerate(families):
                compatible[view, kind, q] = by_route[kind, route]
    limit = list(map(len, prior['selected']))
    ttl = clock.archive.FPS[target]
    planned = candidates(obs, raw, base, book, limit, compatible, names, types, ttl)
    keep = obs[:, 0] <= prior['mid']
    count = sum(t <= prior['mid'] for t, *_ in book)
    prefix = candidates(obs[keep], raw[:, keep], base[:, keep], book[:count], limit[:count],
                        compatible, names, types[keep], ttl)
    assert prefix == [p for p in planned if p['t'] <= prior['mid']]
    edits = reach.support(obs, base.shape, book, planned, ttl)
    dest = OUT / 'support' / d / v
    dest.mkdir(parents=True, exist_ok=True)
    mask = dest / 'mask.npz'
    np.savez_compressed(mask, shape=base.shape, bits=np.packbits(edits.ravel()))
    plan = dest / 'addresses.json'
    write(plan, planned)
    receipt = dest / 'unit.json'
    assert not guard
    write(receipt, dict(source=item, data=sha(mask), count=int(edits.sum()), schedule=sha(plan),
                        direction=d, planned=len(planned), limit=sum(limit), calls=prior['calls'],
                        tokens=prior['tokens'], queries=len(texts), GT_open_attempts=0))
    return str(receipt), sha(receipt)


def prepare():
    contract()
    guard = clock.gaze.generation_guard()
    started = perf_counter()
    parent = clock.OUT / 'before_GT.json'
    evidence = clock.OUT / 'evidence_seal.json'
    assert read(parent)['sources'][str(evidence)] == sha(evidence) and not read(parent)['GT_open_attempts']
    saved = read(evidence)
    assert saved['passed'] and not saved['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(plan_unit, saved['units'].items()))
    totals = defaultdict(Counter)
    for f, h in units.items():
        assert sha(Path(f)) == h
        row = read(Path(f))
        keys = ('planned', 'limit', 'calls', 'tokens', 'queries', 'count')
        totals[row['direction']].update({k: row[k] for k in keys})
    assert not guard and len(units) == 148
    assert [sum(x[k] for x in totals.values()) for k in ('calls', 'tokens', 'queries')] == [14038, 2422554, 3506]
    assert all(x['planned'] <= x['limit'] for x in totals.values())
    write(OUT / 'scope.json', dict(units=units, protocol=sha(PROTOCOL), generation=sha(parent),
                                    totals=totals, seconds=perf_counter() - started, GT_open_attempts=0))
    print('PRIORITY SCOPE SEALED', dict(totals), flush=True)


def evaluate():
    reach.evaluate(title='按覆盖优先的共享视野选址',
                   observation='新计划中的跨句地址', section='固定计划的理想纠正范围')
    path = clock.PUBLIC / (NAME + '.json')
    report = read(path)
    planned = read(OUT / 'scope.json')
    reference = read(clock.PUBLIC / (clock.NAME + '_REACH.json'))
    old = reference['summary']['task'] - reference['summary']['base']
    delta = report['summary']['task'] - report['summary']['base']
    passed = delta >= 1.0 and delta >= 2 * old
    count = sum(x['planned'] for x in planned['totals'].values())
    debit = sum(x['limit'] for x in planned['totals'].values())
    write(path, dict(report, planning=planned['totals'], planned_suffixes=count, suffix_cap=debit,
                     current_oracle_gain=delta, preceding_oracle_gain=old, passes_prescreen=passed,
                     new_teacher=0, new_gpu=0))
    note = clock.PUBLIC / (NAME + '.md')
    lines = note.read_text().splitlines()
    lines[2:2] = [f'旧选址的理想增益为 {old:+.6f} HOTA。本次为 {delta:+.6f}，'
                  f'筛查门槛{"通过" if passed else "未通过"}。新计划在允许的 {debit:,} 个文本位置中'
                  f'安排了 {count:,} 个。每个视频保持原付费地址和视觉费用。这是事后理想纠正，'
                  '新增教师问答和 GPU 使用均为 0。', '']
    note.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage', choices=('contract', 'prepare', 'oracle', 'evaluate'))
    args = cli.parse_args()
    reach.NAME, reach.ROOT, reach.PROTOCOL = NAME, OUT, PROTOCOL
    if args.stage in ('prepare', 'contract', 'evaluate'):
        globals()[args.stage]()
    else:
        getattr(reach, args.stage)()

