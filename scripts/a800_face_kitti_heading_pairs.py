"""Pair paid KITTI heading observations at an unchanged per-frame visual clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_paid_heading_rank as paid
from scripts import a800_face_kitti_vehicle_heading as heading
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_heading_pairs_20261203'
OUT = paid.OUT.with_name(NAME)
gaze, read, sha, write = paid.gaze, paid.read, paid.sha, paid.write
KEYS = paid.KEYS


def heading_side(text):
    matched = parse(text)
    return 0 if not matched else (-1 if matched[0] == 'left' else 1)


def frame_pair(slots, observations, scores, declared):
    """Find a near-boundary car pair using only frozen current-frame margins."""
    candidates = []
    for q in dict.fromkeys(s['query_id'] for s in slots):
        side = declared[q]
        pool = [i for i, (track, kind, edge) in enumerate(observations)
                if kind == 1 and (not side or edge == side)]
        sign = scores[q]
        inside = sorted((i for i in pool if sign[i] > 0), key=lambda i: (sign[i], observations[i][0]))
        outside = sorted((i for i in pool if sign[i] <= 0), key=lambda i: (-sign[i], observations[i][0]))
        if not inside or not outside:
            continue
        x, y = inside[0], outside[0]
        pair = [(q, int(observations[i][0])) for i in (x, y)]
        addresses = [(r['query_id'], r['track_id']) for r in slots]
        retained = set(pair) & set(addresses)
        vacant = [i for i, a in enumerate(addresses) if a not in retained]
        moving = sorted(vacant, key=lambda i: (addresses[i][0] != q, i))
        swap = [(i, a) for i, a in zip(moving, [a for a in pair if a not in retained])]
        assert len(swap) + len(retained) == 2
        candidates.append((len(pair) - len(retained), float(sign[x] - sign[y]), q, pair, swap))
    if not candidates:
        return None
    _, _, q, pair, swap = min(candidates, key=lambda r: r[:3])
    return q, pair, swap


def plan_one(job):
    d, v = (job['case'][k] for k in ('pair', 'evaluated_video'))
    target = heading.probe.TARGET
    meta = gaze.subset_metadata(target, v)
    bank = meta['videos'][v]
    obs = np.asarray(bank['observations'])
    kinds = heading.tracker.typed_candidates(bank)[0]
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']], float)
    with Image.open(Path(bank['image_root']) / f'{obs[0, 0]:06d}.png') as frame:
        width = frame.width
    sides = np.where(boxes[:, 0] + boxes[:, 2] <= width / 2, -1, np.where(boxes[:, 0] >= width / 2, 1, 0))
    file = Path(job['case']['temporal_queries'])
    assert sha(file) == job['case']['temporal_queries_sha256']
    query = {r['query_id']: r for r in read(file)['queries']}
    meta_global = [q for q in gaze.metadata(target)['episodes'] if q['video_id'] == v]
    book = Path(job['book'])
    assert sha(book) == job['inputs'][str(book)]
    original = read(book)
    groups = defaultdict(list)
    declared = {}
    for slot, item in enumerate(original):
        q = item['query_id']
        rule = heading.scope(query[q]['query_text'])
        if rule is not None and rule[0] == 0:
            groups[item['frame_id'], item['view']].append((slot, item))
            declared[q] = heading_side(query[q]['query_text'])
    counts = Counter(groups=len(groups), opportunities=sum(len(group) >= 2 for group in groups.values()))
    if not groups:
        return v, dict(pair=d, book=str(book), sha=sha(book), count=dict(counts),
                       total=len(original), pairs=[], replace={})
    model = gaze.PAIRS[d][0]
    bank_margin = gaze.margin_bank(target, model)
    margins = {q['expression_id']: bank_margin[q['start']:q['stop']] for q in meta_global
               if q['expression_id'] in declared}
    frames = gaze.by_frame(obs)
    changes, pairs = {}, []
    for (t, view), items in groups.items():
        if len(items) < 2:
            continue
        at = frames[t]
        features = list(zip(obs[at, 1], kinds[at], sides[at], strict=True))
        rows = [r for _, r in items]
        chosen = frame_pair(rows, features, {q: m[at] for q, m in margins.items()}, declared)
        if chosen is None:
            continue
        q, addresses, swapped = chosen
        assert query[q]['view'] == view
        counts['pair_lists'] += 1
        counts['retained_pair_lists' if not swapped else 'new_pair_lists'] += 1
        counts['moved_slots'] += len(swapped)
        pairs.append(dict(frame=t, query=q, tracks=[a[1] for a in addresses], view=view))
        for i, (new_q, tr) in swapped:
            slot = items[i][0]
            assert new_q == q
            changes[slot] = [int(t), q, tr]
    per_frame = defaultdict(set)
    for i, r in enumerate(original):
        t, q, tr = changes.get(i, (r['frame_id'], r['query_id'], r['track_id']))
        assert t == r['frame_id'] and query[q]['view'] == r['view']
        assert (q, tr) not in per_frame[t]
        per_frame[t].add((q, tr))
    return v, dict(pair=d, book=str(book), sha=sha(book), count=dict(counts), total=len(original),
                   pairs=pairs, replace=changes)


def contract():
    slots = [{'query_id': 'a', 'track_id': 1}, {'query_id': 'b', 'track_id': 3}]
    o = [(1, 1, 1), (2, 1, 1), (3, 1, -1), (4, 2, 1)]
    s = {'a': np.array([.4, -.1, .1, -.01]), 'b': np.array([.2, -.05, -.1, -.01])}
    assert frame_pair(slots, o, s, {'a': 1, 'b': -1}) == ('a', [('a', 1), ('a', 2)], [(1, ('a', 2))])
    assert frame_pair(slots, o, s, {'a': -1, 'b': -1}) is None
    print('PASS causal frozen boundary, exactly two distinct candidates and geometry gates', flush=True)


def preflight():
    guard = gaze.generation_guard()
    contract()
    upstream, jobs = paid.jobs()
    totals = defaultdict(dict)
    for job in jobs:
        v, record = plan_one(job)
        totals[record['pair']][v] = record
    assert not guard
    for d, videos in totals.items():
        print(d, {k: v['count'] for k, v in videos.items()}, flush=True)
    write(OUT / 'capacity.json', dict(inputs=sha(upstream), units=totals, GT_open_attempts=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'preflight'))
    globals()[parser.parse_args().phase]()
