"""Measure same-frame comparative coverage at the original visual-call budget."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_kitti_heading_pairs as heading_plan
from scripts import a800_face_road_motion as road
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_kitti_predicate_pairs_20261203'
OUT = heading_plan.OUT.with_name(NAME)
gaze, read, sha, write = heading_plan.gaze, heading_plan.read, heading_plan.sha, heading_plan.write
TARGET = 'KITTI-V2'
REFRESH_FRAMES = 10


def routes(queries):
    positions = parse_v4_query_semantics([r['query_text'] for r in queries])
    selected = {}
    for i, (q, pos) in enumerate(zip(queries, positions, strict=True)):
        text = q['query_text']
        kind, _ = intent(text)
        motion, _ = road.query_group(text)
        head = heading_plan.heading.scope(text)
        if not kind or (motion == 'other' and head is None and not pos['side']):
            continue
        family = 'heading' if head is not None else 'side' if pos['side'] else motion
        side = heading_plan.heading_side(text) if pos['side'] else 0
        selected[q['query_id']] = i, kind, side, family, q['view']
    return selected


def list_pair(tracks, sides, kinds, scores, kind, side):
    pool = (kinds == kind) & ((sides == side) if side else True)
    inside = np.flatnonzero(pool & (scores > 0))
    outside = np.flatnonzero(pool & (scores <= 0))
    if not len(inside) or not len(outside):
        return None
    best_in = min(inside, key=lambda i: (scores[i], tracks[i]))
    best_out = min(outside, key=lambda i: (-scores[i], tracks[i]))
    return (int(tracks[best_in]), int(tracks[best_out])), float(scores[best_in] - scores[best_out])


def schedule(obs, kinds, sides, margins, route, original):
    slots = defaultdict(list)
    for i, slot in enumerate(original):
        slots[slot['frame_id']].append((i, slot['view'], slot['query_id'], slot['track_id']))

    changes, chosen = {}, []
    timeline, last_paid, prev, prev_frame = {}, {}, set(), None
    retained, possible, pair_count = Counter(), Counter(), Counter()
    counters = Counter()
    for f, ix in sorted(gaze.by_frame(obs).items()):
        frame = int(f)
        tracks = obs[ix, 1]
        present = set(tracks)
        continuing = present & prev if prev_frame == f - 1 else set()
        for tr in present - continuing:
            timeline[tr] = frame
        prev, prev_frame = present, f
        if frame not in slots:
            continue
        views = defaultdict(list)
        for row in slots[frame]:
            views[row[1]].append(row)
        for view, rows in sorted(views.items()):
            addresses = {(q, tr): i for i, _, q, tr in rows}
            assert len(addresses) == len(rows)
            donors = {}
            for addr, slot in addresses.items():
                tr = addr[1]
                seen = last_paid.get(addr, -REFRESH_FRAMES - 1)
                if frame - REFRESH_FRAMES <= seen and seen >= timeline[tr]:
                    donors[slot] = frame - seen
            counters['donor_slots'] += len(donors)
            if len(rows) < 2:
                continue
            counters['same_view_clocks'] += 1
            alternatives = []
            for q, (i, kind, side, family, qview) in route.items():
                if qview != view:
                    continue
                pair = list_pair(tracks, sides[ix], kinds[ix], margins[i, ix], kind, side)
                if pair is None:
                    continue
                possible[family] += 1
                track_pair, gap = pair
                wanted = [(q, tr) for tr in track_pair]
                used = {addresses[a] for a in wanted if a in addresses}
                missing = [a for a in wanted if a not in addresses]
                if not missing:
                    retained[family] += 1
                    continue
                movable = sorted(donors.keys() - used, key=lambda s: (donors[s], s))
                if len(movable) >= len(missing):
                    alternatives.append((gap, len(missing), q, track_pair, family, movable, missing))
            if not alternatives:
                continue
            _, _, q, pair, family, movable, missing = min(alternatives, key=lambda a: a[:3])
            for slot, (_, tr) in zip(movable[:len(missing)], missing, strict=True):
                changes[slot] = (frame, q, tr)
            pair_count[family] += 1
            chosen.append(dict(frame=frame, view=view, query=q, tracks=pair, family=family))
        played = set()
        for i, view, q, tr in slots[frame]:
            t, next_q, next_tr = changes.get(i, (frame, q, tr))
            assert t == frame and next_tr in present and (next_q, next_tr) not in played
            if i in changes:
                assert route[next_q][-1] == view
            played.add((next_q, next_tr))
            last_paid[next_q, next_tr] = frame

    return dict(replace=changes, pairs=chosen, total=len(original), moved=len(changes),
                scopes=dict(Counter(r[3] for r in route.values())), possible=dict(possible),
                already_paired=dict(retained), new_pairs=dict(pair_count), **counters)


def continuity_schedule(obs, kinds, sides, margins, route, original):
    output = schedule(obs, kinds, sides, margins, route, original)
    # Repeat with the same prefix and no future observations, boxes, margins or requests.
    cutoff = int((obs[0, 0] + np.max(obs[:, 0])) // 2)
    prefix = obs[:, 0] <= cutoff
    x = schedule(obs[prefix], kinds[prefix], sides[prefix], margins[:, prefix],
                 route, [slot for slot in original if slot['frame_id'] <= cutoff])
    full_prefix = [item for item in output['pairs'] if item['frame'] <= cutoff]
    assert full_prefix == x['pairs']
    old_indices = [i for i, row in enumerate(original) if row['frame_id'] <= cutoff]
    assert {old_indices[i]: v for i, v in x['replace'].items()} == {
        i: v for i, v in output['replace'].items() if v[0] <= cutoff}
    return output


def unit(job):
    c = job['case']
    d, video = c['pair'], c['evaluated_video']
    path = Path(c['temporal_queries'])
    book = Path(job['book'])
    assert sha(path) == c['temporal_queries_sha256'] and sha(book) == job['inputs'][str(book)]
    queries = read(path)['queries']
    bank = gaze.subset_metadata(TARGET, video)['videos'][video]
    obs = np.asarray(bank['observations'])
    kinds, _ = typed_candidates(bank)
    boxes = np.asarray([row.split(',')[2:6] for row in bank['lines']], float)
    with Image.open(Path(bank['image_root']) / f'{obs[0, 0]:06d}.png') as frame:
        middle = frame.width / 2
    sides = np.where(boxes[:, 0] + boxes[:, 2] <= middle, -1, np.where(boxes[:, 0] >= middle, 1, 0))
    slices = [r for r in gaze.metadata(TARGET)['episodes'] if r['video_id'] == video]
    assert [r['expression_id'] for r in slices] == [r['query_id'] for r in queries]
    scores = gaze.margin_bank(TARGET, gaze.PAIRS[d][0])
    margin = np.stack([scores[q['start']:q['stop']] for q in slices])
    assert margin.shape == (len(queries), len(obs)) and np.isfinite(margin).all()
    record = continuity_schedule(obs, kinds, sides, margin, routes(queries), read(book))
    return f'{d}/{video}', dict(record, book=str(book), book_sha=sha(book), queries_sha=sha(path))


def contract():
    obs = np.array([(0, 1), (0, 2), (0, 3), (0, 4),
                    (1, 1), (1, 2), (1, 3), (1, 4),
                    (2, 1), (2, 2), (2, 3), (2, 4)])
    margin = np.asarray([[.3, -.2, .1, .2] * 3])
    route = {'a': (0, 1, 1, 'side', 'pair')}
    kinds, sides = np.ones(len(obs)), np.tile([1, 1, -1, -1], 3)
    log = [dict(frame_id=t, query_id='b', view='pair', track_id=i) for t in (0, 2) for i in (3, 4)]
    result = continuity_schedule(obs, kinds, sides, margin, route, log)
    assert result['replace'] == {2: (2, 'a', 1), 3: (2, 'a', 2)}
    visible = np.arange(len(obs)) != 6
    result = schedule(obs[visible], kinds[visible], sides[visible], margin[:, visible], route, log)
    assert result['moved'] == 0
    print('PASS history eligibility, camera clock, visibility gap and prefix invariance', flush=True)


def run():
    guard = gaze.generation_guard()
    contract()
    source, jobs = heading_plan.paid.jobs()
    records = dict(unit(job) for job in jobs)
    heading_file = heading_plan.OUT / 'capacity.json'
    narrow = read(heading_file)
    assert not guard and not narrow['GT_open_attempts'] and narrow['inputs'] == sha(source)
    narrow_rows = [z for v in narrow['units'].values() for z in v.values()]
    compact = {key: {k: v for k, v in z.items() if k not in ('replace', 'pairs')} for key, z in records.items()}
    rows = [[key, v['total'], v.get('same_view_clocks', 0), v.get('donor_slots', 0),
             sum(v['possible'].values()), sum(v['new_pairs'].values()), v['moved'],
             ', '.join(f'{k} {n}' for k, n in sorted(v['new_pairs'].items())) or '0']
            for key, v in compact.items()]
    h_new = sum(z['count'].get('new_pair_lists', 0) for z in narrow_rows)
    h_move = sum(z['count'].get('moved_slots', 0) for z in narrow_rows)
    audit = dict(comparison_plan=sha(source), narrow_sha=sha(heading_file), GT_open_attempts=0,
                 new_teacher_calls=0, gpu_hours=0, prefix_checks=len(records))
    path = OUT / 'capacity.json'
    write(path, dict(units=records, audit=audit))
    write(PUBLIC / f'{NAME}.json', dict(units=compact, audit=audit, schedule=str(path),
                                       schedule_sha=sha(path), narrow=dict(new=h_new, moved=h_move)))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# KITTI 原预算内的同帧配对容量',
        '沿用正式 F25 每一帧、每种看法的提问槽。候选使用固定 MOT 类别与当前帧冻结分数。'
        '同一句子在阈值两边各取最接近的轨迹。方位句只用完全落在指定半幅的框。'
        '优先选择原始 margin 间距最小的配对。新问题只能替换过去 10 帧已问过且连续可见的地址。'
        '每帧每种看法最多替换一对。八个方向视频均通过截断输入后逐项一致的测试。',
        f'窄版仅允许在本来就在提问的反向车辆句之间借位。新增 {h_new} 对，替换 {h_move} 个槽。',
        table(['方向/视频', '原槽', '同类看法多槽时刻', '可替换槽', '阈值两侧可配名单',
               '新增名单', '替换槽', '新增谓词'], rows),
        'C2/C5 均为已使用过的验证集。总呼叫、token、墙钟的实际等价性需要独立推理验证。'
        '本轮生成 0 份预测，GT 打开 0 次，教师调用 0 次。',
        'PInVerify 在所测设置中未发现主动选视角的稳定收益。本轮因此先测问题所在帧能否提供可区分的候选。'
        'DRA-SAM 的分歧采样启发了同帧阈值两侧配对。'
        '这些是跨任务机制借鉴。相同画面上的教师排序、HOTA 与贡献尚需后续验证。'
        ' [PInVerify](https://arxiv.org/abs/2605.30639) · [DRA-SAM](https://arxiv.org/abs/2610.33057)',
    )) + '\n', encoding='utf-8')
    print(rows, flush=True)


if __name__ == '__main__':
    run()
