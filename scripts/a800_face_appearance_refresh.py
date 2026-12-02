"""GT-free test of causal reuse of an already observed DINO descriptor."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.a800_face_raw_margin_replay import MissingAnswer
from scripts import a800_face_causal_raw_frontend as raw
from scripts.a800_face_measurement_tables import table

cold, gaze, read, sha, write = raw.cold, raw.gaze, raw.read, raw.sha, raw.write
NAME = 'face_appearance_refresh_20261202'
OUT = cold.OUT.parent / NAME
POLICIES = ('DENSE', 'FIXED4', 'EVENT')


def addresses(obs, xywh, fps, policy):
    past = {}
    picks = []
    for i, ((frame, track), box) in enumerate(zip(obs, xywh, strict=True)):
        j = past.get(track)
        refresh = j is None or policy == 'DENSE'
        if not refresh:
            age = int(frame - obs[j, 0])
            if policy == 'FIXED4':
                refresh = age >= (fps + 3) // 4
            else:
                prior = xywh[j]
                distance = np.linalg.norm((prior[:2] + .5 * prior[2:]) - (box[:2] + .5 * box[2:]))
                area = np.prod(box[2:]) / max(np.prod(prior[2:]), 1.)
                refresh = (age >= (fps + 1) // 2 or distance >= .5 * np.linalg.norm(prior[2:])
                           or not 1 / 1.5 <= area <= 1.5)
        if refresh:
            past[track] = i
        picks.append(past[track])
    return np.asarray(picks)


def pixel_addresses(obs, geometric, thumbnails, fps):
    """Reallocate exactly the causal geometry budget within the current frame."""
    from scripts.a800_face_appearance_refresh_signal import colour_change

    last = {}
    selected = np.empty(len(obs), dtype=int)
    valid = thumbnails.sum(axis=2) > 0
    for ids in gaze.by_frame(obs).values():
        budget = int((geometric[ids] == ids).sum())
        fresh = [i for i in ids if obs[i, 1] not in last]
        current = np.asarray([i for i in ids if obs[i, 1] in last], dtype=int)
        assert len(fresh) <= budget
        if len(current):
            past = np.asarray([last[obs[i, 1]] for i in current])
            age = obs[current, 0] - obs[past, 0]
            novelty, _ = colour_change(thumbnails, valid, current, past)
            overdue = age >= fps
            order = np.lexsort((current, -age, -np.where(overdue, age, novelty), ~overdue))
            fresh.extend(current[order[:budget-len(fresh)]])
        for i in fresh:
            last[obs[i, 1]] = i
        selected[ids] = [last[obs[i, 1]] for i in ids]
        assert (selected[ids] == ids).sum() == budget
    return selected


def unit(item):
    (d, video), policy, scope = item
    guard = gaze.generation_guard()
    target = gaze.PAIRS[d][1]
    directory = OUT / scope / d / video / policy
    folder = directory / 'student' / d / target / video
    seal_path = directory / 'sealed.json'
    if seal_path.exists():
        saved = read(seal_path)
        assert not saved['GT_open_attempts'] and sha(directory / 'addresses.npy') == saved['map']
        return saved
    folder.mkdir(parents=True, exist_ok=True)
    bank = gaze.metadata(target)['videos'][video]
    obs = np.asarray(bank['observations'])
    assert (np.diff(obs[:, 0]) >= 0).all()
    box = np.array([row.split(',')[2:6] for row in bank['lines']], float)
    fps = dict(Dance=20, SportsMOT=25, **{'KITTI-V2': 10})[target]
    built = gaze.INPUT / 'student' / d / target / video
    feature = np.load(built / 'features.npy', mmap_mode='r')
    valid = np.load(built / 'valid.npy', mmap_mode='r')
    np.testing.assert_array_equal(obs, np.load(built / 'observations.npy'))
    stop = np.searchsorted(obs[:, 0], np.unique(obs[:, 0])[len(np.unique(obs[:, 0])) // 2])
    thumbnail_cost = None
    if policy == 'PIXEL':
        from scripts.a800_face_appearance_refresh_signal import thumbnail_histograms

        hist, thumbnail_cost = thumbnail_histograms(bank['image_root'], target, obs, box)
        geom = addresses(obs, box, fps, 'EVENT')
        pick = pixel_addresses(obs, geom, hist, fps)
        truncated = pixel_addresses(obs[:stop], geom[:stop], hist[:stop], fps)
    else:
        pick = addresses(obs, box, fps, policy)
        truncated = addresses(obs[:stop], box[:stop], fps, policy)
    assert np.array_equal(obs[pick, 1], obs[:, 1]) and (obs[pick, 0] <= obs[:, 0]).all()
    np.testing.assert_array_equal(pick[:stop], truncated)
    fresh = pick == np.arange(len(obs))
    keep = valid & valid[pick]
    base, reused = feature[keep], feature[pick[keep]]
    cos = np.einsum('ij,ij->i', base, reused) / (np.linalg.norm(base, axis=1) * np.linalg.norm(reused, axis=1))
    np.save(folder / 'features.npy', feature[pick])
    np.save(folder / 'valid.npy', valid[pick])
    np.save(folder / 'observations.npy', obs)
    np.save(directory / 'addresses.npy', pick)

    if scope in ('DANCE_FULL','PIXEL_PILOT'):
        independent = cold.OUT.with_name('face_causal_f25_independent_20261202')
        timing = independent / 'units' / d / video
        seal = timing / 'sealed.json'
        assert read(independent / 'before_GT.json')['units'][str(timing)] == sha(seal)
        parent = read(seal)
        book = Path(parent['book'])
        registration = read(cold.primary.OUT / 'plan.json')
        u = next(u for u in registration['units'] if (u['case']['pair'], u['case']['evaluated_video']) == (d, video))
    else:
        timing = cold.OUT / 'units' / d / 'F25'
        parent = read(timing / 'sealed.json')
        assert not parent['teacher']['cache_hits']
        book = timing / 'answers.json'
        u = cold.benchmark_input(d)
    assert not parent['GT_open_attempts']
    assert sha(book) == parent['answers_sha']
    replies = read(book)
    used = 0
    keys = ('frame_id', 'query_id', 'track_id', 'view')
    result = dict()
    def respond(_, requests):
        nonlocal used
        saved = replies[used:used + len(requests)]
        address = lambda item: [item[k] for k in keys]
        proposed, registered = list(map(address, requests)), list(map(address, saved))
        if proposed != registered:
            raise MissingAnswer(proposed, registered)
        used += len(requests)
        return [dict(yes_probability=r['probability'], request_id=r['key'], cache_hit=False,
                     clip=dict(causal_frames=r['causal_frames'])) for r in saved]

    with patch.object(gaze, 'INPUT', directory):
        try:
            mask, paid, state, _ = cold.primary.replay_case(u, 'F25', directory, teacher=SimpleNamespace(ask=respond))
        except MissingAnswer as change:
            result.update(first_different_requests=change.args, changed_prediction_rows=None)
        else:
            md = gaze.subset_metadata(target, video)
            previous = gaze.mask_from_seal(Path(parent['task']['folder']), md)
            assert used == len(paid) == state['actual_calls']
            result.update(first_different_requests=None, changed_prediction_rows=int(np.count_nonzero(previous != mask)))
    assert not guard
    if policy == 'DENSE':
        assert used == len(replies) and result['changed_prediction_rows'] == 0
    receipt = dict(direction=d, video=video, policy=policy, rows=len(obs), selected_rows=int(sum(fresh)),
                   frames=int(len(np.unique(obs[:, 0]))), selected_frames=int(len(np.unique(obs[fresh, 0]))),
                   valid_changes=int(sum(valid[pick] != valid)),
                   cosine=np.quantile(cos, [.05, .5]).tolist(), valid_pairs=int(keep.sum()),
                   cosine_error_mean=float((1-cos).mean()), cosine_error_p95=float(np.quantile(1-cos,.95)),
                   thumbnail_cost=thumbnail_cost, answers=used, reference_answers=len(replies),
                   bank=sha(built / 'features.npy'), book=sha(book), map=sha(directory / 'addresses.npy'),
                   GT_open_attempts=0, teacher_calls=0, **result)
    write(seal_path, receipt)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    scope_arg = parser.add_mutually_exclusive_group()
    scope_arg.add_argument('--dance-full', action='store_true')
    scope_arg.add_argument('--pixel-pilot', action='store_true')
    args = parser.parse_args()
    policies = POLICIES
    if args.pixel_pilot:
        units, scope, pool_size = cold.WATCH, 'PIXEL_PILOT', 3
        policies = ('DENSE', 'EVENT', 'PIXEL')
    elif args.dance_full:
        videos = sorted(gaze.metadata('Dance')['videos'])
        assert len(videos) == 25
        units = [(d, v) for d in ('C1', 'C6') for v in videos]
        scope, pool_size = 'DANCE_FULL', 6
    else:
        units = cold.WATCH
        scope, pool_size = 'THREE_PILOT', 3
    items = [(u, policy, scope) for u in units for policy in policies]
    with ProcessPoolExecutor(pool_size) as pool:
        receipts = list(pool.map(unit, items))
    if args.pixel_pilot:
        write_pixel(receipts)
        return
    if args.dance_full:
        write_dance(receipts)
        return
    write(cold.primary.PUBLIC / (NAME + '.json'), dict(units=receipts))
    rows = [[r['direction'], r['policy'], f"{r['selected_rows']}/{r['rows']}",
             f"{r['selected_frames']}/{r['frames']}", *(round(x, 4) for x in r['cosine']),
             r['valid_changes'], f"{r['answers']}/{r['reference_answers']}", r['changed_prediction_rows']]
            for r in receipts]
    doc = '# 外观更新频率与已实答请求的可复用性\n\n'
    doc += table(['方向','策略','重算候选','重算帧','余弦 p05','余弦 p50','有效性变化','可重用回答',
                  '预测行变化'], rows)
    doc += '\n\n首次地址不同即停止严格重放。预测行变化为空表示未完成，三段均属开发数据。'
    doc += '零新教师调用、零 GPU、生成 GT 打开 0。 [事前登记](' + NAME + '_PROTOCOL.md)\n'
    (cold.primary.PUBLIC / (NAME + '.md')).write_text(doc)
    print(rows, flush=True)


def write_dance(receipts):
    record = {}
    rows = []
    for direction in ('C1', 'C6'):
        for policy in POLICIES:
            options = [r for r in receipts if r['direction'] == direction and r['policy'] == policy]
            tally = Counter()
            for r in options:
                tally.update({k:r[k] for k in ('rows','selected_rows','frames','selected_frames','answers','reference_answers')})
                differences = r['changed_prediction_rows']
                tally.update(videos=1, divergent=int(differences is None), identical=int(differences == 0),
                             same_questions_changed_mask=int(differences is not None and differences > 0))
            record[direction, policy] = dict(tally)
            rows.append([direction, policy, tally['videos'], tally['identical'], tally['divergent'],
                         tally['same_questions_changed_mask'], f"{tally['selected_rows']}/{tally['rows']}",
                         f"{tally['selected_frames']}/{tally['frames']}"])
    name = NAME + '_dance_full'
    write(cold.primary.PUBLIC / (name + '.json'),
          dict(units=receipts, summary={f'{k[0]}_{k[1]}':v for k,v in record.items()}))
    doc = '# 25 视频 Dance 复核因果稀疏外观\n\n'
    doc += 'C1 和 C6 各覆盖同一批 25 个视频与 425 条表达。使用已封存的独立 F25 答复，首次出现新问题即停止。\n\n'
    doc += table(['方向','策略','视频','逐行一致','问题分叉','问题相同但输出变动','重算候选','重算帧'], rows)
    doc += '\n\n结果只用于判断外观复用能否保持现行方法。零新教师、零 GPU、生成 GT 打开 0。\n'
    (cold.primary.PUBLIC / (name + '.md')).write_text(doc)
    print(rows, flush=True)


def write_pixel(receipts):
    name = 'face_appearance_pixel_replay_20261202'
    all_passed = True
    for d, _ in cold.WATCH:
        dense, geometry, pixel = (next(row for row in receipts if row['direction'] == d
                                       and row['policy'] == method)
                                  for method in ('DENSE', 'EVENT', 'PIXEL'))
        assert dense['changed_prediction_rows'] == 0
        assert geometry['selected_rows'] == pixel['selected_rows']
        assert geometry['valid_pairs'] == pixel['valid_pairs']
        all_passed &= pixel['cosine_error_mean'] < geometry['cosine_error_mean']
        all_passed &= pixel['cosine_error_p95'] <= geometry['cosine_error_p95']
    out = cold.primary.PUBLIC
    write(out / (name + '.json'), dict(results=receipts, passed=all_passed, GT_open_attempts=0, GPU_hours=0))
    rows = [[r['direction'], r['policy'], f"{r['selected_rows']}/{r['rows']}",
             *(f"{r[k]:.5f}" for k in ('cosine_error_mean', 'cosine_error_p95')),
             f"{r['answers']}/{r['reference_answers']}", r['changed_prediction_rows']] for r in receipts]
    content = '# 固定刷新量的当前像素外观回放\n\n'
    content += table(['方向','规则','刷新行','平均漂移','p95 漂移','可复用问答','预测行变化'], rows)
    content += f'\n\n三域漂移共同门槛{"通过" if all_passed else "未通过"}。'
    content += '预测行为空的试验已在第一个不同问答前终止。没有新教师、GPU 或 GT 读取。'
    content += f' [事前口径]({name}_PROTOCOL.md)\n'
    (out / (name+'.md')).write_text(content, encoding='utf-8')
    print(rows, flush=True)


if __name__ == '__main__':
    main()
