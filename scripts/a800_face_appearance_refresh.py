"""GT-free test of causal reuse of an already observed DINO descriptor."""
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


def unit(item):
    (d, video), policy = item
    guard = gaze.generation_guard()
    target = gaze.PAIRS[d][1]
    directory = OUT / d / policy
    folder = directory / 'student' / d / target / video
    folder.mkdir(parents=True)
    bank = gaze.metadata(target)['videos'][video]
    obs = np.asarray(bank['observations'])
    box = np.array([row.split(',')[2:6] for row in bank['lines']], float)
    fps = dict(Dance=20, SportsMOT=25, **{'KITTI-V2': 10})[target]
    built = gaze.INPUT / 'student' / d / target / video
    feature = np.load(built / 'features.npy', mmap_mode='r')
    valid = np.load(built / 'valid.npy', mmap_mode='r')
    np.testing.assert_array_equal(obs, np.load(built / 'observations.npy'))
    pick = addresses(obs, box, fps, policy)
    assert np.array_equal(obs[pick, 1], obs[:, 1]) and (obs[pick, 0] <= obs[:, 0]).all()
    stop = np.searchsorted(obs[:, 0], np.unique(obs[:, 0])[len(np.unique(obs[:, 0])) // 2])
    np.testing.assert_array_equal(pick[:stop], addresses(obs[:stop], box[:stop], fps, policy))
    fresh = pick == np.arange(len(obs))
    keep = valid & valid[pick]
    base, reused = feature[keep], feature[pick[keep]]
    cos = np.einsum('ij,ij->i', base, reused) / (np.linalg.norm(base, axis=1) * np.linalg.norm(reused, axis=1))
    np.save(folder / 'features.npy', feature[pick])
    np.save(folder / 'valid.npy', valid[pick])
    np.save(folder / 'observations.npy', obs)
    np.save(directory / 'addresses.npy', pick)

    timing = cold.OUT / 'units' / d / 'F25'
    parent = read(timing / 'sealed.json')
    assert not parent['GT_open_attempts'] and not parent['teacher']['cache_hits']
    book = timing / 'answers.json'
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
            mask, paid, state, _ = cold.primary.replay_case(cold.benchmark_input(d), 'F25', directory,
                                                           teacher=SimpleNamespace(ask=respond))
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
                   cosine=np.quantile(cos, [.05, .5]).tolist(), answers=used, reference_answers=len(replies),
                   bank=sha(built / 'features.npy'), book=sha(book), map=sha(directory / 'addresses.npy'),
                   GT_open_attempts=0, teacher_calls=0, **result)
    write(directory / 'sealed.json', receipt)
    return receipt


def main():
    items = [(u, policy) for u in cold.WATCH for policy in POLICIES]
    with ProcessPoolExecutor(3) as pool:
        receipts = list(pool.map(unit, items))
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


if __name__ == '__main__':
    main()
