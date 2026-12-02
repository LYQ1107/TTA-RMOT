"""Check whether freshly recomputed margins change causal requests or readout."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import a800_face_causal_raw_frontend as raw
from scripts import a800_face_prefix_pilot as stream
from scripts.a800_face_measurement_tables import table

NAME = 'face_raw_margin_replay_20261202'
primary, gaze = raw.cold.primary, raw.gaze
read, sha, write = raw.read, raw.sha, raw.write


class VideoMargins:
    """Translate existing global episode offsets into one rebuilt video's rows."""
    def __init__(self, episodes, flat):
        self.starts = np.array([e['start'] for e in episodes])
        self.n = int(episodes[0]['stop'] - episodes[0]['start'])
        assert np.all(np.diff(self.starts) > 0) and len(flat) == self.n * len(self.starts)
        assert all(e['stop']-e['start'] == self.n for e in episodes)
        self.values = flat

    def __getitem__(self, index):
        if isinstance(index, slice):
            index = np.arange(index.start, index.stop, index.step or 1)
        index = np.asarray(index)
        q = np.searchsorted(self.starts, index, side='right') - 1
        assert np.all(q >= 0)
        col = index - self.starts[q]
        assert np.all((0 <= col) & (col < self.n))
        return self.values[q * self.n + col]


class MissingAnswer(Exception):
    """The rebuilt state would have asked a different question at this step."""


def one(pair):
    guard = gaze.generation_guard()
    video = dict(raw.cold.WATCH)[pair]
    u = raw.cold.benchmark_input(pair)
    model, target = gaze.PAIRS[pair]
    manifest = read(raw.OUT / 'before_compare.json')
    f = raw.OUT / 'units' / pair / 'SOURCE'
    s = read(f / 'sealed.json')
    assert manifest['units'][str(f)] == sha(f / 'sealed.json') and not s['GT_open_attempts']
    source = Path(s['asset']) / 'margin.npy'
    assert sha(source) == s['hashes']['margin.npy']
    md = gaze.subset_metadata(target, video)
    episodes = [e for e in gaze.metadata(target)['episodes'] if e['video_id'] == video]
    assert [x['expression_id'] for x in episodes] == [x['expression_id'] for x in md['episodes']]
    novel = VideoMargins(episodes, np.load(source, mmap_mode='r'))
    receipt_folder = raw.cold.OUT / 'units' / pair / 'F25'
    receipt = read(receipt_folder / 'sealed.json')
    p = receipt_folder / 'answers.json'
    assert sha(p) == receipt['answers_sha'] and not receipt['teacher']['cache_hits']
    journal = read(p)
    reference = gaze.mask_from_seal(Path(receipt['task']['folder']), md)
    target_path = raw.OUT / 'margin_replay' / pair
    target_path.mkdir(parents=True, exist_ok=True)
    no_change, _, _, _ = primary.replay_case(u, 'F25', target_path, journal=journal)
    np.testing.assert_array_equal(no_change, reference)

    def supplied(t, m):
        assert (t,m) == (target,model)
        return novel

    def native_scores(d, v, inner):
        assert d == pair and v == video
        return np.stack([novel[e['start']:e['stop']] for e in episodes])

    # These bindings apply only in this isolated CPU child.
    stream.margin_bank = gaze.margin_bank = supplied
    primary.native_scores = native_scores
    progress = 0
    keys = ('query_id','frame_id','track_id','view')

    def take(x):
        return tuple(x[k] for k in keys)

    def answer(_, requests):
        nonlocal progress
        rows = journal[progress:progress+len(requests)]
        have, need = [take(r) for r in rows], [take(r) for r in requests]
        if need != have:
            raise MissingAnswer(dict(before=progress, expected=have, proposed=need))
        progress += len(rows)
        return [dict(yes_probability=a['probability'], request_id=a['key'], cache_hit=False,
                     clip=dict(causal_frames=a['causal_frames'])) for a in rows]

    try:
        current, paid, state, _ = primary.replay_case(u, 'F25', target_path, teacher=SimpleNamespace(ask=answer))
    except MissingAnswer as e:
        outcome = dict(stopped_at_first_new_request=e.args[0], changed_rows=None)
    else:
        assert state['actual_calls'] == len(paid) == len(journal) == progress
        outcome = dict(stopped_at_first_new_request=None, changed_rows=int((current!=reference).sum()))
    assert not guard
    return dict(pair=pair, video=video, compared_answers=progress, source=sha(source), journal=sha(p),
                GT_open_attempts=0, **outcome)


def main():
    guard = gaze.generation_guard()
    x = VideoMargins([dict(start=2,stop=4),dict(start=8,stop=10)], np.arange(4))
    np.testing.assert_array_equal(x[np.array([[2,3],[8,9]])], [[0,1],[2,3]])
    with ProcessPoolExecutor(3) as pool:
        items = list(pool.map(one, (d for d,_ in raw.cold.WATCH)))
    assert not guard
    write(primary.PUBLIC / (NAME+'.json'), dict(results=items, GT_open_attempts=0, teacher_calls=0))
    rows = [[r['pair'], r['compared_answers'],
             '—' if r['changed_rows'] is None else r['changed_rows'],
             r['stopped_at_first_new_request']] for r in items]
    (primary.PUBLIC / (NAME+'.md')).write_text('\n\n'.join((
        '# 重建原图源分数是否改变 F25',
        '三段固定视频。由于 PCD、DINO 和颜色逐元素一致，本实验只替换有可能不同的源 margin。'
        'Qwen 使用先前独立同卡 F25 给出的真实答复。如在线选择了新问题，立即结束该单元重放。'
        '0 新教师，0 GPU，生成打开 GT 0。',
        table(['方向','一致的答复条数','输出改动行数','未见答复'],rows),
        '这个短测试检查个别分数扰动能否影响当前闭环，范围只有三个视频。'
        '它不计端到端耗时，也不修改正式全量预测。',
        '[完整机器表](face_raw_margin_replay_20261202.json) · '
        '[原图特征重建](face_causal_raw_frontend_20261202.md)',
    ))+'\n')
    print(rows, flush=True)


if __name__ == '__main__':
    main()
