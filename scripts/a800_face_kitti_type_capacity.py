"""Measure how many KITTI questions can move to a same-type track at the same time."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_identity_edge import OUT as EDGE
from scripts.a800_face_kitti_tracker_type import ACTIVE, TARGET, intent, typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import margin_bank
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, PAIRS, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata,
)

NAME = 'face_kitti_type_capacity_20261202'
OUT = PRIOR.parent / NAME


def alternatives(actions, observations, types, intents, scores, *, cutoff=None):
    frame_rows = defaultdict(list)
    for j, (f, _) in enumerate(observations):
        frame_rows[int(f)].append(j)
    addresses = {(int(f), int(tr)): j for j, (f, tr) in enumerate(observations)}
    frames = defaultdict(list)
    for a in actions:
        if cutoff is None or a['frame_id'] <= cutoff:
            frames[a['frame_id']].append(a)
    seen = set()
    proposals = []
    for frame, batch in sorted(frames.items()):
        now = [a['q'] for a in batch]
        paid = {(q, a['track_id']) for a, q in zip(batch, now, strict=True)}
        reserved = seen | paid
        for a, q in zip(batch, now, strict=True):
            tr = a['track_id']
            tag, pure = intents[q]
            pos = addresses[frame, tr]
            if not tag or tag == types[pos]:
                continue
            row = dict(frame=frame, query=q, original=pos, old_answer=a['probability'],
                       type=tag, pure=pure, same_type=[], fresh=[], boundary=None)
            if not pure:
                here = [j for j in frame_rows[frame] if types[j] == tag]
                fresh = [j for j in here if (q, int(observations[j, 1])) not in reserved]
                row['same_type'] = here
                row['fresh'] = fresh
                if fresh:
                    pick = min(fresh, key=lambda j: (abs(float(scores[q, j])), int(observations[j, 1])))
                    row['boundary'] = int(pick)
                    reserved.add((q, int(observations[pick, 1])))
            proposals.append(row)
        # This diagnostic holds the old answer history fixed, even after a replacement.
        seen.update(paid)
    return proposals


def contract():
    obs = np.array([[1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3]])
    types = np.array([1, 2, 2, 1, 2, 2])
    acts = [dict(frame_id=1, track_id=2, q=0, probability=.1),
            dict(frame_id=1, track_id=1, q=0, probability=.2),
            dict(frame_id=2, track_id=2, q=0, probability=.3),
            dict(frame_id=2, track_id=1, q=0, probability=.4)]
    rows = alternatives(acts, obs, types, [(2, False)], np.zeros((1, 6)))
    assert [r['fresh'] for r in rows] == [[2], [5]]
    assert [r['boundary'] for r in rows] == [2, 5]
    assert rows[:1] == alternatives(acts, obs, types, [(2, False)], np.zeros((1, 6)), cutoff=1)


def build(c):
    guard = generation_guard()
    d, v = c['pair'], c['evaluated_video']
    md = subset_metadata(TARGET, v)
    bank = md['videos'][v]
    types, receipt = typed_candidates(bank)
    obs = np.asarray(bank['observations'])
    p = Path(c['temporal_queries'])
    assert c['temporal_queries_sha256'] == file_sha(p)
    inputs = read(p)['queries']
    q = {x['expression_id']: j for j, x in enumerate(md['episodes'])}
    assert [x['query_id'] for x in inputs] == list(q)
    kinds = [intent(x['query_text']) for x in inputs]
    folder = EDGE/'RSI'/d/v
    f = folder/'actions.json'
    pin = read(folder/'sealed.json')
    assert pin['files']['actions.json'] == file_sha(f) and not pin['GT_open_attempts']
    answers = [dict(a, q=q[a['query_id']]) for a in read(f)]
    assert all(max(a['causal_frames']) <= a['frame_id'] for a in answers)
    margin = margin_bank(TARGET, PAIRS[d][0])
    scores = np.stack([margin[ep['start']:ep['stop']] for ep in md['episodes']])
    new = alternatives(answers, obs, types, kinds, scores)
    cutoff = (int(obs[:, 0].max())+int(obs[:, 0].min()))//2
    assert alternatives(answers, obs, types, kinds, scores, cutoff=cutoff) == [a for a in new if a['frame']<=cutoff]
    out = OUT/d/v/'sealed.json'
    assert not guard
    atomic_json(out, dict(gt=0, data=new, clock=len(answers), predicted_trackers=receipt,
                          actions=file_sha(f), queries=file_sha(p)))
    return str(out), file_sha(out)


def seal():
    contract()
    guard = generation_guard()
    work = [c for c in cohort('full') if c['pair'] in ACTIVE]
    with ProcessPoolExecutor(8) as pool:
        outputs = dict(pool.map(build, work))
    assert not guard and len(outputs) == 8
    atomic_json(OUT/'before_GT.json', dict(gt=0, outputs=outputs))


def report():
    from scripts.a800_face_proxy_risk import truth

    master = OUT/'before_GT.json'
    ready = read(master)
    assert not ready['gt'] and len(ready['outputs']) == 8
    summary = defaultdict(Counter)
    for source, h in ready['outputs'].items():
        p = Path(source)
        assert file_sha(p) == h
        s = read(p)
        assert s['gt'] == 0
        d, v = p.parts[-3:-1]
        summary[d]['calls'] += s['clock']
        md = subset_metadata(TARGET, v)
        y = truth(md, TARGET, v)
        for x in s['data']:
            q, j = x['query'], x['original']
            n = summary[d]
            n.update(wrong_type=1, pure=int(x['pure']), original_match=int(y[q,j]),
                     original_yes=int(x['old_answer']>.5), has_type=int(bool(x['same_type'])),
                     replaceable=int(bool(x['fresh'])), possible_match=int(np.any(y[q,x['fresh']])))
            if x['boundary'] is not None:
                n.update(boundary_match=int(y[q,x['boundary']]))
    assert [(summary[d]['calls'],summary[d]['wrong_type']) for d in ACTIVE] == [(5228,657),(5228,537)]
    keys = ('calls','wrong_type','pure','original_match','original_yes','has_type',
            'replaceable','possible_match','boundary_match')
    rows = [[d,*[summary[d][k] for k in keys]] for d in ACTIVE]
    atomic_json(PUBLIC/(NAME+'.json'),dict(stats=summary,sealed=file_sha(master),teacher_new=0,gt=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# KITTI 在原提问时钟内的同类备选',
        '仅检查实际问到异类的位置，要求明确单类且带修饰，泛称仍单列。'
        '剪辑、查询、观测及当帧其它原问题都固定。备选需是同帧、同句、同预测类，'
        '并且此前没有问过该句–身份。备选只看冻结 margin，以离零最近者为边界对照。'
        '以前视频帧的原付费历史固定，当前批只在一批内排除重复替换。',
        table(['方向','旧实问','异类槽','其中精确泛称','异类真匹配','异类答是',
               '同类在场','有未问同类','未问同类有真匹配','边界备选真匹配'],rows),
        '未问同类存在真匹配是 GT 事后容量。边界备选是真实固定候选位置，但没有新的教师答案，'
        '不将其真匹配率作为部署成绩。KITTI 每向只有四个视频，均为 DEV。'
        '预算表逐行封存后才读取 GT，生成打开 0 次，实际新增问答为 0。',
    ))+'\n')
    print(rows,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('seal','report','contract'))
    globals()[p.parse_args().mode]()
