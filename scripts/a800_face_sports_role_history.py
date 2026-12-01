"""Test causal role-position evidence with a fixed wrong-identity control."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_team_side_diagnostic import binary_auc
from scripts.a800_face_track_allocation import (
    OUT as ROOT, PAIRS, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata,
)

NAME = 'face_sports_role_history_20261202'
OUT = ROOT.parent / NAME
TARGET = 'SportsMOT'
FIELDS = ('CURRENT', 'HISTORY', 'WRONG_ID', 'C3_FROZEN', 'C4_FROZEN')
ROLES = {
    'The libero of the left-side team.': ('libero', -1),
    'The libero of the right-side team.': ('libero', 1),
    'goalkeeper': ('goalkeeper', 0),
}


def frame_groups(obs):
    idx = np.argsort(obs[:, 0], kind='stable')
    return np.split(idx, np.flatnonzero(np.diff(obs[idx, 0])) + 1)


def histories(obs, x):
    current = np.zeros(len(x))
    past = current.copy()
    wrong = current.copy()
    available = np.zeros(len(x), bool)
    memory = {}
    for indices in frame_groups(obs):
        frame = int(obs[indices[0], 0])
        width = len(indices)
        instant = 2 * (rankdata(x[indices]) - 1) / (width - 1) - 1 if width > 1 else np.zeros(1)
        current[indices] = instant
        for i, score in zip(indices, instant, strict=True):
            track = int(obs[i, 1])
            points = memory.setdefault(track, deque())
            if points and points[-1][0] != frame - 1:
                points.clear()
            while points and points[0][0] < frame - 25:
                points.popleft()
            available[i] = bool(points) and width > 1
            points.append((frame, score))
            past[i] = np.median([p for _, p in points]) if available[i] else score
        subset = indices[available[indices]]
        subset = subset[np.argsort(obs[subset, 1])]
        wrong[indices] = instant
        if len(subset) >= 2:
            residual = past[subset] - current[subset]
            wrong[subset] = np.clip(current[subset] + np.roll(residual, 1), -1, 1)
        else:
            past[indices] = instant
            available[indices] = False
    return np.stack((current, past, wrong)), available


def one(case):
    guard = generation_guard()
    video = case['evaluated_video']
    path = Path(case['temporal_queries'])
    assert file_sha(path) == case['temporal_queries_sha256']
    queries = read(path)['queries']
    selected = {i: ROLES[q['query_text']] for i, q in enumerate(queries) if q['query_text'] in ROLES}
    sort_by_role = Path(PUBLIC / 'face_sports_role_inventory_20261202.json')
    assert read(sort_by_role)['video_inputs'][video]['C3_sha256'] == file_sha(path)
    if not selected:
        return video, None
    md = subset_metadata(TARGET, video)
    bank = md['videos'][video]
    assert [a['expression_id'] for a in md['episodes']] == [a['query_id'] for a in queries]
    obs = np.asarray(bank['observations'])
    boxes = np.array([row.split(',')[2:6] for row in bank['lines']], float)
    foot_x = boxes[:, 0] + .5 * boxes[:, 2]
    scores, ok = histories(obs, foot_x)
    limit = (obs[:, 0].min()+obs[:, 0].max()) // 2
    keep = obs[:, 0] <= limit
    prefix, support = histories(obs[keep], foot_x[keep])
    np.testing.assert_array_equal(scores[:, keep], prefix)
    np.testing.assert_array_equal(ok[keep], support)
    folder = OUT / video
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / 'evidence.npz'
    np.savez_compressed(p, scores=scores, available=ok)
    assert not guard
    s = folder / 'sealed.json'
    atomic_json(s, dict(gt=0, sha=file_sha(p), source=file_sha(path), roles=selected, prefix=int(limit)))
    return video, file_sha(s)


def generate():
    guard = generation_guard()
    cases = [c for c in cohort('full') if c['pair'] == 'C3']
    assert len(cases) == 45
    with ProcessPoolExecutor(8) as pool:
        items = dict(pool.map(one, cases))
    assert not guard
    atomic_json(OUT / 'before_GT.json', dict(gt=0, videos=items))
    print('sealed role evidence', sum(pin is not None for pin in items.values()), flush=True)


def measure(item):
    from scripts.a800_face_proxy_risk import truth

    video, pin = item
    p = OUT / video / 'sealed.json'
    assert file_sha(p) == pin
    receipt = read(p)
    assert not receipt['gt']
    data = p.with_name('evidence.npz')
    assert file_sha(data) == receipt['sha']
    with np.load(data) as arrays:
        evidence, available = arrays['scores'], arrays['available']
    md = subset_metadata(TARGET, video)
    obs = np.asarray(md['videos'][video]['observations'])
    episodes = [a for a in metadata(TARGET)['episodes'] if a['video_id'] == video]
    source = [margin_bank(TARGET, PAIRS[d][0]) for d in ('C3', 'C4')]
    labels = truth(md, TARGET, video)
    frames = frame_groups(obs)
    points = []
    for q, (role, side) in receipt['roles'].items():
        index = int(q)
        ep = episodes[index]
        y = labels[index]
        readout = evidence * side if side else np.abs(evidence)
        scores = np.vstack([readout, *(a[ep['start']:ep['stop']] for a in source)])
        mixed = [ix for ix in frames if 0 < y[ix].sum() < len(ix)]
        results = np.array([[binary_auc(y[ix], arm[ix]) for arm in scores] for ix in mixed])
        points.append(dict(video=video, query=ep['expression_id'], role=role, positive=int(y.sum()), negative=int((~y).sum()),
                           usable_candidates=int(available.sum()), candidates=len(available), evaluable_frames=len(mixed),
                           frames=len(frames), auc=results.mean(0).tolist() if mixed else None))
    return points


def evaluate():
    registry = OUT / 'before_GT.json'
    readout = read(registry)
    assert not readout['gt'] and len(readout['videos']) == 45
    with ProcessPoolExecutor(8) as pool:
        pages = list(pool.map(measure, [(v, h) for v,h in readout['videos'].items() if h]))
    flat = [q for p in pages for q in p]
    assert Counter(x['role'] for x in flat) == {'libero':24, 'goalkeeper':13}
    full = {}
    rows = []
    for role in ('libero', 'goalkeeper'):
        q = [x for x in flat if x['role'] == role]
        valid = [x for x in q if x['auc'] is not None]
        groups = defaultdict(list)
        for x in valid:
            groups[x['video'].rsplit('_c', 1)[0]].append(x['auc'])
        averaging = np.array([x['auc'] for x in valid]).mean(0)
        block = np.array([np.sum(v, axis=0) for v in groups.values()])
        counts = np.array([len(v) for v in groups.values()])
        sampled = np.random.RandomState(0).randint(len(block), size=(2000, len(block)))
        values = block[sampled].sum(1) / counts[sampled].sum(1)[:, None]
        ci = np.quantile(values[:, 1, None] - values[:, [0, 2]], [.025, .975], axis=0).T
        support = sum(x['usable_candidates'] for x in q) / sum(x['candidates'] for x in q)
        ok = bool((ci[:, 0] > 0).all())
        full[role] = dict(auc=dict(zip(FIELDS, averaging.tolist())), intervals=ci.tolist(), qualified=ok,
                          videos=len({x['video'] for x in q}), bootstrap_groups=len(groups), q=len(q),
                          usable_queries=len(valid), support=support)
        rows.append([role, len(q), len(valid), len(groups), sum(x['positive'] for x in q),
                     sum(x['negative'] for x in q), support*100, *averaging,
                     *[f'[{lo:.4f}, {hi:.4f}]' for lo, hi in ci], '通过' if ok else '未通过'])
    atomic_json(PUBLIC / (NAME+'.json'), dict(seal=file_sha(registry), evidence=str(registry),
                                             summaries=full, per_query=flat, generation_GT_open_attempts=0))
    (PUBLIC / (NAME+'.md')).write_text('\n\n'.join([
        '# SportsMOT 专项角色的因果历史位置诊断',
        '固定 45 个视频中的 37 条专项角色，不新增教师或 GPU 调用。仅在全部候选证据封存后评估。'
        '表中 AUROC 按帧内同句同候选比较后按句平均，屏蔽只有单一类别的帧。置信区间按原始录像抽样。',
        table(['角色','表达','AUROC 可算表达','原录像聚类','候选正行','候选负行','历史可用率 %',*FIELDS,
               '历史−当前 CI','历史−错配 CI','门槛'], rows),
        '错配保持当帧主体位置不变，只更换同帧另一身份的历史残差。每个视频半程截断重算逐项相等。'
        '样本为开发数据上的角色切面，只有通过的角色才值得实测冻结教师是否能读出颜色之外的因果参照。',
        '[预登记](face_sports_role_history_protocol_20261202.md) · [机器表](face_sports_role_history_20261202.json)',
    ])+'\n')
    print(rows, flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('generate', 'evaluate'))
    globals()[ap.parse_args().phase]()
