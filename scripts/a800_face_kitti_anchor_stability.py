"""Measure same-track verification transfer after a causal geometry change."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_coverage_audit as coverage
from scripts import a800_face_kitti_entailment_scope as semantics
from scripts import a800_face_kitti_motion_witness as motion
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_anchor_stability_20261202'
OUT = coverage.OUT.with_name(NAME)
REPORT = coverage.REPORT.with_name(NAME)
gaze, read, write, sha = coverage.gaze, coverage.read, coverage.write, coverage.sha
AGE_GROUPS = ('01-03','04-10','11+')


def age_group(age):
    return AGE_GROUPS[0 if age <= 3 else 1 if age <= 10 else 2]


def continuous_runs(obs):
    """Link observations only within the same contiguous run of an ID."""
    generations = np.empty(len(obs), dtype=np.int32)
    last = {}
    for i, (f, tr) in enumerate(obs):
        previous = last.get(tr)
        generations[i] = generations[previous] if previous is not None and f == obs[previous,0]+1 else i
        last[tr] = i
    return generations


def prepare_video(job):
    guard = gaze.generation_guard()
    task = job['task']
    direction, video = task['pair'], task['video']
    md = gaze.subset_metadata('KITTI-V2', video)
    bank = md['videos'][video]
    obs = np.asarray(bank['observations'])
    box = np.asarray([row.split(',')[2:6] for row in bank['lines']], dtype=float)
    with Image.open(Path(bank['image_root']) / f'{obs[0,0]:06d}.png') as image:
        h = image.width / 2
    half = np.where(box[:,0]+box[:,2] <= h, 0, np.where(box[:,0] >= h, 1, -1))
    evidence_file, pin = read(motion.OUT/'before_GT.json')['motion'][video]
    receipt = Path(evidence_file)
    assert sha(receipt) == pin and not read(receipt)['GT_open_attempts']
    path = receipt.with_name('evidence.npz')
    assert sha(path) == read(receipt)['sha256']
    with np.load(path) as data:
        np.testing.assert_array_equal(data['obs'], obs)
        moving = data['confirmed'][1]
    tags = [semantics.predicate(q['query_text']) or set() for q in md['episodes']]
    relation = ['motion' if len(t & {'moving','stationary'}) == 1 else
                'side' if coverage.side.cue(q['query_text']) is not None else None
                for t,q in zip(tags,md['episodes'],strict=True)]
    index = dict(zip(map(tuple,obs),range(len(obs)),strict=True))
    ids = {q['expression_id']: i for i,q in enumerate(md['episodes'])}
    generations = continuous_runs(obs)
    rows = []
    for arm, (book, digest) in job['books'].items():
        assert sha(Path(book)) == digest
        previous = {}
        for answer in read(Path(book)):
            q = ids[answer['query_id']]
            category = relation[q]
            if category is None:
                continue
            frame, track = answer['frame_id'], answer['track_id']
            assert max(answer['causal_frames']) <= frame
            i = index[frame,track]
            key = (q, int(generations[i]))
            event = (i, float(answer['probability']))
            earlier = previous.get(key)
            previous[key] = event
            if earlier is None or obs[earlier[0],0] >= frame:
                continue
            j, p = earlier
            a, b = (half[j],half[i]) if category == 'side' else (moving[j],moving[i])
            related = 'UNKNOWN' if category == 'side' and min(a,b)<0 else 'CHANGE' if a!=b else 'HOLD'
            rows.append((arm, category, related, age_group(frame-obs[j,0]), q, j, i, p, event[1]))
    assert not guard
    out = OUT / 'units' / direction / f'{video}.json'
    write(out, dict(pair=direction, video=video, pairs=rows, books=job['books'], geometry=pin,
                    episodes=len(ids), GT_open_attempts=0))
    return str(out), sha(out)


def generate():
    guard = gaze.generation_guard()
    parent = coverage.OUT / 'before_GT.json'
    old = read(parent)
    assert not old['GT_open_attempts'] and len(old['units']) == 8
    with ProcessPoolExecutor(max_workers=8) as pool:
        paths = dict(pool.map(prepare_video, old['units']))
    assert not guard and len(paths) == 8
    write(OUT/'before_GT.json', dict(units=paths, source=sha(parent), GT_open_attempts=0))


def diagnose():
    from scripts.a800_face_proxy_risk import truth

    seal = OUT/'before_GT.json'
    manifest = read(seal)
    assert not manifest['GT_open_attempts']
    grouped = defaultdict(Counter)
    pooled = defaultdict(Counter)
    addresses = defaultdict(set)
    for name,digest in manifest['units'].items():
        path = Path(name)
        assert sha(path) == digest
        unit = read(path)
        direction,video = unit['pair'],unit['video']
        target = truth(gaze.subset_metadata('KITTI-V2',video),'KITTI-V2',video)
        for arm, category, state, lag, q, j, i, first, current in unit['pairs']:
            prior, now = bool(target[q,j]), bool(target[q,i])
            entry = dict(count=1, label_change=int(prior!=now), teacher_flip=int((first>.5)!=(current>.5)),
                         previous_brier=(first-now)**2, current_brier=(current-now)**2)
            grouped[direction,arm,category,state,lag].update(entry)
            pooled[category,state].update(entry)
            addresses[category,state].add((video,q,j,i))
    metrics = ('label_change','teacher_flip','previous_brier','current_brier')
    rows = []
    for key, counts in sorted(grouped.items()):
        n = counts['count']
        rows.append([*key,n,*(counts[k]/n for k in metrics)])
    merged = [[*key, counts['count'], len(addresses[key]), *(counts[k]/counts['count'] for k in metrics)]
              for key,counts in sorted(pooled.items())]
    write(REPORT.with_suffix('.json'),dict(seal=sha(seal), groups=rows, merged=merged,
          GPU_calls=0, new_teacher=0))
    REPORT.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 同轨迹关系变化与付费证据复用',
        '四个 DEV 原录像、两方向、三份已封存的实际回答账本。只比较同一物理轨迹连续存在时的相邻问答。'
        '生成过程只读图像坐标、现有运动证据和历史答复。所有成对地址封存后才读取 GT。'
        '运动变化指相机补偿后的动态信号阈值发生变化，低证据不等同于已确认静止。',
        table(['关系','变化','配对数','唯一几何地址对','GT 变化率','教师翻转率','旧回答 Brier','新回答 Brier'],merged),
        '明确左右互换只覆盖 8 个重复问答对，不能支撑大范围重分配预算。'
        '运动信号变化的 48 对里没有官方匹配标签改变，新回答 Brier 也未降。'
        '现有证据不足以把这两种变化直接用作全流优先重问规则。',
        table(['方向','账本','关系','变化','间隔（帧）','配对数','GT 变化率','教师翻转率','旧回答 Brier','新回答 Brier'],rows),
        '实际重问来自既有策略，样本选择有偏。这里直接检验旧同轨迹答复何时失去时效。'
        '本轮未修改跟踪输出，未新增 GPU 和教师调用。首次读取缓存元数据时没有图像宽度字段，已改用原图头并重跑全部八单元。',
        f'[诊断登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(sum(row[5] for row in rows), 'causal repeated paid pairs evaluated',flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('step', choices=('generate','diagnose'))
    globals()[p.parse_args().step]()
