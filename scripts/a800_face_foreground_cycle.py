"""Audit causal foreground identity links and replay sealed position rankings."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_temporal_coordinate import OUT as SOURCE, clip_xyxy
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata

NAME = 'face_foreground_cycle_20261202'
OUT = SOURCE.parent / NAME
MODES = ('DIRECT', 'CHAIN')


def inside(pts, boxes):
    if not len(boxes):
        return np.zeros((len(pts), 0), dtype=bool)
    return ((pts[:, None, :] >= boxes[None, :, :2]) &
            (pts[:, None, :] < boxes[None, :, 2:])).all(axis=-1)


def interior(boxes):
    d = .1 * (boxes[:, 2:] - boxes[:, :2])
    return np.column_stack((boxes[:, :2] + d, boxes[:, 2:] - d))


def keypoints(image, box, others):
    x, y, u, v = interior(box[None])[0].astype(int)
    mask = np.zeros_like(image)
    mask[y:v, x:u] = 255
    for x, y, u, v in others.astype(int):
        mask[y:v, x:u] = 0
    points = cv2.goodFeaturesToTrack(image, 40, .01, 3, mask=mask)
    return points.reshape(-1, 2) if points is not None else np.empty((0, 2), np.float32)


def step(a, b, points):
    if not len(points):
        return points
    kw = dict(winSize=(21, 21), maxLevel=3)
    dest, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points.reshape(-1, 1, 2), None, **kw)
    valid = ok.ravel().astype(bool) & np.isfinite(dest[:, 0]).all(axis=1)
    origin, dest = points[valid], dest[valid]
    if not len(dest):
        return np.empty((0, 2), np.float32)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(b, a, dest, None, **kw)
    xy = dest[:, 0]
    h, w = b.shape
    valid = (ok.ravel().astype(bool) & (np.linalg.norm(back[:, 0] - origin, axis=1) <= 1.5) &
             (xy >= 0).all(axis=1) & (xy < (w, h)).all(axis=1))
    return xy[valid]


def votes(pts, prior):
    xy = inside(pts, prior)
    clean = xy.sum(axis=1) == 1
    return (xy & inside(pts, interior(prior)) & clean[:, None]).sum(axis=0)


def verdict(v, n):
    j = int(v.argmax())
    lead = int(v[j] - np.max(np.delete(v, j)))
    return j if v[j] >= 5 and 2 * v[j] >= n and lead >= 2 else None


def get_path(row):
    old, now = row['previous'], row['frame']
    lag = now - old
    frames = [now, old + 2 * lag // 3, old + lag // 3, old]
    assert all(a > b for a, b in zip(frames, frames[1:]))
    first, final = map(Path, row['sides'])
    paths = [final.with_name(f'{f:06}{final.suffix}') for f in frames]
    assert paths[0] == final and paths[-1] == first
    return frames, paths


def probe(unit):
    row, nominal, alternate = unit
    guard = generation_guard()
    cv2.setNumThreads(1)
    start = perf_counter()
    frames, paths = get_path(row)
    shas = [file_sha(p) for p in paths]
    assert [shas[-1], shas[0]] == row['image_sha']
    images = [cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_2) for p in paths]
    h, w = images[0].shape
    # OpenCV may round reduced dimensions up for an odd number of pixels.
    assert all(im.shape == (h, w) for im in images)

    def boxes(raw):
        return clip_xyxy(np.asarray(raw) * .5, w, h)

    prior = boxes(row['prior_boxes'])
    current = boxes(row['boxes'])
    anchor = row['ids'].index(row['anchor_id'])
    points = keypoints(images[0], current[anchor], np.delete(current, anchor, axis=0))
    direct = step(images[0], images[-1], points)
    chain = points
    for a, b in zip(images, images[1:]):
        chain = step(a, b, chain)

    modes = {}
    for name, destinations in zip(MODES, (direct, chain), strict=True):
        count = votes(destinations, prior)
        preferred = verdict(count, len(points))
        modes[name] = dict(
            survived=len(destinations), nominal=int(count[nominal]), alternate=int(count[alternate]),
            others=int(np.max(np.delete(count, [nominal, alternate]), initial=0)),
            preferred=('nominal' if preferred == nominal else 'alternate' if preferred == alternate
                       else 'uncertain' if preferred is None else 'different'),
            votes=count.tolist(),
        )
    assert not guard
    return dict(i=row['index'], frames=frames, frames_sha=shas, n=len(points), seconds=perf_counter()-start,
                modes=modes, GT_open_attempts=0)


def contract():
    gen = np.random.RandomState(0)
    past = np.zeros((144, 200), np.uint8)
    past[45:104, 40:100] = gen.randint(0, 256, (59, 60), dtype=np.uint8)
    seq = [cv2.warpAffine(past, np.float32([[1, 0, x], [0, 1, 0]]), (200, 144)) for x in [0, 5, 10, 15]]
    b = np.array([[40, 45, 100, 104], [116, 45, 173, 104]], float)
    pts = keypoints(seq[-1], b[0] + (15, 0, 15, 0), b[1:])
    for a, c in zip(seq[:0:-1], seq[-2::-1], strict=True):
        pts = step(a, c, pts)
    v = votes(pts, b)
    assert verdict(v, 40) == 0, v
    assert verdict(np.array([7, 6]), 10) is None
    assert verdict(np.array([0, 0]), 0) is None
    assert not votes(np.array([[80., 60.]]), np.array([[40, 40, 100, 100], [72, 40, 105, 100]])).any()
    print('verified translated foreground cycle, ambiguity and overlapping-box abstention', flush=True)


def generate():
    guard = generation_guard()
    started = perf_counter()
    sealf, planf = SOURCE/'before_GT.json', SOURCE/'plan.json'
    seal, plan = read(sealf), read(planf)
    assert seal['plan'] == file_sha(planf) and not seal['GT_open_attempts'] and not plan['GT_open_attempts']
    banks = {}
    units = []
    for row in plan['rows']:
        t, v = row['target'], row['video']
        if (t, v) not in banks:
            bank = subset_metadata(t, v)['videos'][v]
            obs = np.asarray(bank['observations'], dtype=int)
            banks[t, v] = (obs, bank['lines'])
        obs, lines = banks[t, v]
        previous = np.flatnonzero(obs[:, 0] == row['previous'])
        ids = obs[previous, 1].tolist()
        assert [list(map(float, lines[i].split(',')[2:6])) for i in previous] == row['prior_boxes']
        nominal, alternate = ids.index(row['anchor_id']), ids.index(row['wrong_id'])
        assert row['prior_boxes'][nominal] == row['prior_bbox'] and row['prior_boxes'][alternate] == row['wrong_bbox']
        units.append((row, nominal, alternate))
    with ProcessPoolExecutor(8) as pool:
        evidence = list(pool.map(probe, units))
    records = []
    for row, ev in zip(plan['rows'], evidence, strict=True):
        f = SOURCE/'answers'/f"{row['index']:03}.json"
        assert file_sha(f) == seal['answers'][str(f)] and not read(f)['GT_open_attempts']
        assert ev['i'] == row['index'] and ev['frames'][0] == row['frame'] and not ev['GT_open_attempts']
        answers = read(f)['results']
        choices = {k: v['chosen'] for k, v in answers.items()}
        choices['PARENT'] = list(range(row['count']))
        for key in MODES:
            arm = 'HISTORY' if ev['modes'][key]['preferred'] == 'nominal' else 'STATIC'
            choices[key+'_SWITCH'] = choices[arm]
        assert all(len(v) == row['count'] and len(set(v)) == row['count'] and
                   min(v) >= 0 and max(v) < len(row['ids']) for v in choices.values())
        records.append(dict(evidence=ev, predictions=choices, answers=file_sha(f)))
    assert not guard
    OUT.mkdir(parents=True, exist_ok=True)
    record = OUT/'readouts.json'
    atomic_json(record, records)
    atomic_json(OUT/'before_GT.json', dict(plan=file_sha(planf), source=file_sha(sealf), readouts=file_sha(record),
                elapsed=perf_counter()-started, cpu_seconds=sum(ev['seconds'] for ev in evidence), GT_open_attempts=0,
                new_teacher_calls=0, new_GPU_calls=0))
    print('sealed', len(records), 'fixed-count lists', flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    seal = read(OUT/'before_GT.json')
    p, s, f = SOURCE/'plan.json', SOURCE/'before_GT.json', OUT/'readouts.json'
    assert not seal['GT_open_attempts'] and (file_sha(p),file_sha(s),file_sha(f)) == (
        seal['plan'], seal['source'], seal['readouts'])
    maps = {}
    coverage = defaultdict(Counter)
    metrics = defaultdict(Counter)
    details = []
    for row, rec in zip(read(p)['rows'], read(f), strict=True):
        d, v, t, k = (row[name] for name in ('direction', 'video', 'target', 'count'))
        if (t, v) not in maps:
            md = subset_metadata(t, v)
            maps[t, v] = ({q['expression_id']: i for i, q in enumerate(md['episodes'])}, truth(md, t, v))
        idx, labels = maps[t, v]
        y = labels[idx[row['query']], row['rows']]
        hits = {m: int(y[ix].sum()) for m, ix in rec['predictions'].items()}
        gains = hits['HISTORY'] - hits['STATIC']
        for name, a in rec['evidence']['modes'].items():
            tally = coverage[d, name]
            nom = a['preferred'] == 'nominal'
            tally.update(lists=1, seeds=rec['evidence']['n'], valid=a['survived'], nominal_votes=a['nominal'],
                         wrong_votes=a['alternate'], nominal_wins=int(nom), alt_wins=int(a['preferred']=='alternate'),
                         different=int(a['preferred']=='different'), abstained=int(a['preferred']=='uncertain'),
                         keep_helped=int(nom and gains>0), keep_hurt=int(nom and gains<0),
                         dropped_helped=int(not nom and gains>0), dropped_hurt=int(not nom and gains<0))
        hits['ORACLE_STATIC_HISTORY'] = max(hits['STATIC'], hits['HISTORY'])
        hits['ORACLE_STATIC_HISTORY_WARP'] = max(hits['ORACLE_STATIC_HISTORY'], hits['WARP'])
        for m, h in hits.items():
            tally = metrics[d, m]
            tally.update(n=1, hits=h, available=int(y.sum()), detections=k, F1=2*h/(k+int(y.sum())))
        details.append(dict(i=row['index'], direction=d, video=v, family=row['group'],
                            preferred={key:a['preferred'] for key,a in rec['evidence']['modes'].items()},
                            hits=hits, size=len(y), matching=int(y.sum()), count=k))

    def effect(name):
        change = {d:(metrics[d,name]['F1']-metrics[d,'STATIC']['F1'])/metrics[d,name]['n'] for d in PAIRS}
        return dict(by_direction=change, kitti=mean(change[d] for d in ('C2','C5')), macro=mean(change.values()))

    effects = {m:effect(m) for (_,m) in metrics}
    main = effects['CHAIN_SWITCH']
    passed = all(main['by_direction'][k] > 0 for k in ('C2','C5')) and main['kitti'] >= .03 and main['macro'] > 0
    cols = ('lists','seeds','valid','nominal_votes','wrong_votes','nominal_wins','alt_wins','different','abstained',
            'keep_helped','keep_hurt','dropped_helped','dropped_hurt')
    counts = [[d,m,*[c[a] for a in cols]] for (d,m),c in sorted(coverage.items())]
    lines = [[d,m,c['n'],c['hits'],c['available'],c['detections'],c['F1']/c['n']]
             for (d,m),c in sorted(metrics.items())]
    atomic_json(PUBLIC/(NAME+'.json'), dict(seal=file_sha(OUT/'before_GT.json'), audit=seal, coverage_columns=cols,
                coverage=counts, metrics=lines, details=details, effects=effects, passed=passed))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 前景往返关联能否筛出有用的历史',
        f'CHAIN_SWITCH 晋升门槛{"通过" if passed else "未通过"}。其它方法沿用上一轮输出。'
        f'195 个固定 DEV 帧–表达的计算用 {seal["elapsed"]:.2f} 秒墙钟与 '
        f'{seal["cpu_seconds"]:.2f} 秒累计工作者处理时间。无新教师、无 GPU，生成 GT 打开 0。',
        table(['方向','关联','列表','初始点','幸存点','同 ID 票','错配框票','同 ID 获胜',
               '错配获胜','其它身份获胜','弃权','保留有益','保留有害','放弃有益','放弃有害'], counts),
        table(['方向','输出','列表','命中','可匹配真行','输出行','F1'], lines),
        table(['输出','C1','C2','C3','C4','C5','C6','KITTI 等权','六向等权'],
              [[n,*[x['by_direction'][d] for d in PAIRS],x['kitti'],x['macro']] for n,x in sorted(effects.items())]),
        '最后一表均为相对 STATIC 的 F1 差值。ORACLE 为事后在已封存名单中选真命中最高值，'
        '用于估计该批历史证据的选择容量。关联的正确参照是原 tracker ID，未使用身份 GT。'
        '语义真匹配使用封存后独立读取的官方候选 IoU 配对，两种判断分别报告。',
        '[事前登记](face_foreground_cycle_protocol_20261202.md) · [机器结果](face_foreground_cycle_20261202.json)',
    ])+'\n')
    print('passed', passed, 'CHAIN', main, 'oracles', {k:v for k,v in effects.items() if k.startswith('ORACLE')}, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('contract','generate','evaluate'))
    args = p.parse_args()
    globals()[args.phase]()
