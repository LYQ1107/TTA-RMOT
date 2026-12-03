"""Test causal rear-facing evidence on the two KITTI transfer directions."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import re

import cv2
import numpy as np

from scripts import a800_face_kitti_categorical_clause as categorical
from scripts import a800_face_kitti_vehicle_heading as heading
from scripts import a800_face_visual_credit_validation as compact
from scripts.a800_face_kitti_foreground_flow import slices, sources
from scripts.a800_face_latest_count_identity import archive
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_paired_rear_20261203'
OUT = archive.OUT.with_name(NAME)
PUBLIC = archive.full.run.PUBLIC
gaze, read, sha, write = archive.gaze, archive.read, archive.sha, archive.write
ARMS = ('PAIR', 'RED', 'OFFSET', 'PAIR_CAL')
DIRECTIONS = ('C2', 'C5')


def lamps(crop):
    if crop.shape[0] < 14 or crop.shape[1] < 24:
        return (False,) * 3
    method = cv2.INTER_AREA if crop.shape[0] > 64 or crop.shape[1] > 96 else cv2.INTER_LINEAR
    image = cv2.resize(crop, (96, 64), interpolation=method).astype(np.int16)
    blue, green, red = image.transpose(2, 0, 1)
    mask = (red >= 75) & (red - np.maximum(green, blue) >= np.maximum(22, .27 * red))
    if mask.mean() > .15:
        return (False,) * 3
    amount = min(mask[20:50, 8:39].sum(), mask[20:50, 58:89].sum()) >= 4
    if not amount:
        return (False,) * 3
    _, components, details, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    sides = ([], [])
    for i, ((x, y, w, h, a), (cx, cy)) in enumerate(zip(details[1:], centers[1:], strict=True), 1):
        if not (4 <= a <= 170 and 2 <= w <= 28 and 2 <= h <= 13 and .30 * 64 <= cy <= .78 * 64):
            continue
        left = .08 * 96 <= cx <= .40 * 96
        right = .60 * 96 <= cx <= .92 * 96
        if left or right:
            regions = np.s_[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3]
            ring = mask[regions][components[regions] != i]
            if ring.size and ring.mean() <= .30:
                sides[int(right)].append((cx, cy, a))
    paired, offset = False, False
    for lx, ly, la in sides[0]:
        for rx, ry, ra in sides[1]:
            if abs(lx + rx - 95) <= 16 and min(la, ra) >= .35 * max(la, ra):
                paired |= abs(ly - ry) <= 5
                offset |= 9 <= abs(ly - ry) <= 20
    return paired, amount, offset


def persistence(obs, bits):
    result = np.zeros_like(bits)
    recent = {}
    for i, (t, tr) in enumerate(obs):
        a = recent.get(tr, ())
        if a and obs[a[-1], 0] < t - 1:
            a = ()
        z = (*a[-2:], i)
        recent[tr] = z
        result[i] = bits[i] & (bits[list(z)].sum(0) >= 2)
    return result


def confirmed(obs, paired, events):
    indices = {tuple(key): i for i, key in enumerate(obs)}
    history = defaultdict(lambda: defaultdict(list))
    for (f, tr), score in events.items():
        if paired[indices[f, tr]]:
            history[f][tr].append(score)
    observed = defaultdict(list)
    active = np.zeros(len(obs), bool)
    enough = np.zeros(len(obs), bool)
    times = iter(sorted(history))
    answered = next(times, None)
    for frame, cols in gaze.by_frame(obs).items():
        while answered is not None and answered < frame:
            for tr, votes in history[answered].items():
                observed[tr].extend(votes)
            answered = next(times, None)
        values = {tr: np.mean(p) for tr, p in observed.items()}
        total = sum(values.values())
        for i in cols[paired[cols]]:
            tr = obs[i, 1]
            n = len(values) - (tr in values)
            enough[i] = n >= 3
            active[i] = enough[i] and (1. + total - values.get(tr, 0.)) / (2. + n) >= .70
    return active, enough


def evidence(video, master):
    if video not in master['pins']:
        return {}, []
    p = heading.OUT/video/'sealed.json'
    pin = master['pins'][video]
    assert sha(p) == pin
    rec = read(p)
    scores = p.with_name('scores.json')
    assert not rec['GT_open_attempts'] and sha(scores) == rec['scores_sha']
    source = defaultdict(list)
    for row in read(scores):
        t, q, tr = row['frame_id'], row['query_id'], row['track_id']
        assert max(row['causal_frames']) <= t
        front, rear, _, _ = categorical.reorder(row['arms']['FACING']['logits'], t, q)
        if front + rear >= .70:
            source[t, tr].append(float(rear / (front + rear)))
    return {k: np.mean(v) for k, v in source.items()}, [str(p), pin]


def scan(obs, boxes, types, root, limit):
    raw = np.zeros((len(obs), 3), bool)
    side = np.zeros(len(obs), np.int8)
    image_shas = sha256()
    check = 0
    for frame, rows in gaze.by_frame(obs).items():
        if frame > limit:
            break
        ids = rows[types[rows] == 1]
        if not len(ids):
            continue
        file = root/f'{frame:06d}.png'
        encoded = file.read_bytes()
        image_shas.update(f'{frame:06d}'.encode())
        image_shas.update(sha256(encoded).digest())
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None, file
        h, w = image.shape[:2]
        check += 1
        for i in ids:
            x, y, bw, bh = boxes[i]
            side[i] = -1 if x + bw <= w / 2 else (1 if x >= w / 2 else 0)
            x1, x2 = max(0, int(np.ceil(x))), min(w, int(np.floor(x + bw)))
            y1, y2 = max(0, int(np.ceil(y))), min(h, int(np.floor(y + bh)))
            if x2 > x1 and y2 > y1:
                raw[i] = lamps(image[y1:y2, x1:x2])
    return raw, side, image_shas.hexdigest(), check


def intent(text):
    use = heading.scope(text)
    if use is None:
        return None
    loc = parse(text)
    side = {'left': -1, 'right': 1}[loc[0]] if loc and loc[1] == 'location' else 0
    return use[0], side


def allocate(obs, base, scores, types, side, queries, locked, cues):
    output = {a: base.copy() for a in ARMS}
    for rows in gaze.by_frame(obs).values():
        for j, use in enumerate(queries):
            if use is None or use[0] != 0:
                continue
            old = base[j, rows]
            eligible = (types[rows] == 1) & ~locked[j, rows]
            if use[1]:
                eligible &= side[rows] == use[1]
            for a, signal in zip(ARMS, cues[rows].T, strict=True):
                doubted = np.flatnonzero(eligible & old & signal)
                fill = np.flatnonzero(eligible & ~old & ~signal)
                n = min(len(doubted), len(fill))
                if n:
                    ranked = np.lexsort((obs[rows, 1], scores[j, rows]))
                    drops = ranked[np.isin(ranked, doubted)][:n]
                    fill = fill[np.lexsort((obs[rows[fill], 1], -scores[j, rows[fill]]))[:n]]
                    output[a][j, rows[drops]] = False
                    output[a][j, rows[fill]] = True
        for m in output.values():
            np.testing.assert_array_equal(m[:, rows].sum(1), base[:, rows].sum(1))
    for m in output.values():
        np.testing.assert_array_equal(m[locked], base[locked])
    return output


def contract():
    x = np.full((64, 96, 3), 90, np.uint8)
    x[29:34, 15:22] = [22, 30, 220]
    x[31:36, 74:81] = [22, 30, 220]
    assert lamps(x) == (True, True, False)
    x[31:36, 74:81] = 90
    assert lamps(x) == (False, False, False)
    x[43:48, 74:81] = [22, 30, 220]
    assert lamps(x) == (False, True, True)
    x[:] = [22, 30, 220]
    assert lamps(x) == (False,) * 3
    assert lamps(x[0:10]) == (False,) * 3
    obs = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 1], [3, 1]])
    paired = np.ones(len(obs), bool)
    np.testing.assert_array_equal(persistence(obs, paired), [0, 0, 0, 0, 1, 0])
    active, enough = confirmed(obs, paired, {(0, tr): 1. for tr in (1, 2, 3)})
    assert not active.any() and not enough.any()
    active, _ = confirmed(obs, paired, {(0, tr): 1. for tr in (1, 2, 3, 4)})
    np.testing.assert_array_equal(active, [0, 0, 0, 0, 1, 1])
    base = np.array([[False, True, False, False, True, False]])
    scores = np.array([[.1, .5, .2, .9, .3, .4]])
    out = allocate(obs, base, scores, np.ones(6), np.ones(6), [(0, 1)], np.zeros_like(base),
                   np.tile([0, 1, 0, 0, 1, 0], (4, 1)).T.astype(bool))
    np.testing.assert_array_equal(out['PAIR'], [[False, False, False, True, True, False]])
    print('PASS symmetry, color and displaced controls, crop rejection, gaps, strict delay, track exclusion, equal counts',
          flush=True)


def measure(args):
    guard = gaze.generation_guard()
    cv2.setNumThreads(1)
    video, parent_pin = args
    t = perf_counter()
    md = gaze.subset_metadata('KITTI-V2', video)['videos'][video]
    obs = np.array(md['observations'])
    types, typerec = heading.tracker.typed_candidates(md)
    boxes = np.array([r.split(',')[2:6] for r in md['lines']], dtype=float)
    cut = int((obs[0, 0] + obs[-1, 0]) // 2)
    visible = obs[:, 0] <= cut
    root = Path(md['image_root'])
    bits, side, images, frames = scan(obs, boxes, types, root, obs[-1, 0])
    preview = scan(obs, boxes, types, root, cut)
    np.testing.assert_array_equal(preview[0][visible], bits[visible])
    np.testing.assert_array_equal(preview[1][visible], side[visible])
    keep = persistence(obs, bits)
    np.testing.assert_array_equal(persistence(obs[visible], preview[0][visible]), keep[visible])
    advance = heading.OUT/'before_GT.json'
    marker = read(advance)
    assert not marker['GT_open_attempts'] and sha(heading.OUT/'plan.json') == marker['plan']
    events, evidence_seal = evidence(video, marker)
    pair, enough = confirmed(obs, keep[:, 0], events)
    supported = {k: p for k, p in events.items() if k[0] <= cut}
    np.testing.assert_array_equal(confirmed(obs[visible], keep[visible, 0], supported)[0], pair[visible])
    folder = OUT/'sensors'/video
    folder.mkdir(exist_ok=True, parents=True)
    p = folder/'cue.npz'
    np.savez_compressed(p, obs=obs, types=types, side=side, cue=np.column_stack((keep, pair)))
    rec = folder/'sealed.json'
    assert not guard
    write(rec, dict(video=video, parent=parent_pin, candidates=len(obs), vehicle_rows=int((types == 1).sum()),
                    vehicle_ids=typerec['car_ids'], sensor=sha(p), images=images, image_frames=frames,
                    image_root=str(root), cut=cut, raw=bits.sum(0).tolist(), persistent=keep.sum(0).tolist(),
                    calibration=dict(usable_addresses=len(events), enough=int(enough.sum()), used=int(pair.sum()),
                                     source=evidence_seal, teacher_master=sha(advance)),
                    seconds=perf_counter()-t, GT_open_attempts=0))
    print('SENSOR', video, keep.sum(0).tolist(), 'calibrated', int(pair.sum()), flush=True)
    return video, (str(rec), sha(rec))


def replay(args):
    guard = gaze.generation_guard()
    (d, video), (entry, pin), (receiver, sensor_pin) = args
    assert sha(Path(entry)) == pin and sha(Path(receiver)) == sensor_pin
    z, sensor = read(Path(entry)), read(Path(receiver))
    assert not z['GT_open_attempts'] and not sensor['GT_open_attempts']
    role, v, _, _, md, obs, base, margin = archive.bank(z['unit'])
    assert (role, v) == (d, video) and z['unit']['calls'] == len(z['paid'])
    visible = obs[:, 0] <= sensor['cut']
    locked = lock_rows(obs, base.shape, z['paid'])
    queries = [intent(e['query_text']) for e in md['episodes']]
    f = Path(receiver).with_name('cue.npz')
    assert sha(f) == sensor['sensor']
    with np.load(f) as zdata:
        np.testing.assert_array_equal(zdata['obs'], obs)
        types, side, cues = (zdata[k] for k in ('types', 'side', 'cue'))
    predictions = allocate(obs, base, margin, types, side, queries, locked, cues)
    prefix = allocate(obs[visible], base[:, visible], margin[:, visible], types[visible], side[visible],
                      queries, locked[:, visible], cues[visible])
    tasks, pins, changes = {}, {}, {}
    parent = dict(z['unit']['task'], method='BASE')
    tasks['BASE'] = parent
    pins['BASE'] = z['unit']['seal_sha256']
    root = OUT/d/video
    card = {'unit': {'case': {'pair': d, 'evaluated_video': video}}, 'baseline_sha': pins['BASE']}
    for arm, mask in predictions.items():
        np.testing.assert_array_equal(prefix[arm], mask[:, visible])
        changes[arm] = int((mask & ~base).sum())
        if not changes[arm]:
            tasks[arm] = parent
            pins[arm] = pins['BASE']
        else:
            tasks[arm] = compact.save_mask(root/arm, md, mask.ravel(), card, arm, parent)
            pins[arm] = sha(root/arm/'packed.json')
    assert not guard
    record = root/'sealed.json'
    write(record, dict(tasks=tasks, receipts=pins, changes=changes, source=entry, input=pin, sensor=receiver,
                       sensor_pin=sensor_pin, queries=sum(u is not None and u[0] == 0 for u in queries),
                       calls=z['unit']['calls'], tokens=z['unit']['tokens'], GT_open_attempts=0))
    return str(record), sha(record)


def generate():
    guard = gaze.generation_guard()
    contract()
    units, source = sources()
    t = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        sensors = dict(pool.map(measure, [(v, sha(source)) for d, v in units if d == 'C2']))
    assert len(sensors) == 4
    with ProcessPoolExecutor(8) as pool:
        records = dict(pool.map(replay, [(k, plan, sensors[k[1]]) for k, plan in units.items()]))
    assert not guard and len(records) == 8
    write(OUT/'before_GT.json', dict(units=records, sensors=sensors, source=str(source), source_sha=sha(source),
                                    seconds=perf_counter()-t, GT_open_attempts=0, new_calls=0, GPU_hours=0.))
    print('SEALED', len(records), 'four physical videos', flush=True)


def groups(md):
    output = {}
    for e in md['episodes']:
        use = intent(e['query_text'])
        keys = []
        if use:
            keys = ['same' if use[0] else 'opposite']
        if re.search(r'\b(?:car|cars|vehicles?)\b', e['query_text'].lower()):
            keys.append('vehicle')
        output[e['expression_id']] = keys
    return output


def quantify(video, units):
    from scripts.a800_face_proxy_risk import truth

    md = gaze.subset_metadata('KITTI-V2', video)
    gt = truth(md, 'KITTI-V2', video)
    result = {}
    for d, u in units:
        base = gaze.mask_from_seal(Path(u['tasks']['BASE']['folder']), md)
        counts = {}
        for a in ARMS:
            if not u['changes'][a]:
                counts[a] = dict(recovered=0, lost=0, added_unmatched=0, removed_unmatched=0)
                continue
            x = compact.unpack(Path(u['tasks'][a]['folder'])).reshape(base.shape)
            add, drop = x & ~base, base & ~x
            counts[a] = dict(recovered=int((add & gt).sum()), lost=int((drop & gt).sum()),
                             added_unmatched=int((add & ~gt).sum()), removed_unmatched=int((drop & ~gt).sum()))
        result[d] = counts
    return video, result


def score(units, root):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    tasks = {}
    pending = []
    for d, v, entry in units:
        for a in ('BASE', *ARMS):
            t = entry['tasks'][a]
            tasks[d, v, a] = compact.rehydrate(t, root) if entry['changes'].get(a) else t
            if entry['changes'].get(a):
                pending.append(tasks[d, v, a])
    measurements = evaluate_many(pending, max_workers=12, use_cache=False) if pending else {}
    receipts, aggregate, details = {}, {}, {}
    for d in DIRECTIONS:
        vids = [v for role, v, _ in units if role == d]
        q = {v: groups(gaze.subset_metadata('KITTI-V2', v)) for v in vids}
        aggregate[d], details[d] = {}, {}
        for a in ('BASE', *ARMS):
            block = [tasks[d, v, a] for v in vids]
            m, _, error = result(block)
            assert error == 0.
            aggregate[d][a] = dict(metrics=m, slices=slices(block, q))
            details[d][a] = {v: result([tasks[d, v, a]])[0] for v in vids}
        for role, v, entry in units:
            if role == d:
                for a in ARMS:
                    item = compact.compact_official(tasks[d, v, a], entry['tasks'][a])
                    if item:
                        receipts[item[0]] = item[1]
    return aggregate, details, receipts, measurements


def evaluate():
    marker = OUT/'before_GT.json'
    master = read(marker)
    assert not master['GT_open_attempts'] and sha(Path(master['source'])) == master['source_sha']
    units = []
    for file, pin in master['units'].items():
        assert sha(Path(file)) == pin
        entry = read(Path(file))
        assert not entry['GT_open_attempts'] and sha(Path(entry['source'])) == entry['input']
        assert sha(Path(entry['sensor'])) == entry['sensor_pin']
        for a, task in entry['tasks'].items():
            folder = Path(task['folder'])
            p = folder/('packed.json' if entry['changes'].get(a) else 'predictions_seal.json')
            assert sha(p) == entry['receipts'][a]
            compact.check_mask(folder)
        task = entry['tasks']['BASE']
        units.append((task['pair'], task['video'], entry))
    assert len(units) == 8
    t = perf_counter()
    with TemporaryDirectory(prefix='face-rear-', dir='/dev/shm') as scratch:
        aggregate, details, receipts, costs = score(units, Path(scratch))
    videos = sorted({v for _, v, _ in units})
    with ProcessPoolExecutor(4) as pool:
        counts = dict(pool.map(quantify, videos, [[(d, x) for d, v, x in units if v == video] for video in videos]))
    write(OUT/'official_receipts.json', dict(source=sha(marker), receipts=receipts, exact_recompute_error=0.))
    gate = {}
    for d, z in aggregate.items():
        x, baseline = z['PAIR'], z['BASE']
        gate[d] = dict(HOTA=x['metrics']['HOTA'] > baseline['metrics']['HOTA'],
                       AssA=x['metrics']['AssA'] >= baseline['metrics']['AssA'],
                       opposite=all(x['slices']['opposite']['HOTA'] > z[k]['slices']['opposite']['HOTA']
                                    for k in ('BASE', 'RED', 'OFFSET')))
    z = dict(metrics=aggregate, per_video=details, transitions=counts, gates=gate,
             sensors={v: read(Path(item[0])) for v, item in master['sensors'].items()},
             runs={f'{d}/{v}': dict(calls=u['calls'], tokens=u['tokens'], changes=u['changes'], queries=u['queries'])
                   for d, v, u in units}, official=costs, evaluation_seconds=perf_counter()-t,
             generation_seconds=master['seconds'], GT_open_attempts=0, GPU_hours=0., new_calls=0,
             predictions=str(marker), predictions_sha=sha(marker), official_sha=sha(OUT/'official_receipts.json'))
    write(PUBLIC/(NAME+'.json'), z)
    report(z)
    print('RESULT', {d: {a: s['metrics']['HOTA'] for a, s in m.items()} for d, m in aggregate.items()}, gate, flush=True)


def report(z):
    passes = all(all(x.values()) for x in z['gates'].values())
    fields = ('HOTA', 'DetA', 'AssA', 'IDF1', 'DetRe', 'rows')
    heading_rows = []
    for d, m in z['metrics'].items():
        for a, s in m.items():
            heading_rows.append([d, a, *(s['metrics'][k] for k in fields), s['slices']['opposite']['HOTA']])
    transitions = []
    for d in DIRECTIONS:
        for a in ARMS:
            series = [m[d][a] for m in z['transitions'].values()]
            transitions.append([d, a, *(sum(x[k] for x in series) for k in series[0])])
    sensors = [[v, r['vehicle_rows'], *r['persistent'], r['calibration']['usable_addresses'],
                r['calibration']['enough'], r['calibration']['used'], round(r['seconds'], 2)]
               for v, r in z['sensors'].items()]
    rows = []
    for d, values in z['per_video'].items():
        for v in values['BASE']:
            rows.append([d, v, *(values[a][v]['HOTA'] for a in ('BASE', *ARMS))])
    text = ['# KITTI 后灯对称性、反方向证据与在线教师一致性',
            f"固定数量的后灯配对贡献门槛{'通过' if passes else '未通过'}。C2 和 C5 各覆盖全部 4 个验证视频、862 条表达。",
            table(['方向', '方法', *fields, '反方向 HOTA'], heading_rows),
            table(['方向', '方法', '恢复匹配', '丢失匹配', '增加未匹配', '删除未匹配'], transitions),
            table(['视频', '车辆观测', '成对', '红量', '错位', '教师地址', '达到样本量', '通过校准', 'CPU 秒'], sensors),
            table(['方向', '视频', 'BASE', *ARMS], rows),
            f"生成 {z['generation_seconds']:.2f} 秒，官评与归因 {z['evaluation_seconds']:.2f} 秒。"
            '新增 GPU 小时和教师调用都是 0。已付费调用数、视觉 token、方向子集、遮罩 SHA 和逐视频完整指标见机器表。'
            '每条表达每帧输出数量和已询问轨迹的锁定行均一致。半程截断与完整生成的前缀逐行一致。'
            '生成阶段 GT 打开次数为 0，官方 HOTA 复算误差为 0。KITTI 只有四个验证视频，表中为点估计。',
            '[预先登记的规则](face_kitti_paired_rear_20261203_PREREG.md) · [机器结果](face_kitti_paired_rear_20261203.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('step', choices=('contract', 'generate', 'evaluate'))
    globals()[p.parse_args().step]()
