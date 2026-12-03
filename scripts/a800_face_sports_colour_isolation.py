"""Paired pixel intervention on the unmodified FACE-v6 garment teacher."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_foil_foveation as foil
from scripts import a800_face_sports_garment_graph as archive
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_sports_colour_isolation_20261203'
MODULE = 'scripts.a800_face_sports_colour_isolation'
OUT = archive.OUT.with_name(NAME)
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
ARMS = ('BASE', 'TARGET', 'OTHER', 'GRAY')
TARGET, DIRECTIONS = archive.TARGET, archive.DIRECTIONS
bank, live = foil.bank, foil.live
read, write, sha = archive.read, archive.write, archive.sha
GARMENT = re.compile(
    r'(?:the )?(?:(?:basketball|volleyball|soccer|football) )?player '
    r'(?:in|wearing) (red|blue|green|yellow|brown|purple)'
    r'(?: (clothes|shirt|tshirt|jersey|shorts|pants))?'
)


def scope(query):
    match = GARMENT.fullmatch(query.lower().strip(' .').replace('t-shirt', 'tshirt'))
    if match:
        piece = match[2]
        if piece in ('shorts', 'pants'):
            return 'LOWER'
        return 'UPPER' if piece in ('shirt', 'tshirt', 'jersey') else 'UNSPECIFIED'


def isolate(crop, box, bounds, zone):
    rgb = np.asarray(crop)
    gray = np.asarray(crop.convert('L'))
    mono = np.repeat(gray[:, :, None], 3, axis=2)
    x, y, r, b = np.asarray(box, float)
    bx, by, br, bb = bounds
    height, width = gray.shape
    xx = bx + (np.arange(width) + .5) * (br - bx) / width
    yy = by + (np.arange(height) + .5) * (bb - by) / height
    inside_x = (xx >= x + .25 * (r - x)) & (xx < x + .75 * (r - x))
    bands = [np.flatnonzero((yy >= y + t * (b - y)) & (yy < y + (t + .28) * (b - y)))
             for t in (.18, .57)]
    n = min(map(len, bands))
    if n == 0 or not inside_x.any():
        return None
    regions = []
    for rows in bands:
        middle = (len(rows) - n) // 2
        target = mono.copy()
        ix = np.ix_(rows[middle:middle + n], inside_x)
        target[ix] = rgb[ix]
        regions.append(Image.fromarray(target))
    correct = int(zone == 'LOWER')
    return {'BASE': crop, 'TARGET': regions[correct], 'OTHER': regions[1 - correct],
            'GRAY': Image.fromarray(mono)}, int(n * inside_x.sum())


def propose(job, cutoff=None):
    c = job['case']
    d, v = c['pair'], c['evaluated_video']
    case = foil.depth.live.subset_metadata(TARGET, v)
    obs = np.asarray(case['videos'][v]['observations'])
    box_frame = {int(f): {int(obs[i, 1]): i for i in ids} for f, ids in archive.gaze.by_frame(obs).items()}
    path = Path(c['temporal_queries'])
    assert sha(path) == c['temporal_queries_sha256']
    qlist = read(path)['queries']
    ids = {q['query_id']: i for i, q in enumerate(qlist)}
    assert list(ids) == [e['expression_id'] for e in case['episodes']]
    eligible = {q['query_id']: scope(q['query_text']) for q in qlist}
    p = Path(job['formal']['folder'])
    pin = p / 'predictions_seal.json'
    assert sha(pin) == job['formal_sha'] and not read(pin)['GT_open_attempts']
    roster = foil.depth.mask_from_seal(p, case)
    source = foil.depth.native_scores(d, v, case)
    trace = Path(job['book'])
    assert sha(trace) == job['inputs'][str(trace)]
    by_frame = defaultdict(list)
    for item in read(trace):
        assert max(item['causal_frames']) <= item['frame_id']
        by_frame[item['frame_id']].append(item)
    assert sum(map(len, by_frame.values())) == job['calls']
    selected, seen, used = [], defaultdict(set), Counter()
    for t, paid in sorted(by_frame.items()):
        if cutoff is not None and t > cutoff:
            break
        if len(selected) == 6:
            break
        for a in paid:
            seen[a['query_id']].add(a['track_id'])
        current, last = box_frame.get(t, {}), box_frame.get(t - 1, {})
        for a in sorted(paid, key=lambda r: (used[r['query_id']], r['query_id'], r['track_id'])):
            key, track = a['query_id'], a['track_id']
            zone = eligible[key]
            if not zone or track not in last:
                continue
            route, _ = classify_semantic_cortical_route(a['query_text'], a['view'])
            if route != 'FOVEAL_CLEAN':
                continue
            q = ids[key]
            assert qlist[q]['query_text'] == a['query_text']
            available = [k for k in current if k in last and k not in seen[key]]
            if not available:
                continue
            rival = min(available, key=lambda k: (
                roster[q, last[k]] == roster[q, last[track]],
                abs(float(source[q, current[k]] - source[q, current[track]])), k))
            tracks = [track, rival]
            columns = [int(current[k]) for k in tracks]
            selected.append(dict(frame=t, tracks=tracks, columns=columns, query=qlist[q], q=q,
                                 zone=zone, count=int(roster[q, columns].sum()), view=a['view']))
            used[key] += 1
            break
    return dict(direction=d, video=v, rows=selected)


def contract():
    assert scope('volleyball player in blue clothes') == 'UNSPECIFIED'
    assert scope('soccer player wearing green shorts.') == 'LOWER'
    assert scope('player in red jersey') == 'UPPER'
    for s in ('player in red or blue', 'player in white', 'player on the left in red'):
        assert scope(s) is None
    rng = np.random.RandomState(0)
    rgb = Image.fromarray(rng.randint(0, 256, (72, 52, 3), dtype=np.uint8))
    above, n = isolate(rgb, (14, 3, 58, 93), (10, 1, 65, 95), 'UPPER')
    below, m = isolate(rgb, (14, 3, 58, 93), (10, 1, 65, 95), 'LOWER')
    assert n == m > 0
    for a, b in (('TARGET', 'OTHER'), ('OTHER', 'TARGET'), ('BASE', 'BASE'), ('GRAY', 'GRAY')):
        assert images_sha([above[a]]) == images_sha([below[b]])
        assert np.array_equal(np.asarray(above[a].convert('L')), np.asarray(rgb.convert('L')))
    assert isolate(rgb, (100, 100, 110, 115), (0, 0, 52, 72), 'UPPER') is None
    print('PASS exact luminance, equal footprint, region swap, scoped grammar', flush=True)


def plan():
    guard = bank.generation_guard()
    contract()
    src, jobs = archive.source()
    frozen = foil.depth.ROSTER / 'sealed.json'
    source = read(frozen)['sources']
    assert all(sha(Path(source[k]['path'])) == source[k]['sha'] for k in DIRECTIONS)
    units = []
    for job in jobs:
        entry = propose(job)
        if entry['rows']:
            middle = entry['rows'][len(entry['rows']) // 2]['frame']
            assert propose(job, middle)['rows'] == [r for r in entry['rows'] if r['frame'] <= middle]
            units.append(entry)
    assert set(u['direction'] for u in units) == set(DIRECTIONS) and not guard
    write(OUT / 'plan.json', dict(units=units, manifest=sha(PROTOCOL), comparison_plan=sha(src),
          source={d: source[d] for d in DIRECTIONS}, roster_sha=sha(frozen), GT_open_attempts=0))
    print('READY', dict(Counter(u['direction'] for u in units)),
          sum(len(u['rows']) for u in units), flush=True)


def worker(slot, card):
    from scripts.active_run import video_spec

    bank.configure_worker()
    guard = bank.generation_guard()
    clock = perf_counter()
    p = OUT / 'plan.json'
    a = read(OUT / 'allocation.json')
    assert a['plan'] == sha(p) and not read(p)['GT_open_attempts']
    teacher = bank.PeripheralFovealTeacher(bank.ROOT, [], OUT / f'teacher_{slot}.sqlite', pf_mode='FACE_V6')
    model = teacher.backend
    assert model.weight_sha == bank.EXPECTED_WEIGHT_SHA
    cost = {arm: Counter() for arm in ARMS}
    rows, rejected = [], []
    video = None
    batches = 0
    for u in a['shards'][slot]:
        v = u['video']
        if v != video:
            md = live.subset_metadata(TARGET, v)['videos'][v]
            teacher.set_videos([video_spec(TARGET, v, md)])
            video = v
        key = TARGET, v
        pending = []

        def flush():
            nonlocal batches
            if not pending:
                return
            arms = list(ARMS[batches % len(ARMS):] + ARMS[:batches % len(ARMS)])
            batches += 1
            base = len(rows)
            for arm in arms:
                inputs = [[images[arm]] for _, prepared in pending for images, _ in prepared]
                prompts = [p for _, prepared in pending for _, p in prepared]
                reply = model.forward(inputs, prompts)
                assert len(reply) == len(inputs)
                cost[arm].update(calls=len(reply), tokens=sum(r['visual_tokens'] for r in reply),
                                 forward=reply[0]['batch_forward_seconds'])
                for i, (reply_row, ims) in enumerate(zip(reply, inputs, strict=True)):
                    reply_row['array_sha256'] = images_sha(ims)
                    rows[base - len(pending) + i // 2]['arms'][arm].append(reply_row)
            for row in rows[base - len(pending):base]:
                assert all(len({row['arms'][k][i]['visual_tokens'] for k in ARMS}) == 1
                           for i in (0, 1))
            pending.clear()

        for r in u['rows']:
            t = r['frame']
            frame = teacher.views.frame(key, t)[0]
            prepared = []
            audited = []
            for tr in r['tracks']:
                request = dict(target=TARGET, video_id=v, frame_id=t, track_id=tr,
                               query_id=r['query']['query_id'], query_text=r['query']['query_text'], view=r['view'])
                _, images, prompt, info = teacher.prepare(request)
                assert info['clip']['route'] == 'FOVEAL_CLEAN' and info['clip']['causal_frames'] == [t]
                x, y, x2, y2 = info['input']['bbox']
                bound = model.upstream['xywh_to_xyxy_with_margin'](
                    (x, y, x2 - x, y2 - y), frame.size, .2, None, 8)
                result = isolate(images[0], (x, y, x2, y2), bound, r['zone'])
                if result is None:
                    break
                alternatives, pixels = result
                prepared.append((alternatives, prompt))
                audited.append(dict(original=info['input']['image'], bbox=info['input']['bbox'],
                                    area=pixels, baseline=info['input']['visual']))
            unit = dict(r, direction=u['direction'], video=v)
            if len(prepared) != 2:
                rejected.append(unit)
                continue
            rows.append(dict(unit, audit=audited, arms={k: [] for k in ARMS}))
            pending.append((r, prepared))
            if len(pending) == 2:
                flush()
        flush()
    frozen = teacher.close()
    assert not guard and not frozen['cache_hits'] and frozen['backend_unmodified']
    assert all(cost[k]['calls'] == 2 * len(rows) for k in ARMS)
    assert all(r['arms']['BASE'][i]['array_sha256'] == r['audit'][i]['baseline']
               for r in rows for i in (0, 1))
    write(OUT / f'worker_{slot}.json', dict(plan=a['plan'], rows=rows, rejected=rejected, cost=cost,
          elapsed=perf_counter() - clock, GPU=card, frozen=frozen, GT_open_attempts=0))
    print(card, len(rows), len(rejected), flush=True)


def launch():
    guard = bank.generation_guard()
    start = perf_counter()
    p = OUT / 'plan.json'
    units = read(p)['units']
    allocation = OUT / 'allocation.json'
    cards, snapshot = bank.admit()
    if not allocation.exists():
        assert cards
        shards = [[] for _ in cards]
        sizes = [0 for _ in cards]
        for u in sorted(units, key=lambda r: (-len(r['rows']), r['video'], r['direction'])):
            k = min(range(len(cards)), key=sizes.__getitem__)
            shards[k].append(u)
            sizes[k] += len(u['rows'])
        write(allocation, dict(shards=shards, initial_cards=cards, snapshot=snapshot, plan=sha(p)))
    a = read(allocation)
    assert a['plan'] == sha(p)
    pins = [OUT / f'worker_{i}.json' for i in range(len(a['shards']))]
    todo = [i for i, f in enumerate(pins) if not f.exists()]
    assert len(cards) >= len(todo)

    def run(item):
        slot, gpu = item
        with (OUT / f'worker_{slot}.log').open('a') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'worker', str(slot), gpu], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), stdout=log, stderr=subprocess.STDOUT)

    if todo:
        print('GPU ADMISSION', list(zip(todo, cards)), flush=True)
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run, zip(todo, cards)))

    def address(r):
        return r['direction'], r['video'], r['frame'], r['q']

    expected = Counter(address(dict(r, direction=u['direction'], video=u['video']))
                       for u in units for r in u['rows'])
    actual = Counter()
    for f in pins:
        packet = read(f)
        assert packet['plan'] == a['plan'] and not packet['GT_open_attempts']
        actual.update(address(r) for r in packet['rows'] + packet['rejected'])
    assert not guard and expected == actual and max(actual.values()) == 1
    write(OUT / 'before_GT.json', dict(plan=sha(p), allocation=sha(allocation), GT_open_attempts=0,
          wall=perf_counter() - start, files={str(f): sha(f) for f in pins}, proposed=len(actual)))
    print('SEALED', len(actual), flush=True)


def metrics(rows, arm):
    tp = fp = fn = hits = ceiling = mixed = 0
    brier = rank = 0.
    for r, label in rows:
        answer = r['arms'][arm]
        s = np.asarray([a['yes_logit'] - a['no_logit'] for a in answer])
        p = np.asarray([a['yes_probability'] for a in answer])
        tp += int(((s > 0) & label).sum())
        fp += int(((s > 0) & ~label).sum())
        fn += int(((s <= 0) & label).sum())
        brier += float(np.square(p - label).sum())
        ix = np.lexsort((r['tracks'], -s))[:r['count']]
        hits += int(label[ix].sum())
        ceiling += min(r['count'], int(label.sum()))
        if label.sum() == 1:
            gap = s[label][0] - s[~label][0]
            mixed += 1
            rank += float(gap > 0) + .5 * float(gap == 0)
    return dict(lists=len(rows), mixed=mixed, rank=rank/mixed if mixed else None,
                hits=hits, count_ceiling=ceiling, TP=tp, FP=fp, FN=fn, f1=2*tp/max(1, 2*tp+fp+fn),
                brier=brier/(2*len(rows)) if rows else None)


def clustered(rows, arm, reference='BASE'):
    values = defaultdict(lambda: np.zeros(2))
    for r, y in rows:
        if y.sum() != 1:
            continue
        pair = []
        for k in (arm, reference):
            s = np.asarray([a['yes_logit'] - a['no_logit'] for a in r['arms'][k]])
            rank = s[y][0] - s[~y][0]
            pair.append(float(rank > 0) + .5 * float(rank == 0))
        values[str(live.recording(r['video']))] += (pair[0] - pair[1], 1)
    buckets = np.stack(list(values.values()))
    n = len(buckets)
    sample = buckets[np.random.RandomState(0).randint(n, size=(2000, n))].sum(axis=1)
    return dict(clusters=n, difference=float(buckets[:, 0].sum()/buckets[:, 1].sum()),
                ci=np.quantile(sample[:, 0] / sample[:, 1], [.025, .975]).tolist())


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    start = perf_counter()
    sealed = OUT / 'before_GT.json'
    s = read(sealed)
    assert s['plan'] == sha(OUT / 'plan.json') and not s['GT_open_attempts']
    audited = []
    reject = 0
    rows = []
    y = {}
    for file, h in s['files'].items():
        p = Path(file)
        assert sha(p) == h
        a = read(p)
        assert a['plan'] == s['plan'] and not a['GT_open_attempts']
        for r in a['rows']:
            v = r['video']
            if v not in y:
                y[v] = truth(live.subset_metadata(TARGET, v), TARGET, v)
            rows.append((r, y[v][r['q'], r['columns']]))
        reject += len(a['rejected'])
        audited.append({k: a[k] for k in ('GPU', 'cost', 'frozen', 'elapsed')})
    assert reject + len(rows) == s['proposed']
    groups = {'Pooled': rows}
    for d in DIRECTIONS:
        group = [(r, label) for r, label in rows if r['direction'] == d]
        groups[d] = group
        for zone in ('UPPER', 'LOWER', 'UNSPECIFIED'):
            scoped = [(r, label) for r, label in group if r['zone'] == zone]
            if scoped:
                groups[f'{d}/{zone}'] = scoped
    stats = {g: {arm: metrics(rs, arm) for arm in ARMS} for g, rs in groups.items()}
    bootstrap = {g: {arm: clustered(groups[g], arm) for arm in ARMS[1:]} for g in ('Pooled', *DIRECTIONS)}
    relative = {g: clustered(groups[g], 'TARGET', 'OTHER') for g in ('Pooled', *DIRECTIONS)}
    agg = stats['Pooled']
    gate = (bootstrap['Pooled']['TARGET']['difference'] >= .03 and bootstrap['Pooled']['TARGET']['ci'][0] > 0
            and all(bootstrap[d]['TARGET']['difference'] > 0 and stats[d]['TARGET']['hits'] > stats[d]['BASE']['hits']
                    for d in DIRECTIONS)
            and agg['TARGET']['rank'] > max(agg[k]['rank'] for k in ('OTHER', 'GRAY')))
    write(PUBLIC / (NAME + '.json'), dict(seal=sha(sealed), lists=len(rows), rejected=reject, metrics=stats,
          bootstrap=bootstrap, target_vs_other=relative, GPU=audited, passed=gate, wall=s['wall'],
          evaluation=perf_counter() - start,
          GT_open_attempts=0))
    orig, local, gray = (agg[k] for k in ('BASE', 'TARGET', 'GRAY'))
    delta = bootstrap['Pooled']['TARGET']
    belt = relative['Pooled']
    lower, upper = (100 * v for v in delta['ci'])
    belt_lower, belt_upper = (100 * v for v in belt['ci'])
    body = [
        '# SportsMOT 衣物颜色隔离',
        f'预登记通过：**{gate}**。共 {len(rows)} 个成对名单和 {2*len(rows)} 个候选，'
        f'跨 {len(y)} 个 SportsMOT 视频。因衣物区面积不足跳过 {reject} 组。'
        '所有候选同原 FACE-v6 净中央凹问法、视觉 token 和尺寸。封存后单独使用 v4 固定 IoU，结果为 DEV。',
        f'原 crop 的同帧排序为 {orig["rank"]:.2%}，仅保留对应部位颜色为 {local["rank"]:.2%}，'
        f'差 {100*delta["difference"]:+.2f} 个百分点，录像聚类 95% CI [{lower:+.2f}, {upper:+.2f}]。'
        f'只保留对应部位颜色较等面积另一部位差 {100*belt["difference"]:+.2f} 个百分点，'
        f'区间 [{belt_lower:+.2f}, {belt_upper:+.2f}]。全灰为 {gray["rank"]:.2%}。'
        f'固定原人数的真命中为 {orig["hits"]}→{local["hits"]}（上界 {orig["count_ceiling"]}）。'
        f'在原 Yes/No 阈值上，TP {orig["TP"]}→{local["TP"]}，FP {orig["FP"]}→{local["FP"]}。',
        table(['范围', '臂', '名单', '混合名单', '排序', '固定人数真命中', '固定人数上界', 'Brier', 'TP', 'FP', 'FN', 'F1'],
              [[g, k, a['lists'], a['mixed'], a['rank'], a['hits'], a['count_ceiling'], a['brier'],
                a['TP'], a['FP'], a['FN'], a['f1']]
               for g, d in stats.items() for k, a in d.items()]),
        table(['范围', '干预', '相对 BASE 排序变化', '95% CI', '原录像簇'],
              [[g, k, a['difference'], a['ci'], a['clusters']] for g, d in bootstrap.items() for k, a in d.items()]),
        table(['探索性归因', 'TARGET − OTHER 排序差', '95% CI', '原录像簇'],
              [[g, a['difference'], a['ci'], a['clusters']] for g, a in relative.items()]),
        '本次实际支持的查询均为只写衣着颜色的描述，按登记取上半身。固定人数上界使用事后 GT，'
        '只衡量这组名单中的排序空间。样本对通过原付费时钟抽取，不能直接外推到两方向所有衣物表达。',
        table(['A800', '臂', '真实前向候选数', '视觉 token', '前向秒', '进程墙钟秒', '峰值 GiB'],
              [[r['GPU'], k, c['calls'], c['tokens'], c['forward'], r['elapsed'],
                r['frozen']['peak_allocated_bytes']/1024**3]
               for r in audited for k, c in r['cost'].items()]),
        f'调度到封存 {s["wall"]:.2f} 秒。生成打开 GT 0，未来帧 0，缓存命中 0，'
        f'原冻结模型每卡 SHA 校验通过。共 {8*len(rows)} 个真实候选前向。'
        '单臂调用相同。探针包含四次干预前向，未用于完整视频端到端测速。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    (PUBLIC / (NAME + '.md')).write_text('\n\n'.join(body) + '\n', encoding='utf-8')
    print('GATE', gate, 'C3/C4', {d: stats[d] for d in DIRECTIONS}, 'pooled', bootstrap['Pooled'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=('contract', 'plan', 'launch', 'worker', 'evaluate'))
    parser.add_argument('slot', nargs='?', type=int)
    parser.add_argument('device', nargs='?')
    args = parser.parse_args()
    if args.phase == 'worker':
        worker(args.slot, args.device)
    else:
        globals()[args.phase]()
