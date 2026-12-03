"""Probe flip equivariance and delayed, track-excluded steering of frozen Qwen."""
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
from PIL import Image, ImageOps

from scripts import a800_face_active_witness_full as parent
from scripts import a800_face_causal_cold as admission
from scripts import a800_face_kitti_compound_halfspace as compound
from scripts import a800_face_kitti_reference_line as probe
from scripts.a800_face_kitti_foreground_flow import sources
from scripts.a800_face_kitti_spatial_foil import contrast
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_kitti_reflection_gate_20261203'
OUT = probe.OUT.with_name(NAME)
gaze, read, sha, write = probe.gaze, probe.read, probe.sha, probe.write
ASK = ('ORIGINAL', 'MIRROR', 'FOIL', 'RESIDUAL')
REPORT = (*ASK, 'ORIGINAL_GEOM', 'MIRROR_GEOM', 'PAIR_GEOM', 'PREQ_GEOM', 'RESIDUAL_GEOM')
SIDES = re.compile(r'\b(left|right)\b', re.I)
POSITION = re.compile(r'\((\d\.\d+), (\d\.\d+)\)')


def reflect(text):
    text = SIDES.sub(lambda m: {'left':'right', 'right':'left'}[m[0].lower()], text)
    return POSITION.sub(lambda m: f'({1-float(m[1]):.2f}, {m[2]})', text)


def transform(arm, row, images, prompt):
    if arm == 'ORIGINAL':
        return images, prompt
    original = row['query']['query_text']
    assert prompt.count(original) == 1
    if arm == 'RESIDUAL':
        return images, prompt.replace(original, row['residual'], 1)
    first, rest = prompt.split(original, 1)
    return [ImageOps.mirror(im) for im in images], reflect(first) + (
        row['flipped'] if arm == 'MIRROR' else original) + reflect(rest)


def historical_gain(ledger, tr):
    others = [v for track, v in ledger.items() if track != tr]
    return float(np.mean([x / n for x, n in others])) if len(others) >= 4 else None


def contract():
    image = Image.new('RGB', (64, 48))
    image.putpixel((0, 3), (231, 5, 1))
    original = 'red vehicles on the left'
    text = 'Observed: left side of road (0.19, 0.71). Does "' + original + '" match?'
    row = dict(query=dict(query_text=original), flipped='red vehicles on the right', residual='red vehicles')
    a, p = transform('MIRROR', row, [image, image], text)
    assert a[0].getpixel((63, 3)) == (231, 5, 1) and a[0].size == image.size
    assert p == 'Observed: right side of road (0.81, 0.71). Does "red vehicles on the right" match?'
    assert reflect(reflect(text)) == text
    assert transform('FOIL', row, [image, image], text)[1].count('right') == 1
    assert transform('RESIDUAL', row, [image, image], text)[0][0] is image
    assert historical_gain({i:(.8,1) for i in range(4)}, 1) is None
    assert historical_gain({i:(.8,1) for i in range(5)}, 1) == .8
    print('PASS exact reflection, coordinate transport, side falsification and leave-track-out online gate', flush=True)


def choose(v, meta, queries):
    bank = meta['videos'][v]
    obs = np.array(bank['observations'])
    types, _ = typed_candidates(bank)
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']], dtype=float)
    with Image.open(Path(bank['image_root'])/f'{obs[0, 0]:06d}.png') as image:
        mid = image.width / 2
    side = np.where(boxes[:, 0]+boxes[:, 2] <= mid, -1, np.where(boxes[:, 0]>=mid, 1, 0))
    pool = defaultdict(list)
    for i, (kind, direction, *_) in compound.clauses([q['query_text'] for q in queries]).items():
        query = queries[i]
        variants = contrast(query['query_text'], direction)
        if variants and parent.route(query) in ('DORSAL_SPATIAL', 'DORSAL_EGO_KINEMATIC'):
            pool[direction, kind].append((query, *variants))
    frames = gaze.by_frame(obs)
    ends = np.linspace(obs[0, 0], obs[-1, 0]+1, 7)
    use = Counter()
    panels = []
    for i, (lo, hi) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
        for (direction, kind), options in sorted(pool.items()):
            choices = []
            for t, at in frames.items():
                if not lo <= t < hi:
                    continue
                valid = at[types[at] == kind]
                if len(valid) < 2:
                    continue
                balanced = min((side[valid] == direction).sum(), (side[valid] == -direction).sum())
                choices.append((-min(3, balanced), abs(t-(lo+hi)/2), t, valid))
            if not choices:
                continue
            _, _, f, cols = min(choices, key=lambda x:x[:3])
            query, flipped, residual = min(options, key=lambda a:(use[a[2]], probe.digest(v, f, a[0]['query_id'])))
            use[residual] += 1
            panels.append(dict(frame=int(f), bin=i, query=query, kind=kind, flipped=flipped, residual=residual,
                               side=direction, tracks=obs[cols, 1].tolist(),
                               compatible={str(tr):bool(s!=-direction) for tr,s in zip(obs[cols, 1],side[cols],strict=True)}))
    return sorted(panels, key=lambda a:(a['frame'], a['query']['query_id']))


def plan():
    guard = gaze.generation_guard()
    contract()
    units, base = sources()
    p = parent.OUT/'comparison_plan.json'
    historical = read(p)
    assert not historical['GT_open_attempts']
    jobs = {}
    for job in historical['rows']:
        case = job['case']
        if case['pair'] != 'C2':
            continue
        v = case['evaluated_video']
        q = Path(case['temporal_queries'])
        assert sha(q) == case['temporal_queries_sha256']
        md = gaze.subset_metadata('KITTI-V2', v)
        labels = read(q)['queries']
        assert [a['query_id'] for a in labels] == [a['expression_id'] for a in md['episodes']]
        rows = choose(v, md, labels)
        assert len({(a['frame'],a['query']['query_id']) for a in rows}) == len(rows)
        for i in range(2):
            segment = rows[i::2]
            assert segment
            name = f'{v}_{i}'
            directory = OUT/name
            pin = directory/'plan.json'
            payload = dict(cases={v:dict(lists=segment)}, query_input=str(q), query_sha=sha(q), GT_open_attempts=0)
            if pin.exists():
                assert read(pin) == payload
            else:
                write(pin, payload)
            jobs[name] = dict(video=v, plan_sha=sha(pin), lists=len(segment),
                              events=sum(len(a['tracks']) for a in segment))
    assert len(jobs) == len(units) == 8 and not guard
    write(OUT/'plan.json', dict(shards=jobs, prior=str(base), prior_sha=sha(base), official_input=sha(p),
                              prereg=sha(PUBLIC/(NAME+'_PROTOCOL.md')), GT_open_attempts=0))
    print('PLAN', jobs, flush=True)


def worker(name):
    args = read(OUT/'plan.json')['shards'][name]
    out = OUT/name
    assert sha(out/'plan.json') == args['plan_sha']
    probe.worker(args['video'], output=out, arms=ASK, variant=transform)


def launch():
    guard = gaze.generation_guard()
    plan = OUT/'plan.json'
    z = read(plan)
    assert not z['GT_open_attempts']
    tasks = list(z['shards'].items())
    pins = {}
    pending = [(n, j) for n, j in tasks if not (OUT/n/j['video']/'sealed.json').exists()]
    now = perf_counter()
    if pending:
        snapshot = admission.snapshot()
        safe = [g for g,r in snapshot.items() if 'A800' in r['name'] and int(r['memory.free']) >= 24 * 1024]
        safe.sort(key=lambda g:(len(snapshot[g]['jobs']),int(snapshot[g]['utilization.gpu']),
                                -int(snapshot[g]['memory.free']),int(g)))
        assert safe, 'No safely admitted device'
        lanes = defaultdict(list)
        slots = sorted(pending, key=lambda item:-item[1]['events'])
        for i, (name, _) in enumerate(slots):
            lanes[safe[i%len(safe)]].append(name)
        write(OUT/'admission.json', dict(snapshot=snapshot, lanes=lanes, plan=sha(plan), memory_fraction=.14))

        def lane(item):
            gpu, names = item
            for name in names:
                with (OUT/name/'worker.log').open('a') as f:
                    subprocess.run([sys.executable,'-u','-m','scripts.a800_face_kitti_reflection_gate','worker',name],
                                   stdout=f, stderr=subprocess.STDOUT, check=True,
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))

        with ThreadPoolExecutor(len(lanes)) as pool:
            list(pool.map(lane,lanes.items()))
    for n, j in tasks:
        seal = OUT/n/j['video']/'sealed.json'
        r = read(seal)
        assert not r['GT_open_attempts'] and r['plan']==j['plan_sha']
        assert sha(seal.with_name('scores.json')) == r['scores_sha']
        assert r['rows'] == j['events']
        pins[str(seal)] = sha(seal)
    assert not guard
    write(OUT/'before_GT.json', dict(pins=pins, plan=sha(plan), GT_open_attempts=0, wall=perf_counter()-now))
    print('SEALED 8 disjoint shards', flush=True)


def stream(rows):
    """Fuse archived answers in strict time order without target labels."""
    done = defaultdict(lambda: [0., 0])
    previous = None
    updates = defaultdict(list)
    for (t, q), (spec, values) in sorted(rows.items()):
        if previous is not None and t != previous:
            for tr, errors in updates.items():
                done[tr][0] += np.mean(errors)
                done[tr][1] += 1
            updates.clear()
        previous = t
        assert sorted(v['track_id'] for v in values) == sorted(spec['tracks'])
        values.sort(key=lambda x:x['track_id'])
        tracks = [x['track_id'] for x in values]
        numbers = {a: np.array([x['arms'][a]['prob'] for x in values]) for a in ASK}
        compatible = np.asarray([spec['compatible'][str(tr)] for tr in tracks])
        p,qf = numbers['ORIGINAL'], numbers['MIRROR']
        gains = np.array([historical_gain(done,tr) for tr in tracks], dtype=float)
        flags = gains >= .03
        probabilities = {**numbers,
                         'ORIGINAL_GEOM':p*compatible, 'MIRROR_GEOM':qf*compatible,
                         'PAIR_GEOM':.5*(p+qf)*compatible,
                         'PREQ_GEOM':np.where(flags, qf, p)*compatible,
                         'RESIDUAL_GEOM':numbers['RESIDUAL']*compatible}
        for i,tr in enumerate(tracks):
            if not compatible[i]:
                updates[tr].append(p[i]**2 - qf[i]**2)
        yield t, q, tracks, spec, probabilities, flags, gains


def report():
    from scripts.a800_face_proxy_risk import truth

    p = OUT/'before_GT.json'
    master = read(p)
    plan = read(OUT/'plan.json')
    assert not master['GT_open_attempts'] and master['plan']==sha(OUT/'plan.json')
    assert sha(Path(plan['prior'])) == plan['prior_sha']
    base,_ = sources()
    costs, sets = {}, defaultdict(dict)
    for file,pin in master['pins'].items():
        f = Path(file)
        assert sha(f)==pin
        v, shard = f.parent.name, f.parent.parent.name
        r = read(f)
        assert not r['GT_open_attempts'] and r['plan']==sha(f.parents[1]/'plan.json')
        assert r['scores_sha']==sha(f.with_name('scores.json'))
        teacher = r['teacher']
        costs[shard] = dict(card=r['physical_gpu'], arms=r['costs'], n=r['rows'], wall=r['wall_seconds'],
                            peak_allocated=teacher['peak_allocated_bytes'], cache_hits=teacher['cache_hits'],
                            frozen_sha=teacher['teacher_weight_sha256'])
        assert len({a['tokens'] for a in r['costs'].values()})==1
        specs = {(x['frame'],x['query']['query_id']):x for x in read(f.parents[1]/'plan.json')['cases'][v]['lists']}
        for a in read(f.with_name('scores.json')):
            assert max(a['causal_frames']) <= a['frame_id']
            assert a['arms']['MIRROR']['visual'] == a['arms']['FOIL']['visual']
            assert a['arms']['ORIGINAL']['visual'] == a['arms']['RESIDUAL']['visual']
            key = (a['frame_id'],a['query_id'])
            entry = sets[v].setdefault(key,(specs[key],[]))
            assert entry[0] is specs[key]
            entry[1].append(a)
    all_groups, steering = defaultdict(list), {}
    for v, rows in sets.items():
        md = gaze.subset_metadata('KITTI-V2',v)
        labels = truth(md,'KITTI-V2',v)
        loc = {tuple(a):i for i,a in enumerate(md['videos'][v]['observations'])}
        queries = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
        donors = {}
        for d in ('C2','C5'):
            file,pin = base[d,v]
            assert sha(Path(file)) == pin
            desc = read(Path(file))
            assert not desc['GT_open_attempts']
            unit = desc['unit']
            folder = Path(unit['task']['folder'])
            assert sha(folder/'predictions_seal.json') == unit['seal_sha256']
            donors[d] = gaze.mask_from_seal(folder,md)
        used = Counter(addresses=0, independent_history=0, mirror=0, changed=0)
        peak = None
        for t,q,tr,spec,a,flags,gains in stream(rows):
            cols = [loc[t,i] for i in tr]
            i = queries[q]
            g = dict(prob=a, track_ids=tr, truth=labels[i,cols], counts={d:int(x[i,cols].sum()) for d,x in donors.items()})
            for s in ('overall', v, str(spec['kind']), 'left' if spec['side']<0 else 'right'):
                all_groups[s].append(g)
            used['addresses'] += len(tr)
            observed = gains[np.isfinite(gains)]
            used['independent_history'] += len(observed)
            if len(observed):
                bound = float(max(observed))
                peak = bound if peak is None else max(peak, bound)
            used['mirror'] += int(flags.sum())
            used['changed'] += int(np.count_nonzero(a['ORIGINAL_GEOM'] != a['PREQ_GEOM']))
        steering[v] = dict(used, best_historical_gain=peak)
    measures = {k:probe.metrics(z,REPORT) for k,z in all_groups.items()}
    baseline, x = measures['overall'], measures['overall']['PREQ_GEOM']
    passed = all(x['Brier'] < baseline[a]['Brier'] and x['FP'] <= baseline[a]['FP'] and
                 all(x['matches'][d] > baseline[a]['matches'][d] for d in ('C2','C5'))
                 for a in ('ORIGINAL_GEOM','RESIDUAL_GEOM'))
    peak = max(a['peak_allocated'] for a in costs.values()) / 1024**3
    hour = sum(a['wall'] for a in costs.values()) / 3600
    report = dict(passed=passed, measures=measures, costs=costs, steering=steering, seal=sha(p), wall=master['wall'],
                  GPU_hours=hour, peak_allocated_GiB=peak, admission_sha=sha(OUT/'admission.json'),
                  GT_open_attempts=0, real_teacher_calls=4*sum(x['n'] for x in costs.values()))
    write(PUBLIC/(NAME+'.json'),report)
    rows = [[k,a,r['Brier'],r['macro_AUC'],r['TP'],r['FP'],r['FN'],r['matches']['C2'],r['matches']['C5']]
            for k, m in measures.items() for a, r in m.items()]
    notes = ['# KITTI 冻结教师的方位镜像核验',
             f"预登记的单读出门槛{'通过' if passed else '未通过'}。8 个互斥分片共进行 {report['real_teacher_calls']} 次冻结教师推理。"
             f"并行墙钟 {master['wall']:.2f} 秒，占用时长之和 {hour:.4f} GPU 小时，单卡峰值分配 {peak:.3f} GiB。"
             '镜像前后逐地址视觉 token 相同。各臂 GPU、时间和读取数量见机器表。',
             table(['切面','读出','Brier','同帧 AUROC','TP','FP','FN','原 C2 数量命中','原 C5 数量命中'], rows),
             table(['录像','探针地址','有足量独立历史','选择镜像','兼容概率改变','最大历史 Brier 改善'],
                   [[v,*a.values()] for v,a in steering.items()]),
             '在线读出只在已有证据来自其他物理轨迹、且严格早于当前帧时才选择镜像。历史探针对全部四臂都实际支付。'
             '生成 GT 打开为零，帧号和候选 ID 全部一致。此表为探针结果。'
             '固定数量命中只在本次采样的候选集合内按对应父方法数量计算。',
             '[登记规则](face_kitti_reflection_gate_20261203_PROTOCOL.md) · [机器结果](face_kitti_reflection_gate_20261203.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(notes)+'\n')
    print('RESULT', passed, measures['overall'], steering, flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('step', choices=('contract','plan','launch','worker','report'))
    p.add_argument('name', nargs='?')
    args = p.parse_args()
    if args.step == 'worker':
        worker(args.name)
    else:
        globals()[args.step]()
