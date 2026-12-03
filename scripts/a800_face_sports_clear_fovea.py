"""Test a causal clear-exposure fovea against current and nearest same-track crops."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np

from flex_uda.active.chromatic_evidence import observe
from flex_uda.active.query_entailment import describe
from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import (
    EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, _draw_foveal_crop, _draw_peripheral_frame,
)
from scripts import a800_face_sports_garment_graph as prior
from scripts.a800_face_causal_cold import admitted, snapshot
from scripts.a800_face_linked_fovea import ROOT, configure_worker, paths
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_paired_live import recording

NAME = 'face_sports_clear_fovea_20261203'
OUT = prior.OUT.with_name(NAME)
gaze, read, sha, write = prior.gaze, prior.read, prior.sha, prior.write
ARMS = ('CURRENT', 'NEAREST', 'CLEAR')
DIRECTIONS = prior.DIRECTIONS
LAGS = (2, 4, 8, 12, 16)
MAX_PER_DIRECTION = 48
PROMPT = ('Image 1 shows the current scene and the candidate in a red box. Use the scene and the trail, '
          'if present, for position and motion. Image 2 shows a close-up of the same person at or shortly '
          'before the current frame. Does the candidate match the description "{query}"? Answer Yes or No.')


def xyxy(box):
    x, y, w, h = box
    return float(x), float(y), float(x+w), float(y+h)


def quality(rgb, box, others):
    x, y, x2, y2 = xyxy(box)
    h, w = rgb.shape[:2]
    left, top, right, bottom = max(0, int(x)), max(0, int(y)), min(w, int(x2)), min(h, int(y2))
    if right-left < 6 or bottom-top < 12:
        return -1.
    pixels = rgb[top:bottom, left:right].mean(2)
    tight = pixels[int(.15*len(pixels)):int(.65*len(pixels)),
                   int(.20*pixels.shape[1]):int(.80*pixels.shape[1])]
    if min(tight.shape) < 3:
        return -1.
    detail = (np.mean(abs(np.diff(tight, axis=0))) + np.mean(abs(np.diff(tight, axis=1)))) / 255.
    area = (right-left)*(bottom-top)
    full = max(1., (x2-x)*(y2-y))
    if len(others):
        alternative = np.asarray([xyxy(b) for b in others])
        overlap = np.maximum(0, np.minimum([right, bottom], alternative[:, 2:]) -
                             np.maximum([left, top], alternative[:, :2])).prod(1).max()/area
    else:
        overlap = 0.
    return float(np.sqrt(area) * (area/full) * (1-overlap) * (.01 + detail))


def contracts():
    rgb = np.ones((60, 80, 3), dtype=np.uint8)
    textured = rgb.copy()
    textured[15:45, 10:35] = np.indices((30, 25)).sum(0)[..., None] % 2 * 255
    r = [5, 8, 34, 46]
    peer = [[17, 14, 35, 28]]
    assert 0 < quality(rgb, r, []) < quality(textured, r, [])
    assert quality(textured, r, peer) < quality(textured, r, [])
    assert quality(rgb, [78, 0, 10, 10], []) == -1
    assert LAGS == tuple(sorted(LAGS)) and min(LAGS) > 0
    print('PASS exposure detail, overlap penalty, visibility and strictly historical lags', flush=True)


def plan_unit(job):
    guard = gaze.generation_guard()
    c = job['case']
    d, v = c['pair'], c['evaluated_video']
    md = gaze.subset_metadata(prior.TARGET, v)
    video = md['videos'][v]
    obs = np.asarray(video['observations'])
    boxes = np.asarray([x.split(',')[2:6] for x in video['lines']], float)
    frame_index = gaze.by_frame(obs)
    refs = {(int(f), int(k)): j for j, (f, k) in enumerate(obs)}
    queries = md['episodes']
    lookup = {r['expression_id']: i for i, r in enumerate(queries)}
    tag = [describe(r['query_text']) or frozenset() for r in queries]
    eligible = set(prior.rules([r['query_text'] for r in queries]))
    eligible.update(i for i, x in enumerate(tag) if x & {'goalkeeper', 'libero'})
    book = Path(job['book'])
    parent = Path(job['formal']['folder'])
    assert sha(book) == job['inputs'][str(book)]
    assert sha(parent/'predictions_seal.json') == job['formal_sha']
    assert not read(parent/'predictions_seal.json')['GT_open_attempts']
    base = gaze.mask_from_seal(parent, md)
    full = gaze.metadata(prior.TARGET)['episodes']
    native = gaze.margin_bank(prior.TARGET, gaze.PAIRS[d][0])
    src = [q for q in full if q['video_id'] == v]
    assert [q['expression_id'] for q in src] == list(lookup)
    order = np.stack([native[q['start']:q['stop']] for q in src])
    by_frame_view = defaultdict(list)
    for r in read(book):
        assert max(r['causal_frames']) <= r['frame_id']
        by_frame_view[r['frame_id'], r['view']].append(r)
    get = paths(video['image_root'], prior.TARGET)
    proposals, elapsed = [], Counter()
    for (frame, view), rows in sorted(by_frame_view.items()):
        if len(rows) < 2:
            continue
        asked = {lookup[r['query_id']] for r in rows} & eligible
        if not asked:
            continue
        elapsed['paid_frames'] += 1
        old = frame_index.get(frame-1, [])
        if not len(old):
            continue
        ixs = frame_index[frame]
        history = {}
        for j in ixs:
            tr = int(obs[j, 1])
            times = []
            for f in range(frame-1, frame-max(LAGS)-1, -1):
                if (f, tr) not in refs:
                    break
                if frame-f in LAGS:
                    times.append(f)
            if len(times) >= 2:
                history[tr] = times
        indices = [j for j in ixs if int(obs[j, 1]) in history]
        if len(indices) < 2:
            continue
        rgb = np.array(get(frame))
        raw = observe(rgb, boxes[indices])
        keep = raw[:, 0, 10] >= 32
        hist = np.sqrt((raw[:, 0, :9]+.5)/(raw[:, 0, 10:11]+4.5))
        dist = ((hist[:, None]-hist[None])**2).sum(2)/2
        proposals_here = []
        for q in sorted(asked):
            for a in range(len(indices)):
                for b in range(a+1, len(indices)):
                    if not keep[a] or not keep[b] or dist[a, b] > .12:
                        continue
                    js = indices[a], indices[b]
                    ids = [int(obs[j, 1]) for j in js]
                    old_ix = [refs[frame-1, tr] for tr in ids]
                    contrast = bool(base[q, old_ix[0]] != base[q, old_ix[1]])
                    score_gap = abs(float(order[q, js[0]]-order[q, js[1]]))
                    proposals_here.append((not contrast, float(dist[a,b]), score_gap, q, ids, old_ix))
        if proposals_here:
            _, distance, gap, q, ids, old_ix = min(proposals_here)
            shots = {}
            for tr in ids:
                points = {}
                for past in history[tr]:
                    b = refs[past, tr]
                    neighbor = [c for c in frame_index[past] if c != b]
                    score = quality(np.asarray(get(past)), boxes[b], boxes[neighbor])
                    if score >= 0:
                        points[past] = score
                if len(points) >= 2:
                    shots[tr] = [max(points), max(points, key=lambda f: (points[f], f)), points]
            if len(shots) == 2:
                proposals.append(dict(frame=frame, view=view, old_pair=base[q,old_ix].tolist(), tracks=ids,
                                      query=queries[q]['expression_id'], text=queries[q]['query_text'],
                                      distance=distance, margin_gap=gap, shots=shots,
                                      box_indices=[refs[frame,tr] for tr in ids]))
    assert not guard
    return d,v,proposals,dict(book=str(book), book_sha=sha(book), parent_sha=job['formal_sha'], **elapsed)


def prepare():
    guard = gaze.generation_guard()
    contracts()
    manifest, jobs = prior.source()
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(plan_unit, jobs))
    available, used, manifest_units = defaultdict(dict), defaultdict(set), {}
    for d, v, rows, pins in results:
        available[d][v] = sorted(rows, key=lambda r: (sum(r['old_pair']) != 1,
                                all(x[0] == x[1] for x in r['shots'].values()), r['distance'], r['margin_gap'], r['frame']))
        manifest_units[f'{d}/{v}'] = dict(pins, proposals=len(rows))
    outputs = {}
    for d in DIRECTIONS:
        count = 0
        while count < MAX_PER_DIRECTION:
            old = count
            for raw in sorted({recording(v) for v in available[d]}):
                current = [(v, rows[0]) for v, rows in available[d].items() if recording(v) == raw and rows]
                if not current:
                    continue
                v, _ = min(current, key=lambda x: (sum(x[1]['old_pair']) != 1, x[1]['distance'], x[0]))
                rows = available[d][v]
                while rows and rows[0]['frame'] in used[d,v]:
                    rows.pop(0)
                if not rows:
                    continue
                row = rows.pop(0)
                assert row['frame'] not in used[d,v]
                used[d,v].add(row['frame'])
                outputs.setdefault(f'{d}/{v}', []).append(row)
                count += 1
                if count == MAX_PER_DIRECTION:
                    break
            if count == old:
                break
        assert count > 0
    assert not guard
    for k in outputs:
        outputs[k].sort(key=lambda x:x['frame'])
    write(OUT/'plan.json',dict(source=sha(manifest), inventory=manifest_units, units=outputs,GT_open_attempts=0))
    print({d:sum(len(v) for k,v in outputs.items() if k.startswith(d+'/')) for d in DIRECTIONS},
          'units',len(outputs),flush=True)


def evaluate_unit(key, requests, plan_hash, backend):
    guard = gaze.generation_guard()
    d, video = key.split('/')
    root = OUT/'answers'/d/video
    pin = root/'sealed.json'
    score_path = root/'scores.json'
    if pin.is_file():
        result = read(pin)
        assert result['plan'] == plan_hash and result['scores'] == sha(score_path)
        return str(pin), sha(pin)
    bank = gaze.subset_metadata(prior.TARGET, video)['videos'][video]
    obs = np.asarray(bank['observations'])
    boxes = [tuple(map(float, row.split(',')[2:6])) for row in bank['lines']]
    refs = {tuple(map(int, x)): i for i, x in enumerate(obs)}
    image = paths(bank['image_root'], prior.TARGET)
    outputs = []
    totals = {a: Counter() for a in ARMS}
    for k,q in enumerate(requests):
        t = q['frame']
        current = image(t)
        peripheral, peripheral_hash, focal = [], [], []
        times = {'CURRENT': [t,t], 'NEAREST': [], 'CLEAR': []}
        for index,tr in zip(q['box_indices'], q['tracks'], strict=True):
            assert index == refs[t,tr]
            history = []
            for f in range(t, max(-1,t-max(LAGS)-1), -2):
                if (f,tr) not in refs:
                    break
                history.append(SimpleNamespace(bbox_xyxy=xyxy(boxes[refs[f,tr]])))
            wide,_ = _draw_peripheral_frame(current, history[0], history_pts=history[::-1], draw_trail=True)
            peripheral.append(wide)
            peripheral_hash.append(images_sha([wide]))
            nearest, best, values = q['shots'][str(tr)]
            assert nearest == max(map(int,values)) < t and best < t
            assert t-nearest in LAGS and t-best in LAGS
            assert all((f,tr) in refs for f in range(min(nearest,best),t+1))
            times['NEAREST'].append(nearest)
            times['CLEAR'].append(best)
        results, reference_tokens = {}, None
        for arm in (*ARMS[k%3:], *ARMS[:k%3]):
            start = perf_counter()
            images = []
            for j,(tr,f) in enumerate(zip(q['tracks'], times[arm], strict=True)):
                candidate = SimpleNamespace(bbox_xyxy=xyxy(boxes[refs[f,tr]]))
                close = _draw_foveal_crop(image(f),candidate,backend.upstream)
                images.append([peripheral[j],close])
            prompts = [PROMPT.format(query=q['text'])]*2
            answers = backend.forward(images,prompts)
            assert len(answers) == 2 and all(x['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA for x in answers)
            assert all(x['batch_size'] == 2 and x['images'] == 2 for x in answers)
            tokens = [r['visual_tokens'] for r in answers]
            assert reference_tokens is None or tokens == reference_tokens
            reference_tokens = tokens
            accum = totals[arm]
            accum.update(samples=2, tokens=sum(tokens), forward=answers[0]['batch_forward_seconds'],
                         wall=perf_counter()-start)
            accum['peak'] = max(accum['peak'], int(answers[0]['allocated_peak_bytes']))
            results[arm] = [dict(answer, visual_sha=images_sha(pictures), close_frame=f)
                            for answer,pictures,f in zip(answers,images,times[arm],strict=True)]
        assert not guard
        outputs.append(dict(q, arms=results, peripheral_sha=peripheral_hash, times=times))
    write(score_path,outputs)
    write(pin,dict(plan=plan_hash,scores=sha(score_path),records=len(outputs),costs=totals,GT_open_attempts=0,
                   cache_hits=0,device=os.environ['CUDA_VISIBLE_DEVICES']))
    print(key,len(outputs),flush=True)
    return str(pin),sha(pin)


def worker(index):
    guard = gaze.generation_guard()
    configure_worker()
    master = OUT/'plan.json'
    plan = read(master)
    admission = read(OUT/'admission.json')
    assert admission['plan'] == sha(master) and not plan['GT_open_attempts']
    keys = admission['groups'][index]
    home = OUT/f'worker_{index}'
    home.mkdir(parents=True,exist_ok=True)
    runner = PeripheralFovealTeacher(ROOT, [], home/'unused.sqlite', pf_mode='FACE_V6')
    checks = dict(evaluate_unit(key,plan['units'][key],sha(master),runner.backend) for key in keys)
    unchanged = runner.backend.seal_frozen()
    assert unchanged['frozen_parameters_unchanged'] and unchanged['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA
    runner.close()
    assert not guard
    write(home/'receipt.json',dict(units=checks,weights=unchanged,GT_open_attempts=0))


def launch(output=OUT,module='scripts.a800_face_sports_clear_fovea',admission_test=None):
    guard = gaze.generation_guard()
    master = output/'plan.json'
    plan = read(master)
    assert not plan['GT_open_attempts']
    admission = output/'admission.json'
    actual = snapshot()
    if admission_test is None:
        devices = [g for g,s in actual.items() if not s['jobs'] and admitted(s)]
    else:
        devices = [g for g,s in sorted(actual.items(), key=lambda x: (
            len(x[1]['jobs']), int(x[1]['utilization.gpu']), -int(x[1]['memory.free']), int(x[0]),
        )) if admission_test(s)]
    if not admission.is_file():
        n = min(len(plan['units']),len(devices))
        assert n
        groups = [[] for _ in range(n)]
        loads = [0]*n
        for key, rows in sorted(plan['units'].items(), key=lambda r: (-len(r[1]),r[0])):
            j = loads.index(min(loads))
            groups[j].append(key)
            loads[j] += len(rows)
        write(admission, dict(devices=devices[:n],groups=groups,plan=sha(master),snapshot=actual))
    a = read(admission)
    assert a['plan'] == sha(master)
    pending = [(i,g) for i,g in enumerate(a['devices']) if not (output/f'worker_{i}'/'receipt.json').is_file()]
    assert all(g in devices for _,g in pending)

    def run(task):
        i,gpu = task
        with (output/f'worker_{i}.log').open('a') as handle:
            subprocess.run([sys.executable,'-u','-m',module,'worker','--index',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu), stdout=handle,stderr=subprocess.STDOUT,check=True)

    beginning = perf_counter()
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,pending))
    units, workers = {}, {}
    for i in range(len(a['devices'])):
        f = output/f'worker_{i}'/'receipt.json'
        r = read(f)
        assert not r['GT_open_attempts'] and r['weights']['frozen_parameters_unchanged']
        units.update(r['units'])
        workers[str(f)] = sha(f)
    assert len(units) == len(plan['units']) and not guard
    for path, fingerprint in units.items():
        assert sha(Path(path)) == fingerprint
    write(output/'before_GT.json',dict(plan=sha(master),admission=sha(admission),units=units,workers=workers,
                                   GT_open_attempts=0,wall=perf_counter()-beginning))
    print('SEALED',len(units),'units',flush=True)


def paired_ci(entries, mode):
    mixed = [r for r in entries if r['mixed']]
    if not mixed:
        return dict(estimated_delta=None, bounds=None, videos=0)
    grouped = defaultdict(list)
    for r in mixed:
        grouped[recording(r['video'])].append(r['rank'][mode] - r['rank']['CURRENT'])
    groups = np.array([[sum(y), len(y)] for _, y in sorted(grouped.items())])
    drawn = np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
    z = groups[drawn].sum(1)
    return dict(estimated_delta=float(groups[:,0].sum()/groups[:,1].sum()),
                bounds=np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist(),videos=len(groups))


def report_unit(item):
    from scripts.a800_face_proxy_risk import truth

    p,h,plan_hash,*override = item
    arms = override[0] if override else ARMS
    path = Path(p)
    assert sha(path) == h
    s = read(path)
    d,v = path.parts[-3:-1]
    assert not s['GT_open_attempts'] and not s['cache_hits'] and s['plan'] == plan_hash
    scores = path.with_name('scores.json')
    assert sha(scores) == s['scores']
    md = gaze.subset_metadata(prior.TARGET,v)
    y = truth(md,prior.TARGET,v)
    ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    obs = np.asarray(md['videos'][v]['observations'])
    out = []
    for line in read(scores):
        q = ids[line['query']]
        ix = line['box_indices']
        np.testing.assert_array_equal(obs[ix,1],line['tracks'])
        assert np.all(obs[ix,0]==line['frame'])
        supported = y[q,ix].tolist()
        prob = {m:[x['yes_probability'] for x in line['arms'][m]] for m in arms}
        mixed = sum(supported) == 1
        rank = {}
        one = {}
        for m,z in prob.items():
            first = min(range(2),key=lambda j:(-z[j],line['tracks'][j]))
            one[m] = int(supported[first])
            if mixed:
                pos = supported.index(True)
                other = z[1-pos]
                rank[m] = .5 if z[pos] == other else float(z[pos] > other)
        out.append(dict(video=v,query=line['query'],frame=line['frame'],truth=supported,mixed=mixed,
                        rank=rank,one=one,old_pair=line['old_pair'],prob=prob,times=line['times'],
                        shots=line['shots'],distance=line['distance'],tracks=line['tracks']))
    return d,v,out,s['costs']


def report():
    pin = OUT/'before_GT.json'
    master = read(pin)
    plan = OUT/'plan.json'
    admission = OUT/'admission.json'
    assert not master['GT_open_attempts'] and master['plan'] == sha(plan) and master['admission'] == sha(admission)
    assert all(sha(Path(f))==h for f,h in master['workers'].items())
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(report_unit, [(a,b,sha(plan)) for a,b in master['units'].items()]))
    report, display, wall = {}, [], []
    for d in DIRECTIONS:
        entries = [x for pair,_,batch,_ in parts if pair==d for x in batch]
        y = np.asarray([r['truth'] for r in entries],bool)
        mixed = [r for r in entries if r['mixed']]
        contest = [r for r in entries if sum(r['old_pair'])==1]
        exposures = sum(t!=z for r in entries for t,z in zip(r['times']['CLEAR'],r['times']['NEAREST'],strict=True))
        record = dict(entries=entries,count=len(entries),mixed=len(mixed),opposed=len(contest),changed_exposures=exposures,
                      metrics={},intervals={},cost={})
        for arm in ARMS:
            p = np.asarray([r['prob'][arm] for r in entries])
            choose = p>.5
            tp,fp = int((y&choose).sum()),int((~y&choose).sum())
            precision = tp/max(tp+fp,1)
            recall = tp/max(1,y.sum())
            fp_rate = fp/max(1,(~y).sum())
            brier = float(np.square(p-y).mean())
            correct = sum(r['rank'][arm] for r in mixed)
            count = sum(r['one'][arm] for r in contest)
            compare = paired_ci(entries,arm)
            metrics = dict(tp=tp,fp=fp,precision=float(precision),recall=float(recall),
                           false_positive_rate=float(fp_rate),brier=brier,correct=correct,one=count)
            record['metrics'][arm] = metrics
            record['intervals'][arm] = compare
            costs = Counter()
            peak = 0
            for pair,_,_,c in parts:
                if pair==d:
                    peak=max(peak,c[arm]['peak'])
                    costs.update({k:c[arm][k] for k in ('samples','tokens','forward','wall')})
            assert costs['samples'] == 2 * len(entries)
            record['cost'][arm] = dict(costs,peak=peak)
            display.append([d,arm,len(entries),len(mixed),correct,len(contest),count,tp,fp,100*recall,
                            100*fp_rate,brier,str(compare['bounds'])])
            lags = [r['frame']-t for r in entries for t in r['times'][arm]]
            wall.append([d,arm,costs['samples'],costs['tokens'],costs['forward'],costs['wall'],
                         peak/2**30,float(np.median(lags)),exposures])
        clear, base, near = (record['metrics'][arm] for arm in ('CLEAR','CURRENT','NEAREST'))
        lower = record['intervals']['CLEAR']['bounds']
        record['promotion'] = bool(clear['correct'] - base['correct'] >= 3 and lower and lower[0] > 0
                                   and clear['correct'] > near['correct'] and clear['recall'] >= base['recall'] - .02)
        record['previous_hits'] = int(sum(bool(r['truth'][r['old_pair'].index(True)]) for r in contest))
        report[d] = record

    name = PUBLIC/NAME
    write(name.with_suffix('.json'),dict(results=report,plan=sha(plan),seal=sha(pin),
          promotion=all(r['promotion'] for r in report.values()),elapsed=master['wall'],GT_open_attempts=0))
    table1=['方向','视野','候选对','一真一假','排序正确','一入一出','固定一人命中','TP','FP','召回%','误肯定%',
            'Brier','排序差区间']
    table2=['方向','视野','视觉编码数','视觉 token','冻结前向秒','渲染加前向秒','峰显存 GiB','中位回看帧数',
            '清晰与最近不同的曝光数']
    name.with_suffix('.md').write_text('\n\n'.join((
        '# SportsMOT 同色候选的清晰中央凹回看',
        '原 F25 已付费时钟里满足条件的两向地址各 31 对。三个视野共享当前周边上下文和因果尾迹。'
        '逐候选实际视觉 token 相等，所有权重冻结，缓存命中和生成 GT 打开均为 0。'
        '各臂固定一人的比较只计上一帧一入一出的地址。这是以开发数据为对象的单问观测实验。',
        table(table1,display),
        table(table2,wall),
        f'{len(read(admission)["devices"])} 张 A800 并行墙钟 {master["wall"]:.3f} 秒，含模型载入。'
        '这是观察组件计时。没有更改完整跟踪预测。'
        f'两向晋级通过为 {all(r["promotion"] for r in report.values())}。'
        '排序差相对 CURRENT，原录像聚类 bootstrap 2,000 次，种子 0。'
        '原名单一人命中分别为 '+ '／'.join(str(report[d]['previous_hits']) for d in DIRECTIONS)+'。',
        '[预登记](face_sports_clear_fovea_20261203_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print({d:{a: row['metrics'][a]['correct'] for a in ARMS} for d,row in report.items()},flush=True)


if __name__ == '__main__':
    argp = ArgumentParser(description=__doc__)
    argp.add_argument('phase',choices=('contracts','prepare','launch','worker','report'))
    argp.add_argument('--index',type=int)
    a = argp.parse_args()
    worker(a.index) if a.phase == 'worker' else globals()[a.phase]()
