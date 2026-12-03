"""Probe frozen motion perception with a compensated stationary ground mark."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from flex_uda.teacher.peripheral_foveal_views import _draw_peripheral_frame, classify_semantic_cortical_route
from scripts import a800_face_kitti_reference_line as probe
from scripts import a800_face_road_motion as road
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_latest_count_identity import archive
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_kitti_stationary_foot_20261203'
MODULE = 'scripts.a800_face_kitti_stationary_foot'
OUT = probe.OUT.with_name(NAME)
BASE_OUT = OUT
ADDITIVE = False
TARGET = 'KITTI-V2'
ARMS = ('ORIGINAL', 'RAW', 'ROAD', 'SHAM')
DIRECTIONS = ('C2', 'C5')
MARK_PROMPT = ('Yellow shows the current ground contact point. Cyan shows where that point would be now '
               'if the target had stayed in the same place on the road. Consider the separation and the '
               'visual context when judging motion. ')
gaze, read, write, sha = probe.gaze, probe.read, probe.write, probe.sha


def points(old_a, old_b, current, transform_a, transform_b):
    a = road.project(old_a, transform_a)
    b = road.project(old_b, transform_b)
    return np.array([current, old_b, (a + b) / 2.])


def controls(marks, scales):
    """Transport another object's residual to the current candidate's scale."""
    current = marks[:, 0]
    residual = (marks[:, 2] - current) / scales[:, None]
    sham = current + np.roll(residual, 1, axis=0) * scales[:, None]
    return np.concatenate((marks, sham[:, None]), axis=1)


def paint(image, current, projected):
    result = image.copy()
    w, h = image.size
    draw = ImageDraw.Draw(result)
    for mark, color in ((projected, (50, 225, 255)), (current, (255, 205, 40))):
        x, y = np.rint(np.asarray(mark) * [w, h]).astype(int)
        draw.line((x-5, y, x+5, y), fill=color, width=2)
        draw.line((x, y-5, x, y+5), fill=color, width=2)
    return result


def contract():
    h = np.array([[1.,0.,4.],[0.,1.,2.],[0.,0.,1.]])
    np.testing.assert_allclose(points([2.,3.], [4.,5.], [8.,9.], h, h),
                               [[8,9], [4,5], [7,6]])
    marks = np.array([[[10.,10.], [9.,6.], [12.,14.]], [[20.,20.], [19.,18.], [28.,20.]]])
    out = controls(marks, np.array([2.,4.]))
    np.testing.assert_allclose(out[:,3], [[14,10],[24,28]])
    image = Image.new('RGB', (128,64))
    drawn = paint(image, [.5,.5], [.3,.5])
    assert drawn.size == image.size and np.asarray(drawn).sum() > 0 and not np.asarray(image).any()
    print('PASS current-coordinate stationary projection, same-type normalized sham and immutable pixel inputs', flush=True)


def queries_by_motion(queries):
    out = defaultdict(list)
    for i, q in enumerate(queries):
        family = classify_semantic_cortical_route(q['query_text'], q['view'])[0]
        label, kind = road.query_group(q['query_text'])
        if label in ('moving', 'still') and family == 'DORSAL_EGO_KINEMATIC':
            out[label, kind].append((i, q))
    return out


def select(metadata, queries, paid, v):
    cv2.setNumThreads(1)
    kind, _ = typed_candidates(metadata)
    obs = np.asarray(metadata['observations'])
    boxes = np.asarray([line.split(',')[2:6] for line in metadata['lines']], float)
    boxes[:, 2:] += boxes[:, :2]
    foot = np.column_stack(((boxes[:, 0]+boxes[:, 2])/2, boxes[:, 3]))
    frames = {f: {int(obs[i,1]):i for i in ix} for f, ix in gaze.by_frame(obs).items()}
    bins = queries_by_motion(queries)
    stats = Counter()
    clock = sorted({row[0] for row in paid[0]})
    earliest_paid = {}
    for book in paid:
        for f, q, track, *_ in book:
            address = (q, track)
            earliest_paid[address] = min(f, earliest_paid.get(address, f))

    @lru_cache(maxsize=12)
    def image(f):
        with Image.open(Path(metadata['image_root']) / f'{f:06d}.png') as picture:
            im = np.asarray(picture.convert('L'))
        return cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), np.array(im.shape[::-1])

    eligible = defaultdict(list)
    for f in clock:
        current = frames[f]
        if f - 3 not in frames or f - 7 not in frames:
            continue
        prev = [frames[f-lag] for lag in (3,7)]
        common = sorted(current.keys() & prev[0].keys() & prev[1].keys())
        if len(common) < 2:
            continue
        stats['times_with_history'] += 1
        bg_current, size = image(f)
        camera = [road.reference(image(f-lag)[0], bg_current, boxes[list(old.values())]/2,
                                 boxes[list(current.values())]/2, True)
                  for lag, old in zip((3,7), prev, strict=True)]
        if any(h is None for h, _ in camera):
            continue
        stats['times_with_road_fit'] += 1
        vectors = np.array([points(foot[prev[0][tr]]/2, foot[prev[1][tr]]/2, foot[current[tr]]/2,
                                   camera[0][0], camera[1][0])*2 for tr in common])
        common = np.array(common)
        for (label, category), objects in bins.items():
            candidate = np.array([kind[current[t]] == category for t in common])
            candidate &= np.isfinite(vectors).all(axis=(1,2)) & ((vectors>5)&(vectors<size-5)).all(axis=(1,2))
            if candidate.sum() < 2:
                continue
            # Hash ordering is independent of past teacher probabilities, scores and GT.
            for qid, q in sorted(objects, key=lambda p:probe.digest(v,f,label,category,p[1]['query_id'])):
                valid = candidate & np.array([earliest_paid.get((qid,tr), np.inf)>f for tr in common])
                if valid.sum() < 2:
                    continue
                tracks = common[valid]
                heights = np.array([boxes[current[t],3]-boxes[current[t],1] for t in tracks])
                pixel = controls(vectors[valid], heights.clip(1.))
                normalized = pixel / size
                if not ((normalized>0)&(normalized<1)).all():
                    continue
                eligible[label,category].append(dict(frame=int(f), tracks=tracks.tolist(), query=q,
                    side=label, category=category, marks={str(t):z.tolist() for t,z in zip(tracks,normalized,strict=True)},
                    numeric={str(t):float(np.linalg.norm(z[2]-z[0])/h) for t,z,h in zip(tracks,pixel,heights.clip(1.),strict=True)},
                    geometry_frames=[int(f-7),int(f-3),int(f)], heldout_error=[err for _,err in camera]))
                break
    rows = []
    for (label, category), group in sorted(eligible.items()):
        stats[f'eligible_{label}_{category}'] = len(group)
        ids = np.rint(np.linspace(0,len(group)-1,min(8,len(group)))).astype(int)
        rows.extend(group[i] for i in ids)
    return sorted(rows,key=lambda x:(x['frame'],x['query']['query_id'])), dict(stats, clock=len(clock))


def plan_one(item):
    v, paths, case = item
    guard = gaze.generation_guard()
    query_path = Path(case['temporal_queries'])
    assert sha(query_path)==case['temporal_queries_sha256']
    md = gaze.subset_metadata(TARGET, v)
    queries = read(query_path)['queries']
    assert [q['query_id'] for q in queries]==[e['expression_id'] for e in md['episodes']]
    books = []
    for src, pin in paths:
        assert sha(Path(src)) == pin
        z = read(Path(src))
        assert not z['GT_open_attempts']
        books.append(z['paid'])
    rows, stats = select(md['videos'][v], queries, books, v)
    assert not guard
    return v, dict(lists=rows, stats=stats, reference=paths, query_sha=sha(query_path), GT_open_attempts=0)


def plan():
    guard = gaze.generation_guard()
    p = archive.OUT/'before_GT.json'
    base = read(p)
    assert not base['GT_open_attempts']
    paths = {}
    for f,pin in base['plans'].items():
        d,v = Path(f).parent.name, Path(f).stem
        if d in DIRECTIONS:
            paths[d,v]=(f,pin)
    jobs = {c['case']['evaluated_video']: c['case'] for c in read(probe.full.OUT/'plan.json')['cases']
            if c['case']['pair']=='C2'}
    assert len(jobs)==4
    with ProcessPoolExecutor(4) as pool:
        cases = dict(pool.map(plan_one, [(v,[paths[d,v] for d in DIRECTIONS],spec) for v,spec in jobs.items()]))
    assert not guard
    write(OUT/'plan.json',dict(cases=cases, source=str(p), source_sha=sha(p), GT_open_attempts=0))
    print('SEALED PLAN', {v:(len(a['lists']),sum(len(x['tracks']) for x in a['lists']),a['stats'])
                          for v,a in cases.items()}, flush=True)


def render(arm, row, images, prompt, info, teacher):
    assert max(row['geometry_frames']) <= row['frame']
    if arm == 'ORIGINAL':
        return images, prompt
    scene = images[0]
    if not ADDITIVE:
        key = (info['target'], info['video_id'])
        frame = teacher.views.frame(key, info['frame_id'])[0]
        obs = teacher.views.observations[key, info['frame_id'], info['track_id']]
        scene, _ = _draw_peripheral_frame(frame, obs, max_side=teacher.views.periph_max_side)
        assert scene.size == images[0].size
    marks = row['marks'][str(info['track_id'])]
    shown = paint(scene, marks[0], marks[ARMS.index(arm)])
    message = ('Image 1 shows the full scene with the target in the red box. Image 2 is a close-up. '
               + MARK_PROMPT + f'Does the target match the description: "{info["query_text"]}"? Answer Yes or No.')
    if ADDITIVE:
        question = 'Does this target match the description:'
        assert prompt.count(question)==1
        message = prompt.replace(question, MARK_PROMPT + question)
    return [shown, images[1]], message


def launch():
    guard = gaze.generation_guard()
    master = OUT / 'plan.json'
    if ADDITIVE:
        source = BASE_OUT / 'plan.json'
        before = read(BASE_OUT / 'before_GT.json')
        assert not before['GT_open_attempts'] and before['plan']==sha(source)
        if not master.exists():
            master.parent.mkdir(parents=True,exist_ok=True)
            copyfile(source, master)
        assert sha(source)==sha(master)
    cases = read(master)['cases']
    assert any(c['lists'] for c in cases.values())
    for video, case in cases.items():
        if case['lists']:
            continue
        scores = OUT / video / 'scores.json'
        pin = scores.with_name('sealed.json')
        if not pin.exists():
            write(scores, [])
            empty = {a: dict(samples=0, tokens=0, forward=0., wall=0.) for a in (ARMS[1:] if ADDITIVE else ARMS)}
            write(pin, dict(plan=sha(master), scores_sha=sha(scores), rows=0, status='NO_SUPPORTED_LISTS',
                            wall_seconds=0., costs=empty, teacher=None, physical_gpu=None,
                            GT_open_attempts=0))
    assert not guard
    probe.launch(output=OUT, module=MODULE, worker_flags=('--additive',) if ADDITIVE else ())


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    before = OUT/'before_GT.json'
    pins = read(before)
    plan_path = OUT/'plan.json'
    assert not pins['GT_open_attempts'] and pins['plan']==sha(plan_path)
    plan_data = read(plan_path)
    assert sha(Path(plan_data['source']))==plan_data['source_sha']
    panels = defaultdict(list)
    costs = {}
    old = read(BASE_OUT/'before_GT.json') if ADDITIVE else pins
    assert old['plan']==pins['plan'] and not old['GT_open_attempts']
    for v,pin in pins['pins'].items():
        child = OUT/v/'sealed.json'
        scores = child.with_name('scores.json')
        receipt = read(child)
        assert sha(child)==pin and sha(scores)==receipt['scores_sha'] and not receipt['GT_open_attempts']
        costs[v] = dict(costs=receipt['costs'], gpu=receipt['physical_gpu'], wall=receipt['wall_seconds'])
        data = plan_data['cases'][v]
        if not data['lists']:
            assert not receipt['rows'] and not read(scores)
            continue
        assert receipt['teacher']['backend_unmodified'] and not receipt['teacher']['cache_hits']
        banks = {}
        labels = None
        for d,(path, digest) in zip(DIRECTIONS,data['reference'],strict=True):
            assert sha(Path(path))==digest
            _,_,_,_,md,obs,base,_ = archive.bank(read(Path(path))['unit'])
            if labels is None:
                labels = truth(md,TARGET,v)
            banks[d]=base
        qids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
        index = {tuple(row):j for j,row in enumerate(obs)}
        grouped = defaultdict(dict)
        for row in read(scores):
            grouped[row['frame_id'],row['query_id']][row['track_id']]=row
        if ADDITIVE:
            original_pin = BASE_OUT/v/'sealed.json'
            original = original_pin.with_name('scores.json')
            assert old['pins'][v]==sha(original_pin) and read(original_pin)['scores_sha']==sha(original)
            for row in read(original):
                current = grouped[row['frame_id'],row['query_id']][row['track_id']]
                baseline = row['arms']['ORIGINAL']
                assert all(a['tokens']==baseline['tokens'] for a in current['arms'].values())
                current['arms']['ORIGINAL'] = baseline
        for row in data['lists']:
            frame,q = row['frame'],row['query']['query_id']
            tracks = row['tracks']
            ix = [index[frame,t] for t in tracks]
            positive = labels[qids[q],ix]
            bits = {d: banks[d][qids[q],ix] for d in DIRECTIONS}
            numeric = np.array([row['numeric'][str(t)] for t in tracks])
            p = {arm:np.array([grouped[frame,q][t]['arms'][arm]['prob'] for t in tracks]) for arm in ARMS}
            geom = -numeric if row['side']=='still' else numeric
            panels[v].append(dict(frame=frame,query=q,mode=row['side'],category=row['category'],truth=positive,
                                  counts={d:int(x.sum()) for d,x in bits.items()},track_ids=tracks,prob=p,
                                  geom=geom,base_hits={d:int((x&positive).sum()) for d,x in bits.items()}))
    total = [x for rows in panels.values() for x in rows]
    groups = {'全部':total, **panels}
    groups.update({label:[p for p in total if p['mode']==label] for label in ('moving','still')})
    results = {}
    for scope, rows in groups.items():
        if not rows:
            continue
        z = probe.metrics(rows, ARMS)
        mixed = [probe.auc(a['truth'],a['geom']) for a in rows if 0<a['truth'].sum()<len(a['truth'])]
        z['GEOMETRY'] = dict(macro_AUC=float(np.mean(mixed)) if mixed else None,
             matches={d:sum(int(a['truth'][np.lexsort((a['track_ids'],-a['geom']))[:a['counts'][d]]].sum())
                             for a in rows) for d in DIRECTIONS})
        results[scope] = dict(metrics=z, lists=len(rows), mixed=len(mixed),
                  positions=sum(len(r['truth']) for r in rows),
                  base_hits={d:sum(r['base_hits'][d] for r in rows) for d in DIRECTIONS})
    overall = results['全部']['metrics']
    effects = {a:dict(brier=overall[a]['Brier']-overall['ROAD']['Brier'],
                      fixed={d:overall['ROAD']['matches'][d]-overall[a]['matches'][d] for d in DIRECTIONS})
               for a in ('ORIGINAL','RAW','SHAM')}
    gate = all(a['brier']>0 and min(a['fixed'].values())>0 for a in effects.values())
    row_labels = [[k,a,z['lists'],z['mixed'],r.get('Brier','—'),r['macro_AUC'],
                   r.get('TP','—'),r.get('FP','—'),*[r['matches'][d] for d in DIRECTIONS]]
                  for k,z in results.items() for a,r in z['metrics'].items()]
    price = [[v,c['gpu'],a,t['samples'],t['tokens'],t['forward'],c['wall']]
             for v,c in costs.items() for a,t in c['costs'].items()]
    coverage = [[v,len(c['lists']),*[(c['stats'].get(k,0)) for k in
                    ('clock','times_with_history','times_with_road_fit')]]
                for v,c in plan_data['cases'].items()]
    text = ['# 静止落点提示的 KITTI 固定人数探针',
            f"道路投影晋级结果 {gate}。{len(total)} 个名单，GT 打开 0 次的输入生成和教师阶段均先封存。",
            table(['视频','名单','父时钟帧','有共同过去观测','3/7 帧道路拟合均通过'],coverage),
            table(['范围','读出','名单','可区分名单','Brier','AUROC','TP','FP','固定 C2 命中','固定 C5 命中'],row_labels),
            table(['录像','物理 GPU','臂','调用','视觉 token','批前向秒','录像合计墙钟'],price),
            '三种标记臂共用提示和像素大小，同对照逐候选视觉 token 一致。结果限于当前计划的候选子集。固定人数使用封存正式名单在该子集上的人数，其它候选保留。',
            f'[规程]({NAME}_PROTOCOL.md) · [封存和精确值]({NAME}.json)']
    before_sha=sha(before)
    write(PUBLIC / (NAME+'.json'),dict(official_filtered_matching=True,results=results,gates=effects,pass_gate=gate,
                                  costs=costs,coverage=coverage,source=before_sha,GT_open_attempts=0,
                                  reused_original=sha(BASE_OUT/'before_GT.json') if ADDITIVE else None))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    print('RESULT',gate,overall, effects, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract','plan','launch','worker','evaluate'))
    parser.add_argument('video', nargs='?')
    parser.add_argument('--additive', action='store_true')
    args = parser.parse_args()
    ADDITIVE = args.additive
    if ADDITIVE:
        NAME = NAME.replace('_2026','_additive_2026')
        OUT = OUT.with_name(NAME)
    if args.phase=='worker':
        probe.worker(args.video,output=OUT,arms=ARMS[1:] if ADDITIVE else ARMS,render=render)
    else:
        globals()[args.phase]()
