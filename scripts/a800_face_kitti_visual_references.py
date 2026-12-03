"""Test earlier same-query visual references at the original paid addresses."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts import a800_face_kitti_paid_heading_rank as paid
from scripts import a800_face_kitti_reference_line as probe
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.diag_pf_query_information import average_precision

NAME = 'face_kitti_visual_references_20261204'
MODULE = 'scripts.a800_face_kitti_visual_references'
OUT = Path('/dev/shm') / NAME
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
ARMS = ('ORIGINAL', 'REFERENCE', 'SHAM')
DIRECTIONS = ('C2', 'C5')
CAP = 128
gaze, read, sha, write = probe.gaze, probe.read, probe.sha, probe.write


def sample(book, limit=CAP):
    history = defaultdict(list)
    result = []
    clock = lambda row: row['frame_id']
    assert [clock(r) for r in book] == sorted(clock(r) for r in book)
    for frame, rows in groupby(book, key=clock):
        batch = sorted(rows, key=lambda x: probe.digest(x['query_id'], frame, x['track_id'], x['view']))
        for row in batch:
            q, track = row['query_id'], row['track_id']
            hits = [r for r in reversed(history[q]) if frame - clock(r) <= 100 and r['track_id'] != track]
            pos = next((a for a in hits if a['probability'] >= .85), None)
            neg = next((a for a in hits if a['probability'] <= .15 and pos is not None
                        and a['track_id'] != pos['track_id']), None)
            if pos is not None and neg is not None:
                result.append((row, pos, neg))
                if len(result) == limit:
                    return result
        for row in batch:
            history[row['query_id']].append(row)
    return result


def canvas(original, left=None, right=None):
    width, height = original.size
    split = round(.70 * height)
    surface = Image.new('RGB', original.size, (20, 20, 20))
    panels = ((original, 0, 0, width, split),
              (left, 0, split + 1, width // 2, height - split - 1),
              (right, width // 2, split + 1, width - width // 2, height - split - 1))
    for image, x, y, w, h in panels:
        if image is None:
            continue
        resized = ImageOps.contain(image, (w - 4, h - 4), Image.Resampling.LANCZOS)
        surface.paste(resized, (x + (w - resized.width) // 2, y + (h - resized.height) // 2))
    marks = ImageDraw.Draw(surface)
    marks.line((0, split, width - 1, split), fill=(215, 215, 215), width=1)
    marks.line((width // 2, split, width // 2, height - 1), fill=(215, 215, 215), width=1)
    return surface


def render(arm, row, images, original, info, teacher):
    if arm == 'ORIGINAL':
        return images, original
    if arm == 'LAYOUT_ONLY':
        return [canvas(images[0]), *images[1:]], ('The current view is the top area of Image 1 and any separate image. '
                                                'The boxes at the bottom are empty. ' + original)
    now, track = row['frame'], info['track_id']
    key = (probe.TARGET, info['video_id'])
    support = row['support'][str(track)]['references']
    assert all(a['frame_id'] < now and a['track_id'] != track for a in support)
    crops = [teacher.views.patch(key, teacher.views.observations[key, ref['frame_id'], ref['track_id']])
             for ref in support]
    positive_left = int(probe.digest(key[1], now, track, info['query_id']), 16) % 2 == 0
    pixels = canvas(images[0], *crops[::1 if positive_left else -1])
    pos = 'left' if positive_left == (arm == 'REFERENCE') else 'right'
    neg = 'right' if pos == 'left' else 'left'
    prefix = ('The top area of Image 1 and any separate image show the current candidate. '
              f'The bottom {pos} crop is an earlier example that matched the phrase. '
              f'The bottom {neg} crop did not match. Use these earlier panels for appearance and object comparison only. '
              'Judge position and motion from the current views only. ')
    return [pixels, *images[1:]], prefix + original


def contract():
    def row(f, k, p, q='query'):
        return dict(frame_id=f, track_id=k, query_id=q, view='CROP', probability=p)

    book = [row(0, 1, .9), row(0, 2, .1), row(1, 1, .8), row(1, 3, .5),
            row(1, 4, .95, 'other'), row(2, 3, .5), row(102, 3, .5)]
    picked = sample(book)
    assert [(x[0]['frame_id'], x[0]['track_id']) for x in picked] == [(1, 3), (2, 3)]
    assert picked[0][1:] == (book[0], book[1])
    assert picked[:1] == sample(book[:5]) == sample(book, limit=1)
    panel = canvas(Image.new('RGB', (300, 104), 'white'), Image.new('RGB', (50, 50), 'red'),
                   Image.new('RGB', (50, 50), 'blue'))
    assert panel.size == (300, 104) and panel.getpixel((75, 88)) == (255, 0, 0)
    empty = canvas(Image.new('RGB', (300, 104), 'white'))
    np.testing.assert_array_equal(np.asarray(panel)[:73], np.asarray(empty)[:73])
    print('PASS strictly earlier same-query retrieval, distinct IDs, expiration, prefix and exact canvas geometry', flush=True)


def plan():
    guard = gaze.generation_guard()
    contract()
    source, jobs = paid.jobs()
    units = defaultdict(dict)
    for job in jobs:
        key = job['case']
        d, v = key['pair'], key['evaluated_video']
        path = Path(job['book'])
        assert sha(path) == job['inputs'][str(path)]
        book = read(path)
        assert len(book) == job['calls'] and all(max(row['causal_frames']) <= row['frame_id'] for row in book)
        chosen = sample(book)
        mid = (book[0]['frame_id'] + book[-1]['frame_id']) // 2
        assert [x for x in chosen if x[0]['frame_id'] <= mid] == sample([r for r in book if r['frame_id'] <= mid])
        groups = {}
        for row, pos, neg in chosen:
            address = row['frame_id'], row['query_id'], row['view']
            entry = groups.setdefault(address, dict(frame=row['frame_id'], side=0, tracks=[], support={},
                                      query={field:row[field] for field in ('query_id', 'view', 'query_text')}))
            k = row['track_id']
            assert k not in entry['tracks']
            entry['tracks'].append(k)
            entry['support'][str(k)] = dict(key=row['key'], references=[pos, neg], book_probability=row['probability'])
        units[d][v] = dict(lists=list(groups.values()), input=str(path), sha=sha(path), prefix=mid)
    for d in DIRECTIONS:
        write(OUT / d / 'plan.json', dict(cases=units[d], source=sha(source), prereg=sha(PROTOCOL), GT_open_attempts=0))
    assert not guard
    print('CALLS PER ARM', {d:{v:sum(len(x['tracks']) for x in z['lists']) for v,z in units[d].items()} for d in DIRECTIONS}, flush=True)


def launch(layout=False):
    clock = perf_counter()
    guard = gaze.generation_guard()
    run = OUT / 'layout' if layout else OUT
    if layout:
        primary = read(OUT / 'before_GT.json')
        assert not primary['GT_open_attempts']
        for d in DIRECTIONS:
            path = OUT / d / 'plan.json'
            assert primary['inputs'][str(path)] == sha(path)
            write(run / d / 'plan.json', dict(read(path), diagnostic_prereg=sha(PROTOCOL)))
    units = [(d,v) for d in DIRECTIONS for v in read(run / d / 'plan.json')['cases']]
    assert len(units) == 8
    snapshot = probe.full.run.cold.snapshot()
    cards = [k for k,s in sorted(snapshot.items(), key=lambda x: len(x[1]['jobs']))
             if 'A800' in s['name'] and int(s['memory.free']) >= 30 * 1024]
    assert cards
    pending = [(d,v) for d,v in units if not (run / d / v / 'sealed.json').exists()]
    assignments = dict(zip(cards, [[] for _ in cards], strict=True))
    for i, task in enumerate(pending):
        assignments[cards[i % len(cards)]].append(task)

    def execute(item):
        card, tasks = item
        for d, v in tasks:
            assert int(probe.full.run.cold.snapshot()[card]['memory.free']) >= 30 * 1024
            with (run / d / f'worker_{v}.log').open('a') as log:
                mode = 'layout_worker' if layout else 'worker'
                subprocess.run([sys.executable, '-u', '-m', MODULE, mode, d, v], check=True,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=card), stdout=log, stderr=subprocess.STDOUT)

    write(run / 'admission.json', dict(snapshot=snapshot, assigned=assignments))
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        list(pool.map(execute, assignments.items()))
    inputs = {str(run / d / 'plan.json'): sha(run / d / 'plan.json') for d in DIRECTIONS}
    pins = {}
    for d,v in units:
        f = run / d / v / 'sealed.json'
        s = read(f)
        assert not s['GT_open_attempts'] and s['plan'] == inputs[str(run / d / 'plan.json')]
        assert s['scores_sha'] == sha(f.with_name('scores.json'))
        pins[str(f)] = sha(f)
    assert not guard
    write(run / 'before_GT.json', dict(inputs=inputs, pins=pins, GT_open_attempts=0, wall=perf_counter()-clock))
    print('SEALED', len(pins), flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    before = OUT / 'before_GT.json'
    master = read(before)
    assert not master['GT_open_attempts'] and len(master['pins']) == 8
    assert all(sha(Path(f)) == h for f,h in master['inputs'].items())
    all_rows, teacher = defaultdict(list), {}
    support_audit = defaultdict(lambda: defaultdict(list))
    replay_diffs = defaultdict(list)
    diagnostics = {}
    for f,h in master['pins'].items():
        path = Path(f)
        assert sha(path) == h
        s = read(path)
        d, v = path.parent.parent.name, path.parent.name
        teacher[f'{d}/{v}'] = s
        plan = read(OUT / d / 'plan.json')['cases'][v]
        assert sha(Path(plan['input'])) == plan['sha']
        scores = path.with_name('scores.json')
        assert sha(scores) == s['scores_sha'] and not s['GT_open_attempts']
        requests = {(row['frame'],row['query']['query_id'],int(k),row['query']['view']):sup
                    for row in plan['lists'] for k,sup in row['support'].items()}
        md = gaze.subset_metadata(probe.TARGET, v)
        y = truth(md, probe.TARGET, v)
        qi = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
        oi = {tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
        stats = Counter()
        by_video = []
        for row in read(scores):
            t, q, k, view = (row[x] for x in ('frame_id','query_id','track_id','view'))
            context = requests[t,q,k,view]
            assert max(row['causal_frames']) <= t and row['key'] == context['key']
            pos,neg = context['references']
            assert max(pos['frame_id'],neg['frame_id']) < t
            refs = [bool(y[qi[q],oi[a['frame_id'],a['track_id']]]) for a in (pos,neg)]
            a,b = (row['arms'][x] for x in ('REFERENCE','SHAM'))
            assert a['visual'] == b['visual'] and a['tokens'] == b['tokens']
            p = [row['arms'][a]['prob'] for a in ARMS]
            stats['supports_both_correct'] += refs == [True,False]
            stats['positive_support_correct'] += refs[0]
            stats['negative_support_correct'] += not refs[1]
            difference = abs(p[0]-context['book_probability'])
            stats['sources_reproduced_to_1e5'] += difference <= 1e-5
            stats['source_classification_changed'] += (p[0] >= .5) != (context['book_probability'] >= .5)
            example = [bool(y[qi[q],oi[t,k]]), *p]
            all_rows[d].append(example)
            support_audit[d]['both_correct' if refs == [True,False] else 'one_or_more_wrong'].append(example)
            replay_diffs[d].append(difference)
            by_video.append(example)
        assert len(by_video) == len(requests) == s['rows']
        diagnostics[f'{d}/{v}'] = dict(n=len(by_video), **stats)
    metrics, gates = {}, {}
    matrix = []
    for d,rows in all_rows.items():
        data = np.asarray(rows)
        y = data[:,0].astype(bool)
        m = {}
        original = data[:,1] >= .5
        for arm, p in zip(ARMS,data[:,1:].T,strict=True):
            predictions = p >= .5
            fixed = int(((original != y) & (predictions == y)).sum())
            broken = int(((original == y) & (predictions != y)).sum())
            m[arm] = dict(n=len(p), brier=float(np.mean((p-y)**2)), ap=average_precision(p,y),
                          recall=float(predictions[y].mean()), fpr=float(predictions[~y].mean()),
                          fixed=fixed, broken=broken)
            matrix.append([d,arm,*m[arm].values()])
        metrics[d] = m
        r,o,s = (m[a] for a in ('REFERENCE','ORIGINAL','SHAM'))
        gates[d] = [r['brier'] <= o['brier'] - .01, r['brier'] <= s['brier'] - .01,
                    r['recall'] >= o['recall'] - .02]
    promote = all(all(v) for v in gates.values())
    baseline_calls = sum(s['rows'] for s in teacher.values())
    posthoc = {}
    for d,groups in support_audit.items():
        posthoc[d] = {}
        for name, rows in groups.items():
            data = np.asarray(rows)
            brier = np.mean(np.square(data[:,1:]-data[:,[0]]),axis=0)
            posthoc[d][name] = dict(n=len(rows), **dict(zip(ARMS,brier.tolist(),strict=True)))
    source_replay = {d:dict(mean_abs=float(np.mean(values)), max_abs=max(values),
                            classification_changes=sum(z['source_classification_changed'] for k,z in diagnostics.items()
                                                       if k.startswith(d+'/')))
                     for d,values in replay_diffs.items()}
    write(PUBLIC / (NAME+'.json'), dict(metrics=metrics, gates=gates, promote=promote,
              diagnostics=diagnostics, seconds=master['wall'], before_GT=sha(before),
              runs=teacher, prediction_pins=master['pins'], inputs=master['inputs'], run_root=str(OUT),
              teacher_calls=baseline_calls*len(ARMS), GT_open_attempts=0,
              posthoc_reference_quality=posthoc, source_replay=source_replay))
    (PUBLIC / (NAME+'.md')).write_text('\n\n'.join([
        '# KITTI 的因果正反视觉参照',
        f'四视频两方向完成观察验证。原时钟每臂 {baseline_calls} 个地址，三臂 {baseline_calls*len(ARMS)} 次真实冻结前向。适配阶段准入结果为 {promote}。',
        table(['方向','方法','观察数','Brier','AP','召回','误报率','纠正','破坏'],matrix),
        table(['单元','地址数','两参照都对','正参照对','反参照对','原分数重放 1e-5 内','重放二值变化'],[
            [u,*z.values()] for u,z in diagnostics.items()]),
        '## 独立归因',
        table(['方向','参照事后质量','地址数','原问题 Brier','原参照 Brier','换标签 Brier'],[
            [d,g,*z.values()] for d,groups in posthoc.items() for g,z in groups.items()]),
        table(['方向','原问题重跑对旧分数的绝对误差均值','最大值','二值变化数'],[
            [d,*z.values()] for d,z in source_replay.items()]),
        f"采集墙钟 {master['wall']:.3f} 秒，生成 GT 打开 0，未来帧 0，缓存命中 0。所有地址复验原请求键，三臂视觉 token 逐地址相同。"
        '原问题按本轮匹配的批次重跑，三臂均以此重跑为比较基础。参照正确率只用于事后解释。KITTI 只给点估计。',
        f'[预登记]({PROTOCOL.name}) · [机器报告及封存清单]({NAME}.json)',
    ])+'\n',encoding='utf-8')
    print('RESULT',metrics,gates,flush=True)


def evaluate_layout():
    from scripts.a800_face_proxy_risk import truth

    files = OUT / 'before_GT.json', OUT / 'layout' / 'before_GT.json'
    original,layout = (read(f) for f in files)
    for part in (original,layout):
        assert not part['GT_open_attempts'] and len(part['pins']) == 8
        assert all(sha(Path(f)) == h for f,h in part['inputs'].items())
    groups = defaultdict(list)
    for name,pin in layout['pins'].items():
        new = Path(name)
        old = OUT / new.relative_to(OUT / 'layout')
        assert sha(new) == pin and sha(old) == original['pins'][str(old)]
        for f in (new,old):
            assert read(f)['scores_sha'] == sha(f.with_name('scores.json'))
        extra,earlier = (read(f.with_name('scores.json')) for f in (new,old))
        d,v = new.parent.parent.name,new.parent.name
        md = gaze.subset_metadata(probe.TARGET,v)
        y = truth(md,probe.TARGET,v)
        qi = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
        oi = {tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
        for a,b in zip(extra,earlier,strict=True):
            assert a['key'] == b['key'] and a['causal_frames'] == b['causal_frames']
            assert a['arms']['LAYOUT_ONLY']['tokens'] == b['arms']['REFERENCE']['tokens']
            is_true = bool(y[qi[a['query_id']],oi[a['frame_id'],a['track_id']]])
            groups[d].append([is_true, b['arms']['ORIGINAL']['prob'], a['arms']['LAYOUT_ONLY']['prob'],
                              b['arms']['REFERENCE']['prob'], b['arms']['SHAM']['prob']])
    summary = {}
    for d,examples in groups.items():
        data = np.asarray(examples)
        y = data[:,0].astype(bool)
        summary[d] = {}
        for arm,p in zip(('ORIGINAL','LAYOUT_ONLY','REFERENCE','SHAM'),data[:,1:].T,strict=True):
            summary[d][arm] = dict(n=len(p), brier=float(np.mean((p-y)**2)), ap=average_precision(p,y),
                                   recall=float((p[y]>=.5).mean()), fpr=float((p[~y]>=.5).mean()))
    calls = sum(map(len,groups.values()))
    stem = NAME + '_LAYOUT'
    write(PUBLIC / (stem+'.json'),dict(metrics=summary, receipts={str(f):sha(f) for f in files},
           pins=layout['pins'], seconds=layout['wall'], teacher_calls=calls, GT_open_attempts=0))
    (PUBLIC / (stem+'.md')).write_text('\n\n'.join([
        '# KITTI 参照实验的画布对照',
        f"事后独立增加一个布局臂。原三臂成绩与准入规则沿用。共新增 {calls} 次冻结教师问答，墙钟 {layout['wall']:.3f} 秒，生成 GT 打开 0。每个地址复验原请求键、因果帧和实际视觉 token。",
        table(['方向','方法','地址','Brier','AP','召回','误报率'],[
            [d,a,*m.values()] for d,z in summary.items() for a,m in z.items()]),
        f'[主报告]({NAME}.md) · [布局对照机器结果]({stem}.json)',
    ])+'\n',encoding='utf-8')
    print('LAYOUT RESULT',summary,flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('stage', choices=('contract','plan','launch','worker','evaluate','launch_layout','layout_worker','evaluate_layout'))
    p.add_argument('direction', nargs='?')
    p.add_argument('video', nargs='?')
    args = p.parse_args()
    if args.stage == 'worker':
        probe.worker(args.video,output=OUT/args.direction,arms=ARMS,render=render,native_routes=True)
    elif args.stage == 'layout_worker':
        probe.worker(args.video,output=OUT/'layout'/args.direction,arms=('LAYOUT_ONLY',),render=render,native_routes=True)
    elif args.stage == 'launch_layout':
        launch(layout=True)
    else:
        globals()[args.stage]()
