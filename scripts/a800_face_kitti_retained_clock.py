"""Retain original questions unless a causal disagreement warrants replacement."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.special import expit

from scripts import a800_face_kitti_joint_clock as joint
from scripts.a800_face_count_witness import pre_visual
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_kitti_retained_clock_20261203'
OUT = joint.OUT.with_name(NAME)
REPORT = joint.primary.PUBLIC / NAME
ARM = 'RETAIN'
gaze, read, write, sha = joint.gaze, joint.read, joint.write, joint.sha


class Disagreement:
    """Count consecutive frames with the same direction of disagreement."""
    def __init__(self):
        self.frame = -2
        self.cells = {}

    def update(self, frame, tracks, raw, prediction):
        direction = (raw > 0).astype(np.int8) - (prediction > .5)
        previous = self.cells if self.frame == frame-1 else {}
        self.cells = {}
        for j, track in enumerate(tracks):
            sign = direction[:, j]
            old_sign, old_streak = previous.get(track, (0, 0))
            streak = np.where(sign == 0, 0, np.where(sign == old_sign, old_streak+1, 1))
            self.cells[track] = sign, np.minimum(6, streak)
        self.frame = frame
        return np.column_stack([self.cells[t][1] for t in tracks])


def worthwhile(new_value, new_risk, old_value, old_risk):
    return (new_value > 1.25*old_value) & (new_risk > old_risk+.05)


class RetainedClock(joint.JointClock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.disagreement = Disagreement()
        self.address_trace = []

    def record_before_questions(self, frame, tracks, margin, prediction):
        self.streak = self.disagreement.update(frame, tracks, margin, prediction)

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        wanted = self.clock.get(frame, ())
        if not wanted:
            return np.empty(0, int), np.empty(0, int)
        assert len(wanted) <= batch <= 4
        original_q, original_k = joint.primary.BudgetGaze.choose(
            self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors)
        base, _ = pre_visual(self, margin, prediction)
        raw = expit(np.where(base, -margin, margin).astype(float))
        risk = self.estimate.predictions(base, raw)
        age = np.array([self.by_age[t] for t in tracks])
        support = (1+self.streak/6) * np.sqrt(np.minimum(age, 20))[None, :]
        value = risk * support
        eligible = (self.streak >= 3) & ((self.category[:, None] == 0) |
                                       (self.category[:, None] == self.types[frame]))
        for (q, track), records in self.calls.items():
            j = self.edge_ids.get(track)
            if j is None:
                continue
            lag = frame-records[-1][0]
            if lag < age[j]:
                eligible[q, j] = False
                value[q, j] *= 1-.5*np.exp2(-lag/10)
        orig = [(q, self.edge_ids[t]) for _, q, t in wanted]
        eligible[tuple(np.array(orig).T)] = False
        qnew, knew = [], []
        self.chosen = []
        for (route, old_q, old_track), (_, old_j) in zip(wanted, orig, strict=True):
            compatible = (self.teacher_routes == route) & (self.views == self.views[old_q])
            allowed = eligible & compatible[:, None] & worthwhile(value, risk, value[old_q, old_j], risk[old_q, old_j])
            q, j = old_q, old_j
            if allowed.any():
                q, j = np.unravel_index(np.argmax(np.where(allowed, value, -np.inf)), base.shape)
                eligible[q, j] = False
            self.chosen.append((q, j, True, bool(base[q, j]), float(raw[q, j]), float(risk[q, j])))
            qnew.append(q)
            knew.append(j)
            self.allocation_audit.update(replaced=int((q, j) != (old_q, old_j)), slots=1)
            self.address_trace.append(dict(
                frame=int(frame), old=[int(old_q), int(old_track)], new=[int(q), int(tracks[j])],
                old_risk=float(risk[old_q, old_j]), new_risk=float(risk[q, j]),
                old_value=float(value[old_q, old_j]), new_value=float(value[q, j]),
                disagreement=int(self.streak[q, j]), route=str(route), view=str(self.views[q])))
        return self.finish_selection(frame, tracks, original_q, original_k, qnew, knew)


def contract():
    joint.contract()
    h = Disagreement()
    raw = np.array([[1., 1.], [-1., -1.]])
    p = np.array([[.2, .8], [.9, .1]])
    for f in (1, 2, 3):
        np.testing.assert_array_equal(h.update(f, [5, 1], raw, p), [[f, 0], [f, 0]])
    np.testing.assert_array_equal(h.update(4, [1, 5], raw[:, ::-1], p[:, ::-1]), [[0, 4], [0, 4]])
    np.testing.assert_array_equal(h.update(5, [5], -raw[:, :1], 1-p[:, :1]), [[1], [1]])
    np.testing.assert_array_equal(h.update(7, [5], raw[:, :1], p[:, :1]), [[1], [1]])
    np.testing.assert_array_equal(worthwhile(np.array([1.26, 1.20, 1.50]), np.array([.4, .4, .28]), 1, .25),
                                  [True, False, False])
    print('PASS track reordering, direction reversal, gap reset and donor protection', flush=True)


def worker(index):
    joint.primary.configure_worker()
    row = read(OUT/'admission.json')['jobs'][index]['row']
    joint.one(row, ARM, root=OUT, ranker=RetainedClock)


def launch():
    guard = gaze.generation_guard()
    rows = joint.plans()
    cards, snapshot = gaze.admit()
    assert cards
    rows.sort(key=lambda r: -r['calls'])
    jobs = [dict(gpu=cards[i%len(cards)], row=r) for i, r in enumerate(rows)]
    OUT.mkdir(exist_ok=True, parents=True)
    write(OUT/'admission.json', dict(jobs=jobs, snapshot=snapshot, GT_open_attempts=0))
    start = perf_counter()

    def run(gpu):
        for i, job in enumerate(jobs):
            if job['gpu'] != gpu:
                continue
            current, _ = gaze.admit()
            assert gpu in current
            with (OUT/f'worker_{i}.log').open('a') as log:
                subprocess.run([sys.executable, '-u', '-m', 'scripts.a800_face_kitti_retained_clock', 'worker', str(i)],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), check=True,
                               stdout=log, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(run, cards))
    units, tasks = {}, []
    for job in jobs:
        case = job['row']['unit']['case']
        p = OUT/'units'/case['pair']/case['evaluated_video']/ARM
        marker = p/'sealed.json'
        units[str(p)] = sha(marker)
        r = read(marker)
        assert not r['GT_open_attempts'] and r['parent']==job['row']['reference_sha256']
        tasks.extend(r['tasks'])
    assert len(tasks)==len(units)==8 and not guard
    write(OUT/'before_GT.json', dict(units=units, tasks=tasks, GT_open_attempts=0, wall_seconds=perf_counter()-start))


def project():
    guard = gaze.generation_guard()
    seal = OUT/'before_GT.json'
    master = read(seal)
    parents = read(joint.OUT/'priors.json')['units']
    static_refs = read(joint.OUT/'before_GT.json')['units']
    assert not master['GT_open_attempts']
    tasks, units, controls = list(master['tasks']), dict(master['units']), {}
    for name, pin in master['units'].items():
        dest = Path(name)
        d, v = dest.parts[-3:-1]
        ref = joint.OUT/'prior'/d/v
        static = joint.OUT/'units'/d/v/'STATIC'
        static_marker = static/'sealed.json'
        assert sha(static_marker)==static_refs[str(static)]
        static_task, = read(static_marker)['tasks']
        controls[str(static_marker)] = dict(pin=sha(static_marker), task=static_task)
        assert pin==sha(dest/'sealed.json') and parents[str(ref)]==sha(ref/'sealed.json')
        new, old = (read(p/'sealed.json') for p in (dest, ref))
        assert not (new['GT_open_attempts'] or old['GT_open_attempts'])
        md = gaze.subset_metadata('KITTI-V2', v)
        obs = np.asarray(md['videos'][v]['observations'])
        primary = dict(old['task'], method='P')
        controls[str(ref/'sealed.json')] = dict(pin=parents[str(ref)], task=primary)
        order, masks = {}, {}
        for key, row, folder, task in ((ARM, new, dest, new['tasks'][0]), ('P', old, ref, primary)):
            path = folder/'order.npy'
            assert sha(path)==row['order']
            order[key] = np.load(path, mmap_mode='r')
            masks[key] = gaze.mask_from_seal(Path(task['folder']), md)
            np.testing.assert_array_equal(project_framewise(order[key], masks[key], obs), masks[key])
        for a, b in ((ARM, 'P'), ('P', ARM)):
            method = f'{a}_at_{b}'
            mask = project_framewise(order[a], masks[b], obs)
            for cols in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(mask[:, cols].sum(1), masks[b][:, cols].sum(1))
            folder = OUT/'projected'/d/v/method
            gaze.seal_mask(folder, md, mask.ravel(), target='KITTI-V2', model=gaze.PAIRS[d][0], method=method,
                           GT_open_attempts=len(guard))
            gaze.verify_predictions(folder)
            tasks.append(dict(pair=d, video=v, method=method, folder=str(folder)))
    assert len(tasks)==24 and len(controls)==16 and not guard
    write(OUT/'evaluation_inputs.json', dict(tasks=tasks, units=units, sources=sha(seal), controls=controls,
                                             GT_open_attempts=0))


def replaced_address_stats(video, parent, original, replacement):
    """Attribute position-level replacements against the sealed parent's errors."""
    from scripts.a800_face_proxy_risk import truth

    md = gaze.subset_metadata('KITTI-V2', video)
    queries = {r['expression_id']: i for i, r in enumerate(md['episodes'])}
    columns = {tuple(key): i for i, key in enumerate(md['videos'][video]['observations'])}
    base = gaze.mask_from_seal(Path(parent['folder']), md)
    labels = truth(md, 'KITTI-V2', video)
    sides = {'old': Counter(), 'new': Counter()}
    for left, right in zip(original, replacement, strict=True):
        assert left['frame_id']==right['frame_id'] and left['view']==right['view']
        if (left['query_id'], left['track_id']) == (right['query_id'], right['track_id']):
            continue
        for side, item in (('old', left), ('new', right)):
            q = queries[item['query_id']]
            c = columns[item['frame_id'], item['track_id']]
            yes = item['probability']>.5
            observed, target = base[q, c], labels[q, c]
            sides[side].update(slots=1, correction=int(yes!=observed and yes==target),
                               damage=int(yes!=observed and yes!=target),
                               missed=int(target and not observed), over=int(observed and not target),
                               wrong_answer=int(yes!=target))
    return sides


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    path = OUT/'evaluation_inputs.json'
    master = read(path)
    assert not master['GT_open_attempts'] and sha(OUT/'before_GT.json')==master['sources']
    for name, pin in master['units'].items():
        assert sha(Path(name)/'sealed.json')==pin
    groups = defaultdict(lambda: defaultdict(list))
    for name, row in master['controls'].items():
        assert sha(Path(name))==row['pin']
        task = row['task']
        gaze.verify_predictions(Path(task['folder']))
        groups[task['pair']][task['method']].append(task)
    official = evaluate_many(master['tasks'], max_workers=16, use_cache=False)
    for task in master['tasks']:
        groups[task['pair']][task['method']].append(task)
    costs, addresses, replacements = {}, {}, {}
    for row in joint.fixed.registration():
        base, _, original, _, _, _ = joint.input_for(row)
        case = row['unit']['case']
        d, v = case['pair'], case['evaluated_video']
        dest = OUT/'units'/d/v/ARM
        saved = read(dest/'sealed.json')
        static = joint.OUT/'units'/d/v/'STATIC'
        books = {'P': original}
        for name, p in ((ARM, dest), ('STATIC', static)):
            book = p/'actions.json'
            r = read(p/'sealed.json')
            assert sha(book)==r['actions']
            books[name] = read(book)
        key = f'{d}/{v}'
        addresses[key] = joint.address_diagnostic(v, base['task'], books)
        replacements[key] = replaced_address_stats(v, base['task'], original, books[ARM])
        c = saved['cost']
        old = saved['original_cost']
        assert replacements[key]['new']['slots']==saved['audit']['replaced']
        costs[key] = dict(actual=c, original=old, seconds=saved['seconds'], replaced=saved['audit']['replaced'],
                          calls=saved['calls'], token_match=c['tokens']==old['tokens'],
                          seal=sha(dest/'sealed.json'))
    rows, gates, values, individual = [], {}, {}, []
    for d, methods in sorted(groups.items()):
        h = {}
        values[d] = {}
        for method in ('P', 'STATIC', ARM, ARM+'_at_P', 'P_at_'+ARM):
            tasks = methods[method]
            assert len(tasks)==4
            metrics, _, error = result(tasks)
            assert error==0
            h[method] = metrics['HOTA']
            values[d][method] = metrics
            rows.append([d, method, metrics['HOTA'], metrics['DetA'], metrics['AssA'], metrics['IDF1'], metrics['rows']])
        for new in methods[ARM]:
            p, = [r for r in methods['P'] if r['video']==new['video']]
            stat, = [r for r in methods['STATIC'] if r['video']==new['video']]
            n, b, s = (result([t])[0]['HOTA'] for t in (new, p, stat))
            individual.append([d, new['video'], n, n-b, n-s])
        gates[d] = dict(native=h[ARM]>max(h['P'], h['STATIC']), fixed_p=h[ARM+'_at_P']>h['P'],
                        fixed_new=h[ARM]>h['P_at_'+ARM],
                        equal_tokens=all(r['token_match'] for key,r in costs.items() if key.startswith(d+'/')))
    promoted = all(all(part.values()) for part in gates.values())
    data = dict(metrics=values, gates=gates, promoted=promoted, costs=costs, addresses=addresses,
                replacements=replacements,
                by_video=individual, official=official, input=sha(path), GT_open_attempts=0,
                wall_seconds=read(OUT/'before_GT.json')['wall_seconds'])
    write(REPORT.with_suffix('.json'), data)
    summary = '# KITTI 保留原问题的因果提名\n\n'
    summary += f"晋级条件{'全部满足' if promoted else '未全部满足'}。两个方向各四段，共 24 套新封存预测完成官方 TrackEval，HOTA 聚合复算误差 0.0。所有生成进程的 GT 打开尝试为 0，问题和名单通过半视频前缀核验。\n\n"
    summary += table(['方向','方案','HOTA','DetA','AssA','IDF1','行数'], rows)
    summary += '\n\n'+table(['方向','视频','HOTA','较原时钟','较 STATIC'], individual)
    summary += '\n\n'+table(['单元','实际问数','替换','实际 token','原 token','VLM 前向秒','回放和推理墙钟秒'],
                             [[k,r['calls'],r['replaced'],r['actual']['tokens'],r['original']['tokens'],
                               r['actual']['forward'],r['seconds']] for k,r in sorted(costs.items())])
    counts = defaultdict(lambda: defaultdict(Counter))
    for key, part in addresses.items():
        for arm, fields in part.items():
            counts[key.split('/')[0]][arm].update(fields)
    summary += '\n\n'+table(['方向','方案','父名单漏选地址','父名单误选地址','真实 Yes','错误 Yes','离线完美答复净行容量'],
                             [[d,a,*[r[k] for k in ('old_missed','old_false_positive','true_yes','false_yes','oracle_net_rows')]]
                              for d,part in sorted(counts.items()) for a,r in part.items()])
    swapped = defaultdict(lambda: defaultdict(Counter))
    for key, part in replacements.items():
        for side, fields in part.items():
            swapped[key.split('/')[0]][side].update(fields)
    summary += '\n\n'+table(['方向','换问位置','地址数','当帧纠正父名单','当帧改错父名单','教师答错'],
                             [[d,label,*[part[side][key] for key in ('slots','correction','damage','wrong_answer')]]
                              for d,part in sorted(swapped.items()) for side,label in
                              (('old','被撤下'),('new','新地址'))])
    summary += '\n\n净行容量由封存后的当前真值计算，限制为同一连续轨迹段，每句每段最多选一个地址。它只用于离线选址诊断。耗时的共同起点是封存学生分数。KITTI 只有四个物理录像，报告点估计。\n\n'
    summary += f'[登记]({NAME}_PROTOCOL.md) · [机器记录]({NAME}.json)\n'
    REPORT.with_suffix('.md').write_text(summary, encoding='utf-8')
    print(rows, gates, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'launch', 'worker', 'project', 'evaluate'))
    parser.add_argument('index', type=int, nargs='?')
    args = parser.parse_args()
    if args.phase == 'worker':
        worker(args.index)
    else:
        globals()[args.phase]()
