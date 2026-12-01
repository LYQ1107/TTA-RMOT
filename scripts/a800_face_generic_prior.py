"""Replace verified tracker-scope questions while preserving their independent weak evidence."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import logit

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts.a800_face_generic_reassign import (
    DIRECTIONS, OUT as BASE_OUT, MeteredTeacher, ReallocatedGaze, admit,
    atomic_json, cohort, configure_worker, file_sha, generation_guard, official_part, read, run,
)
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_track_allocation import verify_predictions


NAME = 'face_generic_prior_20261202'
OUT = BASE_OUT.parent / NAME
ARMS = ('KEEP', 'REDIRECT', 'PRESERVE_FIXED', 'PRESERVE_RECURSIVE')
WEAK_SUPPORT = .9


class ScopedGaze(ReallocatedGaze):
    def __init__(self, *args, mode, views, **kwargs):
        super().__init__(*args, mode='FIXED' if mode == 'PRESERVE_FIXED' else 'FEEDBACK', **kwargs)
        self.views = np.asarray(views)
        self.preserve = mode.startswith('PRESERVE')
        self.virtual_count = 0

    def alternative_addresses(self, source, available):
        return np.nonzero(available & (self.views == self.views[source])[:, None])

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        q, k = super().choose(frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors)
        for route in self.routes.values():
            route['old_view'] = str(self.views[route['old_q']])
            route['view'] = str(self.views[route['q']])
            assert route['old_view'] == route['view'] == 'CROP'
        self.weak = None
        if self.preserve and self.routes:
            indices = {int(t): i for i, t in enumerate(tracks)}
            rows = np.array([a['old_q'] for a in self.routes.values()])
            cols = np.array([indices[a['old_id']] for a in self.routes.values()])
            assert all(int(row) in self.generic for row in rows)
            self.weak = (rows, tracks[cols], [x[cols] for x in descriptors], logit(WEAK_SUPPORT)-margin[rows, cols])
        return q, k

    def local_evidence(self, frame, tracks, q, k, y):
        received = super().local_evidence(frame, tracks, q, k, y)
        if self.weak is not None:
            rows, tr, descriptors, residual = self.weak
            # The prior contributes to the kernel only. Teacher calibration,
            # paired judgments and direct held answers receive real observations.
            for learner, x in zip(self.streams, descriptors, strict=True):
                learner.append(rows, tr, x, residual)
            self.virtual_count += len(rows)
        return received


def contract():
    a = ScopedGaze.__new__(ScopedGaze)
    a.views = np.array(['CROP', 'CLIP', 'CROP'])
    allowed = np.array([[True, True], [True, True], [False, True]])
    q, k = a.alternative_addresses(0, allowed)
    np.testing.assert_array_equal(q, [0, 0, 2])
    np.testing.assert_array_equal(k, [0, 1, 1])


def panel():
    parents = {}
    for c in sorted(cohort('full'), key=lambda c: c['evaluated_video']):
        d, v = c['pair'], c['evaluated_video']
        if d in DIRECTIONS:
            parents.setdefault((d, v.rsplit('_c', 1)[0]), c)
    cases = list(parents.values())
    assert set(c['pair'] for c in cases) == set(DIRECTIONS)
    return cases


def work(args):
    import torch

    configure_worker()
    torch.cuda.set_per_process_memory_fraction(.16)
    plan = read(args.plan)
    teacher = MeteredTeacher(OUT / f'worker_{args.slot}.sqlite')
    sealed = {}
    for c in plan['shards'][args.slot]:
        path = Path(c['temporal_queries'])
        assert file_sha(path) == c['temporal_queries_sha256']
        views = tuple(x['view'] for x in read(path)['queries'])
        # Keep all four arms for a video on the same physical GPU.
        for m in ARMS:
            cls = ReallocatedGaze if m == 'KEEP' else partial(ScopedGaze, views=views)
            p, h = run(c, m, teacher, work_root=OUT, ranker=cls)
            sealed[p] = h
    state = teacher.client.backend.seal_frozen() if teacher.client is not None else None
    if state is not None:
        assert state['frozen_parameters_unchanged']
        teacher.client.close()
    atomic_json(OUT / f'worker_{args.slot}.json', dict(units=sealed, weight=state))


def launch():
    contract()
    guard = generation_guard()
    cases = panel()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = OUT / 'plan.json'
    if not plan.exists():
        cards, snapshot = admit()
        assert cards
        loads = np.zeros(len(cards))
        shards = [[] for _ in cards]
        for case in sorted(cases, key=lambda c: -c['logical_budget']):
            slot = int(loads.argmin())
            shards[slot].append(case)
            loads[slot] += case['logical_budget']
        atomic_json(plan, dict(gpus=cards, admission=snapshot, shards=shards))
    p = read(plan)
    slots = [i for i, values in enumerate(p['shards']) if values]

    def start(i):
        if (OUT / f'worker_{i}.json').exists():
            return
        with (OUT / f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable, '-m', 'scripts.a800_face_generic_prior', 'worker',
                            '--plan', str(plan), '--slot', str(i)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=p['gpus'][i]),
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(len(slots)) as pool:
        list(pool.map(start, slots))
    units = {}
    tasks = []
    clocks = defaultdict(dict)
    for i in slots:
        units.update(read(OUT / f'worker_{i}.json')['units'])
    assert len(units) == len(cases)*len(ARMS) and not guard
    for f, h in units.items():
        path = Path(f)
        assert file_sha(path/'sealed.json') == h
        z = read(path/'sealed.json')
        assert z['gt'] == 0 and all(file_sha(path/n) == digest for n, digest in z['files'].items())
        mode, direction, v = path.parts[-3:]
        actions = read(path/'actions.json')
        assert z['retained'] == len(actions) and all(not a['cache_hit'] for a in actions)
        assert z['virtual'] == (z['replaced'] if mode.startswith('PRESERVE') else 0)
        clocks[direction, v][mode] = [a['frame_id'] for a in actions]
        for t in z['tasks']:
            where = Path(t['folder'])
            assert file_sha(where/'predictions_seal.json') == z['pins'][t['method']]
            verify_predictions(where)
            tasks.append(t)
    assert all(len(x) == len(ARMS) and all(clock == x['KEEP'] for clock in x.values()) for x in clocks.values())
    atomic_json(OUT/'before_GT.json', dict(gt=0, units=units, tasks=tasks, videos=len(cases)))
    print(f'{len(units)} units and {len(tasks)} predictions sealed', flush=True)


def report():
    src = OUT/'before_GT.json'
    work = read(src)
    assert not work['gt'] and read(OUT/'official.json')['seal'] == file_sha(src)
    videos = defaultdict(lambda: defaultdict(dict))
    costs = defaultdict(Counter)
    routes = defaultdict(Counter)
    semantic_route = lru_cache(None)(classify_semantic_cortical_route)
    for f, h in work['units'].items():
        p = Path(f)
        assert file_sha(p/'sealed.json') == h
        z = read(p/'sealed.json')
        mode, d, v = p.parts[-3:]
        videos[d][v].update({t['method']: t for t in z['tasks']})
        costs[d, mode].update(z['cost'])
        costs[d, mode].update(virtual=z['virtual'], redirected=z['replaced'], elapsed=z['wall'])
        assert file_sha(p/'actions.json') == z['files']['actions.json']
        routes[d, mode].update(semantic_route(a['query_text'], a['view'])[0] for a in read(p/'actions.json'))
    comparisons = [('REDIRECT', 'KEEP'), ('PRESERVE_FIXED', 'KEEP'),
                   ('PRESERVE_RECURSIVE', 'KEEP'), ('PRESERVE_RECURSIVE', 'REDIRECT'),
                   ('PRESERVE_RECURSIVE', 'PRESERVE_FIXED')]
    summary = []
    effects = []
    cost_rows = []
    passes = []
    data = {}
    for d, values in sorted(videos.items()):
        data[d] = dict(metrics={}, comparisons={}, cost={})
        per_game = {v: {m: official([t]) for m,t in r.items()} for v,r in values.items()}
        for m in ARMS:
            n = routes[d,m]
            assert 100*n['FOVEAL_CLEAN']+364*n['DORSAL_SPATIAL'] == costs[d,m]['tokens']
            data[d]['cost'][m] = dict(costs[d,m], semantic_routes=dict(n))
            cost_rows.append([d,m,*[costs[d,m][k] for k in ('calls','tokens','forward','elapsed','redirected','virtual')],
                              *[n[k] for k in ('FOVEAL_CLEAN','DORSAL_SPATIAL','DORSAL_EGO_KINEMATIC')]])
            for n in ('HOLD', 'SCOPE'):
                k = m+'_'+n
                agg = metrics([r[k] for r in values.values()])
                data[d]['metrics'][k] = agg
                summary.append([d, len(values),m,n,*[agg[x] for x in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        for a, b in comparisons:
            key = f'{a}-{b}'
            x = intervals(per_game,a+'_SCOPE',b+'_SCOPE',False)
            data[d]['comparisons'][key] = x
            effects.append([d,a,b,x['delta'],ci(x['ci95'])])
        rel = costs[d,'PRESERVE_RECURSIVE']['tokens'] / costs[d,'KEEP']['tokens']
        primary = data[d]['comparisons']['PRESERVE_RECURSIVE-KEEP']
        support = data[d]['comparisons']['PRESERVE_RECURSIVE-REDIRECT']
        feedback = data[d]['comparisons']['PRESERVE_RECURSIVE-PRESERVE_FIXED']
        passes.append([d, primary['delta']>=.5, primary['ci95'][0]>0, support['delta']>0,feedback['delta']>0,rel<=1.05,rel])
    result = all(all(row[1:6]) for row in passes)
    atomic_json(PUBLIC/(NAME+'.json'),dict(data=data, gates=passes,passed=result,gt=0,seal=file_sha(src)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 省掉泛称调用时保留独立的场景先验',
        f'两向分别按原录像取第一个剪辑，共 {work["videos"]} 个方向–视频。泛称替换限于同一个名义请求类型 CROP，逐帧同提问数，各臂零答案缓存并在相同物理 GPU 上执行。实际渲染仍由 FACE-v6 解析完整表达；同为 CROP 请求可能生成单图或双图。每个视频固定先跑 KEEP，进程内权重可复用，不能用完整流秒计算冷启动加速。全为 DEV。',
        f'全量扩展门槛 {"通过" if result else "未通过"}。',
        table(['方向','视频','策略','读出','HOTA','DetA','AssA','IDF1','IDSW'],summary),
        table(['方向','策略','参照','HOTA 差','95% 原录像区间'],effects),
        table(['方向','策略','实问','视觉 token','前向秒','完整流秒','改问','先验观测','单裁剪路由','双图空间路由','双图运动路由'],cost_rows),
        table(['方向','≥0.5','区间下界>0','高于只改问','高于固定','token≤1.05倍','token倍数'],passes),
        '本面板中的每个配置，实际视觉 token 恰等于 100 × 单裁剪次数 + 364 × 双图空间次数。'
        '递归版多出的 3,432/2,904 token 对应多出的 13/11 次双图空间路由。'
        '下一次公平比较应按实际渲染路由核算预算，每多一次双图需要真实腾挪 264 个视觉 token。'
        '这个开销关系仅在本面板核实。'
        '只有实际教师观测更新校准与已问记忆。先验只进入原关系核。'
        '每个视频的生成打开 GT 0 次，且因果前缀逐项重放。官方评测在封存后独立运行。',
        '[预注册与论文依据](face_generic_prior_protocol_20261202.md)',
    ))+'\n')
    print(passes,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('launch','report','worker','contract','official'))
    p.add_argument('--plan',type=Path)
    p.add_argument('--slot',type=int)
    args = p.parse_args()
    if args.mode == 'worker':
        work(args)
    elif args.mode == 'official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[args.mode]()
