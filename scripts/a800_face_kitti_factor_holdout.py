"""Test dense compositional rank predictions without the target phrasing or its aliases."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_covisible_order as prior
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_paraphrase_pool import Reliability, frame_ranks, pick
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_factor_holdout_20261203'
OUT = prior.OUT.with_name(NAME)
REPORT = prior.REPORT.with_name(NAME)
PROTOCOL = REPORT.with_name(NAME + '_PROTOCOL.md')
common, compact, gaze = prior.common, prior.compact, prior.gaze
read, write, sha = prior.read, prior.write, prior.sha
MODES = ('NOW', 'ALIAS', 'FACTOR', 'SHAM', 'ADAPT')
PLACEMENT = ('MAIN_AT_POOL', 'POOL_AT_MAIN', 'MAIN_AT_MAIN')
ARMS = tuple(mode + '__' + q for mode in MODES for q in PLACEMENT)
PARKED = re.compile(r'\bparked\b', re.I)
BAD_MOTION = re.compile(r'\b(?:to the (?:left|right)|(?:left|right)ward|'
                        r'from the (?:left|right)|turn(?:ing|s)?|same direction|opposite direction)\b', re.I)


def canonical(text):
    tags = predicate(text)
    if not tags or BAD_MOTION.search(text):
        return None
    if 'parked' in tags or PARKED.search(text):
        tags = tags | {'parked'}
    kind = 1 if 'vehicle' in tags else 2
    if {'moving', 'stationary'} <= tags:
        return None
    return kind, tuple(sorted(tags - {'vehicle', 'person'}))


def design(groups):
    """Compute the exact ridge prediction matrix with zero self-group dependence."""
    factors = sorted({word for group in groups for word in group})
    x = np.asarray([[True, *[word in group for word in factors]] for group in groups], dtype=float)
    h = x @ np.linalg.solve(x.T @ x + np.diag([.1, *[1.] * len(factors)]), x.T)
    w = h / (1. - h.diagonal())[:, None]
    np.fill_diagonal(w, 0.)
    support = x[:, 1:].sum(0)
    learnable = (x[:, 1:].sum(1) > 0) & np.all((x[:, 1:] == 0) | ((support >= 3) & (support < len(x))), axis=1)
    return w, learnable


def prepare(texts):
    by_kind = defaultdict(lambda: defaultdict(list))
    for q, t in enumerate(texts):
        item = canonical(t)
        if item is not None:
            kind, key = item
            by_kind[kind][key].append(q)
    models = {}
    for kind, groups in by_kind.items():
        tags = sorted(groups)
        w, learned = design(tags)
        members = [np.asarray(groups[t], dtype=int) for t in tags]
        active = [i for i, v in enumerate(learned) if v]
        chosen = np.asarray(sorted(q for g in active for q in members[g]), dtype=int)
        belongs = {int(q): j for j in active for q in members[j]}
        # For query i, only its other surface phrasings enter ALIAS.
        aliases = {q: members[g][members[g] != q] for q, g in belongs.items()}
        models[kind] = dict(tags=tags, w=w, members=members, active=active, chosen=chosen,
                            belongs=belongs, aliases=aliases)
    return models


def decode(obs, types, models, raw, parent, protection, tapes):
    results = {mode + '__' + p: parent[p.split('_AT_')[1]].copy()
               for mode in MODES for p in PLACEMENT}
    cases = defaultdict(list)
    for s, book in tapes.items():
        for f, q, t, answer in book:
            cases[f, s].append((int(q), int(t), answer))
    feedback = {s: {kind: [Reliability() for _ in m['tags']] for kind, m in models.items()}
                for s in raw}
    stats = {s: Counter() for s in raw}
    forecasts = {s: [] for s in raw}

    for time, cols in gaze.by_frame(obs).items():
        current = {}
        for kind, model in models.items():
            cc = cols[types[cols] == kind]
            if len(cc) < 2 or not len(qs := model['chosen']):
                continue
            cc = cc[np.argsort(obs[cc, 1], kind='stable')]
            ids = obs[cc, 1]
            ref = np.ix_(qs, cc)
            here = model['belongs']
            group = np.asarray([here[q] for q in qs])
            paid = protection[ref]
            for side in raw:
                ranks = frame_ranks(raw[side][:, cc])
                m = np.stack([np.median(ranks[q], axis=0) for q in model['members']])
                estimate = np.clip((model['w'] @ m)[group], 0., 1.)
                alias = ranks[qs].copy()
                for i, q in enumerate(qs):
                    others = model['aliases'][q]
                    if len(others):
                        alias[i] = np.median(ranks[others], axis=0)
                source = ranks[qs]
                w = np.stack([np.array([feedback[side][kind][g].weight(t) for t in ids])
                              for g in model['active']])
                group_row = {g: i for i, g in enumerate(model['active'])}
                alpha = w[[group_row[g] for g in group]]
                blended = source + alpha * (estimate - source)
                methods = {
                    'NOW': source,
                    'ALIAS': .5 * (source + alias),
                    'FACTOR': .5 * (source + estimate),
                    'SHAM': .5 * (source + np.roll(estimate, 1, axis=1)),
                    'ADAPT': blended,
                }
                priority = .25 * parent[side][ref]
                for p in PLACEMENT:
                    source_side, count_side = p.split('_AT_')
                    if side != source_side:
                        continue
                    for mode, rank in methods.items():
                        result = pick(rank + priority, parent[count_side][ref], paid)
                        results[mode + '__' + p][ref] = result
                        np.testing.assert_array_equal(result.sum(1), parent[count_side][ref].sum(1))
                        np.testing.assert_array_equal(result[paid], parent[count_side][ref][paid])
                stats[side]['candidate_scores'] += int(source.size)
                # Store scores before reading any label from this frame.
                current[side, kind] = ({int(t): j for j, t in enumerate(ids)},
                                       {int(q): i for i, q in enumerate(qs)}, source, estimate, blended)

        for side in raw:
            for q, t, y in cases[time, side]:
                for kind, model in models.items():
                    if q not in model['belongs'] or (side, kind) not in current:
                        continue
                    col, row, p, a, b = current[side, kind]
                    if t not in col:
                        continue
                    i, j = row[q], col[t]
                    x, v, mixed = float(p[i,j]), float(a[i,j]), float(b[i,j])
                    if feedback[side][kind][model['belongs'][q]].update(t, x, v, y):
                        stats[side].update(used=1, raw_brier=(x-y)**2, factor_brier=(v-y)**2,
                                           adapt_brier=(mixed-y)**2)
                        forecasts[side].append([int(time), q, t, x, v, mixed, float(y)])
    return results, stats, forecasts


def contract():
    rng = np.random.RandomState(3)
    groups = [(), ('a',), ('b',), ('a','b'), ('a','c'), ('b','c')]
    w, valid = design(groups)
    assert valid.tolist() == [False, True, True, True, False, False]
    y = rng.rand(len(groups), 11)
    x = np.asarray([[1., *(float(t in g) for t in ('a','b','c'))] for g in groups])
    for i in range(len(groups)):
        keep = np.arange(len(groups)) != i
        fit = np.linalg.solve(x[keep].T @ x[keep] + np.diag([.1,1.,1.,1.]), x[keep].T @ y[keep])
        np.testing.assert_allclose((w @ y)[i], x[i] @ fit)
    before = (w @ y)[3].copy()
    y[3] = 4.
    np.testing.assert_array_equal((w @ y)[3], before)
    assert canonical('vehicle to the left of us') is None
    assert canonical('red parked cars') != canonical('stationary red cars')
    assert canonical('moving blue cars') == canonical('blue cars that are moving')
    print('PASS leave-entire-group exact ridge against direct fits and conservative phrase tests', flush=True)


def unit(item):
    guard = gaze.generation_guard()
    start = perf_counter()
    file, pin = item
    old, d, v, md, obs, types, _, raw, base, lock, tapes = prior.phase_inputs(file, pin)
    models = prepare([q['query_text'] for q in md['episodes']])
    masks, stats, seen = decode(obs, types, models, raw, base, lock, tapes)
    mid = (int(obs[0,0]) + int(obs[-1,0])) // 2
    short = obs[:,0] <= mid
    prefix, _, seen_old = decode(obs[short], types[short], models, {k:a[:,short] for k,a in raw.items()},
                                 {k:a[:,short] for k,a in base.items()}, lock[:,short],
                                 {k:[r for r in s if r[0]<=mid] for k,s in tapes.items()})
    for side in raw:
        assert seen_old[side] == [r for r in seen[side] if r[0] <= mid]
    root = OUT / 'units' / d / v
    root.mkdir(parents=True, exist_ok=True)
    tasks = {a: old['tasks'][a] for a in ('BASE','POOL')}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
    cache = {sha256(np.packbits(z).tobytes()).digest(): tasks[k] for k,z in (('BASE',base['MAIN']),('POOL',base['POOL']))}
    for name, mask in masks.items():
        np.testing.assert_array_equal(mask[:,short],prefix[name])
        digest = sha256(np.packbits(mask).tobytes()).digest()
        if digest not in cache:
            cache[digest] = compact.save_mask(root/name,md,mask.ravel(),card,name,tasks['BASE'])
        tasks[name] = cache[digest]
    support = {k: dict(groups=len(m['tags']), identified_groups=len(m['active']),
                       expressions=len(m['chosen']), design=[list(m['tags'][g]) for g in m['active']])
               for k,m in models.items()}
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={file:pin},audit=dict(
        support=support,ranks=stats,cost=old['audit']['cost'],seconds=perf_counter()-start)))


def generate():
    guard = gaze.generation_guard()
    contract()
    t = perf_counter()
    source = prior.prior.OUT/'before_GT.json'
    seal = read(source)
    assert not seal['GT_open_attempts'] and len(seal['units']) == 8
    with ProcessPoolExecutor(8) as pool:
        items = dict(pool.map(unit,sorted(seal['units'].items())))
    assert len(items) == 8 and not guard
    write(OUT/'before_GT.json',dict(units=items,sources={str(s):sha(s) for s in (source,PROTOCOL)},
          totals=dict(units=8,episodes=1724),seconds=perf_counter()-t,GT_open_attempts=0))
    print('SEALED', len(items), flush=True)


def evaluate():
    from scripts.a800_face_kitti_family_nuisance import single_video

    r = common.evaluate(OUT,methods=ARMS,expected_units=8)
    with ProcessPoolExecutor(8) as pool:
        splits = dict(pool.map(single_video,sorted(read(OUT/'before_GT.json')['units'].items())))
    main = r['metrics']['native']
    full, comparisons, cuts, edits, anchors = [], [], [], [], []
    gates = {}
    for direction, res in main.items():
        for k,v in res.items():
            full.append([direction,k,*[v[a] for a in ('HOTA','DetA','DetRe','AssA','IDF1','TP50','FP50','rows')]])
            cuts.extend([direction,k,c,x['HOTA']] for c,x in v['slices'].items())
        h = lambda a: res[a]['HOTA']
        for mode in MODES:
            target = h(mode+'__MAIN_AT_POOL')
            diff = [target-h('NOW__MAIN_AT_POOL'),target-h('ALIAS__MAIN_AT_POOL'),
                    target-h('SHAM__MAIN_AT_POOL'),target-h('POOL'),
                    h(mode+'__MAIN_AT_MAIN')-h(mode+'__POOL_AT_MAIN')]
            comparisons.append([direction,mode,*diff])
            if mode=='ADAPT':
                gates[direction] = diff[0]>=.15 and min(diff[1:])>0
            if mode!='NOW':
                label=mode+'__MAIN_AT_POOL'
                a = np.sum([x[label] for key,x in r['fixed_match_edits'].items() if key.split('/')[1]==direction],axis=0)
                edits.append([direction,mode,*a.tolist()])
    for name,a in r['audits'].items():
        for provider,s in a['ranks'].items():
            n = s.get('used',0)
            anchors.append([name,provider,sum(g['expressions'] for g in a['support'].values()),
                            s['candidate_scores'],n,*[s[k]/n if n else None for k in ('raw_brier','factor_brier','adapt_brier')],
                            *a['cost'][provider]])
    r.update(by_video=splits,fixed_comp=comparisons,gates=gates)
    write(REPORT.with_suffix('.json'),r)
    text = [
        '# KITTI 留整组成分排序的完整官评',
        f'晋级 {gates}。两方向各 4 个完整 KITTI DEV 视频，各 862 条表达。原框、ID、人数与已付费保护位均不变。'
        '生成 GT 打开为 0，因果前缀逐位一致。新增 GPU 与教师调用为 0。正式评测在密封后独立执行，复算误差 0.0。',
        table(['方向','配置','HOTA','DetA','DetRe','AssA','IDF1','TP50','FP50','行数'],full),
        table(['方向','排序','同 pooled 人数相对 NOW','相对 ALIAS','相对 SHAM',
               '相对 pooled','同主方法人数相对 pooled'],comparisons),
        table(['方向','配置','较正式名单增真','减真','增假','减假'],edits),
        table(['单元','供体','可用表达','候选评分数','教师核验','NOW Brier','FACTOR Brier','ADAPT Brier','原调用','原 token'],anchors),
        table(['方向','配置','切面','HOTA'],cuts),
        table(['视频',*next(iter(splits.values())).keys()],[[k,*v.values()] for k,v in splits.items()]),
        f'生成阶段 {r["generated_seconds"]:.2f} 秒，独立官评加真值归因 {r["eval_seconds"]:.2f} 秒。'
        '全量范围仍使用旧公开的实际成本。KITTI 只报告点估计。',
        '固定 pooled 数量时，递归因子比原排名略高，C2 仍低于循环错配，C5 的优势也很小。'
        '两向均低于同人数 pooled。既有目标域配平中，0013 的 pooled 使用更多视觉调用，本文保持原账本并逐视频列出成本。'
        '当前结果只检验属性成分能否从现有分数独立恢复。相邻研究涵盖属性与对象的条件相依性。 '
        '[Conditional Probability Framework](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_A_Conditional_Probability_Framework_for_Compositional_Zero-shot_Learning_ICCV_2025_paper.html)',
        f'[实验登记]({PROTOCOL.name})',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(gates,comparisons,flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
