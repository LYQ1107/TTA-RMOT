"""Probe vehicle facing, a visible proxy for relative driving direction."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import re

import numpy as np

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_kitti_categorical_clause as categorical
from scripts import a800_face_kitti_reference_line as probe
from scripts import a800_face_kitti_spatial_scope as parent
from scripts import a800_face_kitti_tracker_type as tracker
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_vehicle_heading_20261203'
OUT = probe.OUT.with_name(NAME)
gaze, read, write, sha = probe.gaze, probe.read, probe.write, probe.sha
ASK = ('JOINT', 'DIRECTION', 'FACING')
ARMS = (*ASK, 'REVERSED')
SAME = re.compile(r'\bsame[ -]+direction\b')
OPP = re.compile(r'\bopposite[ -]+direction\b')
UNSCOPED = re.compile(r'\b(?:behind|faster|slower|than|turn\w*|park\w*|not|neither|or|bike|'
                      r'trucks?|vans?|buses|suvs?|across)\b|\b(?:left|right)\s+of\b')
COLOR = re.compile(r'\b(?:white|black|silver|grey|gray|red|blue|green|yellow|brown|'
                   r'purple|light[ -]colou?red|dark[ -]colou?red|light|dark)\b')


def scope(text):
    text = text.lower()
    same, opposite = bool(SAME.search(text)), bool(OPP.search(text))
    info = parse_v4_query_semantics([text])[0]
    if same == opposite or info['ent'] != 1 or UNSCOPED.search(text):
        return None
    colors = set(COLOR.findall(text))
    if len(colors) > 1:
        return None
    name = 'vehicle'
    if colors:
        color = next(iter(colors))
        color = {'light': 'light-colored', 'dark': 'dark-colored'}.get(color, color)
        name = f'{color} {name}'
    if info['side']:
        location = parse(text)
        if not location or location[1] != 'location':
            return None
        name += f' on the {location[0]} side of Image 1'
    return int(same), name


def select(video, obs, types, queries):
    axes = defaultdict(list)
    for query in queries:
        item = scope(query['query_text'])
        if item is not None:
            side, residual = item
            axes[side].append((query, residual))
    if set(axes) != {0, 1}:
        return [], {a: len(v) for a, v in axes.items()}
    frames = {t: ix[types[ix] == 1] for t, ix in gaze.by_frame(obs).items()}
    times = np.linspace(obs[0, 0], obs[-1, 0] + 1, 21)
    candidates = []
    cross = {a: {b: [x for x in q if (x[1] != 'vehicle') == b] for b in (False, True)}
             for a, q in axes.items()}
    for s, (start, stop) in enumerate(zip(times[:-1], times[1:], strict=True)):
        available = [t for t, idx in frames.items() if start <= t < stop and len(idx) >= 2]
        if not available:
            continue
        f = min(available, key=lambda t: (abs(t - .5 * (start + stop)), t))
        tracks = sorted(map(int, obs[frames[f], 1]))
        for desired in (0, 1):
            pool = cross[desired][bool((s + desired) % 2)] or axes[desired]
            query, residual = min(pool, key=lambda item: probe.digest(video, f, desired, item[0]['query_id']))
            candidates.append(dict(frame=int(f), query=query, residual=residual, side=desired, tracks=tracks))
    return candidates, {a: len(v) for a, v in axes.items()}


def question(arm, row, images, prompt, info, teacher):
    if arm == 'JOINT':
        return images, prompt
    name = row['residual']
    common = f'The boxed object matches this description: {name}.'
    posneg = ('It is driving in the opposite direction to the camera vehicle.',
              'It is driving in the same direction as the camera vehicle.')
    fwdback = ('Its front, such as the grille and headlights, clearly faces the camera.',
               'Its rear, such as taillights and the trunk, clearly faces the camera.')
    states = (tuple(f'{common} {p}' for p in (posneg if arm == 'DIRECTION' else fwdback))
              + (f'{common} The orientation is unclear, side-on, or there is clear evidence it is parked.',
                 'The boxed object does not match the description.'))
    order = categorical.permutation(row['frame'], row['query']['query_id'])
    choices = ' '.join(f'{key}. {states[i]}' for key, i in zip(categorical.LETTERS, order, strict=True))
    return images, f'{categorical.HEADER} {choices} Answer with one letter only.'


def contract():
    assert scope('red cars moving in the opposite direction on the left') == (0, 'red vehicle on the left side of Image 1')
    assert scope('white cars travelling in the same direction') == (1, 'white vehicle')
    assert scope('white cars faster than us in the same direction') is None
    assert scope('cars to the left of those in the opposite direction') is None
    toy = dict(query=dict(query_id='a'), frame=1, residual='red vehicle')
    marks = ['periphery', 'fovea']
    x, p = question('FACING', toy, marks, '', None, None)
    assert x is marks and 'grille and headlights' in p and 'taillights' in p
    print('PASS direction scope, color/side preservation, and identical visual input', flush=True)


def plan():
    guard = gaze.generation_guard()
    contract()
    source = parent.source.official_parent.OUT / 'comparison_plan.json'
    cases, survey = {}, {}
    for job in read(source)['rows']:
        case = job['case']
        if case['pair'] != 'C2':
            continue
        v = case['evaluated_video']
        path = Path(case['temporal_queries'])
        assert sha(path) == case['temporal_queries_sha256']
        bank = gaze.subset_metadata(probe.TARGET, v)['videos'][v]
        lists, n = select(v, np.asarray(bank['observations']), tracker.typed_candidates(bank)[0],
                          read(path)['queries'])
        survey[v] = n
        if lists:
            cases[v] = dict(lists=lists, source=sha(path))
    assert len(survey) == 4 and len(cases) >= 2 and not guard
    write(OUT / 'plan.json', dict(cases=cases, survey=survey, source=sha(source), GT_open_attempts=0))
    print('PLAN', {v: (len(x['lists']), sum(len(q['tracks']) for q in x['lists'])) for v, x in cases.items()},
          'LEXICAL', survey, flush=True)


def worker(video):
    probe.worker(video, output=OUT, arms=ASK, render=question, observe=categorical.observe)


def assess():
    from scripts.a800_face_proxy_risk import truth
    p = OUT / 'before_GT.json'
    seal = read(p)
    assert seal['plan'] == sha(OUT / 'plan.json') and not seal['GT_open_attempts']
    original = parent.source.official_parent.OUT / 'comparison_plan.json'
    plan = read(OUT / 'plan.json')
    assert plan['source'] == sha(original)
    base = read(original)['rows']
    all_panels, panels, cost = [], {}, {}
    for v, fingerprint in seal['pins'].items():
        root = OUT / v
        assert sha(root / 'sealed.json') == fingerprint
        row = read(root / 'sealed.json')
        assert not row['GT_open_attempts'] and sha(root / 'scores.json') == row['scores_sha']
        cost[v] = dict(rows=row['rows'], GPU=row['physical_gpu'], costs=row['costs'])
        assert len({x['samples'] for x in row['costs'].values()}) == 1
        assert len({x['tokens'] for x in row['costs'].values()}) == 1
        donors = {}
        for d in ('C2', 'C5'):
            job = next(j for j in base if (j['case']['pair'], j['case']['evaluated_video']) == (d, v))
            _, _, md, donors[d] = parent.formal(job)
        gt = truth(md, probe.TARGET, v)
        obs = md['videos'][v]['observations']
        ids = {tuple(key): i for i, key in enumerate(obs)}
        queries = {q['expression_id']: i for i, q in enumerate(md['episodes'])}
        groups = defaultdict(list)
        for a in read(root / 'scores.json'):
            assert max(a['causal_frames']) <= a['frame_id']
            assert len({v['visual'] for v in a['arms'].values()}) == 1
            groups[a['frame_id'], a['query_id']].append(a)
        target = []
        for (t, query), entries in groups.items():
            ix = [ids[t, r['track_id']] for r in entries]
            q = queries[query]
            side = entries[0]['side']
            a, b = (categorical.reorder([x['arms'][name]['logits'] for x in entries], t, query)
                    for name in ('DIRECTION', 'FACING'))
            prob = dict(JOINT=np.asarray([x['arms']['JOINT']['prob'] for x in entries]),
                        DIRECTION=a[:, side] + .5 * a[:, 2], FACING=b[:, side] + .5 * b[:, 2],
                        REVERSED=b[:, 1 - side] + .5 * b[:, 2])
            target.append(dict(track_ids=[x['track_id'] for x in entries], truth=gt[q, ix], prob=prob,
                               counts={d: int(x[q, ix].sum()) for d, x in donors.items()},
                               direction='same' if side else 'opposite'))
        panels[v] = target
        all_panels.extend(target)
    groups = {'ALL': all_panels, **panels}
    groups.update({s: [p for p in all_panels if p['direction'] == s] for s in ('same', 'opposite')})
    metrics = {label: probe.metrics(value, ARMS) for label, value in groups.items()}
    overall = metrics['ALL']
    match = overall['FACING']
    passes = all(match['Brier'] < overall[ref]['Brier'] and all(
        match['matches'][d] > overall[ref]['matches'][d] for d in ('C2', 'C5'))
                 for ref in ('JOINT', 'DIRECTION', 'REVERSED')) and match['FP'] <= overall['JOINT']['FP']
    rows = [[label, arm, a['Brier'], a['macro_AUC'], a['TP'], a['FP'], a['FN'],
             a['matches']['C2'], a['matches']['C5']] for label, v in metrics.items() for arm, a in v.items()]
    write(PUBLIC / (NAME + '.json'), dict(seal=sha(p), passed=passes, costs=cost,
          survey=plan['survey'], results=metrics, lists={g: len(v) for g, v in groups.items()}))
    (PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# KITTI 冻结教师的车辆车头与车尾方向证据',
        f'晋级判据为 {passes}。支持录像为 {list(panels)}，其余录像的词法筛查写入机器表。'
        '三个真实询问臂逐地址双视野像素、视觉 token 和批次相同，问答先封存。',
        table(['切面', '读出', 'Brier', '名单 AUROC', 'TP', 'FP', 'FN', 'C2 固定人数命中', 'C5 固定人数命中'], rows),
        table(['片段', 'GPU', '读出', '调用', '视觉 token', '前向秒', '读出与前向秒'],
              [[v, x['GPU'], arm, a['samples'], a['tokens'], a['forward'], a['wall']]
               for v, x in cost.items() for arm, a in x['costs'].items()]),
        '朝向相反是同一份真实答复的机制对照。生成读取 GT 0 次。该实验报告真匹配与排序，'
        '完整 RMOT HOTA 保持已封存的正式六向值。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    )) + '\n')
    print('RESULT', passes, overall, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'worker', 'launch', 'assess'))
    parser.add_argument('video', nargs='?')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.video)
    elif args.action == 'launch':
        probe.launch(output=OUT, module='scripts.a800_face_kitti_vehicle_heading',
                     expected=len(read(OUT / 'plan.json')['cases']))
    else:
        globals()[args.action]()
