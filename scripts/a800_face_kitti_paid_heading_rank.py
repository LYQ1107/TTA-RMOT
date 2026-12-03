"""Replay facing evidence at the original paid opposite-direction addresses."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_vehicle_heading as heading
from scripts import a800_face_kitti_categorical_clause as categorical
from scripts import a800_face_kitti_local_parallax as local
from scripts import a800_face_kitti_reference_line as probe
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_paid_heading_rank_20261203'
OUT = heading.OUT.with_name(NAME)
gaze, read, sha, write = heading.gaze, heading.read, heading.sha, heading.write
ARMS = ('JOINT_FIXED', 'FACING_FIXED', 'FACING_EDIT')
KEYS = ('frame_id', 'query_id', 'track_id')
ASK = ('JOINT', 'FACING')


def jobs():
    source = heading.parent.source.official_parent.OUT / 'comparison_plan.json'
    units = [j for j in read(source)['rows'] if j['case']['pair'] in ('C2', 'C5')]
    assert len(units) == 8
    return source, units


def plan():
    guard = gaze.generation_guard()
    source, units = jobs()
    supported = defaultdict(dict)
    refs = {}
    for job in units:
        c = job['case']
        d, v = c['pair'], c['evaluated_video']
        path = Path(c['temporal_queries'])
        assert sha(path) == c['temporal_queries_sha256']
        queries = {x['query_id']: x for x in read(path)['queries']}
        book = Path(job['book'])
        ref = job['inputs'][str(book)]
        assert sha(book) == ref
        selected = 0
        for row in read(book):
            q = queries[row['query_id']]
            use = heading.scope(q['query_text'])
            if use is None or use[0] != 0:
                continue
            f, name, track = (row[k] for k in KEYS)
            entry = supported[v].setdefault((f, name), dict(frame=f, query=q, side=0,
                                                            residual=use[1], requests={}))
            k = entry['requests'].setdefault(str(track), {})
            k[d] = dict(key=row['key'], causal_frames=row['causal_frames'])
            selected += 1
        refs[f'{d}/{v}'] = dict(book=str(book), sha=ref, selected=selected, calls=job['calls'])
    cases = {}
    for v, rows in sorted(supported.items()):
        entries = [dict(x, tracks=sorted(map(int, x['requests']))) for _, x in sorted(rows.items())]
        cases[v] = dict(lists=entries)
    assert sum(z['selected'] for z in refs.values()) == 173 and not guard
    write(OUT / 'plan.json', dict(cases=cases, books=refs, source=sha(source), GT_open_attempts=0))
    print('PLAN', {v: sum(len(x['tracks']) for x in z['lists']) for v, z in cases.items()}, flush=True)


def worker(v):
    probe.worker(v, output=OUT, arms=ASK, render=heading.question, observe=categorical.observe)


def read_tape(v, d):
    before = read(OUT / 'before_GT.json')
    ref = OUT / 'plan.json'
    assert not before['GT_open_attempts'] and sha(ref) == before['plan']
    record = read(ref)
    if v not in before['pins']:
        assert record['books'][f'{d}/{v}']['selected'] == 0
        return [], {}
    file = OUT / v / 'sealed.json'
    assert sha(file) == before['pins'][v]
    z = read(file)
    p = file.with_name('scores.json')
    assert not z['GT_open_attempts'] and sha(p) == z['scores_sha']
    intended = {(r['frame'], r['query']['query_id'], int(tr)): by[d]
                for r in record['cases'][v]['lists'] for tr, by in r['requests'].items() if d in by}
    tape = []
    audit = defaultdict(int)
    for entry in read(p):
        key = tuple(entry[n] for n in KEYS)
        if key not in intended:
            continue
        saved = intended[key]
        audit['requested'] += 1
        if entry['key'] != saved['key'] or entry['causal_frames'] != saved['causal_frames']:
            audit['different_original_key_or_frames'] += 1
            continue
        a, b = (entry['arms'][n] for n in ASK)
        assert a['visual'] == b['visual'] and a['tokens'] == b['tokens']
        f = categorical.reorder(b['logits'], key[0], key[1])
        direct = int(a['prob'] > .5) - int(a['prob'] < .5)
        facing = int(f[0] > .5) - int(f[1] > .5)
        tape.append((*key, direct, facing))
        audit['local_visual_tokens'] += a['tokens']
        audit['accepted'] += 1
    assert audit['requested'] == len(intended)
    return tape, dict(audit)


def edit(obs, native, order, tape, sides, membership, types):
    events = defaultdict(list)
    for t, q, tr, direct, facing in tape:
        events[t].append((q, tr, direct, facing))
    prev, last = set(), None
    live = {}
    out = {a: native.copy() for a in ARMS}
    for frame, ix in gaze.by_frame(obs).items():
        index = {int(tr): j for j, tr in enumerate(obs[ix, 1]) if types[ix[j]] == 1}
        continuing = prev & index.keys() if last == frame - 1 else set()
        live = {key: value for key, value in live.items() if key[1] in continuing
                and frame - value[0] <= 10 and
                (not membership[key[0]] or sides[ix[index[key[1]]]] != -membership[key[0]])}
        prev, last = set(index), frame
        for q, tr, direct, facing in events.get(frame, ()):
            if tr in index and (not membership[q] or membership[q] == sides[ix[index[tr]]]):
                live[q, tr] = (frame, direct, facing)
        bits = defaultdict(list)
        for (q, tr), (_, d, f) in live.items():
            col = ix[index[tr]]
            if not membership[q] or membership[q] == sides[col]:
                bits[q].append((index[tr], d, f))
        for q, evidence in bits.items():
            mat = np.asarray(evidence)
            allowed = (types[ix] == 1) & ((sides[ix] == membership[q]) if membership[q] else True)
            pool = np.flatnonzero(allowed)
            mask = native[q, ix]
            rank = (np.argsort(np.argsort(order[q, ix], kind='stable'), kind='stable') + .5) / len(ix)
            fixed = rank + mask
            for key, votes in (('JOINT_FIXED', mat[:, 1]), ('FACING_FIXED', mat[:, 2])):
                s = fixed.copy()
                s[mat[:, 0]] += 2. * votes
                top = pool[np.argsort(-s[pool], kind='stable')[:int(mask[pool].sum())]]
                out[key][q, ix[pool]] = False
                out[key][q, ix[top]] = True
            yes, no = mat[:, 2] == 1, mat[:, 2] == -1
            out['FACING_EDIT'][q, ix[mat[yes, 0]]] = True
            out['FACING_EDIT'][q, ix[mat[no, 0]]] = False
    return out


def contract():
    obs = np.array([[0, 1], [0, 2], [1, 1], [1, 2], [3, 1], [3, 2]])
    native = np.array([[True, False] * 3])
    rank = np.zeros(native.shape)
    x = edit(obs, native, rank, [(0, 0, 2, -1, 1)], np.ones(6, int), [1], np.ones(6, int))
    np.testing.assert_array_equal(x['JOINT_FIXED'], native)
    np.testing.assert_array_equal(x['FACING_FIXED'], [[False, True, False, True, True, False]])
    print('PASS fixed cardinality and expiration over a missed frame', flush=True)


def replay(job):
    guard = gaze.generation_guard()
    d, v, meta, base = heading.parent.formal(job)
    tape, audit = read_tape(v, d)
    ids = {e['expression_id']: i for i, e in enumerate(meta['episodes'])}
    tasks = {'BASE': dict(job['formal'], method='BASE')}
    pins = {'BASE': job['formal_sha']}
    changes = {}
    if not tape:
        assert not guard
        return dict(tasks=tasks, pins=pins, audit=audit, changes=changes, GT_open_attempts=0)
    bank = meta['videos'][v]
    obs = np.asarray(bank['observations'])
    types = heading.tracker.typed_candidates(bank)[0]
    box = np.asarray([l.split(',')[2:6] for l in bank['lines']], float)
    with Image.open(Path(bank['image_root']) / f'{obs[0, 0]:06d}.png') as image:
        mid = image.width / 2
    sides = np.where(box[:, 0] + box[:, 2] <= mid, -1, np.where(box[:, 0] >= mid, 1, 0))
    membership = np.zeros(len(ids), int)
    for e in meta['episodes']:
        location = parse(e['query_text'])
        if location and heading.scope(e['query_text']) is not None:
            membership[ids[e['expression_id']]] = -1 if location[0] == 'left' else 1
    tape = [(t, ids[q], k, a, b) for t, q, k, a, b in tape]
    model, target = gaze.PAIRS[d]
    anchor = gaze.margin_bank(target, model)
    globally = [e for e in gaze.metadata(target)['episodes'] if e['video_id'] == v]
    assert [e['expression_id'] for e in globally] == list(ids)
    order = np.stack([anchor[e['start']:e['stop']] for e in globally])
    assert order.shape == base.shape and np.isfinite(order).all()
    output = edit(obs, base, order, tape, sides, membership, types)
    cutoff = (int(obs[0, 0]) + int(obs[-1, 0])) // 2
    keep = obs[:, 0] <= cutoff
    short = edit(obs[keep], base[:, keep], order[:, keep], [x for x in tape if x[0] <= cutoff],
                 sides[keep], membership, types[keep])
    protected = sorted(set(range(len(ids))) - {q for _, q, *_ in tape})
    for key, x in output.items():
        np.testing.assert_array_equal(x[:, keep], short[key])
        np.testing.assert_array_equal(x[protected], base[protected])
        if key.endswith('FIXED'):
            for ix in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(x[:, ix].sum(1), base[:, ix].sum(1))
        dest = OUT / 'runs' / d / v / key
        gaze.seal_mask(dest, meta, x.ravel(), target=target, model=model, method=key, GT_open_attempts=0)
        tasks[key] = dict(pair=d, video=v, folder=str(dest), method=key)
        pins[key] = sha(dest / 'predictions_seal.json')
        changes[key] = [int((x & ~base).sum()), int((base & ~x).sum())]
    assert not guard
    return dict(tasks=tasks, pins=pins, audit=audit, changes=changes, GT_open_attempts=0)


def predictions():
    guard = gaze.generation_guard()
    contract()
    source, units = jobs()
    with ProcessPoolExecutor(8) as pool:
        records = list(pool.map(replay, units))
    assert not guard
    write(OUT / 'prediction_seal.json', dict(videos=records, source=sha(source),
          reply_source=sha(OUT / 'before_GT.json'), GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    path = OUT / 'prediction_seal.json'
    z = read(path)
    assert not z['GT_open_attempts'] and z['reply_source'] == sha(OUT / 'before_GT.json')
    jobs = []
    for v in z['videos']:
        assert not v['GT_open_attempts']
        for k, t in v['tasks'].items():
            dest = Path(t['folder'])
            assert sha(dest / 'predictions_seal.json') == v['pins'][k]
            if k != 'BASE':
                jobs.append(t)
    official = evaluate_many(jobs, max_workers=12, use_cache=False) if jobs else {}
    official_files = {}
    for job in jobs:
        p = Path(job['folder']) / 'official_completion.json'
        state = read(p)
        assert state['status'] == 'PASS' and state['detailed_sha256'] == sha(p.parent / 'results/pedestrian_detailed.csv')
        assert state['prediction_seal_sha256'] == sha(p.parent / 'predictions_seal.json')
        official_files[str(p)] = sha(p)
    write(OUT / 'prediction_official.json', dict(source=sha(path), receipts=official_files))
    videos = {v['tasks']['BASE']['video'] for v in z['videos']}
    selector = {v: {e['expression_id']: ['opposite'] if (heading.scope(e['query_text']) or (None,))[0] == 0 else []
                    for e in gaze.subset_metadata(probe.TARGET, v)['episodes']} for v in videos}
    rows, states, costs = [], {}, []
    for d in ('C2', 'C5'):
        units = [r for r in z['videos'] if r['tasks']['BASE']['pair'] == d]
        values = {}
        for k in ('BASE', *ARMS):
            tasks = [r['tasks'].get(k, r['tasks']['BASE']) for r in units]
            a, _, e = result(tasks)
            assert e == 0 and len(tasks) == 4
            sub = local.foreground.slices(tasks, selector)['opposite']
            values[k] = dict(a, opposite=sub)
            rows.append([d, k, a['HOTA'], sub['HOTA'], a['AssA'], a['DetA'], a['TP50'], a['FP50']])
        primary = values['FACING_FIXED']
        passed = (all(primary['HOTA'] > values[a]['HOTA'] and primary['opposite']['HOTA'] >
                      values[a]['opposite']['HOTA'] for a in ('BASE', 'JOINT_FIXED'))
                  and primary['AssA'] >= values['BASE']['AssA'])
        states[d] = dict(scores=values, passed=passed)
        for r in units:
            a = r['audit']
            costs.append([d, r['tasks']['BASE']['video'], a.get('requested', 0), a.get('accepted', 0),
                          a.get('local_visual_tokens', 0)])
    write(PUBLIC / (NAME + '.json'), dict(predictions=sha(path), official=official, scores=states,
                                         unchanged_baseline_count=24 - len(jobs), costs=costs))
    (PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# KITTI 原问时钟反向车的全视频复评',
        f'两向晋级为 { {d: r["passed"] for d, r in states.items()} }。'
        f'两方向的四个视频全部纳入，{len(jobs)} 套新名单先封存再独立官评。'
        '没有反向语句或有效证据的单元引用原名单。生成 GT 打开为零，官评复算误差 0。',
        table(['方向', '读出', 'HOTA', '反向句 HOTA', 'AssA', 'DetA', 'TP50', 'FP50'], rows),
        table(['方向', '视频', '计划原槽', '原请求键/历史相同的槽', '每臂视觉 token'], costs),
        '各原槽重新获取两个同像素反事实。单个部署臂替换原答复，保留逐视频调用量。'
        '本轮未回写正式六向，也未作全原图冷启动。 [预登记](face_kitti_paid_heading_rank_20261203_PROTOCOL.md)',
    )) + '\n')
    print('RESULT', {d: r['passed'] for d, r in states.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'worker', 'launch', 'predictions', 'report'))
    parser.add_argument('video', nargs='?')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.video)
    elif args.action == 'launch':
        probe.launch(output=OUT, module='scripts.a800_face_kitti_paid_heading_rank', expected=2)
    else:
        globals()[args.action]()
