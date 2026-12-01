"""Compare separated, repeated, and other-track support with a single strong answer."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logit

from scripts.a800_face_dance_compatibility import OUT as COMPAT
from scripts.a800_face_dance_early_presence import DIRECTIONS, NAME as PARENT_NAME, OUT as PARENT
from scripts.a800_face_generic_reassign import EDGE
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_team_six_direction import NAME as SIX
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, official_part, read,
    seal_mask, subset_metadata, verify_predictions,
)

NAME = 'face_dance_repeat_20261202'
OUT = PARENT.parent / NAME
CONTROLS = ('BASE', 'ANCHOR')
NEW = ('REPEAT_ANY', 'SEPARATED', 'OTHER_TRACK')
ARMS = (*CONTROLS, *NEW)
STRONG_ODDS = logit(.9)


def decisions(base, obs, stream):
    """Combine at most one earlier real answer with the latest on each track."""
    frame_rows = defaultdict(list)
    run_start = {}
    segment = {}
    for row, (t, track) in enumerate(obs):
        t, track = int(t), int(track)
        frame_rows[t].append(row)
        start, end = run_start.get(track, (t, t))
        run_start[track] = (t if t > end + 1 else start, t)
        segment[t, track] = run_start[track][0]
    latest, history = {}, defaultdict(list)
    outputs = {method: base.copy() for method in ARMS}
    gates = np.zeros((len(ARMS), len(base)), bool)
    costs = Counter()
    for t, cols in sorted(frame_rows.items()):
        if t in stream:
            for q, track, p, sources in stream[t]:
                k = (q, track)
                item = (t, p, frozenset(sources), segment[t, track])
                if k in latest:
                    history[k].append(latest[k])
                latest[k] = item
            gates.fill(False)
            for (q, track), (now, prob, src, run) in latest.items():
                if prob <= .5:
                    continue
                gates[0, q] = True
                if prob > .9:
                    gates[1:, q] = True
                    continue
                log_odds = logit(prob)
                for old, p, old_src, old_run in history[q, track]:
                    if p <= .5 or old_run != run or log_odds + logit(p) <= STRONG_ODDS:
                        continue
                    gates[2, q] = True
                    if now - old >= 10 and src.isdisjoint(old_src):
                        gates[3, q] = True
                for (q2, other), (old, p, old_src, _) in latest.items():
                    if (q2 == q and other != track and now - old >= 10
                        and p > .5 and src.isdisjoint(old_src) and log_odds + logit(p) > STRONG_ODDS):
                        gates[4, q] = True
                        break
        for i, (method, z) in enumerate(zip(ARMS, gates, strict=True)):
            outputs[method][:, cols] &= z[:, None]
            if i > 1:
                costs[method] += int((z & ~gates[1]).sum())
    return outputs, costs


def contract():
    obs = np.array([[t, track] for t in range(1, 15) for track in (1, 2) if (t, track) != (7, 2)])
    base = np.ones((3, len(obs)), bool)
    s = {1:[(0, 1, .8, (1,)), (1, 2, .8, (1,)), (2, 1, .8, (1,))],
         11:[(0, 1, .8, (10, 11)), (1, 2, .8, (11,)), (2, 2, .8, (11,))],
         14:[(0, 1, .2, (13, 14))]}
    z, _ = decisions(base, obs, s)
    t11 = obs[:, 0] == 11
    assert not z['ANCHOR'].any()
    assert z['SEPARATED'][:, t11].all(1).tolist() == [True, False, False]
    assert z['OTHER_TRACK'][:, t11].all(1).tolist() == [False, False, True]
    assert not z['SEPARATED'][0, obs[:, 0] >= 14].any()
    assert not z['SEPARATED'][0, obs[:, 0] < 11].any()
    overlapping = dict(s)
    overlapping[11] = [(0, 1, .8, (1, 11))]
    alt, _ = decisions(base, obs, overlapping)
    assert alt['REPEAT_ANY'][0, t11].all() and not alt['SEPARATED'][0, t11].any()


def unit(case):
    guard = generation_guard()
    d, v = case['pair'], case['evaluated_video']
    root, compat = PARENT / d / v, COMPAT / d / v
    receipt = read(root/'sealed.json')
    cref = read(compat/'sealed.json')
    assert not receipt['gt'] and not cref['gt']
    assert file_sha(root/'sealed.json') == read(PARENT/'before_GT.json')['units'][str(root)]
    assert file_sha(compat/'sealed.json') == read(COMPAT/'before_GT.json')['units'][str(compat)]
    ref = dict(next(t for t in receipt['tasks'] if t['method']=='AFFIRMATIVE'), method='BASE')
    anchor = dict(next(t for t in cref['tasks'] if t['method']=='RAW_9TO1'), method='ANCHOR')
    assert file_sha(Path(anchor['folder'])/'predictions_seal.json') == cref['pins']['RAW_9TO1']
    md = subset_metadata('Dance', v)
    obs = np.asarray(md['videos'][v]['observations'])
    index = {item['expression_id']:i for i, item in enumerate(md['episodes'])}
    source = EDGE / 'RSI' / d / v / 'actions.json'
    assert file_sha(source) == receipt['source'] == cref['answers']
    stream = defaultdict(list)
    for a in read(source):
        t = int(a['frame_id'])
        sources = a['causal_frames']
        assert max(sources) <= t
        stream[t].append((index[a['query_id']], int(a['track_id']), a['probability'], sources))
    assert sum(map(len,stream.values())) == receipt['calls']
    roster = mask_from_seal(Path(receipt['base']['folder']), md)
    start = perf_counter()
    z, counts = decisions(roster, obs, stream)
    seconds = perf_counter() - start
    np.testing.assert_array_equal(z['BASE'], mask_from_seal(Path(ref['folder']), md))
    np.testing.assert_array_equal(z['ANCHOR'], mask_from_seal(Path(anchor['folder']), md))
    cutoff = (obs[-1,0] + obs[0,0]) // 2
    keep = obs[:,0] <= cutoff
    sz, _ = decisions(roster[:,keep], obs[keep], {t:r for t,r in stream.items() if t<=cutoff})
    dest = OUT / d / v
    tasks = []
    for m in ARMS:
        assert np.array_equal(z[m][:,keep], sz[m])
        assert not np.any(z[m] & ~z['BASE'])
        if m in CONTROLS:
            continue
        assert not np.any(z['ANCHOR'] & ~z[m])
        if m == 'SEPARATED':
            assert not np.any(z[m] & ~z['REPEAT_ANY'])
        path = dest / m
        seal_mask(path, md, z[m].ravel(), target='Dance', model=PAIRS[d][0], method=m,
                  GT_open_attempts=len(guard))
        verify_predictions(path)
        tasks.append(dict(pair=d, video=v, method=m, folder=str(path)))
    assert not guard
    atomic_json(dest/'sealed.json', dict(gt=0, reused=[ref,anchor], tasks=tasks, counts=counts,
        calls=receipt['calls'], seconds=seconds, answers=receipt['source'],
        pins={q['method']:file_sha(Path(q['folder'])/'predictions_seal.json') for q in tasks}))
    return str(dest), file_sha(dest/'sealed.json'), tasks


def generate():
    contract()
    cases = [v for v in cohort('full') if v['pair'] in DIRECTIONS]
    assert len(cases) == 50
    with ProcessPoolExecutor(12) as pool:
        batches = list(pool.map(unit, cases))
    atomic_json(OUT/'before_GT.json', dict(gt=0, units={p:h for p,h,_ in batches},
         tasks=[t for _,_,items in batches for t in items],
         parents={str(d):file_sha(d/'before_GT.json') for d in (PARENT, COMPAT)}))
    print('sealed', len(batches), 'units', flush=True)


def report():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_proxy_risk import truth
    from scripts.analyze_pf_full_offline import load_eval_gt

    f = OUT/'before_GT.json'
    meta = read(f)
    assert not meta['gt'] and file_sha(f) == read(OUT/'official.json')['seal']
    assert all(file_sha(Path(d)/'before_GT.json') == h for d,h in meta['parents'].items())
    bank, costs, counts, labels = defaultdict(dict), defaultdict(Counter), defaultdict(Counter), {}
    for name, sha in meta['units'].items():
        path = Path(name)
        d,v = path.parts[-2:]
        assert file_sha(path/'sealed.json') == sha
        r = read(path/'sealed.json')
        assert not r['gt']
        costs[d].update(r['counts'])
        costs[d].update(calls=r['calls'], decision_CPU_seconds=r['seconds'])
        md = subset_metadata('Dance', v)
        if v not in labels:
            y = truth(md,'Dance',v)
            p = np.array([bool(load_eval_gt(gt_root('Dance'),v,e['expression_id'])) for e in md['episodes']])
            labels[v] = p,y
        p,y = labels[v]
        bank[d][v] = {m['method']: m for m in [*r['reused'],*r['tasks']]}
        for m,t in bank[d][v].items():
            if m in NEW:
                assert r['pins'][m] == file_sha(Path(t['folder'])/'predictions_seal.json')
            q = mask_from_seal(Path(t['folder']), md)
            counts[d,m].update(present_total=int(p.sum()), present=int((q.any(1)&p).sum()),
               empty=int((q.any(1)&~p).sum()), empty_rows=int(q[~p].sum()), matched=int((q & y).sum()),
               unmatched=int((q & ~y).sum()))
    rows, subset, comparisons, passed = [], [], [], {}
    for d,clips in sorted(bank.items()):
        assert len(clips) == 25 and costs[d]['calls'] == 883
        stats = {v:{m:official([a]) for m,a in dirs.items()} for v,dirs in clips.items()}
        for m in ARMS:
            z = metrics([clip[m] for clip in clips.values()])
            c = counts[d,m]
            assert c['present_total'] == 40
            subset.append([d,m,*[c[k] for k in ('present','empty','empty_rows','matched','unmatched')]])
            vs = {b:intervals(stats,m,b,False) for b in ('BASE','ANCHOR','REPEAT_ANY')}
            main = vs['BASE']
            rows.append([d,m,*[z[k] for k in ('HOTA','DetA','AssA','IDF1')],main['delta'],ci(main['ci95'])])
            if m in NEW:
                comparisons.append(dict(direction=d,method=m,comparisons=vs))
            if m == 'SEPARATED':
                passed[d] = bool(main['delta'] >= .25 and main['ci95'][0] > 0
                    and all(vs[x]['delta']>0 for x in ('ANCHOR','REPEAT_ANY'))
                    and c['present'] >= counts[d,'BASE']['present']-2)
    total = []
    if all(passed.values()):
        six = read(PUBLIC/(SIX+'.json'))['six_direction_sources']
        earlier = {a[0]:a for a in read(PUBLIC/(PARENT_NAME+'.json'))['full']}
        coverage = Counter()
        for d,t in sorted(six.items()):
            if d in DIRECTIONS:
                t = [c['SEPARATED'] for c in bank[d].values()]
            coverage.update(units=len(t), expressions=sum(read(Path(x['folder'])/'predictions_seal.json')['episode_count'] for x in t))
            h = metrics(t)['HOTA']
            b = earlier[d]
            total.append([d,h,h-b[2],h-b[4],h-b[6],h-b[8]])
        assert coverage=={'units':148,'expressions':3506}
        total.append(['六方向等权',*np.array([x[1:] for x in total]).mean(0).tolist()])
    comp = [[a['direction'],a['method'],b,z['delta'],ci(z['ci95'])]
            for a in comparisons for b,z in a['comparisons'].items() if b!='BASE']
    print(rows, passed, total, flush=True)
    lines = [
        '# 同一笔预算下的 Dance 跨时间证据复核',
        '每个方向 25 个原始视频、425 条查询。BASE 与正式门控逐行一致，ANCHOR 与旧 9:1 诊断逐行一致。封存后独立官方评分。前半段独立重放逐行一致。新增教师调用、GPU、生成期 GT 打开和未来帧均为零。两个方向均为 DEV。',
        table(['方向','方式','HOTA','DetA','AssA','IDF1','相对 BASE','95% 原视频聚类区间'], rows),
        table(['方向','方式','有目标有输出/40','空句有输出','空句预测行','固定候选匹配行','无匹配行'], subset),
        table(['方向','方式','参照','HOTA 差值','区间'],comp),
        table(['方向','原调用量','处理累计秒','相对 ANCHOR 多开的查询–帧 SEPARATED','REPEAT_ANY','OTHER_TRACK'],
              [[d,z['calls'],z['decision_CPU_seconds'],*[z[m] for m in ('SEPARATED','REPEAT_ANY','OTHER_TRACK')]]
                for d,z in sorted(costs.items())]),
        '按预注册门槛采用 SEPARATED。' if total else 'SEPARATED 未通过双向门槛。',
    ]
    if total:
        lines.append(table(['方向','新 HOTA','对上轮差值','对同预算最强','对满预算单框','对满预算最强'],total))
    lines.append('[固定协议](face_dance_repeat_protocol_20261202.md)')
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=rows,counts=subset,comparisons=comparisons,
         costs=costs,passed=passed,full=total,GT_open_attempts=0,source=file_sha(f)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate','report'))
    phase = p.parse_args().phase
    if phase=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[phase]()
