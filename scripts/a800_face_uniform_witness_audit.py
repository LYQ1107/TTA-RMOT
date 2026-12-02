"""Compare archived teacher approval and official membership on unseen write effects."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_retime_reliability as live
from scripts.a800_face_causal_pareto_kd import OUT as ORDINARY
from scripts.a800_face_measurement_tables import table

NAME = 'face_uniform_witness_audit_20261203'
OUT = live.OUT.with_name(NAME)
gaze, read, sha, write = live.gaze, live.read, live.sha, live.write
FIELDS = ('ON_POLICY', 'UNIFORM_UNASKED_ADDRESS', 'UNIFORM_UNSEEN_PAIR', 'UNIFORM_UNSEEN_TRACK')


def eligible(f, q, track, exact, pairs, tracks):
    if (f, q, track) in exact:
        return ()
    levels = [FIELDS[1]]
    if pairs.get((q, track), float('inf')) > f:
        levels.append(FIELDS[2])
    if tracks.get(track, float('inf')) > f:
        levels.append(FIELDS[3])
    return levels


def unit(item):
    guard = gaze.generation_guard()
    file, expected, uniform_expected = item
    receipt = Path(file)
    assert sha(receipt) == expected
    job = read(receipt)
    prev = job['source']
    d, video = prev['pair'], prev['video']
    _, target = gaze.PAIRS[d]
    audit = ORDINARY/'units'/'FULL'/d/video
    anchor = audit/'sealed.json'
    assert sha(anchor) == uniform_expected
    cand = read(anchor)
    bank = audit/'FACE'/'answers.json'
    assert sha(bank) == cand['outputs']['FACE']['answers_sha'] and not cand['GT_open_attempts']
    assert not job['GT_open_attempts'] and job['files']['feedback.json'] == sha(receipt.parent/'feedback.json')
    assert job['files']['HOLD/predictions_seal.json'] == sha(Path(job['tasks']['HOLD']['folder'])/'predictions_seal.json')
    source_folder = Path(prev['folder']).parent
    source_seal = read(source_folder/'sealed.json')
    assert not source_seal['GT_open_attempts']
    book = source_folder/'actions.json'
    assert source_seal['files']['actions.json'] == sha(book) and source_seal['files']['predictions/predictions_seal.json'] == sha(Path(prev['folder'])/'predictions_seal.json')
    paid = read(book)
    exact, pairs, tracks = set(), {}, {}
    for row in paid:
        f, q, tr = live.prior.key(row)
        exact.add((f, q, tr))
        pairs[q, tr] = min(f, pairs.get((q, tr), f))
        tracks[tr] = min(f, tracks.get(tr, f))
    meta = gaze.subset_metadata(target, video)
    ep = {x['expression_id']: i for i, x in enumerate(meta['episodes'])}
    obs = {tuple(x): i for i, x in enumerate(meta['videos'][video]['observations'])}
    h = gaze.mask_from_seal(Path(job['tasks']['HOLD']['folder']), meta)
    r = gaze.mask_from_seal(Path(prev['folder']), meta)
    selected = defaultdict(list)
    seen = set()

    def remember(group, f, q, tr, sign, score):
        key = group, tr, sign
        if key not in seen:
            selected[group].append((f, q, tr, sign, score))
            seen.add(key)

    for f, q, tr, sign, p, _, _ in read(receipt.parent/'feedback.json'):
        remember(FIELDS[0], f, q, tr, sign, p if sign else 1-p)
    rows = read(bank)
    assert len(rows) == cand['calls'] and all(max(x['causal_frames']) <= x['request']['frame_id'] for x in rows)
    coincidences = Counter()
    for item in sorted(rows, key=lambda x: live.prior.key(x['request'])):
        f, q, tr = live.prior.key(item['request'])
        p = item['answer']['yes_probability']
        a, b = h[ep[q], obs[f, tr]], r[ep[q], obs[f, tr]]
        eligible_groups = eligible(f, q, tr, exact, pairs, tracks)
        coincidences.update(all=1, new_address=bool(eligible_groups), change=bool(a != b),
                            change_unasked=bool(a != b and eligible_groups))
        if a != b:
            for group in eligible_groups:
                remember(group, f, q, tr, int(b), p if b else 1-p)
    sub = OUT/'receipts'/d/(video+'.json')
    assert not guard
    write(sub, dict(pair=d, target=target, video=video, selection=selected, population=coincidences,
                    active=expected, uniform=uniform_expected, GT_open_attempts=0))
    return str(sub), sha(sub)


def prepare():
    guard = gaze.generation_guard()
    source = live.OUT/'before_GT.json'
    uniform = ORDINARY/'before_GT.json'
    src, controls = read(source), read(uniform)
    assert not src['GT_open_attempts'] and not controls['GT_open_attempts'] and len(src['units']) == 148
    jobs = []
    for f, h in src['units'].items():
        t = read(Path(f))['source']
        uniform_unit = ORDINARY/'units'/'FULL'/t['pair']/t['video']
        jobs.append((f, h, controls['units'][str(uniform_unit)]))
    with ProcessPoolExecutor(10) as pool:
        receipts = dict(pool.map(unit, jobs))
    assert len(receipts) == 148 and not guard
    write(OUT/'before_GT.json', dict(receipts=receipts, active=sha(source), uniform=sha(uniform), GT_open_attempts=0))
    print('SEALED 148 uniform proxy audits', flush=True)


def stats(rows, kitti):
    values = np.array(list(rows.values()), dtype=float)
    if not len(values):
        return dict(n=0, groups=0, teacher=None, truth=None, gap=None, ci95=None)
    n, tq, gt = values.sum(0)
    result = dict(n=int(n), groups=len(values), teacher=tq/n, truth=gt/n, gap=(tq-gt)/n, ci95=None)
    if not kitti:
        draw = np.random.RandomState(0).randint(len(values), size=(2000, len(values)))
        sample = values[draw].sum(1)
        result['ci95'] = np.quantile((sample[:, 1]-sample[:, 2])/sample[:, 0], [.025, .975]).tolist()
    return result


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_paired_live import recording

    source = OUT/'before_GT.json'
    receipt = read(source)
    assert not receipt['GT_open_attempts']
    results, population = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter))), defaultdict(Counter)
    for f, h in receipt['receipts'].items():
        path = Path(f)
        assert sha(path) == h
        picks = read(path)
        d, target, video = (picks[k] for k in ('pair','target','video'))
        population[d].update(picks['population'])
        if not picks['selection']:
            continue
        m = gaze.subset_metadata(target, video)
        labels = truth(m, target, video)
        ep = {x['expression_id']: i for i, x in enumerate(m['episodes'])}
        obs = {tuple(x): i for i, x in enumerate(m['videos'][video]['observations'])}
        cluster = recording(video) if target == 'SportsMOT' else video
        for field, values in picks['selection'].items():
            for frame, query, track, verdict, score in values:
                n = bool(labels[ep[query], obs[frame, track]]) == bool(verdict)
                group = results[d][field][verdict]
                group[cluster] = group.get(cluster, 0) + np.array([1, score, int(n)])
    assert sum(z['all'] for z in population.values()) == 55019
    summary = {d: {field: {sign: stats(results[d][field][i], target=='KITTI-V2')
                           for i, sign in enumerate(('DROP', 'ADD'))} for field in FIELDS}
               for d, (_, target) in gaze.PAIRS.items()}
    report = live.PUBLIC/NAME
    write(report.with_suffix('.json'), dict(source=sha(source), population=population, summary=summary,
        GT_diagnostic=True, generation_GT_open_attempts=0, new_teacher_calls=0))
    report.with_suffix('.md').write_text('# 同账本写入的独立均匀答复审计\n\n'
        '取 55,019 个原均匀全预算答复。活动生成器看不到这些新审计数据。先封存地址和代理支持，'
        '再读官方候选匹配标签。每物理 ID 每方向每层只计首个地址，区间按录像聚类，KITTI 仅报点估计。\n\n'
        +table(['方向','原均匀槽','原流未问精确地址','两路输出不同','不同且未问地址'],
            [[d,c['all'],c['new_address'],c['change'],c['change_unasked']] for d,c in sorted(population.items())])
        +'\n\n'+table(['方向','来源','操作','样本','录像','教师支持','GT 正确率','教师−真值','95% 区间'],
            [[d,group,sign,*[v[k] for k in ('n','groups','teacher','truth','gap','ci95')]]
             for d,g in summary.items() for group,sides in g.items() for sign,v in sides.items()])
        +f'\n\n[预登记]({NAME}_PROTOCOL.md)\n',encoding='utf-8')
    print({d: (s[FIELDS[3]]['ADD']['n'], s[FIELDS[3]]['DROP']['n']) for d, s in summary.items()}, flush=True)


def contract():
    a = {(2,'q',1)}
    q = {('q',1):2, ('x',2):5}
    t = {1:2, 2:5, 3:1}
    assert eligible(2,'q',1,a,q,t) == ()
    assert eligible(3,'q',1,a,q,t) == [FIELDS[1]]
    assert eligible(2,'q',3,a,q,t) == list(FIELDS[1:3])
    assert eligible(4,'x',2,a,q,t) == list(FIELDS[1:])
    print('PASS exact same slot exclusion and separate causal prior exposure levels', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract','prepare','evaluate'))
    globals()[parser.parse_args().phase]()
