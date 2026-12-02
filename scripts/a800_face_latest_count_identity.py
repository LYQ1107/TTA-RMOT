"""Measure official HOTA under post-seal count and identity interventions."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_entry_budget as archive
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows

NAME = 'face_latest_count_identity_20261203'
OUT = archive.OUT.with_name(NAME)
read, sha, write, gaze = archive.read, archive.sha, archive.write, archive.gaze
PUBLIC = archive.full.run.PUBLIC
ARMS = ('COUNT', 'IDENTITY', 'JOINT', 'EARLY_IDENTITY', 'ESTABLISHED_IDENTITY')


def visible_age(observations):
    """Number of frames since the fixed ID became visible in its current run."""
    last = {}
    result = np.zeros(len(observations), dtype=np.int32)
    for i, (frame, track) in enumerate(observations):
        if track in last:
            j = last[track]
            if observations[j, 0] == frame - 1:
                result[i] = result[j] + 1
        last[track] = i
    return result


def choose(score, original, available, count):
    """Fill each query's free slots while keeping every locked row."""
    priority = np.where(available, score, -np.inf)
    ranking = np.argsort(-priority, axis=1, kind='stable')
    picked = np.zeros_like(original)
    np.put_along_axis(picked, ranking, np.arange(len(ranking[0])) < count[:, None], axis=1)
    assert not (picked & ~available).any()
    return (original & ~available) | picked


def classify(obs, base, margins, target, lock, early):
    out = {name: base.copy() for name in ARMS}
    for ids in gaze.by_frame(obs).values():
        ids = ids[np.argsort(obs[ids, 1], kind='stable')]
        old, raw, truth, free = (data[:, ids] for data in (base, margins, target, ~lock))
        # Existing membership ranks first. A positive label outranks both old groups
        # only in the identity interventions.
        gap = np.ptp(raw, axis=1, keepdims=True) + 1.
        roster_scores = raw + gap * old
        target_scores = roster_scores + 2. * gap * truth
        out['COUNT'][:, ids] = choose(roster_scores, old, free, (truth & free).sum(1))
        out['JOINT'][:, ids] = np.where(free, truth, old)
        for name, allowed in (('IDENTITY', free), ('EARLY_IDENTITY', free & early[ids]),
                              ('ESTABLISHED_IDENTITY', free & ~early[ids])):
            out[name][:, ids] = choose(target_scores, old, allowed, (old & allowed).sum(1))
        for name in ('IDENTITY', 'EARLY_IDENTITY', 'ESTABLISHED_IDENTITY'):
            np.testing.assert_array_equal(out[name][:, ids].sum(1), old.sum(1))
        np.testing.assert_array_equal(out['COUNT'][:, ids].sum(1), out['JOINT'][:, ids].sum(1))
    assert all(np.array_equal(value[lock], base[lock]) for value in out.values())
    np.testing.assert_array_equal(out['EARLY_IDENTITY'][:, ~early], base[:, ~early])
    np.testing.assert_array_equal(out['ESTABLISHED_IDENTITY'][:, early], base[:, early])
    return out


def contract():
    obs = np.array([[0, 3], [0, 2], [0, 1], [0, 4], [1, 3], [1, 2], [3, 3]])
    np.testing.assert_array_equal(visible_age(obs), [0, 0, 0, 0, 1, 1, 0])
    earlier = visible_age(obs) == 0
    base = np.array([[1, 1, 0, 0, 1, 0, 0], [1, 1, 0, 1, 1, 1, 1]], bool)
    labels = np.array([[0, 0, 1, 1, 0, 1, 1], [0, 0, 1, 0, 0, 1, 0]], bool)
    lock = np.zeros_like(base)
    lock[0, 0] = True
    margin = np.array([[7, 6, 4, 4, 7, 6, 5]] * 2, float)
    out = classify(obs, base, margin, labels, lock, earlier)
    np.testing.assert_array_equal(out['COUNT'][0], [1, 1, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(out['IDENTITY'][0], [1, 0, 1, 0, 0, 1, 0])
    np.testing.assert_array_equal(out['JOINT'][0], [1, 0, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(out['EARLY_IDENTITY'][0], [1, 0, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(out['ESTABLISHED_IDENTITY'][0], [1, 1, 0, 0, 0, 1, 0])
    for name, mask in classify(obs[:4], base[:, :4], margin[:, :4], labels[:, :4],
                               lock[:, :4], earlier[:4]).items():
        np.testing.assert_array_equal(mask, out[name][:, :4])
    print('PASS locked rows, count invariants, track-ID ties, gap resets, prefixes', flush=True)


def register():
    guard = gaze.generation_guard()
    source = archive.OUT/'before_GT.json'
    old = read(source)
    assert not old['GT_open_attempts'] and len(old['plans']) == 148
    assert all(sha(Path(ref)) == pin for ref, pin in old['source'].items())
    counts = defaultdict(int)
    for name, pin in old['plans'].items():
        p = Path(name)
        assert sha(p) == pin
        r = read(p)
        assert not r['GT_open_attempts']
        unit = r['unit']
        counts['episodes'] += unit['episodes']
        counts['calls'] += unit['calls']
        counts['tokens'] += unit['tokens']
        folder = Path(unit['task']['folder'])
        assert sha(folder/'predictions_seal.json') == unit['seal_sha256']
    assert counts == {'episodes':3506, 'calls':14038, 'tokens':2422554} and not guard
    write(OUT/'before_GT.json', dict(plans=old['plans'], source=sha(source), totals=counts,
                                     GT_open_attempts=0, new_calls=0, GPU_hours=0))
    print('SEALED 148 intervention scopes and paid ledgers', flush=True)


def offline_unit(item):
    from scripts.a800_face_proxy_risk import truth

    entry, digest = item
    p = Path(entry)
    assert sha(p) == digest
    desc = read(p)
    assert not desc['GT_open_attempts']
    direction, video, source, target, md, obs, base, margins = archive.bank(desc['unit'])
    labels = truth(md, target, video)
    lock = lock_rows(obs, base.shape, desc['paid'])
    early = visible_age(obs) < archive.FPS[target]
    out = classify(obs, base, margins, labels, lock, early)
    root = OUT/direction/video
    tasks = {'BASE':dict(desc['unit']['task'], method='BASE')}
    pins = {'BASE':desc['unit']['seal_sha256']}
    for name, mask in out.items():
        folder = root/name
        gaze.seal_mask(folder, md, mask.ravel(), target=target, model=source, method='ORACLE_'+name,
                       GT_open_attempts=len(md['episodes']), status='SEALED_ORACLE_AFTER_GT',
                       extra=dict(offline_oracle_uses_GT=True, input_plan_sha256=digest,
                                  source_GT_open_attempts=0))
        tasks[name] = dict(pair=direction, video=video, method='ORACLE_'+name, folder=str(folder))
        pins[name] = sha(folder/'predictions_seal.json')
    details = {}
    for name, mask in dict(BASE=base, **out).items():
        added, removed = mask & ~base, base & ~mask
        details[name] = [int(x.sum()) for x in (added & labels, added & ~labels, removed & labels, removed & ~labels)]
    cohort = {}
    for title, eligible in (('EARLY', early), ('ESTABLISHED', ~early)):
        free = eligible & ~lock
        cohort[title] = [int(x.sum()) for x in (free, free & labels & ~base, free & ~labels & base)]
    receipt = root/'unit.json'
    write(receipt, dict(direction=direction, video=video, plan=digest, tasks=tasks,
                        pins=pins, edits=details, cohort=cohort))
    return str(receipt), sha(receipt)


def oracle():
    start = perf_counter()
    source = OUT/'before_GT.json'
    registered = read(source)
    assert not registered['GT_open_attempts'] and registered['source']==sha(archive.OUT/'before_GT.json')
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(offline_unit, registered['plans'].items()))
    assert len(units) == 148
    write(OUT/'before_eval.json', dict(units=units, source=sha(source), oracle=True,
                                       seconds=perf_counter()-start))
    print('SEALED', len(units)*len(ARMS), 'truth-intervention predictions for independent evaluation', flush=True)


def aggregate(units, registered, official):
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_causal_pareto_counts import factorial

    metrics, pairs, effects = {}, {}, {}
    for d, (_, target) in gaze.PAIRS.items():
        group = [u for u in units if u['direction'] == d]
        by_video = defaultdict(dict)
        values = {}
        for name in ('BASE', *ARMS):
            values[name], detail, error = result([u['tasks'][name] for u in group])
            assert error == 0
            for v, stat in detail.items():
                key = archive.recording(v) if target == 'SportsMOT' else v
                by_video[key][name] = by_video[key].get(name, 0)+stat
        metrics[d] = values
        pairs[d] = {name:archive.intervals(by_video, name, 'BASE', target=='KITTI-V2') for name in ARMS}
        pairs[d]['ESTABLISHED-EARLY'] = archive.intervals(
            by_video, 'ESTABLISHED_IDENTITY', 'EARLY_IDENTITY', target=='KITTI-V2')
        effects[d] = {k:float(x) for k,x in factorial(
            [values[name]['HOTA'] for name in ('BASE','IDENTITY','COUNT','JOINT')]).items()}
    macro = {name:mean(v[name]['HOTA'] for v in metrics.values()) for name in ('BASE', *ARMS)}
    prior = read(PUBLIC/(archive.parent.NAME+'.json'))
    assert all(metrics[d]['BASE']['HOTA'] == prior['directions'][d]['HOTA'] for d in metrics)
    assert macro['BASE'] == prior['macro']['HOTA']
    reference = {d:dict(single=prior['directions'][d]['HOTA']-prior['directions'][d]['single'],
                         delta=prior['directions'][d]['single'], calls=prior['directions'][d]['calls'],
                         tokens=prior['directions'][d]['tokens']) for d in metrics}
    edits = {d:{name:np.sum([row['edits'][name] for row in units if row['direction']==d], axis=0).tolist()
                for name in ARMS} for d in metrics}
    visible = {d:{name:np.sum([u['cohort'][name] for u in units if u['direction']==d], axis=0).tolist()
                  for name in ('EARLY','ESTABLISHED')} for d in metrics}
    write(PUBLIC/(NAME+'.json'), dict(registration=sha(OUT/'before_GT.json'), seal=sha(OUT/'before_eval.json'),
          totals=registered['totals'], official=official, metrics=metrics, paired=pairs, macro=macro,
          rank_count=effects, edits=edits, visibility=visible, single_box_reference=reference, oracle=True))
    headings = ['HOTA','DetA','AssA','DetRe','TP50','FP50','FN50','rows']
    document = [
        '# 当前六方向组合的数量与身份反事实',
        '**【ORACLE，仅诊断】** 148 个方向–视频和 3,506 条表达。'
        '正式报告仍为 BASE；其余各臂用 GT 诊断，不计作实际方法的增益。',
        table(['方向','BASE','满额单框 HOTA','BASE 较单框','调用','视觉 token'],
              [[d, metrics[d]['BASE']['HOTA'], *r.values()] for d,r in reference.items()]),
        table(['方案','宏 HOTA','相对正式 BASE'], [[name,value,value-macro['BASE']] for name,value in macro.items()]),
        table(['方向','方案',*headings], [[d,name,*[cell[k] for k in headings]]
              for d,values in metrics.items() for name,cell in values.items()]),
        table(['方向','人数平均边际','身份平均边际','联合交互','联合相对 BASE'],
              [[d, a['count'], a['rank'], a['interaction'], a['total']] for d,a in effects.items()]),
        table(['方向','比较','配对点估计','95% 聚类区间'],
              [[d,arm,a['delta'],a['ci95']] for d,values in pairs.items() for arm,a in values.items()]),
        table(['方向','自由候选时段','自由行','匹配未选','误选行'],
              [[d,k,*a] for d,values in visible.items() for k,a in values.items()]),
        table(['方向','方案','新增匹配','新增误选','删掉匹配','删掉误选'],
              [[d,k,*a] for d,values in edits.items() for k,a in values.items()]),
        f'官评 {official["tasks"]} 套离线预测，{official["cached_episodes"]} 条等 SHA 序列从正式评测缓存复用，'
        'HOTA 聚合误差为 0.0。原 14,038 调用及 2,422,554 视觉 token 固定，新增教师和 GPU 均为 0。'
        f'本轮离线干预封存 {read(OUT/"before_eval.json")["seconds"]:.1f} 秒，官评 {official["seconds"]:.1f} 秒，'
        '不计作部署端到端速度。全部为官方验证集上的开发诊断。',
        f'[预登记]({NAME}_PROTOCOL.md) · [旧行数盘点](face_current_capacity_20261202.md)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(document)+'\n', encoding='utf-8')
    print('MACRO', macro, flush=True)


def evaluate():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start = perf_counter()
    registration = OUT/'before_GT.json'
    registered = read(registration)
    sealed = read(OUT/'before_eval.json')
    assert sealed['source'] == sha(registration) and sealed['oracle'] and not registered['GT_open_attempts']
    units, tasks = [], []
    for f,pin in sealed['units'].items():
        path = Path(f)
        assert sha(path) == pin
        unit = read(path)
        for name,t in unit['tasks'].items():
            assert sha(Path(t['folder'])/'predictions_seal.json') == unit['pins'][name]
        tasks.extend(unit['tasks'][name] for name in ARMS)
        units.append(unit)
    assert len(tasks) == 740 and len(units) == 148
    with ProcessPoolExecutor(14) as pool:
        paths = list(pool.map(oracle_evaluate, tasks))
    pins = {}
    cache = 0
    for p in paths:
        folder = Path(p)
        row = folder/'official_completion.json'
        receipt = read(row)
        assert receipt['offline_oracle_uses_GT'] and receipt['status']=='PASS'
        assert receipt['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert receipt['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        pins[str(row)] = sha(row)
        cache += receipt['exact_episode_reuse']
    write(OUT/'official_receipts.json', dict(seal=sha(OUT/'before_eval.json'), official=pins))
    official = dict(tasks=len(tasks), cached_episodes=cache, seconds=perf_counter()-start,
                    receipt_sha=sha(OUT/'official_receipts.json'))
    print('VERIFIED', len(tasks), 'official receipts', flush=True)
    aggregate(units, registered, official)


def slices():
    from csv import DictReader

    from scripts import a800_face_causal_fair_kitti_slices as labels
    from scripts.analyze_pf_video_uncertainty import HOTA, unpack

    official = read(OUT/'official_receipts.json')
    sealed = read(OUT/'before_eval.json')
    assert official['seal'] == sha(OUT/'before_eval.json')
    summary_path = PUBLIC/(NAME+'.json')
    summary = read(summary_path)
    assert summary['official']['receipt_sha'] == sha(OUT/'official_receipts.json')
    registry = read(labels.counts.main.OUT/'plan.json')['units']
    metric = HOTA({'PRINT_CONFIG':False})
    output = {}
    for direction in ('C2','C5'):
        tags = labels.slice_labels(registry,direction)
        by_arm = defaultdict(dict)
        for f, digest in sealed['units'].items():
            unit = read(Path(f))
            if unit['direction'] != direction:
                continue
            assert sha(Path(f)) == digest
            for arm, task in unit['tasks'].items():
                folder = Path(task['folder'])
                receipt = folder/'official_completion.json'
                if arm != 'BASE':
                    assert sha(receipt) == official['official'][str(receipt)]
                record = read(receipt)
                detail = folder/'results/pedestrian_detailed.csv'
                assert sha(detail) == record['detailed_sha256']
                assert unit['pins'][arm] == record['prediction_seal_sha256']
                with detail.open() as stream:
                    for row in DictReader(stream):
                        if row['seq'] == 'COMBINED':
                            continue
                        score = unpack(row,metric)
                        for tag in tags[row['seq']]:
                            by_arm[arm,tag][row['seq']] = score
        result = defaultdict(dict)
        for (arm,tag), episodes in sorted(by_arm.items()):
            scores = metric.combine_sequences(episodes)
            result[tag][arm] = dict(queries=len(episodes),
                **{k:float(scores[k].mean()*100) for k in ('HOTA','DetA','AssA','DetRe')})
        for arm, scores in result['ALL'].items():
            assert abs(scores['HOTA'] - summary['metrics'][direction][arm]['HOTA']) < 1e-9
        output[direction] = result
    path = PUBLIC/(NAME+'_SLICES')
    write(path.with_suffix('.json'),dict(official=sha(OUT/'official_receipts.json'), summary=sha(summary_path),
          category_sha=sha(labels.CATEGORY), values=output, oracle=True))
    rows = [[d,tag,arms['BASE']['queries'],arms['BASE']['HOTA'],
             *[arms[arm]['HOTA']-arms['BASE']['HOTA'] for arm in ARMS]]
            for d,values in output.items() for tag,arms in sorted(values.items())]
    path.with_suffix('.md').write_text('# KITTI 语义与类别切面\n\n'
        '**【ORACLE，仅诊断】** 采用已登记的类别和文本分组，切面可重叠。'
        '所有差值相对同一切面的当前正式组合。四个视频仅给点估计。\n\n'
        +table(['方向','切面','表达','BASE',*ARMS], rows)
        +f'\n\n[全量报告]({NAME}.md) · [分组的历史用法]({labels.NAME}.md)\n',encoding='utf-8')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('contract','register','oracle','evaluate','slices'))
    globals()[cli.parse_args().phase]()
