"""After scoring the signed garment graph, isolate its positive and negative count moves."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_sports_garment_graph as test
from scripts.a800_face_measurement_tables import table

NAME = test.NAME + '_COUNT_AUDIT'
OUT = test.OUT.with_name(test.NAME + '_count_audit')
gaze, read, sha, write = test.gaze, test.read, test.sha, test.write
ARMS = ('LOWER_ONLY', 'RAISE_ONLY')


def isolate(obs, base, adapt, at_base):
    result = {a: at_base.copy() for a in ARMS}
    choices = Counter()
    for ix in gaze.by_frame(obs).values():
        before = base[:, ix].sum(1)
        after = adapt[:, ix].sum(1)
        np.testing.assert_array_equal(at_base[:, ix].sum(1), before)
        for a, active in zip(ARMS, (after < before, after > before), strict=True):
            q = np.flatnonzero(active)
            result[a][np.ix_(q, ix)] = adapt[np.ix_(q, ix)]
            choices[a] += len(q)
    return result, choices


def unit(item):
    guard = gaze.generation_guard()
    name, digest = item
    p = Path(name)
    assert sha(p) == digest
    u = read(p)
    assert not u['GT_open_attempts']
    tasks = u['tasks']
    d, v = (tasks['BASE'][k] for k in ('pair', 'video'))
    work = OUT/d/v
    marker = work/'sealed.json'
    if marker.is_file():
        assert read(marker)['inputs'] == digest
        return str(marker), sha(marker)
    md = gaze.subset_metadata(test.TARGET, v)
    obs = np.asarray(md['videos'][v]['observations'])
    sample = []
    for a in ('BASE', 'ADAPT', 'ADAPT_AT_PARENT'):
        f = Path(tasks[a]['folder'])
        assert sha(f/'predictions_seal.json') == u['files'][a]
        sample.append(gaze.mask_from_seal(f, md))
    result, counts = isolate(obs, *sample)
    upto = obs[:, 0] <= (obs[:, 0].min() + obs[:, 0].max()) // 2
    shortened, _ = isolate(obs[upto], *(a[:, upto] for a in sample))
    files, result_tasks = {}, {}
    for a, mask in result.items():
        np.testing.assert_array_equal(mask[:, upto], shortened[a])
        earlier = next((n for n, arr in zip(('BASE', 'ADAPT', 'ADAPT_AT_PARENT'), sample, strict=True)
                        if np.array_equal(arr, mask)), None)
        if earlier:
            files[a], result_tasks[a] = u['files'][earlier], dict(tasks[earlier], method=a)
            continue
        dest = work/a
        gaze.seal_mask(dest, md, mask.ravel(), target=test.TARGET, model=gaze.PAIRS[d][0],
                       method=a, GT_open_attempts=0)
        files[a] = sha(dest/'predictions_seal.json')
        result_tasks[a] = dict(pair=d, video=v, method=a, folder=str(dest))
    assert not guard
    write(marker, dict(inputs=digest, source=name, files=files, tasks=dict(tasks, **result_tasks),
                       count_changes=counts, GT_open_attempts=0))
    return str(marker), sha(marker)


def generate():
    guard = gaze.generation_guard()
    old = test.OUT/'before_GT.json'
    after = test.OUT/'official_receipts.json'
    s, metrics = read(old), read(after)
    assert not s['GT_open_attempts'] and len(s['units']) == 90 and metrics['source'] == sha(old)
    start = perf_counter()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit, s['units'].items()))
    assert not guard and len(units) == 90
    write(OUT/'before_GT.json', dict(units=units, source=sha(old), posthoc=True,
                                    wall=perf_counter()-start, GT_open_attempts=0))
    print('SEALED COUNT AUDIT', len(units), flush=True)


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_local_evidence_report import intervals
    from scripts.a800_face_paired_live import recording

    seal = OUT/'before_GT.json'
    report = read(seal)
    assert not report['GT_open_attempts'] and report['source'] == sha(test.OUT/'before_GT.json')
    records, new = [], []
    for f, h in report['units'].items():
        p = Path(f)
        assert sha(p) == h
        item = read(p)
        assert not item['GT_open_attempts'] and sha(Path(item['source'])) == item['inputs']
        for arm in ARMS:
            task = item['tasks'][arm]
            parent = Path(task['folder'])
            assert sha(parent/'predictions_seal.json') == item['files'][arm]
            if parent.is_relative_to(OUT):
                gaze.verify_predictions(parent)
                new.append(task)
        records.append(item)
    stats = evaluate_many(new, max_workers=16, use_cache=False) if new else {}
    pins = {}
    for t in new:
        p = Path(t['folder'])/'official_completion.json'
        r = read(p)
        assert r['status'] == 'PASS' and r['prediction_seal_sha256'] == sha(p.parent/'predictions_seal.json')
        assert r['detailed_sha256'] == sha(p.parent/'results/pedestrian_detailed.csv')
        pins[str(p)] = sha(p)
    write(OUT/'official_receipts.json', dict(source=sha(seal), receipts=pins))

    modes = ('BASE', 'ADAPT_AT_PARENT', 'ADAPT', *ARMS)
    keys = ('HOTA', 'DetA', 'AssA', 'DetRe', 'TP50', 'FP50', 'rows')
    rows, effects, writes = [], [], {}
    for d in test.DIRECTIONS:
        block = [u for u in records if u['tasks']['BASE']['pair'] == d]
        assert len(block) == 45
        scores = {}
        clusters = defaultdict(lambda: defaultdict(lambda: np.zeros((2, 19))))
        for a in modes:
            scores[a], per, error = result([u['tasks'][a] for u in block])
            assert error == 0 and len(per) == 45
            for name, value in per.items():
                clusters[recording(name)][a] += value
            rows.append([d, a, *[scores[a][k] for k in keys]])
        ci = {a: intervals(clusters, a, 'ADAPT_AT_PARENT', False) for a in ARMS}
        for a, z in ci.items():
            effects.append([d, a, z['delta'], *z['ci95'],
                            sum(u['count_changes'].get(a, 0) for u in block)])
        writes[d] = dict(scores=scores, relative_to_parent_count=ci)
    f = test.PUBLIC/f'{NAME}'
    write(f.with_suffix('.json'), dict(results=writes, seal=sha(seal), official=sha(OUT/'official_receipts.json'),
          independent_predictions=len(pins), scoring=stats, posthoc=True, new_GPU=0, new_teacher=0))
    f.with_suffix('.md').write_text('\n\n'.join((
        '# SportsMOT 名单缩减和扩张的事后归因',
        '从已封存的 ADAPT 排序出发，默认维持原人数。LOWER_ONLY 仅接受原 ADAPT 的人数下调，'
        'RAISE_ONLY 仅接受上调。不改同一人数下的排序。每向 45 个完整片段与 466 个表达。'
        '本诊断在看到上一轮总体结果之后登记，没有用来重新选择主方法。',
        table(['方向', '读出', *keys], rows),
        table(['方向', '变更', '相对固定原人数 HOTA', '95% 下界', '95% 上界', '变动的帧–句数'], effects),
        '配对区间按原始录像聚类，2,000 次、seed 0。生成 GT 打开 0。所有输出先封存后独立官评。'
        '新增教师和 GPU 前向均为 0。原框和 ID 保留。'
        ' [服装图主实验](face_sports_garment_graph_20261203.md)',
    ))+'\n', encoding='utf-8')
    print(effects, flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('generate', 'report'))
    globals()[ap.parse_args().phase]()
