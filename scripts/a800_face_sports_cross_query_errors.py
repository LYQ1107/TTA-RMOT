"""Attribute sealed SportsMOT referring errors to same-frame rival expressions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_uda.active.query_entailment import SPORTS, describe
from scripts import a800_face_kitti_paid_heading_rank as parent
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_sports_cross_query_errors_20261203'
gaze, read, sha, write = parent.gaze, parent.read, parent.sha, parent.write
TARGET = 'SportsMOT'
RIVALS = [('team:left', 'team:right'), ('team:light', 'team:dark')]


def relation(texts):
    tags = [describe(text) or frozenset() for text in texts]
    edges = np.zeros((len(tags), len(tags)), dtype=bool)
    for a, b in RIVALS:
        first, second = defaultdict(list), defaultdict(list)
        for i, tag in enumerate(tags):
            if a in tag and b not in tag:
                first[tag - {a}].append(i)
            if b in tag and a not in tag:
                second[tag - {b}].append(i)
        for form in first.keys() & second.keys():
            edges[np.ix_(first[form], second[form])] = True
            edges[np.ix_(second[form], first[form])] = True

    def family(tag, text):
        words = set(text.lower().split())
        if tag and tag <= (SPORTS | {'player'}):
            return '泛称'
        if words & {'libero', 'goalkeeper', 'goalie', 'referee', 'referees'}:
            return '角色'
        if any(a.startswith('team:') for a in tag):
            return '队伍'
        if any(a.startswith('worn:') for a in tag):
            return '服装'
        return '其他'

    return [family(tag, text) for tag, text in zip(tags, texts, strict=True)], edges


def attribution(pred, truth, edges):
    rivalry = (edges.astype(np.int16) @ truth.astype(np.int16)) > 0
    tracked_as_other = truth.any(0) & ~truth
    false = pred & ~truth
    return dict(
        rows=pred.sum(1), positive=(pred & truth).sum(1), false=false.sum(1),
        false_no_matched_query=(false & ~tracked_as_other).sum(1),
        false_only_other_queries=(false & tracked_as_other & ~rivalry).sum(1),
        false_exclusive_rival=(false & rivalry).sum(1),
        true_exclusive_conflict=(truth & rivalry).sum(1),
        predicted_true_exclusive_conflict=(pred & truth & rivalry).sum(1),
    )


def contract():
    _, e = relation(['player of left-side team', 'player of right-side team',
                     'player of right-side team in blue shirt', 'player'])
    assert e.sum() == 2 and e[0, 1] and e[1, 0]
    truth = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 0, 0], [1, 1, 0, 1]], dtype=bool)
    pred = truth.copy()
    pred[0, 1:3] = True
    pred[2, 1] = True
    a = attribution(pred, truth, e)
    assert a['false_exclusive_rival'].tolist() == [1, 0, 0, 0]
    assert a['false_no_matched_query'].tolist() == [1, 0, 0, 0]
    assert a['false_only_other_queries'].tolist() == [0, 0, 1, 0]
    assert a['true_exclusive_conflict'].sum() == 2


def unit(item):
    from scripts.a800_face_proxy_risk import truth

    video, jobs = item
    md = gaze.subset_metadata(TARGET, video)
    texts = [e['query_text'] for e in md['episodes']]
    bucket, rivals = relation(texts)
    matches = truth(md, TARGET, video)
    result = {}
    for job in jobs:
        d = job['case']['pair']
        p = Path(job['formal']['folder'])
        seal = p / 'predictions_seal.json'
        assert sha(seal) == job['formal_sha'] and not read(seal)['GT_open_attempts']
        mask = gaze.mask_from_seal(p, md)
        assert mask.shape == matches.shape
        measures = attribution(mask, matches, rivals)
        np.testing.assert_array_equal(measures['false'], measures['false_no_matched_query'] +
                                      measures['false_only_other_queries'] + measures['false_exclusive_rival'])
        result[d] = dict(metrics={k: {n: int(z[np.asarray(bucket) == k].sum()) for n, z in measures.items()}
                                  for k in sorted(set(bucket))},
                         pairs=int(rivals.sum() // 2), sequences=len(texts), formal=sha(seal))
    return video, result


def run():
    contract()
    source = parent.heading.parent.source.official_parent.OUT / 'comparison_plan.json'
    jobs = defaultdict(list)
    for j in read(source)['rows']:
        if j['case']['pair'] in ('C3', 'C4'):
            jobs[j['case']['evaluated_video']].append(j)
    assert len(jobs) == 45 and all({j['case']['pair'] for j in z} == {'C3', 'C4'} for z in jobs.values())
    with ProcessPoolExecutor(4) as pool:
        units = dict(pool.map(unit, sorted(jobs.items())))
    totals = defaultdict(lambda: defaultdict(Counter))
    for x in units.values():
        for d, z in x.items():
            for k, row in z['metrics'].items():
                totals[d][k].update(row)
                totals[d]['全部'].update(row)
    keys = ['rows', 'false', 'false_no_matched_query', 'false_only_other_queries',
            'false_exclusive_rival', 'true_exclusive_conflict', 'predicted_true_exclusive_conflict']
    rows = [[d, family, *(z[k] for k in keys)] for d, buckets in sorted(totals.items())
            for family, z in sorted(buckets.items())]
    write(PUBLIC / f'{NAME}.json', dict(source=sha(source), videos=units, totals=totals,
          postseal_oracle=True, new_predictions=0, new_teacher_calls=0, gpu_hours=0))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# SportsMOT 误选中有多少能用表达互斥解释',
        '【ORACLE，仅诊断】读取 C3/C4 的已封存 F25 名单与 v4 GT 的固定候选 IoU≥0.5 一对一匹配。'
        '对每条未匹配行，先看该框在同帧是否匹配同视频其他表达。另统计匹配对立队伍表达的行。'
        '对立仅含 left/right 或 light/dark，要求两边其余明确语义完全一致。'
        '同时核对两个对立表达的 GT 都匹配该框的次数。',
        table(['方向', '表达族', '预测行', '未匹配', '无任何匹配表达', '只匹配其他非对立表达',
               '匹配对立表达', 'GT 双命中', '已输出且 GT 双命中'], rows),
        '表中未匹配是固定候选诊断。官方 TrackEval 的匹配会随预测集合变化。'
        '无任何匹配表达包括固定框和标注范围带来的缺口。'
        'GT 双命中用于量化强制互斥可能损失的真值。全为 DEV，共 45 个物理视频。',
    )) + '\n', encoding='utf-8')
    print({d: dict(rows=z['全部']['rows'], false=z['全部']['false'],
                   rival=z['全部']['false_exclusive_rival'], overlap=z['全部']['true_exclusive_conflict'])
           for d, z in totals.items()}, flush=True)


if __name__ == '__main__':
    run()
