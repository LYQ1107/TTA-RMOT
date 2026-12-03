"""Disaggregate the sealed garment graph results by literal clothing scope."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_sports_garment_graph as test
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_paired_live import recording
from scripts.a800_face_predicate_ceiling import hota, matrices

read, sha, write = test.read, test.sha, test.write
NAME = test.NAME + '_SLICES'


def run():
    seal = test.OUT/'before_GT.json'
    master = read(seal)
    official_file = test.OUT/'official_receipts.json'
    official = read(official_file)
    assert not master['GT_open_attempts'] and official['source'] == sha(seal)
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros((2, 19)))))
    coverage = defaultdict(Counter)
    arms = ('BASE', *test.ARMS)
    for location, digest in master['units'].items():
        path = Path(location)
        assert sha(path) == digest
        unit = read(path)
        d, video = (unit['tasks']['BASE'][k] for k in ('pair', 'video'))
        md = test.gaze.subset_metadata(test.TARGET, video)
        q = md['episodes']
        rules = test.rules([e['query_text'] for e in q])
        assert set(unit['routed']) == {q[i]['expression_id'] for i in rules}
        labels = {}
        for i, e in enumerate(q):
            key = f'{video}+{e["expression_id"]}'
            if i not in rules:
                labels[key] = '范围外'
            else:
                clauses, partial = rules[i]
                labels[key] = '部分条件' if partial else ('单色' if len(clauses) == 1 else '两色')
        coverage[d].update(labels.values())
        for arm in arms:
            folder = Path(unit['tasks'][arm]['folder'])
            assert sha(folder/'predictions_seal.json') == unit['files'][arm]
            if unit['files'][arm] != unit['files']['BASE']:
                pin = folder/'official_completion.json'
                assert sha(pin) == official['receipts'][str(pin)]
            values = matrices(folder)
            assert values.keys() == labels.keys()
            for key, values_ in values.items():
                stats[d, labels[key]][recording(video)][arm] += values_

    rows = []
    for (d, label), units in sorted(stats.items()):
        assert sum(coverage[d].values()) == 466
        for arm in arms:
            value = hota(sum(v[arm] for v in units.values()))
            ci = intervals(units, arm, 'BASE', False)
            if label == '范围外':
                assert ci['delta'] == 0
            rows.append([d, label, coverage[d][label], len(units), arm, value, ci['delta'], *ci['ci95']])
    write(test.PUBLIC/f'{NAME}.json', dict(rows=rows, prediction_source=sha(seal), official=sha(official_file)))
    (test.PUBLIC/f'{NAME}.md').write_text('\n\n'.join((
        '# SportsMOT 服装邻接的分表达诊断',
        '按预测封存时固定的词法分类复算 TrackEval。采用原始录像聚类配对抽样 2,000 次，种子 0。',
        table(['方向', '颜色切面', '表达', '原录像', '读出', 'HOTA', '减父', '区间下界', '区间上界'], rows),
        '[全量报告](face_sports_garment_graph_20261203.md)',
    ))+'\n', encoding='utf-8')
    print([r for r in rows if r[4] == 'ADAPT'], flush=True)


if __name__ == '__main__':
    run()
