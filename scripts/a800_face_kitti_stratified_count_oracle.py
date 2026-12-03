"""Offline perfect-answer diagnosis for sealed KITTI sampling addresses."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_stratified_count as experiment
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_proxy_risk import truth

read, write, sha = experiment.read, experiment.write, experiment.sha
REPORT = experiment.REPORT.with_name(experiment.NAME + '_ORACLE')


def replay():
    out = experiment.OUT
    protocol = REPORT.with_name(REPORT.name + '_PROTOCOL.md')
    assert protocol.is_file()
    plan = read(out / 'plan.json')
    collection = read(out / 'before_GT.json')
    predictions = read(out / 'counts_before_GT.json')
    assert not (collection['GT_open_attempts'] or predictions['GT_open_attempts'] or plan['GT_open_attempts'])
    assert collection['plan'] == predictions['plan'] == sha(out / 'plan.json')
    assert predictions['responses'] == sha(out / 'before_GT.json')
    assert predictions['prereg'] == sha(experiment.PROTOCOL)

    by_scope = defaultdict(list)
    prefix = defaultdict(list)
    for file, receipt in sorted(collection['pins'].items()):
        path = Path(file)
        key = '/'.join(path.parts[-3:-1])
        direction, video = key.split('/')
        assert sha(path) == receipt
        stamp = read(path)
        answers = path.with_name('scores.json')
        assert stamp['scores_sha'] == sha(answers) and not stamp['GT_open_attempts']
        bank = experiment.archive.bank(plan['cases'][key]['parent'])
        _, _, _, target, metadata, obs, parent, _ = bank
        labels = truth(metadata, target, video)
        index = {tuple(s): i for i, s in enumerate(obs)}
        queries = {r['expression_id']: q for q, r in enumerate(metadata['episodes'])}
        oracle_answers = read(answers)
        for a in oracle_answers:
            q = queries[a['query_id']]
            col = index[a['frame_id'], a['track_id']]
            a['arms']['REQUERY']['prob'] = float(labels[q, col])
        rows = plan['cases'][key]['lists']
        records = experiment.estimate_unit(rows, oracle_answers)
        original = predictions['units'][key]['results']
        for a, b in zip(records, original, strict=True):
            assert (a['frame'], a['query'], a['matched_budget']) == (b['frame'], b['query'], b['matched_budget'])
            if not a['matched_budget']:
                continue
            q = queries[a['query']]
            ids = [index[a['frame'], t] for t in a['rank']]
            actual = labels[q, ids]
            present = actual.sum()
            landmark = np.asarray(actual)
            if present:
                k = np.arange(1, len(landmark) + 1)
                at_truth = float(landmark[:present].sum() / present)
                best = float(np.max(2 * landmark.cumsum() / (k + present)))
            else:
                at_truth = best = 1.
            for scope in ('all', video):
                by_scope[direction, scope].append((actual, parent[q, ids], a))
                prefix[direction, scope].append((int(present), at_truth, best))

    groups = {d: {scope: experiment.stats(items)
                  for (direction, scope), items in by_scope.items() if d == direction}
              for d in experiment.DIRECTIONS}
    assert sum(groups[d]['all']['FOCUS']['n'] for d in groups) == 302
    ceilings = [[d, scope, len(values), *np.asarray(values).mean(axis=0).tolist()]
                for (d, scope), values in sorted(prefix.items())]
    original = read(experiment.REPORT.with_suffix('.json'))
    compare = [
        [d, arm, original['groups'][d]['all'][arm]['mae'], row['mae'],
         original['groups'][d]['all'][arm]['f1'], row['f1']]
        for d, scopes in groups.items() for arm, row in scopes['all'].items()
    ]
    outcome = {d: [group['all']['RECURSIVE'][k] - group['all']['FOCUS'][k]
                   for k in ('mae', 'f1')] for d, group in groups.items()}
    write(REPORT.with_suffix('.json'), dict(groups=groups, ceilings=ceilings, compared=compare,
          changes_vs_perfect_focus=outcome, original_count_seal=sha(out/'counts_before_GT.json'),
          oracle_prereg=sha(protocol), GT_only_diagnostic=True, GPU_calls=0))
    text = [
        '# KITTI 原时钟两次抽查的完美答复诊断',
        '【ORACLE，仅诊断】原候选、原计费和固定排序。当前问题使用完美答复，历史同样用完美答复。'
        '这些诊断不产生可部署的估计器，新增 GPU、模型或教师调用均为 0。',
        table(['方向', '估计', '真实教师 MAE', '完美答复 MAE', '真实教师前缀 F1', '完美答复前缀 F1'],
              compare),
        table(['方向', '切面', '估计', '名单', 'MAE', '偏差', '全对比例', '前缀 F1'],
              [[d, s, a, *[m[k] for k in ('n','mae','bias','exact','f1')]]
               for d,g in groups.items() for s,v in g.items() for a,m in v.items()]),
        table(['方向', '范围', '名单', '平均实际匹配数', '真值人数的 F1', '最佳人数前缀的 F1'], ceilings),
        f'[判定与范围登记]({protocol.name}) · [真实答复与效果]({experiment.REPORT.name}.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(text) + '\n', encoding='utf-8')
    print(outcome, ceilings, flush=True)


if __name__ == '__main__':
    replay()
