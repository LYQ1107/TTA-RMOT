"""Attribute the sealed same-count ranking gap to disjoint query scopes."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import re

import numpy as np

from scripts import a800_face_sports_uniform_fair as f25
from scripts import a800_face_sports_uniform_full_pareto as grid
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_predicate_ceiling import hota, matrices

NAME = 'face_sports_uniform_rank_gap_20261202'
REPORT = grid.REPORT.with_name(NAME)
read,write,sha = grid.read,grid.write,grid.sha
SCOPE = ('LIGHT','COLOR','OTHER')
OTHER = ('GENERIC','ROLE','TEAM_SIDE','REMAINDER')
COMPARISON = 'FACE_POOLED'


def group(video):
    meta = f25.gaze.subset_metadata('SportsMOT',video)
    parsed = f25.partition.parsed([episode['query_text'] for episode in meta['episodes']])
    def subtype(text):
        text = text.lower().strip(' .')
        if re.fullmatch(r'(?:(?:basketball|football|soccer|volleyball) )?players?',text):
            return 0
        if re.search(r'\b(?:libero|goalkeeper|goalie|referee)\b',text):
            return 1
        if re.search(r'\b(?:left|right)[ -]side team\b',text):
            return 2
        return 3

    return {video+'+'+episode['expression_id']:
            (SCOPE.index(parsed[i][0].upper()),None) if i in parsed else (2,subtype(episode['query_text']))
            for i,episode in enumerate(meta['episodes'])}


def shapley(stats,other):
    a,b = stats
    original,changed = a.sum(0),b.sum(0)
    cumulative = np.zeros(len(SCOPE))
    inside = np.zeros(len(OTHER))
    for path in permutations(range(len(SCOPE))):
        value = original.copy()
        for index in path:
            if index==2:
                for nested in permutations(range(len(OTHER))):
                    partial = value.copy()
                    for sub in nested:
                        new_partial = partial + other[1,sub] - other[0,sub]
                        inside[sub] += (hota(new_partial)-hota(partial))/(6*24)
                        partial = new_partial
            current = value + b[index] - a[index]
            cumulative[index] += (hota(current)-hota(value))/6
            value = current
    d = hota(changed) - hota(original)
    assert abs(d - cumulative.sum())<1e-9
    assert abs(inside.sum()-cumulative[2])<1e-9
    return d,cumulative,inside


def run():
    guard = f25.gaze.generation_guard()
    official = read(grid.REPORT.with_suffix('.json'))
    reports,details,rows,detail_other = {},[],[],[]
    for budget in grid.BUDGETS:
        root = f25.OUT if budget=='F25' else f25.OUT.with_name(f'face_sports_uniform_{budget.lower()}_fair_20261202')
        manifest = root/'before_GT.json'
        sealed = read(manifest)
        assert len(sealed['units'])==90 and not sealed['GT_open_attempts']
        scores = {d:np.zeros((2,len(SCOPE),2,19)) for d in f25.SPORTS}
        sub = {d:np.zeros((2,len(OTHER),2,19)) for d in f25.SPORTS}
        counts = {d:Counter() for d in f25.SPORTS}
        sub_count = {d:Counter() for d in f25.SPORTS}
        for folder,pin in sealed['units'].items():
            receipt = Path(folder)/'sealed.json'
            row = read(receipt)
            assert sha(receipt)==pin and not row['GT_open_attempts']
            tasks = row['tasks'] + row['reference' if budget=='F25' else 'reused']
            d,v = tasks[0]['pair'],tasks[0]['video']
            by = {t['method']:Path(t['folder']) for t in tasks}
            target = group(v)
            left,right = (matrices(by[k]) for k in (COMPARISON,'P_AT_'+COMPARISON))
            assert left.keys()==right.keys()==target.keys()
            for seq,(scope,subtype) in target.items():
                item = (left[seq],right[seq])
                scores[d][:,scope] += item
                counts[d][scope] += 1
                if subtype is not None:
                    sub[d][:,subtype] += item
                    sub_count[d][subtype] += 1
        for direction,stats in scores.items():
            assert [counts[direction][i] for i in range(3)]==[30,169,267]
            gap,credits,subcredits = shapley(stats,sub[direction])
            expected = next(r[3] for r in official['rankings'] if r[:3]==[direction,budget,COMPARISON])
            assert abs(gap-expected)<1e-9
            change = [hota(right)-hota(left) for left,right in zip(*stats,strict=True)]
            details.append([direction,budget,*change])
            rows.append([direction,budget,*credits,gap])
            detail_other.append([direction,budget,*subcredits,credits[2]])
        reports[budget] = sha(manifest)
    assert not guard
    write(REPORT.with_suffix('.json'),dict(before_GT=reports,rank_summary_sha256=sha(grid.REPORT.with_suffix('.json')),
          exact_group_contribution=rows,within_scope_gaps=details,other_contribution=detail_other,
          other_counts={d:{k:sub_count[d][i] for i,k in enumerate(OTHER)} for d in f25.SPORTS},GT_open_attempts=0))
    REPORT.with_suffix('.md').write_text('\n\n'.join((
        '# 双视野池化人数下的 SportsMOT 排序缺口从哪里来',
        '事后统计，每方向 466 条表达。明暗队服 30、原词表支持的颜色 169、其他 267。'
        '固定两臂逐帧逐句相同的人数。直接复用封存的官方充分统计量。',
        '依次用 FACE 排序的组统计替换双视野池化排序，遍历三组全部六种顺序。'
        '表中贡献精确加和到官方总差。',
        table(['方向','预算','明暗组贡献','颜色组贡献','其他组贡献','复算总差'],rows),
        table(['方向','预算','明暗组内 HOTA 差','颜色组内 HOTA 差','其他组内 HOTA 差'],details),
        '在每次替换其他组时，遍历其四个子类的全部 24 种替换次序。下面的各行精确加和到对应其他组贡献。',
        table(['方向','预算','泛称','明确角色','队伍侧','其余','其他合计'],detail_other),
        table(['方向','泛称','明确角色','队伍侧','其余'],
              [[d,*[sub_count[d][i] for i in range(4)]] for d in f25.SPORTS]),
        '这里的组贡献只描述现有输出。各组统计使用同一匹配协议、同一候选库。'
        '新增教师、训练、GPU 和 GT 文件读取为零。'
        ' [双向排序总表](face_sports_uniform_full_pareto_20261202.md)'
    ))+'\n',encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    run()
