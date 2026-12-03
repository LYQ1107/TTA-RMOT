"""Separate per-address quality and tracking-list effects after fixed-count seals."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_paid_heading_rank as paid
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth

NAME = paid.NAME + '_ATTRIBUTION'
gaze, read, sha, write = paid.gaze, paid.read, paid.sha, paid.write


def run():
    seal = paid.OUT / 'prediction_seal.json'
    official = paid.OUT / 'prediction_official.json'
    registered = read(seal)
    results = read(official)
    assert not registered['GT_open_attempts'] and results['source'] == sha(seal)
    assert all(sha(Path(p)) == h for p, h in results['receipts'].items())
    per = []
    for unit in registered['videos']:
        tasks = unit['tasks']
        d, v = (tasks['BASE'][k] for k in ('pair', 'video'))
        if 'FACING_FIXED' not in tasks:
            continue
        for name, t in tasks.items():
            assert sha(Path(t['folder']) / 'predictions_seal.json') == unit['pins'][name]
        meta = gaze.subset_metadata('KITTI-V2', v)
        obs = meta['videos'][v]['observations']
        ids = {tuple(o): i for i, o in enumerate(obs)}
        qids = {e['expression_id']: i for i, e in enumerate(meta['episodes'])}
        tape, audited = paid.read_tape(v, d)
        y = truth(meta, 'KITTI-V2', v)
        selected = {name: gaze.mask_from_seal(Path(t['folder']), meta) for name, t in tasks.items()}
        direct_lists = Counter((frame, name) for frame, name, *_ in tape)
        slots = defaultdict(Counter)
        for t, q, k, joint, facing in tape:
            i, j = qids[q], ids[t, k]
            for a, p in (('JOINT', joint), ('FACING', facing)):
                slots[a]['true' if y[i, j] else 'false'] += 1
                if p > 0:
                    slots[a]['TP' if y[i, j] else 'FP'] += 1
                elif not p:
                    slots[a]['unknown'] += 1
        edits = {}
        for name, mask in selected.items():
            if name == 'BASE':
                continue
            plus = mask & ~selected['BASE']
            minus = ~mask & selected['BASE']
            edits[name] = dict(add=int(plus.sum()), remove=int(minus.sum()), true_add=int((plus & y).sum()),
                               true_remove=int((minus & y).sum()))
        per.append(dict(pair=d, video=v, single_address=sum(n == 1 for n in direct_lists.values()),
                        multi_address=sum(n > 1 for n in direct_lists.values()), slots=slots, edits=edits,
                        planned=audited['requested']))
    rows = []
    amounts = []
    for d in ('C2', 'C5'):
        group = [z for z in per if z['pair'] == d]
        sums = {a: sum((Counter(z['slots'][a]) for z in group), Counter()) for a in ('JOINT', 'FACING')}
        for a, z in sums.items():
            amounts.append([d, a, sum(g['single_address'] for g in group), sum(g['multi_address'] for g in group),
                            z['true'], z['TP'], z['FP'], z['unknown']])
        for a in paid.ARMS:
            counts = sum((Counter(z['edits'][a]) for z in group), Counter())
            rows.append([d, a, *[counts[k] for k in ('add', 'remove', 'true_add', 'true_remove')]])
    write(PUBLIC / f'{NAME}.json', dict(per_video=per, source=sha(seal), official=sha(official)))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# 反向车排序证据从原问到跟踪名单的实际覆盖',
        '【GT，仅诊断】仅在双向预测全封存后读取官方匹配。对照每个方向实际买问的候选及'
        '固定同一人数时的名单变化。表中「多候选」只数同句同帧至少付费两次的名单。',
        table(['方向', '答复', '当帧单候选名单', '当帧多候选名单', '真候选', '真肯定', '误肯定', '未知'], amounts),
        table(['方向', '读出', '新增行', '删除行', '新增真匹配', '删除真匹配'], rows),
        '新问的方向信号在探针上可比较全部可见车。在实际原时钟中，付费覆盖稀疏，'
        '固定人数编辑主要以有证据轨迹和未付费轨迹对换，不能视为全名单已获得同等证据。'
        '没有新增教师、预测或 GT 输入到方法。',
        '[完整轨迹官评](face_kitti_paid_heading_rank_20261203.md)',
    )) + '\n')
    print(rows, amounts, flush=True)


if __name__ == '__main__':
    run()
