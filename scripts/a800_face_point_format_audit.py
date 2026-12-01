"""Check native point objects in immutable completions, then measure their assignment."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from scripts.a800_face_point_glance import ROOT, PUBLIC, assign, atomic_json, file_sha, generation_guard, inputs, read
from scripts.a800_face_measurement_tables import table

OUTPUT = ROOT.parent / 'face_point_format_audit_20261201'


def coordinates(reply):
    if not reply['ended'] or reply['status'] != 'invalid_coordinates':
        return []
    content = reply['text'].strip()
    if content.startswith('```') and content.endswith('```'):
        content = content.split('\n', 1)[1].rsplit('```', 1)[0]
    try:
        items = json.loads(content)
    except ValueError:
        return []
    if not isinstance(items, list) or not items:
        return []
    points = []
    for item in items:
        p = item.get('point_2d') if isinstance(item, dict) else None
        if not isinstance(p, list) or len(p) != 2:
            return []
        if any(type(x) not in (float, int) or not np.isfinite(x) or not 0 <= x <= 1000 for x in p):
            return []
        points.append(p)
    return points


def extract():
    guard = generation_guard()
    seal = read(ROOT / 'forecast_seal.json')
    _, bank = inputs()
    records = []
    for path, expected in seal['units'].items():
        assert file_sha(path) == expected
        video = read(Path(path))
        for item in video['items']:
            points = coordinates(item['loc'])
            if not points:
                continue
            r = bank[item['key']]
            selected, matches = assign(np.asarray(points), r['boxes'], video['size'])
            records.append(dict(key=item['key'], target=Path(path).parent.name, video=Path(path).stem,
                                points=points, selected=selected.tolist(), assignments=matches,
                                parents={p:d['parent'] for p,d in item['directions'].items()}))
    OUTPUT.mkdir(exist_ok=True)
    raw = OUTPUT / 'raw.json'
    atomic_json(raw, records)
    assert not guard
    atomic_json(OUTPUT / 'seal.json', dict(sha=file_sha(raw), gt_opens=len(guard),
                prior_seal=file_sha(ROOT/'forecast_seal.json')))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
    seal = read(OUTPUT/'seal.json')
    assert file_sha(OUTPUT/'raw.json') == seal['sha'] and seal['gt_opens'] == 0
    _, bank = inputs()
    stats = defaultdict(Counter)
    total = Counter()
    for entry in read(OUTPUT/'raw.json'):
        r = bank[entry['key']]
        gt = load_eval_gt(gt_root(entry['target']), entry['video'], r['query']).get(r['frame'], [])
        boxes = np.asarray(r['boxes'], dtype=float)
        boxes[:, 2:] += boxes[:, :2]
        matched = matched_pairs(overlaps(boxes, [b for _,b in gt]), list(range(len(boxes))))
        y = np.isin(np.arange(len(boxes)), list(matched))
        total.update(lists=1, points=len(entry['points']), assigned=len(entry['assignments']), gt=len(gt))
        for p, parent in entry['parents'].items():
            for name, mask in [('PARENT', parent), ('NATIVE_POINTS', entry['selected'])]:
                output = np.array(mask, dtype=bool)
                stats[p,name].update(lists=1,tp=int((output & y).sum()),fp=int((output & ~y).sum()),
                                      fn=int((~output & y).sum()))
    rows = [[p,name,*[c[k] for k in ('lists','tp','fp','fn')]] for (p,name),c in sorted(stats.items())]
    dest = 'face_point_format_result_20261201'
    atomic_json(PUBLIC/(dest+'.json'),dict(physical=total,rows=rows,seal=seal))
    (PUBLIC/(dest+'.md')).write_text('\n\n'.join(['# 已封存原生点对象的额外诊断',
        f"保留完整 EOS 与原文的 {total['lists']} 个列表，共 {total['points']} 个模型点，"
        f"其中 {total['assigned']} 个可一对一落入 MOT 框，官方 GT 共 {total['gt']} 个目标观测。",
        table(['方向','方法','列表','TP','FP','FN'],rows),
        '按同一候选全集的一对一标签计数。两个源模型共享原图与教师回答。此表仅覆盖额外能够完整解析的表达，样本按输出格式事后选取，不代表所有视频。原先预登记探针与真实推理时间保持原值。本次新增模型调用为零。[核查口径](face_point_format_audit_20261201.md) · [原实验](face_point_glance_20261201.md)'])+'\n')


if __name__ == '__main__':
    {'extract':extract,'evaluate':evaluate}[sys.argv[1]]()
