"""How much headroom can explicit image-side queries alone provide? Post-seal offline diagnostic."""
from collections import Counter
import csv
from pathlib import Path
import re

import numpy as np

from scripts.a800_face_conditional_transfer import PUBLIC, atomic_json, read, file_sha
from scripts.a800_face_chromatic import cases
from scripts.a800_face_chromatic_attribution import read_stats
from scripts.a800_face_parent_gaze_full import OUT, PILOT, SEEN
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_measurement_tables import table

SIDE = re.compile(r'\b(?:on|to) (?:the )?(left|right)(?:[- ]hand)?(?: side| half)?(?: of (?:the )?(?:frame|image|scene|screen|road|street|court|field))?[ .!?]*$')
DIRECTION = re.compile(r'\b(?:turn(?:s|ing|ed)?|towards?|facing|heading|headed|driv(?:e|es|ing)|walk(?:s|ed|ing)?|mov(?:e|es|ing)|running|lane[- ]change)\b')


def literal_side(text):
    if DIRECTION.search(text.lower()):
        return None
    return SIDE.search(text.lower())


def run():
    full = read(PUBLIC/'face_parent_gaze_full_20261201.json')
    stats = {p:np.zeros((2,2,19)) for p in full['results']}
    counts = {p:Counter() for p in stats}
    texts = {p:set() for p in stats}
    for c in cases():
        p,v = c['pair'],c['evaluated_video']
        folder = (PILOT if (p,v) in SEEN else OUT)/'active'/p/v/'LEARN'
        original = read_stats(folder)
        gt_count = {}
        with (folder/'results/pedestrian_detailed.csv').open() as f:
            for r in csv.DictReader(f):
                if r['seq']!='COMBINED':
                    gt_count[r['seq']]=float(r['HOTA_TP___50'])+float(r['HOTA_FN___50'])
        qs = read(Path(c['temporal_queries']))['queries']
        names = {str(q['query_text']).lower() for q in qs}
        for q in qs:
            key = v+'+'+q['query_id']
            query = q['query_text'].lower()
            a = original.pop(key)
            stats[p][0] += a
            counts[p]['total'] += 1
            m = literal_side(query)
            if m:
                texts[p].add(query)
                counts[p]['eligible']+=1
                other = 'right' if m[1]=='left' else 'left'
                alternative = query[:m.start(1)]+other+query[m.end(1):]
                counts[p]['opposite_in_same_video'] += alternative in names
                stats[p][1] += gt_count[key]
            else:
                stats[p][1] += a
        assert not original
    rows, results=[], {}
    for p,(old,ideal) in sorted(stats.items()):
        base = float(hota(old));upper = float(hota(ideal));n=counts[p]
        assert abs(base-full['results'][p]['metrics']['active/LEARN']['HOTA']) < 1e-9
        result=dict(counts=n,texts=sorted(texts[p]),base=base,optimistic_upper=upper,max_gain=upper-base)
        results[p]=result
        rows.append([p,n['eligible'],n['total'],n['opposite_in_same_video'],base,upper,upper-base])
    atomic_json(PUBLIC/'face_horizontal_opportunity_20261201.json',dict(results=results,primary=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_horizontal_opportunity_20261201.md').write_text('# 一次水平镜像复核最多能解决多大缺口\n\n'+
      table(['方向','明确绝对方位句','总查询','同视频有逐字反义句','现有 HOTA','受限理想上界','最大可能提升'],rows)+
      '\n\n离线上界，仅作诊断。使用原始表达中结尾明确指向左右边或左右半区的保守英语模板，排除转弯、行进或朝向词。合格序列即使能达到完美匹配与关联，其他所有已封存输出维持原样，通过逐阈值把这些序列的分子、分母替换为官方 GT 数计算最乐观值。该理想值可超过固定 MOT 的可实现范围。只限定此文本范围，不能外推到所有空间关系或视觉干预。报告全部命中原文、漏掉的句式不计。未调用教师。\n')


if __name__=='__main__':run()

