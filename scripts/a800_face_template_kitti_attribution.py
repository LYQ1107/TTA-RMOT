"""Post-seal diagnosis of fixed-count swaps by official KITTI category and video."""
from collections import Counter,defaultdict
import csv
from pathlib import Path

import numpy as np
from scripts.a800_face_stay_switch_analysis import labels,subset_metadata
from scripts.a800_face_relational_template_report import ROOT,PUBLIC,frame_index,read,file_sha,atomic_json,NAMES,table


def report():
    master=read(ROOT/'count_seal.json')
    assert master['parent']==file_sha(ROOT/'full_seal.json')
    path=Path('results/multidomain_generality/source_query_categories.csv')
    with path.open() as src:
        cats={(r['video'],r['expression']):r['category'] for r in csv.DictReader(src)}
    by=defaultdict(Counter)
    for k,h in master['files'].items():
        p,v=k.split('/')
        if p not in ('C2','C5'):
            continue
        data=ROOT/'count'/(k+'.json')
        assert file_sha(data)==h
        md=subset_metadata('KITTI-V2',v)
        obs,y=labels(md,'KITTI-V2',v)
        byq={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        addr={tuple(x):i for i,x in enumerate(obs)}
        for item in read(data):
            f,q=frame_index()[item['key']]
            lab=y[byq[q['query']],[addr[f['t'],tr] for tr in f['track_ids']]]
            pos=set(np.flatnonzero(lab))
            s=item['sub']['INDEPENDENT']
            sets=[set(z) for z in s['chosen']]
            a,b=sets[NAMES.index('MEAN')],sets[NAMES.index('OTHER')]
            assert len(a)==len(b)==s['k']
            stats=dict(rows=len(s['ix']),selected=len(a),base=len(a&pos),other=len(b&pos),added=len((b-a)&pos),
                       lost=len((a-b)&pos),exchanges=len(b-a))
            for location,cat in ((v,cats[v,q['query']]),(v,'ALL'),('ALL',cats[v,q['query']]),('ALL','ALL')):
                by[p,location,cat].update(stats)
    rows=[]
    for (p,v,cat),a in sorted(by.items()):
        rows.append([p,v,cat,*[a[k] for k in ('rows','selected','base','other','exchanges','added','lost')],a['other']-a['base']])
    totals=read(PUBLIC/'face_relational_template_20261201.json')['rows']
    for p in ('C2','C5'):
        for mode,k in [('MEAN','base'),('OTHER','other')]:
            row=next(x for x in totals if x[:3]==[p,'INDEPENDENT',mode])
            assert int(row[10])==by[p,'ALL','ALL'][k]
    name='face_relational_template_kitti_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,count_seal=file_sha(ROOT/'count_seal.json'),category_sha=file_sha(path)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# KITTI 固定人数换人的来源',
        '这是看到总体结果后的归因。C2 与 C5 使用相同目标视频，但源权重、已购问题和固定人数各依其自身封存记录。比较仅截距与加入其它查询描述的读出。独立样本从同一句下排除先前和本帧已问过的人。',
        table(['方向','视频','类别','独立格','选择数','仅截距 TP','其它句 TP','换入总数','换回真','换失真','净恢复'],rows),
        '按官方行人/车辆映射拆分，先验预测与人数均已封存。四视频仅报点估计。'])+'\n')


if __name__=='__main__':
    report()
