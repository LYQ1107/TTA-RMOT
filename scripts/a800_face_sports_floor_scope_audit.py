"""Measure the label composition of playing-surface edits after predictions seal."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_sports_floor_scope as floor
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_measurement_tables import table

NAME = 'face_sports_floor_scope_20261202_AUDIT'
REPORT = floor.REPORT.with_name(NAME)
gaze,read,write,sha = floor.gaze,floor.read,floor.write,floor.sha
METHODS = floor.MODELS[:3]


def image_sport(episodes):
    categories = {'basketball player':'basketball','volleyball player':'volleyball',
                  'football player':'football','soccer player':'football'}
    found = {categories[x['query_text'].lower()] for x in episodes if x['query_text'].lower() in categories}
    return next(iter(found)) if len(found)==1 else 'unknown'


def one(item):
    name,h=item
    pin = Path(name)/'sealed.json'
    assert sha(pin)==h
    unit=read(pin)
    assert not unit['GT_open_attempts']
    parent=unit['parent']
    d,v=parent['pair'],parent['video']
    bank=gaze.subset_metadata('SportsMOT',v)
    group=image_sport(bank['episodes'])
    ids={e['expression_id']:i for i,e in enumerate(bank['episodes'])}
    original=gaze.mask_from_seal(Path(parent['folder']),bank)
    reference=truth(bank,'SportsMOT',v)
    labels={name:[ids[x] for x in unit[key]] for name,key in (('generic','generic'),('all_player','scope'))}
    labels['specified'] = sorted(set(labels['all_player'])-set(labels['generic']))
    data={}
    for m in METHODS:
        spec=unit['arms'][m]
        new=gaze.mask_from_seal(Path(spec['task']['folder']),bank) if spec['task'] else original
        assert spec['added']==int((new&~original).sum()) and spec['dropped']==int((~new&original).sum())
        result={}
        for k,order in labels.items():
            a,b,y=original[order],new[order],reference[order]
            add,drop=b&~a,a&~b
            result[k]=dict(add_matched=int((add&y).sum()),add_unmatched=int((add&~y).sum()),
                           drop_matched=int((drop&y).sum()),drop_unmatched=int((drop&~y).sum()),
                           positive_original=int((a&y).sum()),negative_original=int((a&~y).sum()))
        data[m]=result
    evidence=floor.OUT/'observations'/v
    src=evidence/'sealed.json'
    p=evidence/'floor.npz'
    assert sha(src)==unit['scene_sha'] and sha(p)==read(src)['data']
    with np.load(p) as inputs:
        signs=inputs['signs']
    matches=reference[labels['generic']]
    regions={k:dict(observations=int((signs==s).sum()),target=int(matches[:,signs==s].sum()),
                    total=int(matches[:,signs==s].size)) for k,s in (('outside',-1),('unknown',0),('inside',1))}
    return f'{d}/{v}',dict(sport=group,regions=regions,edit=data,usage=unit['usage'],trust=unit['trust'])


def run():
    p=floor.OUT/'before_GT.json'
    seal=read(p)
    assert not seal['GT_open_attempts'] and len(seal['units'])==90
    with ProcessPoolExecutor(8) as workers:
        units=dict(workers.map(one,sorted(seal['units'].items())))
    counts=defaultdict(Counter)
    scenes=defaultdict(Counter)
    for key,row in units.items():
        d=key.split('/')[0]
        for arm,labels in row['edit'].items():
            for k,v in labels.items():
                counts[d,arm,k].update(v)
        if d=='C3':
            for region,v in row['regions'].items():
                scenes[row['sport'],region].update(v)
    changes=[]
    for (d,m,k),x in sorted(counts.items()):
        changes.append([d,m,k,*[x[f] for f in ('add_matched','add_unmatched','drop_matched','drop_unmatched')]])
    vi=[]
    for (s,k),x in sorted(scenes.items()):
        vi.append([s,k,x['observations'],x['target'],x['total'],x['target']/x['total'] if x['total'] else None])
    doc='# 场地信号改到了哪些行\n\n'
    doc+=('【仅离线】使用预测封存后的固定候选匹配。误报和漏检统计基于全候选一对一对应，'
          '与 TrackEval 在每个筛选名单上重新配对的净 TP50/FP50 有所区别。'
          '场内外的真行率只使用精确泛称表达。场地像素证据只按 45 个物理剪辑计一次。\n\n')
    doc+=table(['运动','像素判断','候选观测','泛称真行','泛称总行','真行率'],vi)+'\n\n'
    doc+=table(['方向','方法','语言范围','增真','增错','删真','删错'],changes)+'\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(input=sha(p),rows=units,regions=vi,changes=changes,gt_is_offline=True))
    print(changes,vi,flush=True)


if __name__=='__main__':
    run()
