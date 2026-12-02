"""Audit lexical and mask-change subsets after the foreground predictions are sealed."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_foreground as test
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_kitti_tracker_type import intent
from flex_uda.active.query_entailment import describe

scene, bank, live = test.scene, test.bank, test.live


def unit(item):
    u,path,digest=item
    root=Path(path)
    assert live.sha(root/'sealed.json')==digest
    row=bank.read(root/'sealed.json')
    assert not row['GT_open_attempts'] and row['actions']==live.sha(root/'actions.json')
    actions=bank.read(root/'actions.json')
    old,meta,obs,_,texts,_,_=scene.parse_inputs(u)
    d,v=old['direction'],old['video']
    t=scene.PAIRS[d][1]
    y=truth(meta,t,v)
    loc={tuple(row):i for i,row in enumerate(obs)}
    stats=defaultdict(lambda:defaultdict(Counter))
    for i,x in enumerate(row['rows']):
        q,tr=x['action']['q'],x['action']['track']
        label=bool(y[q,loc[x['frame'],tr]])
        text=texts[q]
        groups={'ALL','COLOR' if scene.vision.atoms(text) else 'NO_COLOR'}
        groups.add('GRAPH_CHANGED' if x['geometry']['changed'] else 'GRAPH_IDENTICAL')
        for tag,_ in scene.descriptors(text,t):
            groups.add(tag.upper())
        if t=='KITTI-V2':
            groups.add(('TYPE_UNKNOWN','VEHICLE','PEDESTRIAN')[intent(text)[0]])
        if t=='SportsMOT' and (tags:=describe(text)) and tags & {'libero','goalkeeper'}:
            groups.add('EXPLICIT_ROLE')
        for g in groups:
            for m in test.ARMS:
                a=actions[m][i]
                p=float(a['answer'])
                stats[g][m].update(n=1,positive=int(label),squared_error=(p-label)**2,
                                   tp=int(a['edit'] and label),fp=int(a['edit'] and not label))
    return d,dict(stats)


def main():
    p=test.OUT/'before_GT.json'
    s=bank.read(p)
    assert not s['GT_open_attempts'] and bank.read(test.OUT/'official.json')['seal']==live.sha(p)
    source=scene.OUT/'plan.json'
    assert bank.read(test.OUT/'plan.json')['input_sha']==live.sha(source)
    tasks=[]
    for u in bank.read(source)['units']:
        c=u['case']
        root=str(test.OUT/'units'/c['pair']/c['evaluated_video'])
        tasks.append((u,root,s['units'][root]))
    result=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    with ProcessPoolExecutor(12) as pool:
        for d,x in pool.map(unit,tasks):
            for g,content in x.items():
                for m,values in content.items():
                    result[d][g][m].update(values)
    main=bank.read(scene.PUBLIC/(test.NAME+'.json'))
    assert main['prediction_sha']==live.sha(p)
    for d,values in main['directions'].items():
        for m,c in values['counts'].items():
            group=result[d]['ALL'][m]
            assert (c['total'],c['matched'],c['tp'],c['fp'])==tuple(group[key] for key in ('n','positive','tp','fp'))
            assert np.isclose(c['brier'],group['squared_error'],atol=1e-12,rtol=0)
    bank.atomic_json(scene.PUBLIC/(test.NAME+'_slices.json'),dict(seal=live.sha(p),GT_only_after_seal=True,directions=result))


if __name__=='__main__':
    main()
