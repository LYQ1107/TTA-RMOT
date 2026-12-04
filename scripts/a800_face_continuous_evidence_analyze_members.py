"""Attribute same-count membership changes after the predictions are sealed."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import re

import numpy as np

import a800_face_continuous_evidence as r
from scripts.a800_face_proxy_risk import truth

ARMS = ('A_AT_P','G_AT_P','V_AT_P','FIXED_AT_P','RECURSIVE_AT_P')


def crowded(md, obs, video):
    values = np.asarray([x.split(',')[2:6] for x in md['videos'][video]['lines']], float)
    mask = np.zeros(len(values),bool)
    for cols in r.gaze.by_frame(obs).values():
        x,y,w,h = values[cols].T
        lowx = np.maximum.outer(x,x)
        lowy = np.maximum.outer(y,y)
        highx = np.minimum.outer(x+w,x+w)
        highy = np.minimum.outer(y+h,y+h)
        common = np.maximum(highx-lowx,0)*np.maximum(highy-lowy,0)
        union = np.add.outer(w*h,w*h)-common
        iou = common/np.maximum(union,1e-9)
        np.fill_diagonal(iou,0)
        mask[cols] = iou.max(axis=0)>=.25
    return mask


def groups(md, target, obs, video):
    txt = [q['query_text'] for q in md['episodes']]
    all_q = np.ones(len(txt),bool)
    all_obs = np.ones(len(obs),bool)
    yield 'All', all_q, all_obs
    if target=='Dance':
        neighbor = crowded(md,obs,video)
        yield 'Candidate overlap', all_q, neighbor
        yield 'No candidate overlap', all_q, ~neighbor
    elif target=='KITTI-V2':
        group = [r.road.query_group(q) for q in txt]
        for label, c in (('Car',1),('Pedestrian',2)):
            yield label, np.asarray([kind==c for _,kind in group]), all_obs
        for state in ('moving','still','direction'):
            yield state,np.asarray([name==state for name,_ in group]),all_obs
        yield 'Left or right',np.asarray([r.parse(t) is not None for t in txt]),all_obs
    else:
        for label, pattern in (('Left or right team',r'\b(?:left|right)[- ]side\s+team\b'),
                               ('Specialist role',r'\b(?:goalkeeper|libero|referee|umpire|setter|catcher|pitcher)\b'),
                               ('Motion action',r'\b(?:run\w*|mov\w*|pass\w*|receiv\w*|shoot\w*|dribbl\w*)\b')):
            yield label,np.asarray([bool(re.search(pattern,q.lower())) for q in txt]),all_obs


def directions(item):
    p = r.verify(item)
    direction, video = p['key'].split('/')
    _,target = r.gaze.PAIRS[direction]
    md = r.gaze.subset_metadata(target,video)
    obs = np.asarray(md['videos'][video]['observations'])
    tasks,pins=p['tasks'],p['pins']
    load=lambda name:r.official.fair.source_mask(tasks[name],pins[name],md)
    baseline = load('P_AT_P')
    y = truth(md,target,video)
    fixed = {}
    parts = list(groups(md,target,obs,video))
    for arm in ARMS:
        current=load(arm)
        added=current & ~baseline
        removed=baseline & ~current
        assert added.sum()==removed.sum()
        bits=(added&y, removed&y, added&~y, removed&~y)
        fixed[arm]={label:np.array([int(x[np.ix_(query,cols)].sum()) for x in bits],np.int64)
                    for label,query,cols in parts}
    return p['key'], fixed


if __name__=='__main__':
    s=r.OUT/'tracking'/'before_GT.json'
    p=r.read(s)
    assert not p['GT_open_attempts'] and len(p['units'])==148
    assert all(r.sha(r.Path(k))==v for k,v in p['sources'].items())
    totals=defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(4,np.int64))))
    by_video={}
    with ProcessPoolExecutor(12) as pool:
        for key,data in pool.map(directions,p['units'].items()):
            for arm,parts in data.items():
                for name,x in parts.items():
                    totals[key[:2]][arm][name]+=x
            by_video[key]={arm:{k:v.tolist() for k,v in d.items()} for arm,d in data.items()}
    result={d:{a:{c:n.tolist() for c,n in o.items()} for a,o in arms.items()} for d,arms in totals.items()}
    r.write(r.OUT/'MEMBERS.json',dict(source=r.pin(s),fields=['true_add','true_remove','false_add','false_remove'],
                                    by_direction=result,by_video=by_video))
    print({d:x['RECURSIVE_AT_P']['All'] for d,x in result.items()},flush=True)
