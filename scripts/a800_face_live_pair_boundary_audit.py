"""Compare the three same-cost acquisitions against frozen fixed-candidate matches."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import a800_face_live_pair_boundary as r


def pair_score(labels, probs):
    if labels[0]==labels[1]:
        return 'same_label'
    d=(int(labels[0])-int(labels[1]))*(probs[0]-probs[1])
    return 'correct' if d>0 else ('wrong' if d<0 else 'tie')


def unit(item):
    from scripts.a800_face_proxy_risk import truth

    result=r.verify(item)
    assert not result['GT_open_attempts']
    d,v=result['key'].split('/')
    _,target=r.gaze.PAIRS[d]
    md=r.gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    frame=r.gaze.by_frame(obs)
    y=truth(md,target,v)
    load=lambda name:r.official.fair.source_mask(result['tasks'][name],result['pins'][name],md)
    p, fp=load('BASE'),load('BASE_FIXED')
    effects={}
    for a,ref in (('TARGET',p),('RANDOM',p),('TARGET_FIXED',fp),('RANDOM_FIXED',fp)):
        after=load(a)
        add,drop=after&~ref, ref&~after
        if a.endswith('_FIXED'):
            for cols in frame.values():
                np.testing.assert_array_equal(after[:,cols].sum(1),ref[:,cols].sum(1))
        effects[a]=dict(add_true=int((add&y).sum()),drop_true=int((drop&y).sum()),
                        add_false=int((add&~y).sum()),drop_false=int((drop&~y).sum()))

    meter=result['audit']
    scope=r.verify(meter['events'])
    counts={a:Counter() for a in r.STATES}
    for t,x in scope.items():
        ix=frame[int(t)]
        q=x['query']
        col={int(obs[i,1]):i for i in ix}
        anchor=col[x['anchor_track']]
        for arm,k in (('CONTROL',x['old']),('TARGET',x['target']['track_id']),('RANDOM',x['random']['track_id'])):
            replace=col[k]
            if arm=='CONTROL':
                other=x['control_prob']
            else:
                other=x['measured'][arm][x['slot']]['probability']
            pressed=(p[q,anchor],p[q,replace])
            gt=(y[q,anchor],y[q,replace])
            row=counts[arm]
            row['pairs']+=1
            row[pair_score(gt,(x['anchor_prob'],other))]+=1
            row['true_alternative']+=int(y[q,replace])
            row['base_cross']+=int(pressed[0]!=pressed[1])
            row['base_wrong_switch_available']+=int(pressed[0]!=pressed[1] and gt[0]!=gt[1] and
                                                   pressed[0]!=gt[0])
    return result['key'],dict(changes=effects,teacher_pairs=counts,source=item)


if __name__=='__main__':
    marker=r.OUT/'tracking'/'before_GT.json'
    index=r.read(marker)
    assert not index['GT_open_attempts'] and len(index['units'])==148
    assert all(r.sha(Path(h))==sha for h,sha in index['sources'].items())
    with ProcessPoolExecutor(8) as pool:
        data=dict(pool.map(unit,(a for a in index['units'].items() if 'tracking/masks' not in a[0] and
                                 'events' in r.verify(a)['audit'])))
    assert len(data)==12
    dirs=defaultdict(lambda:defaultdict(Counter))
    for key, a in data.items():
        for arm,row in a['teacher_pairs'].items():
            dirs[key[:2]][arm].update(row)
    r.write(r.OUT/'AUDIT.json',dict(per_unit=data,per_direction=dirs,source=r.pin(marker),
            class_scope='fixed candidate assignment; true matching accessed only after the predictions were sealed'))
    print({d:{a:dict(c) for a,c in m.items()} for d,m in dirs.items()},flush=True)
    selected = {k:v for k,v in index['units'].items() if r.verify((k,v))['key'] in data}
    pilot = r.OUT/'pilot_eval'
    queries = sum(r.verify(x)['audit']['queries'] for x in selected.items())
    r.write(pilot/'before_GT.json',dict(units=selected,totals=dict(videos=12,queries=queries),
         GT_open_attempts=0,sources=dict([r.pin(marker)]),seconds=0.))
    reduced = r.official.evaluate(pilot,methods=r.METHODS,expected_units=12,
                                  comparisons=[('TARGET','BASE'),('TARGET_FIXED','BASE_FIXED')])
    assert not reduced['official']
    r.write(r.OUT/'PILOT.json',reduced)
    print('PILOT', queries, {d:{m:v['HOTA'] for m,v in row.items()}
                             for d,row in reduced['metrics']['native'].items()},flush=True)
