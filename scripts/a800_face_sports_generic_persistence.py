"""Causal ordinal memory for generic SportsMOT player descriptions."""
import re
from collections import Counter

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_sports_uniform_affinity as ancestry
from scripts.a800_face_observable_clock import blocks

MODES = ('ALIAS','TEMPORAL','RECURSIVE','SHAM')
NAME = 'face_sports_generic_persistence_20261202'
PATTERN = re.compile(r'(?:(?:basketball|football|soccer|volleyball) )?players?')


def expressions(texts):
    ids, generic, named, sports = [], [], [], set()
    for i,text in enumerate(texts):
        value = text.lower().strip(' .')
        if not PATTERN.fullmatch(value):
            continue
        ids.append(i)
        if ' ' in value:
            named.append(i)
            sports.add(value.split()[0])
        else:
            generic.append(i)
    return ids, generic+named if generic and len(sports)==1 else []


def order(obs,source,mask,signs,locked,texts,events):
    gaze, fair = ancestry.gaze,ancestry.fair
    original = fair.score_order(source,mask,signs,obs)
    outputs = {arm:original.copy() for arm in MODES}
    ids, aliases = expressions(texts)
    if not ids:
        return original,outputs,Counter()
    paid = set()
    mix = ancestry.Mixing()
    _,run,_ = blocks(obs)
    by_query = np.array(ids,dtype=int)
    aliases = [ids.index(q) for q in aliases]
    local = {q:i for i,q in enumerate(ids)}
    previous, last = {},None
    cost = Counter()
    for frame,cols in gaze.by_frame(obs).items():
        tracks = obs[cols,1]
        loc = {int(track):i for i,track in enumerate(tracks)}
        last_state = previous if last==frame-1 else {}
        last = frame
        current = (rankdata(source[by_query[:,None],cols],axis=1)-.5)/len(cols)
        if aliases:
            current[aliases] = current[aliases].mean(axis=0)
        aged = np.array([t in last_state for t in tracks])
        stored = np.column_stack([last_state.get(t,current[:,j]) for j,t in enumerate(tracks)])
        memory = .75*stored + .25*current
        previous = dict(zip(tracks,memory.T,strict=True))
        if aged.any():
            weight = np.array([mix.coefficient('generic',t) for t in tracks])
            sham = memory.copy()
            sham[:,aged] = .75*np.roll(stored[:,aged],1,axis=1) + .25*current[:,aged]
        else:
            weight = np.full(len(tracks),.5)
            sham = memory
        for i,q in enumerate(ids):
            for keep in (False,True):
                pos = np.flatnonzero(~locked[q,cols] & (mask[q,cols]==keep))
                if len(pos)<2:
                    continue
                slots = np.sort(original[q,cols[pos]])[::-1]
                x,y,bogus = current[i,pos],memory[i,pos],sham[i,pos]
                values = (x,(x+y)*.5,x+weight[pos]*(y-x),(x+bogus)*.5)
                for arm,s in zip(MODES,values,strict=True):
                    j = pos[np.argsort(-s,kind='stable')]
                    outputs[arm][q,cols[j]] = slots
        for q,t,y in events.get(frame,()):
            if q not in local:
                continue
            i,j = local[q],loc[t]
            key = q,run[cols[j]]
            if key in paid:
                continue
            paid.add(key)
            if not aged[j]:
                continue
            a,b = current[i,j],memory[i,j]
            p = a+weight[j]*(b-a)
            cost.update(audits=1,source_brier=(a-y)**2,visual_brier=(b-y)**2,
                        half_brier=((a+b)/2-y)**2,adaptive_brier=(p-y)**2)
            mix.add('generic',t,a,b,y)
    return original,outputs,cost


def contract():
    obs = np.array([[1,11],[1,7],[2,11],[2,7],[3,11],[4,11],[4,7]])
    source = np.array([[1.,2.,3.,1.,1.,1.,2.],[1.,2.,3.,1.,1.,1.,2.],[2.,1.,1.,2.,1.,2.,1.]])
    mask = np.ones_like(source,dtype=bool)
    lock = np.zeros_like(mask)
    lock[:,[1,3]] = True
    sign = np.zeros_like(source,dtype=np.int8)
    texts = ['player','soccer player','goalkeeper']
    events = {1:[(0,11,1.)],2:[(0,7,0.)]}
    before, predicted, seen = order(obs,source,mask,sign,lock,texts,events)
    _, prefix,_ = order(obs[:4],source[:,:4],mask[:,:4],sign[:,:4],lock[:,:4],texts,events)
    assert seen['audits']==1
    for arm,plot in predicted.items():
        np.testing.assert_array_equal(plot[lock],before[lock])
        np.testing.assert_array_equal(plot[:,:4],prefix[arm])
        np.testing.assert_array_equal(plot[2],before[2])
    assert expressions(['player','soccer player','basketball player'])[1]==[]
    print('PASS alias scope, paid ordering, identity gaps and causal prefixes',flush=True)
