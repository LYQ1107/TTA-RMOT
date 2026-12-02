"""Delay visually unsupported changes in an already observed referring state."""
from math import ceil

import numpy as np
from scipy.special import expit

METHODS = ('TIME','VISUAL','SHAM','ONLINE')


def shape_consistency(before, after):
    """Return per-object overlap of xywh boxes in consecutive real observations."""
    side = np.maximum(0, np.minimum(before[:,:2]+before[:,2:],after[:,:2]+after[:,2:])
                         - np.maximum(before[:,:2],after[:,:2]))
    inter = side.prod(1)
    union = before[:,2:].prod(1)+after[:,2:].prod(1)-inter
    return inter/np.maximum(union,np.finfo(float).tiny)


def stable_patch(color, valid, boxes, before, current):
    usable = valid[before] & valid[current]
    distance = .5*np.square(color[before]-color[current]).sum(-1)
    # Missing pixels never supply corroboration.
    d = (np.where(usable,distance,0).sum(1) / np.maximum(1,usable.sum(1)))
    iou = shape_consistency(boxes[before],boxes[current])
    return usable.any(1) & (d<=.12) & (iou>=.50)


def round_half_up(x):
    return np.floor(np.asarray(x)+.5).astype(int)


def run(obs, boxes, histogram, valid, parent, native, invariant, journal, fps, frames):
    n_obs = parent.shape[1]
    horizon = max(2,ceil(.3*fps))
    default_limit = int(round_half_up(horizon*.5))
    masks = {m:parent.copy() for m in METHODS}
    rank = expit(native)
    if not invariant.any():
        return masks,rank,[],dict(horizon=horizon,fixed_hold=default_limit,eligible=0)
    observed = np.sqrt(histogram)
    # Integer arrays store the beginning, length and previous duration of the active emitted run.
    age = np.ones(parent.shape,np.int32)
    prior = np.zeros_like(age)
    anchor = np.empty_like(age)
    actual_bad = np.zeros(n_obs,np.int32)
    sham_bad = np.zeros_like(actual_bad)
    confirmed = np.zeros_like(parent)
    last = {}
    influence, precision = np.full(2,.5),np.ones(2)
    journal_out = []
    opportunities = 0
    covered_by_visual = 0
    for frame,cols in frames.items():
        tracks = obs[cols,1]
        before = np.array([last.get(t,-1) for t in tracks])
        contiguous = (before>=0)&(obs[before,0]+1==frame)
        prev, cur = before[contiguous],cols[contiguous]
        anchor[:,cols] = cols
        if len(cur):
            stable = stable_patch(observed,valid,boxes,prev,cur)
            perm = np.argsort(obs[cur,1],kind='stable')
            remap = np.empty_like(perm)
            remap[perm] = np.roll(perm,1)
            actual_bad[cur] = actual_bad[prev]+~stable
            sham_bad[cur] = sham_bad[prev]+~stable[remap]
            changed = parent[:,cur]!=parent[:,prev]
            age[:,cur] = np.where(changed,1,age[:,prev]+1)
            prior[:,cur] = np.where(changed,age[:,prev],prior[:,prev])
            anchor[:,cur] = np.where(changed,prev,anchor[:,prev])
            confirmed[:,cur] = ~changed & confirmed[:,prev]
        last.update(zip(tracks,cols,strict=True))
        location = {int(t):int(j) for t,j in zip(tracks,cols,strict=True)}
        batch = journal.get(frame,())
        for q,t,_ in batch:
            confirmed[q,location[t]] = True
        where = invariant[:,None] & (prior[:,cols]>=horizon) & ~confirmed[:,cols]
        col_ages = age[:,cols]
        past = anchor[:,cols]
        actual_ok = actual_bad[cols]==actual_bad[past]
        control_ok = sham_bad[cols]==sham_bad[past]
        w = np.clip(influence/precision,0,1)
        old_sign = (~parent[:,cols]).astype(int)
        online_limit = round_half_up(horizon*w)[old_sign]
        allowed = (where & (col_ages<=default_limit),
                   where & (col_ages<=default_limit) & actual_ok,
                   where & (col_ages<=default_limit) & control_ok,
                   where & (col_ages<=online_limit) & actual_ok)
        for key, mask in zip(METHODS,allowed,strict=True):
            qi, ci = np.nonzero(mask)
            j = cols[ci]
            a = past[qi,ci]
            output = parent[qi,a]
            masks[key][qi,j] = output
            if key=='ONLINE':
                rank[qi,j] = expit((2.*output-1)*np.abs(native[qi,j]))
        time = where & (col_ages<=horizon)
        opportunities += int(time.sum())
        covered_by_visual += int((time&actual_ok).sum())
        index = {int(cur_i):int(prev_i) for cur_i,prev_i in zip(cur,prev,strict=True)}
        for q,t,y in batch:
            j = location[t]
            i = index.get(j)
            if i is None or not invariant[q] or age[q,i]<horizon or actual_bad[j]!=actual_bad[i]:
                continue
            old = bool(parent[q,i])
            if bool(native[q,j]>0)==old:
                continue
            # Only the previous emitted state and current frozen scores are used in this forecast.
            stream = int(old)
            p0 = float(expit(native[q,j]))
            p1 = .25+.5*old
            delta = p1-p0
            journal_out.append(dict(frame=frame,query=q,column=j,old=i,positive=old,weight=float(w[stream]),
                                    source=p0,past=p1,mixture=float(p0+w[stream]*delta),teacher=y))
            influence[stream] += delta*(y-p0)
            precision[stream] += delta*delta
    return masks,rank,journal_out,dict(horizon=horizon,fixed_hold=default_limit,
              eligible=opportunities,visual_stable=covered_by_visual)
