"""Causal transport of a paid referring answer using a physical change clock."""
from collections import defaultdict

import numpy as np
from scipy.special import expit, logit, softmax


FORECASTS = ('SOURCE','HOLD','TIME','STATE','SHAM','ADAPT')
READOUTS = FORECASTS[1:]
EXPERTS = np.array([0,1,2,3])
HORIZON = 4.8


def change_clocks(obs, boxes, canvas, hist, fps, frames):
    """Use current/earlier images and boxes to build per-track cumulative change."""
    centers = (boxes[:, :2] + .5 * boxes[:, 2:]) / canvas
    hist = np.asarray(hist[:, :3, :9], float)
    mass = hist.sum(2, keepdims=True)
    appearance = np.sqrt(hist / np.maximum(mass, 1))
    velocity = np.zeros_like(centers)
    total = np.zeros((len(obs), 3))
    placebo = np.zeros_like(total)
    episode = np.empty(len(obs), dtype=int)
    last = {}
    for frame, cols in frames.items():
        tracks = obs[cols, 1]
        before = np.array([last.get(tr, -1) for tr in tracks])
        gap = frame - obs[before, 0]
        ok = (before >= 0) & (2*gap <= fps)
        prev, current = before[ok], cols[ok]
        rate = (centers[current]-centers[prev]) * (fps / gap[ok, None])
        gain = -np.expm1(-gap[ok, None] / (.4*fps))
        velocity[current] = velocity[prev] + gain * (rate-velocity[prev])
        overlap = (appearance[current] * appearance[prev]).sum(2)
        valid = (mass[current, :, 0] > 0) & (mass[prev, :, 0] > 0)
        measured = np.maximum(0., 1.-overlap)
        increments = np.zeros((len(cols), 3))
        increments[ok, 0] = (np.where(valid,measured,0).sum(1)
                              / np.maximum(valid.sum(1),1)) / .25
        increments[ok, 1] = np.minimum(1., np.abs(centers[current,0]-centers[prev,0])/.20)
        increments[ok, 2] = np.minimum(1., np.linalg.norm(velocity[current]-velocity[prev],axis=1)/.20)
        order = np.argsort(tracks, kind='stable')
        neighbours = np.empty(len(order),int)
        neighbours[order] = np.roll(order,1)
        total[cols] = increments
        placebo[cols] = increments[neighbours]
        total[current] += total[prev]
        placebo[current] += placebo[prev]
        episode[cols] = cols
        episode[current] = episode[prev]
        last.update(zip(tracks,cols,strict=True))
    return total,placebo,episode


def forecasts(native_now, native_before, previous, age, observed, sham, compatible, loss_without_identity):
    """Source logit plus a bounded transported teacher correction."""
    response = logit(np.clip(previous,.02,.98))
    offset = np.clip(response-native_before,-4.,4.)
    decay = np.where(compatible,np.exp(-age/2.4),0.)
    weight = np.column_stack((np.zeros(len(age)),compatible,decay,
                              decay*np.exp(-observed),decay*np.exp(-sham)))
    scores = expit(native_now[:,None] + offset[:,None]*weight)
    weights = softmax(-2.*loss_without_identity,axis=1)
    recursive = (scores[:,EXPERTS]*weights).sum(1)
    return np.column_stack((scores,recursive))


def replay(obs, boxes, canvas, hist, native, parent, journals, attributes, fps, frames):
    """Forecast a contemporaneous batch before opening its answers."""
    real, sham, episode = change_clocks(obs,boxes,canvas,hist,fps,frames)
    native = np.clip(native,-3.,3.)
    masks = {name:parent.copy() for name in READOUTS}
    rank = expit(native)
    records = []
    locations = defaultdict(dict)
    losses = np.zeros(len(EXPERTS))
    held = defaultdict(lambda:np.zeros(len(EXPERTS)))
    training = 0
    for frame, cols in frames.items():
        current = {int(obs[i,1]):int(i) for i in cols}
        live = [(q,i,col,answer) for t,col in current.items() for q,(i,answer) in locations[t].items()
                if frame-obs[i,0] <= HORIZON*fps and episode[i]==episode[col]]
        batch = journals.get(frame,{})
        repeat = [(q,locations[t][q][0],current[t],locations[t][q][1])
                  for q,t in batch if q in locations[t]]
        existing = {(q,col) for q,_,col,_ in live}
        active = list(live)
        active.extend(row for row in repeat if (row[0],row[2]) not in existing)
        key_to_forecast = {}
        if active:
            q, anchor, col, previous = (np.array(a) for a in zip(*active,strict=True))
            q,anchor,col = q.astype(int),anchor.astype(int),col.astype(int)
            tracks = obs[col,1]
            age = (frame-obs[anchor,0])/fps
            original = native[q,col]
            good = (age<=HORIZON) & (episode[anchor]==episode[col])
            dv = np.maximum(0.,real[col]-real[anchor])
            ds = np.maximum(0.,sham[col]-sham[anchor])
            x = forecasts(original,native[q,anchor],previous,age,
                          (dv*attributes[q]).sum(1),(ds*attributes[q]).sum(1),good,
                          np.stack([losses-held[t] for t in tracks]))
            unasked = np.array([(int(a),int(t)) not in batch for a,t in zip(q,tracks,strict=True)])
            for j,(name,mask) in enumerate(masks.items(),1):
                p = x[:,j]
                edit = good & unasked & ((p>=.8)|(p<=.2)) & ((p>.5)==(previous>.5)) & ((p>.5)!=(original>0))
                mask[q[edit],col[edit]] = p[edit] > .5
                if name=='ADAPT':
                    rank[q[edit],col[edit]]=p[edit]
            key_to_forecast = {(int(a),int(tr)):i for i,(a,tr) in enumerate(zip(q,tracks,strict=True))}
        for key,value in batch.items():
            q,t = key
            j = key_to_forecast.get(key)
            if j is not None:
                records.append(dict(frame=frame, query=q, column=current[t], previous=int(anchor[j]),
                    track=t, age=float(age[j]), eligible=bool(good[j]), past_checks=training,
                    previous_teacher=float(previous[j]), answer=value, prediction=x[j].tolist()))
        # Evidence from different tracks can only affect a later frame.
        for key,value in batch.items():
            q,t = key
            j = key_to_forecast.get(key)
            if j is not None and good[j]:
                loss = (x[j,EXPERTS]-value)**2
                losses += loss
                held[t] += loss
                training += 1
            locations[t][q] = (current[t],value)
    return masks,rank,records
