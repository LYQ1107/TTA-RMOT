"""Bridge referring evidence across candidate-ID gaps without editing tracker output."""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

MODES = ('MOTION', 'FIXED', 'ONLINE')
NULL_COST = .65
SEPARATION = .10


def cues(current, old, center, size, velocity, appearance, frames, types):
    scale = np.maximum((size[current, None] + size[old][None, :]) / 2, 4)
    extrapolated = center[old][None, :] + (frames[current, None] - frames[old])[:, :, None] * velocity[old]
    distance = np.linalg.norm((center[current, None] - extrapolated) / scale, axis=-1)
    shape = np.max(np.abs(np.log(size[current, None] / size[old])), axis=-1)
    legal = (distance <= .9) & (shape <= np.log(1.8)) & (types[current, None] == types[old])
    motion = .75 * distance / .9 + .25 * shape / np.log(1.8)
    x, y = appearance[current, None], appearance[None, old]
    available = np.isfinite(x[..., 0]) & np.isfinite(y[..., 0])
    delta = np.where(available[..., None], x-y, 0)
    color = (delta**2).sum((-1, -2)) / (2 * np.maximum(1, available.sum(-1)))
    return np.where(legal, motion, np.inf), np.where(available.any(-1), color, motion)


def assign(cost):
    n, m = cost.shape
    # A private null column makes the optimization feasible and allows abstention.
    rows, cols = linear_sum_assignment(np.column_stack((cost, np.full((n, n), NULL_COST))))
    result = []
    for i, j in zip(rows, cols, strict=True):
        if j >= m:
            continue
        value = cost[i, j]
        row_alt = min(NULL_COST, np.min(np.delete(cost[i], j), initial=np.inf))
        col_alt = min(NULL_COST, np.min(np.delete(cost[:, j], i), initial=np.inf))
        if value + SEPARATION <= min(row_alt, col_alt):
            result.append((int(i), int(j), float(value)))
    return result


def run(obs, boxes, hist, types, parent, stable, journal, frames, fps):
    """Return per-arm masks, rank overrides and causal assignment receipts."""
    size = np.maximum(boxes[:, 2:4], 1.)
    center = boxes[:, :2] + size/2
    velocity = np.zeros_like(center)
    color = hist[:, :3, :9]
    count = hist[:, :3, 10:11]
    appearance = np.where(count >= 20, np.sqrt(color / np.maximum(1, count)), np.nan)
    tf = obs[:, 0]
    gap = max(2, fps // 2)
    state, dormant, paid = {}, {}, defaultdict(dict)
    claimed = {m:set() for m in MODES}
    bridge = {m:{} for m in MODES}
    output = {m:parent.copy() for m in MODES}
    overrides = {m:[] for m in MODES}
    events, audits = [], []
    log_weight = 0.

    for f, ix in frames.items():
        ids = obs[ix, 1]
        visible = set(map(int, ids))
        for a, j in list(dormant.items()):
            if f-tf[j] > gap or a in visible:
                del dormant[a]
        starts = np.array([j for j in ix if obs[j, 1] not in state], dtype=int)
        returns = [j for j in ix if (r := state.get(obs[j, 1])) is not None and 2 <= f-tf[r] <= gap]
        old = np.array(list(dormant.values()), dtype=int)
        for m in MODES:
            arm = bridge[m]
            for dest, (source, until, _) in list(arm.items()):
                if source in visible or until < f:
                    del arm[dest]

        weight = float(softmax([log_weight, 0.])[0])
        if len(old) and len(starts):
            cm, ca = cues(starts, old, center, size, velocity, appearance, tf, types)
            finite = np.isfinite(cm)
            for m, w in zip(MODES, (1., .5, weight), strict=True):
                cost = w*np.where(finite, cm, 0) + (1-w)*ca
                consumed = np.isin(obs[old, 1], list(claimed[m]))
                cost = np.where(finite & ~consumed[None, :], cost, np.inf)
                for i, j, value in assign(cost):
                    prev, new = int(old[j]), int(starts[i])
                    src, dst = int(obs[prev, 1]), int(obs[new, 1])
                    claimed[m].add(src)
                    offers = {q:p for q,(t,p) in paid[src].items() if stable[q] and
                              f-t <= 2*fps and (p >= .8 or p <= .2) and parent[q, prev] == (p > .5)}
                    bridge[m][dst] = (src, f+2*fps-1, offers)
                    events.append(dict(mode=m, frame=f, old=prev, new=new, cost=value, weight=w, offered=len(offers)))

        writes = journal.get(f, ())
        for q, track, p in writes:
            paid[track][q] = f, p
        for j in ix:
            dst = int(obs[j, 1])
            for m in MODES:
                if dst not in bridge[m]:
                    continue
                for q, p in bridge[m][dst][2].items():
                    if q in paid[dst]:
                        continue
                    output[m][q, j] = p > .5
                    overrides[m].append((q, int(j), p))

        # Treat a returning fixed ID as a held-out object, using only its appearance,
        # the eligible dormant alternatives and the same physical cost rules.
        for j in returns:
            correct = state[obs[j, 1]]
            menu = np.r_[correct, old]
            cm, ca = cues(np.array([j]), menu, center, size, velocity, appearance, tf, types)
            good = np.isfinite(cm[0])
            if not good[0] or good.sum() < 2:
                continue
            v, a = cm[0, good], ca[0, good]
            motion_p = float(softmax(-4*np.r_[v, NULL_COST])[0])
            appearance_p = float(softmax(-4*np.r_[a, NULL_COST])[0])
            audits.append(dict(frame=f, column=int(j), rivals=int(good.sum()-1),
                               motion=motion_p, appearance=appearance_p, weight=weight))
            step = .25 * (np.log(motion_p) - np.log(appearance_p))
            log_weight = float(np.clip(log_weight+step, -3., 3.))

        # Each observed ID has one terminal observation known at the next frame.
        for j in ix:
            t = int(obs[j, 1])
            last = state.get(t)
            if last is not None and 0 < f-tf[last] <= gap:
                velocity[j] = (center[j]-center[last])/(f-tf[last])
            state[t] = j
            dormant[t] = j
    return output, overrides, events, audits
