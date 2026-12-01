"""A next-observation reward for deciding which expression to inspect."""
import hashlib

import numpy as np
from scipy.special import expit


def uniform(key):
    word = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
    return (word >> 11) / 2**53


def nominate(queries, tracks, proposed, key):
    people = {tr for _, tr in proposed}
    options = [(q, int(tr)) for q in sorted(queries) for tr in sorted(tracks)
               if (q, int(tr)) not in proposed]
    distinct = [cell for cell in options if cell[1] not in people]
    pool = distinct or options
    if not pool:
        return None
    q, tr = min(pool, key=lambda cell: (uniform(f'{key}/audit/{cell}'), cell))
    return q, tr, bool(distinct)


def snapshot(streams, mix):
    return [(float(w), s.query.clone(), s.alpha.clone()) for w, s in zip(mix, streams, strict=True)]


def shadow_predict(snapshot_, streams, crosses, row, col, margin):
    p = 0.
    for (weight, queries, alpha), s, cross in zip(snapshot_, streams, crosses, strict=True):
        assert s.query[:len(queries)].equal(queries)
        kernel = s.kernel[row, queries] * cross[col, :len(queries)]
        p += weight * expit(float(margin) + (kernel @ alpha).item())
    return float(p)


class Allocator:
    def __init__(self, learn):
        self.learn = learn
        self.log_odds = 0.

    def probability(self):
        return float(.1 + .8 * expit(self.log_odds)) if self.learn else .5

    def observe(self, edge, propensity, before, after, answer, tokens_per_question):
        gain = (before-answer)**2 - (after-answer)**2
        reward = float(np.clip(gain * 100 / tokens_per_question, -1., 1.))
        if self.learn:
            self.log_odds += (1 if edge else -1) * reward / propensity
        return float(gain), reward


def contract():
    from flex_uda.active.schur_fixation import SchurStream
    kernel = np.array([[1., -.2], [-.2, 1.]])
    s = SchurStream(kernel, "cpu")
    q, tr, x = np.array([0]), np.array([4]), np.array([[1.]])
    s.append(q, tr, x, np.array([2.]))
    snap = snapshot([s], [1.])
    ref = expit(-.1 + s.residuals(s.track_cross(tr, x))[1, 0])
    s.append(1-q, tr, x, np.array([-2.]))
    assert abs(shadow_predict(snap, [s], [s.track_cross(tr,x)], 1, 0, -.1) - ref) < 1e-12
    assert nominate([0,1], [4,5,6], {(0,4),(1,5)}, 'a')[1:] == (6,True)
    assert not nominate([0,1], [4,5], {(0,4),(1,5)}, 'a')[2]
    assert nominate([0], [4], {(0,4)}, 'a') is None
    for learn in (False,True):
        alloc = Allocator(learn)
        assert alloc.probability() == .5
        g,r = alloc.observe(True, .5, .1, .9, .9, 100)
        assert g == r and g > 0
        assert (alloc.probability() > .5) == learn
        alloc.observe(True, .5, .9, .1, .9, 100)
        assert abs(alloc.probability()-.5) < 1e-12
