"""Causal geometry and Bayes risk for opposite team-side queries."""
from collections import defaultdict

import numpy as np
from scipy.special import logit, softmax


class RelativeSide:
    """Track means of the center-relative position, computed at each live frame."""

    def __init__(self):
        self.total = defaultdict(float)
        self.count = defaultdict(int)

    def observe(self, ids, centers):
        relative = centers - np.median(centers)
        for track, x in zip(ids, relative, strict=True):
            self.total[track] += float(x)
            self.count[track] += 1
        return np.array([self.total[t] / self.count[t] for t in ids])


def team_posteriors(probabilities, sides, groups, relative, weight):
    """The first category is neither. A query without an opposite stays binary."""
    baseline = {}
    spatial = {}
    mixed = {}
    for q in groups:
        p = np.clip(probabilities[list(q)], 1e-6, 1 - 1e-6)
        scores = np.vstack((np.zeros(p.shape[1]), logit(p)))
        a = softmax(scores, axis=0)
        scores[1:] += 4 * np.asarray([sides[i] for i in q])[:, None] * relative
        b = softmax(scores, axis=0)
        baseline[q], spatial[q] = a, b
        mixed[q] = a + weight * (b - a)
    return baseline, spatial, mixed


def net_observation_value(posterior, index):
    """Reduction in Bayes marginal decision risk for a fixed symmetric .8 sensor."""
    yes = np.full((len(posterior), 1), .2)
    yes[index] = .8
    py = posterior * yes
    pn = posterior * (1 - yes)
    risk = np.minimum(posterior[1:], 1 - posterior[1:]).sum(axis=0)
    afterwards = np.minimum(py[1:], py.sum(0) - py[1:]).sum(axis=0)
    afterwards += np.minimum(pn[1:], pn.sum(0) - pn[1:]).sum(axis=0)
    return np.maximum(0, risk - afterwards)


class ProperMixture:
    """Projected least-squares trust on actual prequential teacher answers."""

    def __init__(self, numerator=.5, denominator=1.):
        self.numerator = float(numerator)
        self.denominator = float(denominator)

    @property
    def weight(self):
        return float(np.clip(self.numerator / self.denominator, 0, 1))

    def observe(self, baseline, spatial, answer):
        delta = spatial - baseline
        self.numerator += delta * (answer - baseline)
        self.denominator += delta * delta

    def state(self):
        return [self.numerator, self.denominator]


def contract():
    p = np.array([[.65, .2, .01], [.53, .8, .01]])
    side = np.array([-.2, .3, .5])
    b, s, m = team_posteriors(p, {0:-1, 1:1}, [(0,1)], side, .5)
    key = (0,1)
    np.testing.assert_allclose(m[key].sum(0), 1)
    np.testing.assert_allclose(m[key], (b[key]+s[key])/2)
    assert s[key][1,0] > b[key][1,0] and s[key][2,1] > b[key][2,1] and m[key][0,2] > .95
    for candidate in (1,2):
        values=net_observation_value(m[key],candidate)
        for j,col in enumerate(m[key].T):
            old=np.minimum(col[1:],1-col[1:]).sum()
            a=[]
            for hit in (0,1):
                likelihood=np.array([.8 if (k==candidate)==hit else .2 for k in range(len(col))])
                updated=col*likelihood
                a.append(np.minimum(updated[1:],updated.sum()-updated[1:]).sum())
            np.testing.assert_allclose(values[j],old-sum(a),atol=1e-14)
    m=ProperMixture()
    m.observe(.4,.6,1.)
    assert .5 < m.weight < 1
    live=RelativeSide()
    np.testing.assert_allclose(live.observe([1,2],[.4,.6]), [-.1,.1])
    np.testing.assert_allclose(live.observe([1,3],[.7,.5]), [0,-.1])
    print('team contract: normalized none state, brute-force Bayes value, causal side, proper update',flush=True)
