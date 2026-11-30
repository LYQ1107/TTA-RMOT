"""Causal probability correction shared between people with similar relative evidence."""
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def evidence_bins(margin):
    def quartiles(axis):
        midrank = rankdata(margin, axis=axis) - .5
        return np.minimum(3, (4 * midrank / margin.shape[axis]).astype(int))
    sign = (margin > 0).astype(int)
    return sign, 16 * sign + 4 * quartiles(1) + quartiles(0)


def select_people(scores, counts, track_ids):
    order = np.lexsort((np.broadcast_to(track_ids, scores.shape), -scores), axis=1)
    mask = np.zeros(scores.shape, bool)
    np.put_along_axis(mask, order, np.arange(len(track_ids)) < counts[:, None], axis=1)
    return mask


class ReciprocalCalibration:
    def __init__(self, history=None):
        self.history = np.zeros((2, 2, 32)) if history is None else np.array(history, dtype=float, copy=True)
        self.numerator = .5
        self.precision = 1.

    @property
    def trust(self):
        return float(np.clip(self.numerator / self.precision, 0., 1.))

    def forecast(self, margin):
        raw = expit(margin.astype(float))
        indices = evidence_bins(margin)
        sign, both = [(2 * raw + h[0, ix]) / (2 + h[1, ix]) for h, ix in zip(self.history, indices)]
        return indices, (raw, sign, both, .5 * (raw + both), raw + self.trust * (both - raw))

    def observe(self, indices, forecasts, queries, persons, answers):
        raw, _, both, _, _ = forecasts
        delta = (both - raw)[queries, persons]
        self.numerator += delta @ (answers - raw[queries, persons])
        self.precision += delta @ delta
        for h, ix in zip(self.history, indices):
            at = ix[queries, persons]
            np.add.at(h[0], at, answers)
            np.add.at(h[1], at, 1)


def contract():
    ids = np.array([7, 3, 1])
    margin = np.zeros((2, 3))
    np.testing.assert_array_equal(select_people(margin, np.array([1, 0]), ids), [[False, False, True], [False]*3])
    h = ReciprocalCalibration()
    bins, before = h.forecast(margin)
    np.testing.assert_array_equal(before[2], before[0])
    h.observe(bins, before, np.array([0, 1]), np.array([0, 2]), np.ones(2))
    np.testing.assert_array_equal(before[2], np.full((2,3),.5))
    assert np.allclose(h.forecast(margin)[1][2], .75) and h.trust == .5
    other = ReciprocalCalibration(h.history)
    assert np.allclose(other.forecast(margin)[1][2], .75)
    assert np.array_equal(h.history[:,1,:].sum(1), [2,2])

