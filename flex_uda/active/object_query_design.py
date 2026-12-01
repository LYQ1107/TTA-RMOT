"""Fixed-budget crossed observations and their prequential readouts."""
import numpy as np
from scipy.special import softmax

POLICIES = ('UNIFORM', 'D_OPT', 'ADAPT')
READOUTS = ('DIRECT', 'QUERY', 'BOTH', 'ROTATE', 'RSI')


def columns(rows, nquery, ntrack, joint):
    query, track = np.divmod(np.asarray(rows, int), ntrack)
    parts = [np.zeros_like(query), 1 + query]
    if joint:
        parts.append(1 + nquery + track)
    return np.column_stack(parts)


def ridge(source, paid, values, joint):
    nq, nt = source.shape
    dim = 1 + nq + (nt if joint else 0)
    indices = columns(paid, nq, nt, joint)
    design = np.zeros((len(paid), dim))
    design[np.arange(len(paid))[:, None], indices] = 1
    target = values - source.ravel()[paid]
    beta = np.linalg.solve(np.eye(dim) + design.T @ design, design.T @ target)
    query = beta[0] + beta[1:nq + 1, None]
    obj = beta[nq + 1:] if joint else np.zeros(nt)
    return tuple(np.clip(source + query + b, 0, 1) for b in (obj, np.roll(obj, 1)))


class Variance:
    def __init__(self, nq, nt, joint):
        self.features = columns(np.arange(nq * nt), nq, nt, joint)
        self.inverse = np.eye(1 + nq + (nt if joint else 0))
        self.variance = np.full(nq * nt, float(self.features.shape[1]))

    def observe(self, index):
        col = self.inverse[:, self.features[index]].sum(axis=1)
        denominator = 1 + self.variance[index]
        self.inverse -= np.outer(col, col) / denominator
        self.variance -= col[self.features].sum(axis=1) ** 2 / denominator


def choose(shape, budget, audit, permutation, policy, weight):
    nq, nt = shape
    allowed = np.ones(nq * nt, dtype=bool)
    allowed[audit] = False
    take = budget - len(audit)
    if policy == 'UNIFORM':
        return np.array([i for i in permutation if allowed[i]][:take], int)
    query, both = Variance(nq, nt, False), Variance(nq, nt, True)
    if policy == 'D_OPT':
        weight = 1.
    chosen = []
    for _ in range(take):
        score = (1 - weight) * query.variance + weight * both.variance
        best = np.max(score[allowed])
        # Algebraically symmetric variances can differ by floating-point roundoff.
        ix = int(np.flatnonzero(allowed & (score >= best - 1e-12))[0])
        chosen.append(ix)
        allowed[ix] = False
        for design in (query, both):
            design.observe(ix)
    return np.array(chosen, int)


def posterior_weight(loss):
    return float(softmax(-np.asarray(loss))[1])


def predict(source, paid, answer, weight):
    query, _ = ridge(source, paid, answer, False)
    both, rotate = ridge(source, paid, answer, True)
    pred = np.stack([source, query, both, rotate, (1 - weight) * query + weight * both])
    q, t = np.divmod(paid, source.shape[1])
    pred[:, q, t] = answer
    np.testing.assert_array_equal(pred[:, q, t], np.broadcast_to(answer, (len(READOUTS), len(paid))))
    return pred


def contracts():
    shape = 3, 4
    all_ix = np.arange(12)
    for joint in (False, True):
        estimator = Variance(*shape, joint)
        dim = len(estimator.inverse)
        x = np.zeros((12, dim))
        x[all_ix[:, None], estimator.features] = 1.
        for paid in (0, 7, 5):
            estimator.observe(paid)
        used = x[[0, 7, 5]]
        inverse = np.linalg.inv(np.eye(dim) + used.T @ used)
        np.testing.assert_allclose(np.sum((x @ inverse) * x, axis=1), estimator.variance)
    source = np.full(shape, .25)
    audit = np.array([4])
    for policy in POLICIES:
        selected = choose(shape, 3, audit, all_ix[::-1], policy, .5)
        assert len(set(selected)) == 2 and not np.isin(audit, selected).any()
    # Every method observes exactly its purchased cells; an object term has a
    # physical-ID-specific effect even on a different, unobserved query.
    result = predict(source, np.array([0]), np.array([1.]), .5)
    assert np.all(result[:, 0, 0] == 1.) and result[2, 1, 0] > result[2, 1, 1]
    assert np.all(result[1, 1] == result[1, 1, 0]) and posterior_weight([1, 0]) > .5

    # A non-contiguous input can make reshaping a stacked array allocate a copy.
    strided = np.asfortranarray(np.full((4, 7), .17))
    purchased = np.array([2, 5, 16, 25])
    answers = np.array([.4, .8, .7, .9])
    got = predict(strided, purchased, answers, .5)
    q, t = np.divmod(purchased, 7)
    np.testing.assert_array_equal(got[:, q, t], np.broadcast_to(answers, (5, 4)))
