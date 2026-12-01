"""One-look variance reduction for the number of referring targets in a frame."""
import numpy as np


def count_model(inside, source):
    """Rows are feasible counts; conditional membership sums to the count."""
    inside = np.asarray(inside, bool)
    source = np.clip(source, 1e-12, 1 - 1e-12)
    base = inside.astype(float)
    hypotheses = [base]
    if inside.any():
        drop = inside * (1 - source)
        hypotheses.append(base - drop / drop.sum())
    if not inside.all():
        add = (~inside) * source
        hypotheses.append(base + add / add.sum())
    return np.stack(hypotheses)


def expected_reduction(hypotheses, source, gain):
    counts = hypotheses.sum(axis=1)
    conditional = (1 - gain) * source + gain * (.2 + .6 * hypotheses)
    prevalence = conditional.mean(axis=0)
    covariance = ((counts - counts.mean())[:, None] * conditional).mean(axis=0)
    return covariance**2 / np.maximum(prevalence * (1 - prevalence), 1e-15)


class Feedback:
    def __init__(self):
        self.cross = np.full(2, .5)
        self.precision = np.ones(2)

    def coefficients(self):
        return np.clip(self.cross / self.precision, 0., 1.)

    def observe(self, inside, source, forecast, answer):
        group = int(inside)
        step = forecast - source
        self.cross[group] += step * (answer - source)
        self.precision[group] += step**2


def contract():
    rng = np.random.RandomState(0)
    for n in (1, 2, 7):
        for k in range(n + 1):
            base = np.arange(n) < k
            source = rng.uniform(.01, .99, n)
            h = count_model(base, source)
            counts = h.sum(axis=1)
            np.testing.assert_allclose(np.sort(counts), np.arange(max(0,k-1),min(n,k+1)+1))
            gain = rng.uniform(.1,.9,n)
            yes = (1-gain)*source + gain*(.2+.6*h)
            direct = []
            for column in yes.T:
                posterior_variance = 0.
                for likelihood in (column,1-column):
                    mean = np.average(counts,weights=likelihood)
                    posterior_variance += np.mean(likelihood*(counts-mean)**2)
                direct.append(counts.var()-posterior_variance)
            np.testing.assert_allclose(expected_reduction(h,source,gain),direct,atol=1e-12)
    feedback = Feedback()
    for _ in range(6):
        feedback.observe(True,.2,.8,.8)
    assert feedback.coefficients()[1] > .5 and feedback.coefficients()[0] == .5

