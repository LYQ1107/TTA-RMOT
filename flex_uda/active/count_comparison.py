"""Acquire a count threshold and verify a single identity on its rank boundary."""
import numpy as np


def survival(mass):
    return np.cumsum(mass[:0:-1])[::-1]


def prior(n, current, kind):
    if kind == 'LOCAL':
        mass = np.exp2(-np.abs(np.arange(n + 1) - current).astype(float))
        return mass / mass.sum()
    if kind != 'DIFFUSE':
        raise ValueError(kind)
    mass = np.full(n + 1, 0.5 / (n + 1))
    mass[current] += 0.5
    return mass


def threshold(mass):
    distance = np.abs(survival(mass) - 0.5)
    return int(np.flatnonzero(distance <= distance.min() + 1e-13)[0] + 1)


def condition(mass, h, answer):
    out = mass.copy()
    out[:h] *= (1 - answer) / mass[:h].sum()
    out[h:] *= answer / mass[h:].sum()
    return out


def decide(tails, base):
    return np.where(np.isclose(tails, 0.5, atol=1e-13, rtol=0), base, tails > 0.5)


def controls(mass, h, ordered_ids):
    other = np.lexsort((ordered_ids, np.round(abs(survival(mass) - 0.5), 13)))
    return h - 1, int(other[other != h - 1][0])


def contract():
    witnessed = 0
    cases = 0
    for n in range(2, 25):
        for k in range(n + 1):
            held = np.arange(n) < k
            for kind in ('LOCAL', 'DIFFUSE'):
                mass = prior(n, k, kind)
                h = threshold(mass)
                np.testing.assert_array_equal(decide(survival(mass), held), held)
                i, j = controls(mass, h, np.arange(n))
                assert i != j and i == h - 1
                for p in (0, .1, .5, .9, 1):
                    after = survival(condition(mass, h, p))
                    assert abs(after[i] - p) < 1e-12
                    difference = decide(after, held) != held
                    difference[i] = False
                    if kind == 'LOCAL':
                        cases += 1
                        assert not difference.any()
                    else:
                        witnessed += int(difference.any())
    assert cases == 1610 and witnessed > 0
    return {'local_checks': cases, 'diffuse_changed_other_cases': witnessed}
