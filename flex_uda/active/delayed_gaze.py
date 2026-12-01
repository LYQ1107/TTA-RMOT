"""Causal track age and a scalar gain verified by later observations."""
import numpy as np


class TrackAge:
    def __init__(self):
        self.last = {}

    def observe(self, frame, tracks):
        ages = []
        for track in tracks:
            previous, length = self.last.get(int(track), (-2, 0))
            age = length + 1 if previous == frame - 1 else 1
            self.last[int(track)] = (frame, age)
            ages.append(age)
        return np.asarray(ages)


def value(prob, ages, fps):
    return prob * (1 - prob) * ages / (ages + fps)


class DelayedGain:
    def __init__(self):
        self.cross = .5
        self.square = 1.
        self.verified = 0

    @property
    def gain(self):
        return float(np.clip(self.cross / self.square, 0, 1))

    def observe(self, innovation, later_base, later_answer):
        self.cross += innovation * (later_answer - later_base)
        self.square += innovation ** 2
        self.verified += 1


def transported(base, innovation, gain):
    return np.clip(base + gain * innovation, 0, 1)


def contract():
    a=TrackAge()
    np.testing.assert_array_equal(a.observe(3,[8,9]),[1,1])
    np.testing.assert_array_equal(a.observe(4,[9,8]),[2,2])
    np.testing.assert_array_equal(a.observe(6,[8]),[1])
    k=DelayedGain()
    x=np.array([.8,-.7]);b=np.array([.1,.8]);y=np.array([.9,.1])
    for i in range(2):k.observe(x[i],b[i],y[i])
    np.testing.assert_allclose(k.gain,(.5+x@(y-b))/(1+x@x))
    np.testing.assert_allclose(transported(b,x,1),y)
    assert value(.5,10,10)>value(.99,20,10)

