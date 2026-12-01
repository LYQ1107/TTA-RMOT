"""Estimate the useful life of a foveal observation using causal MOT visibility."""
import heapq

import numpy as np

from flex_uda.active.delayed_gaze import TrackAge


class Survival:
    def __init__(self, fps):
        self.fps = fps
        self.lags = [(fps*j+2)//4 for j in (1,2,3,4)]
        self.age = TrackAge()
        self.history = {}
        self.due = []
        self.hits = np.ones((4,3),float)
        self.count = np.full((4,3),2.,float)

    def observe(self, frame, tracks):
        ages = self.age.observe(frame,tracks)
        current = dict(zip(map(int,tracks),ages,strict=True))
        while self.due and self.due[0] <= frame:
            date = heapq.heappop(self.due)
            for lag,group,track in self.history.pop(date):
                self.count[lag,group] += 1
                horizon = self.lags[lag]
                self.hits[lag,group] += date == frame and current.get(track,0)>horizon
        group = (2*ages>=self.fps).astype(int)+(ages>=self.fps)
        for lag,horizon in enumerate(self.lags):
            date = frame+horizon
            if date not in self.history:
                heapq.heappush(self.due,date)
                self.history[date] = []
            self.history[date].extend((lag,g,t) for t,g in zip(map(int,tracks),group,strict=True))
        return 1+(self.hits/self.count)[:,group].sum(0)


class Contradiction:
    def __init__(self):
        self.mass = np.zeros((2,4))
        self.count = np.zeros((2,4))

    def lookup(self, base, risk):
        return np.asarray(base,dtype=int),np.minimum(3,np.asarray(4*risk,dtype=int))

    def chance(self, base, risk):
        key = self.lookup(base,risk)
        return (self.mass[key]+4*risk)/(self.count[key]+4)

    def observe(self, base, risk, answer):
        key = self.lookup(base,risk)
        self.mass[key] += 1-answer if base else answer
        self.count[key] += 1


def contract():
    state = Survival(10)
    np.testing.assert_allclose(state.observe(0,[11,22]),[3,3])
    state.observe(1,[11])
    state.observe(2,[11])
    assert state.count.sum()==24
    state.observe(3,[11,22])
    assert state.count.sum()==26 and state.hits[0,0]==2
    state.observe(7,[22])
    assert state.hits[0,0]==2
    model = Contradiction()
    old = model.chance(np.array([True,False]),np.array([.2,.2]))
    np.testing.assert_allclose(old,[.2,.2])
    model.observe(True,.2,.05)
    np.testing.assert_allclose(model.chance(np.array([True,False]),np.array([.2,.2])),[.35,.2])
