"""One-fixation decisions about a complete referring set, with an event-based lifetime."""
import numpy as np

from flex_uda.active.set_decision import decision, mixture, observe


class Observation:
    def __init__(self, weight, components, index):
        weights = np.array([1 - weight, weight])
        self.outcomes = []
        self.value = 0.
        for yes in (False, True):
            posterior, people, probability = observe(weights, components, index, yes)
            mass, empty = mixture(posterior, people)
            self.outcomes.append((mass, empty))
            self.value += probability * decision(mass, empty)[1]

    def after(self, answer):
        no, yes = self.outcomes
        mass = (1 - answer) * no[0] + answer * yes[0]
        empty = (1 - answer) * no[1] + answer * yes[1]
        return decision(mass, empty)[0]


class MemberMemory:
    def __init__(self):
        self.items = {}
        self.frame = None

    def apply(self, frame, tracks, visual, edits):
        if self.frame is not None and frame != self.frame + 1:
            self.items.clear()
        self.frame = frame
        col = {int(track): j for j, track in enumerate(tracks)}
        recalled = visual.copy()
        immediate = visual.copy()
        remaining = {}
        for (q, track), (old, new) in self.items.items():
            j = col.get(track)
            if q not in edits and j is not None and visual[q,j] == old:
                remaining[q,track] = old, new
                recalled[q,j] = new
        for q, (before, after) in edits.items():
            for j in np.flatnonzero((before != after) & (visual[q] != after)):
                remaining[q,int(tracks[j])] = bool(visual[q,j]), bool(after[j])
                recalled[q,j] = immediate[q,j] = after[j]
        self.items = remaining
        return immediate, recalled


def contract():
    from flex_uda.active.set_decision import contract as set_contract
    set_contract()
    x = np.array([[.15,.61,.41],[.8,.2,.8]])
    w = np.array([.5,.5])
    look = Observation(.5,x,1)
    for answer in (False,True):
        beta,p,_ = observe(w,x,1,answer)
        np.testing.assert_array_equal(look.after(float(answer)), decision(*mixture(beta,p))[0])
    mem = MemberMemory()
    tracks = [11,18]; old = np.array([[True,False]]); new = ~old
    a,b = mem.apply(1,tracks,old,{0:(old[0],new[0])})
    np.testing.assert_array_equal(a,new)
    a,b = mem.apply(2,tracks,old,{})
    np.testing.assert_array_equal(a,old); np.testing.assert_array_equal(b,new)
    _,b = mem.apply(3,tracks,old,{0:(old[0],old[0])})
    np.testing.assert_array_equal(b,old)
    mem.apply(4,tracks,old,{0:(old[0],new[0])})
    _,b = mem.apply(6,tracks,old,{})
    np.testing.assert_array_equal(b,old)

