"""Two-person foveal comparisons at a frozen student's inclusion boundary."""
import numpy as np


def student_probability(selected, probability):
    distance = np.abs(probability - .5)
    return np.where(selected, .5 + distance, .5 - distance)


class Comparisons:
    def __init__(self):
        self.live = {}
        self.pending = None
        self.starts = 0
        self.num, self.den = .5, 1.
        self.cancelled = 0
        self.events = []
        self.last_frame = None

    @property
    def weight(self):
        return float(np.clip(self.num / self.den, 0, 1))

    def advance(self, frame, ids):
        adjacent = self.last_frame is None or frame == self.last_frame + 1
        def visible(key):
            return adjacent and key[1] in ids and key[2] in ids
        self.live = {k:v for k,v in self.live.items() if visible(k)}
        if self.pending is not None and not visible(self.pending['key']):
            self.pending = None
            self.cancelled += 1
        self.last_frame = frame

    def begin(self, key, frame, forecast):
        old = self.live.get(key)
        assert self.pending is None and (old is None or (not old['repeat'] and old['frame'] < frame))
        self.pending = dict(key=key, start=int(frame), student=list(map(float,forecast)),
                            previous=old['answers'] if old else None, measured={})
        self.starts += 1

    def receive(self, frame, measured):
        pending = self.pending
        if pending is None:
            return
        q, a, b = pending['key']
        for tr in (a,b):
            if (q,tr) in measured and tr not in pending['measured']:
                pending['measured'][tr] = float(measured[q,tr])
        if len(pending['measured']) != 2:
            return
        answers = [pending['measured'][tr] for tr in (a,b)]
        repeat = pending['previous'] is not None
        before = self.weight
        if repeat:
            student = np.asarray(pending['student'])
            shift = np.asarray(pending['previous']) - student
            self.num += float(shift @ (np.asarray(answers) - student))
            self.den += float(shift @ shift)
        self.live[pending['key']] = dict(answers=answers, frame=int(frame), repeat=repeat)
        self.events.append(dict(key=list(map(int,pending['key'])), start=pending['start'], end=int(frame),
                                repeat=repeat, student=pending['student'], previous=pending['previous'],
                                answers=answers, before=before, after=self.weight))
        self.pending = None

    def decode(self, ids, base, pred):
        out = {m:base.copy() for m in ('RANK','MEMBERS','FIXED','LEARNED','LEARNED_RANK')}
        used = set()
        for key, rec in sorted(self.live.items(),key=lambda kv:(-kv[1]['frame'],kv[0])):
            q,a,b = key
            if (q,a) in used or (q,b) in used:
                continue
            used.update(((q,a),(q,b)))
            cols = [ids[a],ids[b]]
            old = base[q,cols]
            student = student_probability(old,pred[q,cols])
            obs = np.asarray(rec['answers'])
            for name, weight in [('RANK',1.),('LEARNED_RANK',self.weight),('MEMBERS',1.),('FIXED',.5),('LEARNED',self.weight)]:
                forecast = student + weight * (obs-student)
                if name in ('RANK','LEARNED_RANK'):
                    if old.sum()==1 and forecast[0]!=forecast[1]:
                        out[name][q,cols] = [forecast[0]>forecast[1],forecast[1]>forecast[0]]
                else:
                    out[name][q,cols] = np.where(forecast==.5,old,forecast>.5)
        return out


def purchase_slots(q, k, desired):
    actual = list(zip(map(int,q),map(int,k)))
    protected = {actual.index(x) for x in desired if x in actual}
    missing = [x for x in desired if x not in actual]
    free = [i for i in range(len(actual)) if i not in protected]
    for i,x in zip(free[len(free)-len(missing):],missing,strict=True):
        actual[i] = x
    assert len(set(actual))==len(actual)
    return tuple(np.array(v,dtype=int) for v in zip(*actual))


def contract():
    mem = Comparisons()
    ids = {11:0,22:1,33:2}
    mem.advance(1,ids)
    mem.begin((0,11,22),1,[.8,.2])
    mem.receive(1,{(0,11):.1})
    assert mem.pending and not mem.live
    mem.advance(2,ids)
    mem.receive(2,{(0,22):.9})
    base = np.array([[True,False,True]])
    p = np.array([[.8,.2,.6]])
    assert mem.decode(ids,base,p)['RANK'].tolist()==[[False,True,True]]
    assert mem.weight==.5
    mem.advance(3,ids)
    mem.begin((0,11,22),3,[.8,.2])
    mem.receive(3,{(0,11):.1,(0,22):.9})
    assert mem.weight>.5 and mem.events[-1]['repeat']
    mem.advance(4,{11,33})
    assert not mem.live
    mem.begin((0,11,33),4,[.6,.4])
    mem.advance(5,{11,22})
    assert mem.pending is None and mem.cancelled==1
    q,k = purchase_slots([0,1,0],[1,0,2],[(0,1),(0,3)])
    assert list(zip(q,k))==[(0,1),(1,0),(0,3)]
