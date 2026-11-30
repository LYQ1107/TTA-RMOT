"""Transfer a paid answer only between incompatible attributes on the same identity."""
import numpy as np
from flex_uda.active.attribute_fixation import query_rules


def exclusive_queries(texts):
    rules=[{field:set(options) for field,options in q} for q in query_rules(texts)]
    return np.array([[any(a[f].isdisjoint(b[f]) for f in a.keys() & b.keys()) for b in rules] for a in rules])


class ExclusiveWitness:
    def __init__(self,texts):
        self.incompatible=exclusive_queries(texts)
        self.n=len(texts);self.people={};self.pending={};self.verified=set()
        self.num=.5;self.den=1.;self.feedback=[]

    def person(self,tr):
        if tr not in self.people:
            self.people[tr]=(np.full(self.n,-1),np.zeros(self.n),np.full(self.n,-1))
        return self.people[tr]

    def step(self,frame,tracks,base,questions):
        # Only previously emitted, independently checkable forecasts may update trust.
        w=float(np.clip(self.num/self.den,0,1))
        for i,j,y in questions:
            tr=int(tracks[j]);key=(i,tr)
            pending=self.pending.get(tr)
            if pending is None or pending[i]<=.5 or key in self.verified:continue
            s=float(pending[i])
            self.verified.add(key)
            self.feedback.append(dict(frame=int(frame),q=int(i),track=tr,strength=s,weight_before=w,y=float(y)))
            self.num+=s*(1-y);self.den+=s*s
        w=float(np.clip(self.num/self.den,0,1))
        for i,j,y in questions:
            recent,strength,direct=self.person(int(tracks[j]))
            incoming=self.incompatible[i]
            already=incoming&(recent==frame)
            strength[incoming & ~already]=y
            strength[already]=np.maximum(strength[already],y)
            recent[incoming]=frame
            if y>.5:direct[i]=frame
        emitted={name:base.copy() for name in ('SAME','HISTORY','HALF','RSI')}
        self.pending={}
        for j,tr in enumerate(tracks):
            state=self.people.get(int(tr))
            if state is None:continue
            recent,strength,direct=state
            eligible=(recent>direct)&base[:,j]
            proposed=eligible&(strength>.5)
            emitted['SAME'][:,j] &= ~(proposed&(recent==frame))
            emitted['HISTORY'][:,j] &= ~proposed
            emitted['HALF'][:,j] &= ~(eligible&(.5*strength>.5))
            emitted['RSI'][:,j] &= ~(eligible&(w*strength>.5))
            if proposed.any():self.pending[int(tr)]=np.where(proposed,strength,0.)
        return emitted


def contract():
    m=ExclusiveWitness(['white cars','black cars','white cars'])
    assert np.array_equal(m.incompatible,[[0,1,0],[1,0,1],[0,1,0]])
    ids=[9,10];local=np.ones((3,2),bool)
    a=m.step(1,ids,local,[(0,0,.99)])
    assert a['SAME'][:,0].tolist()==[True,False,True] and a['SAME'][:,1].all() and a['RSI'].all()
    b=m.step(2,ids,local,[(1,0,.05)])
    assert b['SAME'].all() and not b['RSI'][1,0] and len(m.feedback)==1
    c=m.step(3,ids,local,[(1,0,.99),(0,0,.99)])
    assert c['HISTORY'][1,0] and c['HISTORY'][0,0] and not c['HISTORY'][2,0] and len(m.feedback)==1
    assert m.step(4,[18,19],local,[])['HISTORY'].all()

