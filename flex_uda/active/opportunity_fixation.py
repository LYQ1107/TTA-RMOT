"""Compare the value of next-frame verification against the decision already held."""
import numpy as np
from flex_uda.active.revisit_disagreement import Revisit


class OpportunityReview(Revisit):
    def __init__(self, adaptive):
        super().__init__()
        self.adaptive=adaptive
        self.observed=np.zeros(2,dtype=np.int64)
        self.soft_yes=np.zeros(2,dtype=float)

    def prediction(self,key):
        q,tr=key
        source=float(self.source[q,self.col[tr]])
        sign=int(source>.5)
        if self.adaptive:
            return (self.soft_yes[sign]+source)/(self.observed[sign]+1)
        return source

    def forecast(self,key):
        _,old,g,w=super().forecast(key)
        return self.prediction(key),old,g,w if self.adaptive else .5

    def price(self,key):
        q,tr=key
        if key in self.records:
            forecast,old,_,w=self.forecast(key)
            chance_yes=w*old+(1-w)*forecast
            held=old>.5
        else:
            chance_yes=self.prediction(key)
            held=self.source[q,self.col[tr]]>.5
        return float(1-chance_yes if held else chance_yes)

    def compare(self,parent,excluded):
        best=parent
        price=self.price(parent)
        best_price=price
        for key in sorted(self.records):
            if key==parent or key in excluded or self.records[key][2]:
                continue
            value=self.price(key)
            if value>best_price:
                best=key
                best_price=value
        return best,price,best_price

    def answer(self,keys,answers):
        checked=super().answer(keys,answers)
        for (q,tr),answer in zip(keys,answers,strict=True):
            group=int(self.source[q,self.col[tr]]>.5)
            self.observed[group]+=1
            self.soft_yes[group]+=answer
        return checked


def contract():
    obs=np.array([8,9,10])
    box=np.array([[0.,0.,1.,1.]]*3)
    margins=np.array([[-2.,0.,-4.]])
    r=OpportunityReview(False)
    r.frame(0,obs,box,margins)
    r.answer([(0,8)],[.99])
    r.frame(1,obs,box,margins)
    assert r.compare((0,9),set())[0]==(0,9)
    assert r.compare((0,10),set())[0]==(0,8)
    assert r.compare((0,10),{(0,8)})[0]==(0,10)
    a=OpportunityReview(True)
    a.frame(0,obs,box,margins)
    assert a.price((0,10))==a.source[0,2]
    a.answer([(0,8),(0,9)],[.99,.8])
    assert abs(a.prediction((0,10))-(1.79+a.source[0,2])/3)<1e-12
    assert a.forecast((0,8))[-1]==.5
    a.frame(1,obs,box,margins)
    _,_,group,w=a.forecast((0,8))
    src=a.prediction((0,8))
    a.answer([(0,8)],[.9])
    assert np.isclose(a.numerator[group],w+(.99-src)*(.9-src))
    assert a.records[(0,8)][2]
