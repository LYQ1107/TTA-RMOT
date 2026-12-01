"""Causal memory of conflicting single-object answers and prequential revisit value."""
import numpy as np
from scipy.special import expit


class Revisit:
    def __init__(self):
        self.records={}
        self.previous=None
        self.numerator=np.full(2,.5)
        self.denominator=np.ones(2)

    def frame(self,t,ids,boxes,margins):
        if self.previous!=t-1:self.records.clear()
        self.previous=t
        self.col={int(tr):j for j,tr in enumerate(ids)}
        self.boxes=boxes
        self.source=expit(np.asarray(margins,dtype=float))
        self.records={k:r for k,r in self.records.items() if k[1] in self.col and
                      (r[0]>.5)!=(self.source[k[0],self.col[k[1]]]>.5)}

    def forecast(self,key):
        old,box,confirmed=self.records[key]
        q,tr=key;j=self.col[tr]
        current=self.boxes[j]
        intersection=np.maximum(0,np.minimum(box[:2]+box[2:],current[:2]+current[2:])-np.maximum(box[:2],current[:2])).prod()
        union=box[2:].prod()+current[2:].prod()-intersection
        group=int(union>0 and intersection>=.5*union)
        w=float(np.clip(self.numerator[group]/self.denominator[group],0,1))
        return float(self.source[q,j]),old,group,w

    def choose(self,excluded):
        options=[]
        for key,(_,_,confirmed) in self.records.items():
            if confirmed or key in excluded:continue
            native,old,_,w=self.forecast(key)
            d=(old-native)**2
            options.append((key,d,w*(1-w)*d))
        if not options:return None,None
        return tuple(min(options,key=lambda row:(-row[i],*row[0]))[0] for i in (1,2))

    def answer(self,keys,answers):
        # Every forecast in the simultaneous batch uses the pre-answer calibrator.
        first={key:self.forecast(key) for key in keys if key in self.records}
        log=[]
        for key,y in zip(keys,answers,strict=True):
            q,tr=key;j=self.col[tr]
            y=float(y);s=float(self.source[q,j])
            prior=first.get(key)
            if prior:
                native,old,g,w=prior
                dx=old-native
                self.numerator[g]+=dx*(y-native)
                self.denominator[g]+=dx*dx
                log.append(dict(q=q,track=tr,source=native,old=old,w=w,stable=g,answer=y))
            if y==.5 or (y>.5)==(s>.5):
                self.records.pop(key,None)
            else:
                confirmed=prior is not None and (prior[1]>.5)==(y>.5)
                self.records[key]=y,self.boxes[j].copy(),confirmed
        return log

    def emit(self,visual):
        carry=visual.copy();confirm=visual.copy()
        for (q,tr),(old,_,agreed) in self.records.items():
            j=self.col[tr];carry[q,j]=old>.5
            if agreed:confirm[q,j]=old>.5
        return carry,confirm


def contract():
    r=Revisit()
    ids=np.array([8,19]);box=np.array([[0.,0.,1.,1.],[.1,.4,.3,.3]])
    m=np.array([[-2.,-1.]])
    r.frame(1,ids,box,m)
    assert r.choose(set())==(None,None)
    r.answer([(0,8)], [.95])
    a,b=r.emit(m>0);assert a[0,0] and not b.any()
    r.frame(2,ids,box,m);assert r.choose(set())==((0,8),(0,8))
    result=r.answer([(0,8)],[.9]);assert result[0]['w']==.5 and result[0]['stable']==1
    assert r.emit(m>0)[1][0,0] and r.choose(set())==(None,None)
    r.frame(3,ids,box,-m);assert not r.records
    r.answer([(0,8)],[.2]);r.frame(5,ids,box,-m);assert not r.records
    r.answer([(0,8)],[.1]);r.frame(6,ids[1:],box[1:],-m[:,1:]);assert not r.records
