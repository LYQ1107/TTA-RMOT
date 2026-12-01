"""Validate a proposed query count on later, distinct physical identities."""
from collections import defaultdict
import math
import numpy as np


class QueryRates:
    def __init__(self, queries):
        self.count=np.zeros(queries,dtype=np.int64)
        self.soft=np.zeros(queries,dtype=float)

    def update(self,q,answers):
        self.count[q]+=len(answers)
        self.soft[q]+=sum(answers)

    def sizes(self,k,n):
        return np.floor((n*self.soft+k)/(self.count+1)+.5).astype(int)

    def proposed(self,q,k,n,answers):
        return math.floor((n*(self.soft[q]+sum(answers))+k)/(self.count[q]+len(answers)+1)+.5)


class DistinctWitness:
    def __init__(self,nq):
        self.rates={m:QueryRates(nq) for m in ('IMMEDIATE','DELAY','VALIDATED')}
        self.pending={}
        self.seen=defaultdict(set)
        self.paid_tracks=set()
        self.events=[]
        self.support_batches=0

    def fresh_groups(self,q,ids):
        groups=defaultdict(list)
        for j,(i,tr) in enumerate(zip(q,ids,strict=True)):
            if int(tr) not in self.seen[int(i)]:
                groups[int(i)].append(j)
        return groups

    def quote(self,t,tracks,q,ids,base_mask,rank):
        events=[]
        current=set(map(int,ids))
        for i,slots in self.fresh_groups(q,ids).items():
            if i not in self.pending:
                continue
            start,support,ys=self.pending[i]
            assert start<t and not (set(support)&{ids[j] for j in slots})
            n=len(tracks);k=int(base_mask[i].sum());rate=self.rates['VALIDATED']
            old=rate.proposed(i,k,n,[]);new=rate.proposed(i,k,n,ys)
            idx={int(tr):j for j,tr in enumerate(tracks)}
            def details(tr):
                r=int(rank[i,idx[tr]])
                return dict(track=int(tr),old=int(r<old),new=int(r<new),global_new=bool(tr not in self.paid_tracks))
            occupied={int(a) for qi,a in zip(q,ids) if qi==i}
            unasked=[details(tr) for b,tr in enumerate(tracks) if (rank[i,b]<old)!=(rank[i,b]<new)
                     and tr not in self.seen[i] and tr not in occupied]
            for row in unasked:
                row['global_new']=row['global_new'] and row['track'] not in current
            events.append(dict(frame=int(t),q=i,start=start,support=support,slots=slots,old_count=old,new_count=new,
                witnesses=[details(ids[j]) for j in slots],other=unasked))
        return events

    def observe(self,t,q,ids,y,quotes):
        groups=self.fresh_groups(q,ids);lookup={e['q']:e for e in quotes}
        for i,slots in groups.items():
            tids=[int(ids[j]) for j in slots]
            answers=[float(y[j]) for j in slots]
            if i not in self.pending:
                self.pending[i]=(int(t),tids,answers)
                self.rates['IMMEDIATE'].update(i,answers)
                self.support_batches+=1
            else:
                _,_,prior=self.pending.pop(i)
                e=lookup[i]
                assert slots==e['slots']
                diffs=[(z['old']-a)**2-(z['new']-a)**2 for z,a in zip(e['witnesses'],answers,strict=True)]
                gain=sum(diffs)
                self.rates['DELAY'].update(i,prior)
                if gain>0:self.rates['VALIDATED'].update(i,prior)
                self.events.append(dict(e,answers=answers,gain=gain,admit=gain>0))
        for i,tr in zip(q,ids,strict=True):self.seen[int(i)].add(int(tr))
        self.paid_tracks.update(map(int,ids))


def contract():
    w=DistinctWitness(1)
    tr=np.array([1,2,3,4])
    b=np.array([[True,False,False,False]]);rank=np.arange(4)[None,:]
    def frame(t,ids,ys):
        q=np.zeros(len(ids),int)
        quotes=w.quote(t,tr,q,ids,b,rank)
        w.observe(t,q,ids,ys,quotes)
    frame(1,[1],[1.]);assert not w.events
    frame(2,[1],[0.]);assert not w.events
    frame(3,[2],[.9]);assert w.events[-1]['admit'] and w.rates['VALIDATED'].count[0]==1
    assert w.events[-1]['other']==[dict(track=3,old=0,new=1,global_new=True)]
    frame(4,[3],[0.]);frame(5,[4],[.5])
    assert not w.events[-1]['admit'] and w.rates['DELAY'].count[0]==2
    assert not w.pending and w.rates['IMMEDIATE'].count[0]==2
