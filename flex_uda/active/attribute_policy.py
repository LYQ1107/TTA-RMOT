"""Spend a shared fixation on a physical attribute and verify consequential deletions."""
from collections import Counter
import numpy as np
from scipy.special import expit
from flex_uda.active.attribute_fixation import query_rules


class AttributePolicy:
    def __init__(self,texts,ids):
        self.rules=query_rules(texts)
        self.names=list(ids)
        self.fields={}
        for i,predicates in enumerate(self.rules):
            for field,options in predicates:
                self.fields.setdefault(field,[]).append((i,options))
        self.observed={};self.proposed={};self.checked=set()
        self.receipts=[];self.stats=Counter()
        self.num=.5;self.precision=1
        self.selected_fields=[]

    @property
    def trust(self):return self.num/self.precision

    def choose(self,policy,spent,tracks,margin,q,k):
        q,k=q.copy(),k.copy()
        p=expit(margin.astype(float));uncertainty=p*(1-p)
        fields=[None]*len(q)
        slots=np.flatnonzero((spent+np.arange(len(q)))%4==0)
        if len(slots):
            slot=slots[0];options=[]
            for field,rules in self.fields.items():
                if len(rules)<2:continue
                qs=[i for i,_ in rules]
                for j,tr in enumerate(tracks):
                    if (int(tr),field) in self.observed:continue
                    value=uncertainty[qs,j].sum()*(self.trust if policy=='FEEDBACK' else 1.)
                    # The representative query is recorded only for the action ledger.
                    representative=min(qs,key=lambda i:self.names[i])
                    options.append((-value,field,int(tr),representative,j))
            if options:
                neg,field,_,i,j=min(options)
                if -neg>uncertainty[q[slot],k[slot]]:
                    fields[slot]=field;q[slot]=i;k[slot]=j
        local=[i for i,f in enumerate(fields) if f is None]
        if local and policy=='FEEDBACK':
            blocked={(int(q[ix]),int(k[ix])) for ix in local[:-1]}
            options=[]
            for j,tr in enumerate(tracks):
                for i in self.proposed.get(int(tr),()):
                    if (int(i),int(tr)) not in self.checked and (i,j) not in blocked:
                        options.append((-uncertainty[i,j],self.names[i],int(tr),i,j))
            if options:_,_,_,q[local[-1]],k[local[-1]]=min(options)
        self.selected_fields=fields
        return q,k,np.array([f is not None for f in fields])

    def observe(self,frame,tracks,q,k,answers,wide,maps):
        for slot,(i,j,value) in enumerate(zip(q,k,answers)):
            tr=int(tracks[j]);key=(int(i),tr)
            if wide[slot]:
                self.observed[tr,self.selected_fields[slot]]=np.asarray(maps[slot])
            elif i in self.proposed.get(tr,()) and key not in self.checked:
                self.checked.add(key)
                self.receipts.append(dict(frame=int(frame),q=int(i),id=tr,base=1.,gate=0.,y=float(value),before=self.trust))
                self.num+=1-value;self.precision+=1
        self.stats.update(global_calls=int(wide.sum()),focal_calls=int((~wide).sum()))

    def emit(self,base,order,tracks):
        remove=np.zeros_like(base)
        for j,tr in enumerate(tracks):
            for field,rules in self.fields.items():
                a=self.observed.get((int(tr),field))
                if a is None:continue
                for i,options in rules:
                    self.stats['attribute_uses']+=1
                    if base[i,j] and a[list(options)].sum()+a[-1]<.5:remove[i,j]=True
            self.proposed[int(tr)]=tuple(np.flatnonzero(remove[:,j]))
        fixed=base & ~remove
        accepted=fixed if self.checked and self.trust>.5 else base
        self.stats.update(proposed=int(remove.sum()),accepted=int((base!=accepted).sum()))
        return dict(LOCAL=base,VETO=fixed,RSI=accepted)

