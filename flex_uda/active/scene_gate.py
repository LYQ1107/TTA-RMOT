"""Store scene coverage by physical identity and verify proposals on later focal views."""
from collections import Counter
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


class SceneGate:
    def __init__(self,qids):
        self.nq=len(qids);self.order=np.argsort(np.argsort(qids))
        self.visits=np.zeros(self.nq,int)
        self.last_scan=np.full(self.nq,-1,int)
        self.last_present=np.zeros(self.nq,bool)
        self.wide={};self.focal={}
        self.last={};self.checked=set()
        self.num=np.full(self.nq,.5);self.den=np.ones(self.nq)
        self.stats=Counter();self.receipts=[]

    def trust(self):
        return (self.num/self.den).clip(0,1)

    def choose(self,policy,spent,tracks,margin,q,k):
        # Each block of four paid questions contains one standalone scene query.
        q=q.copy();k=k.copy()
        wide=(spent+np.arange(len(q)))%4==0
        prob=expit(margin.astype(float));uncertainty=4*prob*(1-prob)
        if wide.any():
            gain=uncertainty.copy()
            for j,tr in enumerate(tracks):
                if int(tr) in self.wide:gain[self.wide[int(tr)][0]>=0,j]=0.
            value=gain.sum(1)
            if policy=='FEEDBACK':value*=self.trust()
            slot=int(np.flatnonzero(wide)[0])
            q[slot]=np.lexsort((self.order,-value,self.visits))[0]
            k[slot]=np.argmin(tracks)  # The full-scene question has no focal person.
        local_slots=np.flatnonzero(~wide)
        if policy=='FEEDBACK' and len(local_slots):
            avoid=set(zip(q[local_slots[:-1]],k[local_slots[:-1]]))
            options=[]
            for j,tr in enumerate(tracks):
                past=self.last.get(int(tr))
                if past is None:continue
                for i in np.flatnonzero(past[0]!=past[1]):
                    if (i,int(tr)) not in self.checked and (i,j) not in avoid:
                        options.append((self.den[i],-uncertainty[i,j],self.order[i],tr,i,j))
            if options:
                *_,i,j=min(options);q[local_slots[-1]]=i;k[local_slots[-1]]=j
        assert len(set(zip(q[~wide],k[~wide])))==len(local_slots)
        return q,k,wide

    def observe(self,frame,tracks,q,k,answers,wide,maps):
        original=self.trust()
        for i,j,y in zip(q[~wide],k[~wide],answers[~wide]):
            i=int(i);tr=int(tracks[j]);p=self.last.get(tr)
            if p is not None and p[0][i]!=p[1][i] and (i,tr) not in self.checked:
                base=float(p[0][i]);gate=float(p[1][i]);dx=gate-base
                self.num[i]+=dx*(y-base);self.den[i]+=dx*dx;self.checked.add((i,tr))
                self.receipts.append(dict(frame=int(frame),q=i,id=tr,base=base,gate=gate,y=float(y),before=float(original[i])))
            if tr not in self.focal:self.focal[tr]=np.full((2,self.nq),-1,int)
            self.focal[tr][int(y>=.5),i]=frame
        for j in np.flatnonzero(wide):
            i=int(q[j]);present=answers[j]>=.5
            self.last_scan[i]=frame;self.last_present[i]=present;self.visits[i]+=1
            density=(rankdata(np.asarray(maps[j]))-.5)/len(tracks)
            for col,tr0 in enumerate(tracks):
                tr=int(tr0)
                if tr not in self.wide:self.wide[tr]=np.vstack((np.full(self.nq,-1),np.zeros((2,self.nq))))
                self.wide[tr][:,i]=(frame,float(present),density[col])
        self.stats.update(global_calls=int(wide.sum()),focal_calls=int((~wide).sum()))

    def emit(self,base,old_order,tracks):
        drop=np.zeros_like(base);add=np.zeros_like(base)
        scores=np.full(base.shape,-np.inf)
        for j,tr0 in enumerate(tracks):
            tr=int(tr0);scan=self.wide.get(tr)
            if scan is None:continue
            when,present,density=scan
            local=self.focal.get(tr)
            last_no,last_yes=local if local is not None else (-1,-1)
            drop[:,j]=base[:,j]&(when>=0)&(present==0)&(last_yes<when)
            allowed=(when>=0)&(when==self.last_scan)&self.last_present&(last_no<when)
            scores[allowed,j]=density[allowed]
        pruned=base&~drop
        can_add=(~pruned.any(1))&np.isfinite(scores).any(1)
        best=np.lexsort((np.broadcast_to(tracks,base.shape),-scores),axis=1)[:,0]
        add[np.flatnonzero(can_add),best[can_add]]=True
        gate=pruned|add
        accepted=np.where(self.trust()[:,None]>=.5,gate,base)
        stable=np.argsort(-old_order,axis=1,kind='stable')
        only_count=np.argsort(stable,axis=1)<gate.sum(1)[:,None]
        self.last={int(tr):(base[:,j].copy(),gate[:,j].copy()) for j,tr in enumerate(tracks)}
        self.stats.update(added=int(add.sum()),removed=int(drop.sum()),accepted_changes=int((accepted!=base).sum()))
        return dict(LOCAL=base,DROP=pruned,ADD=base|add,COUNT=only_count,GATE=gate,RSI=accepted)

