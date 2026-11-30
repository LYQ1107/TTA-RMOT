"""A causal pair-observation memory scored by subsequent independent focal answers."""
from collections import Counter
from hashlib import sha256
import numpy as np
from scipy.special import expit
from flex_uda.active.four_state import conditional,marginals


class FourStateMemory:
    def __init__(self,names,stream_id):
        self.names=list(names);self.stream_id=stream_id
        self.records={};self.last_focal={};self.pending={};self.checked=set()
        self.num=.5;self.precision=1.;self.receipts=[];self.stats=Counter()

    @property
    def trust(self):return float(np.clip(self.num/self.precision,0.,1.))

    def choose(self,policy,spent,frame,tracks,margin,q,k):
        q,k=q.copy(),k.copy()
        partners=np.full(len(q),-1,int)
        prob=expit(np.asarray(margin,float))
        where=np.flatnonzero((spent+np.arange(len(q)))%4==0)
        if len(where) and len(tracks)>1:
            slot=where[0];a=int(k[slot]);i=int(q[slot])
            js=np.flatnonzero(np.arange(len(tracks))!=a)
            if policy=='UNIFORM':
                key=f'0|{self.stream_id}|{frame}|{spent}|{i}|{tracks[a]}'.encode()
                seed=int.from_bytes(sha256(key).digest()[:4],'big')
                b=np.random.RandomState(seed).choice(js[np.argsort(np.asarray(tracks)[js])])
            else:
                score=prob[i,js]*(1-prob[i,js])
                if policy=='FEEDBACK':
                    # A disagreement matters only if the previous proposal concerned this identity.
                    delta=np.array([abs(z[1]-z[0]) if (z:=self.pending.get((i,int(tracks[j])))) is not None else 0. for j in js])
                    score=score*(1+self.trust*delta)
                b=js[np.lexsort((np.asarray(tracks)[js],-score))[0]]
            partners[slot]=b
        local=np.flatnonzero(partners<0)
        if policy=='FEEDBACK' and len(local) and self.pending:
            slot=local[-1];reserved={(int(a),int(b)) for at,(a,b) in enumerate(zip(q,k)) if at!=slot}
            index={int(tr):j for j,tr in enumerate(tracks)};choices=[]
            for (i,tr),(base,proposal,when) in self.pending.items():
                j=index.get(tr)
                if j is None or (i,tr) in self.checked or (i,j) in reserved:continue
                if bool(base)==(proposal>.5):continue
                choices.append((-abs(base-proposal),self.names[i],tr,i,j))
            if choices:_,_,_,q[slot],k[slot]=min(choices)
        return q,k,partners

    def observe(self,frame,tracks,q,k,y,partners,states):
        before=self.trust
        for i,j,ans,other in zip(q,k,y,partners):
            if other>=0:continue
            key=(int(i),int(tracks[j]));prior=self.pending.get(key)
            if prior is not None and key not in self.checked and bool(prior[0])!=(prior[1]>.5):
                base,proposed,when=prior
                assert when<frame
                gap=proposed-base
                self.receipts.append(dict(frame=int(frame),forecast_frame=when,q=key[0],id=key[1],base=base,proposal=proposed,
                                          before=before,y=float(ans)))
                self.num+=gap*(ans-base);self.precision+=gap*gap;self.checked.add(key)
            self.last_focal[key]=frame
        for s in np.flatnonzero(partners>=0):
            i=int(q[s]);tr=int(tracks[k[s]]);chall=int(tracks[partners[s]])
            p=np.array(states[s]);assert np.isclose(p.sum(),1) and abs(marginals(p)[0]-y[s])<1e-10 and chall!=tr
            self.records[i,chall]=(int(frame),tr,p)
        self.stats.update(global_calls=int((partners>=0).sum()),focal_calls=int((partners<0).sum()))

    def outputs(self,frame,tracks,base,prob):
        lookup={int(tr):j for j,tr in enumerate(tracks)}
        out={k:base.copy() for k in ('LOCAL','MARGINAL','CONDITIONAL','RSI')}
        self.pending={};w=self.trust
        for (i,chall),(when,tr,p) in self.records.items():
            a=lookup.get(tr);b=lookup.get(chall)
            if a is None or b is None or self.last_focal.get((i,chall),-1)>=when:continue
            proposed=conditional(p,prob[i,a]);old=float(base[i,b])
            out['MARGINAL'][i,b]=marginals(p)[1]>.5
            out['CONDITIONAL'][i,b]=proposed>.5
            out['RSI'][i,b]=old+w*(proposed-old)>.5
            self.pending[i,chall]=(old,float(proposed),int(frame))
            self.stats['applicable']+=1
        self.stats.update(proposed=int(np.sum(out['CONDITIONAL']!=base)),accepted=int(np.sum(out['RSI']!=base)))
        return out

