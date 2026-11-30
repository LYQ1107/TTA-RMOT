"""Causal, query-specific peripheral order and delayed foveal verification."""
from collections import Counter

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


class SceneMemory:
    def __init__(self, query_ids):
        self.nq=len(query_ids)
        self.query_order=np.argsort(np.argsort(query_ids))
        self.calls=np.zeros(self.nq,int)
        self.accum={}
        self.previous={}
        self.checked=set()
        self.numerator=np.full(self.nq,.5)
        self.precision=np.ones(self.nq)
        self.receipts=[]
        self.stats=Counter()

    @property
    def trust(self):
        return (self.numerator/self.precision).clip(0,1)

    def history(self, tracks):
        shape=(self.nq,len(tracks))
        means=np.zeros(shape)
        covered=np.zeros(shape,bool)
        for j,tr in enumerate(tracks):
            stats=self.accum.get(int(tr))
            if stats is not None:
                total,n=stats
                covered[:,j]=n>0
                means[:,j]=total/n.clip(1)
        return means,covered

    def select(self, mode, tracks, margin, queries, persons):
        if mode=='PARENT':
            return queries,persons
        _,covered=self.history(tracks)
        prob=expit(margin.astype(float))
        variance=4*prob*(1-prob)
        n=self.calls+np.bincount(queries[:-1],minlength=self.nq)
        allowed=np.ones_like(covered)
        allowed[queries[:-1],persons[:-1]]=False
        util=(variance*~covered).sum(1)
        if mode=='BALANCED':
            util.fill(0.)
        elif mode=='FEEDBACK':
            util*=self.trust
        else:
            assert mode=='FIXED'
            util*=.5
        choices=np.flatnonzero(allowed.any(1))
        chosen=choices[np.lexsort((self.query_order[choices],-util[choices],n[choices]))[0]]
        eligible=np.flatnonzero(allowed[chosen])
        disputed=np.array([int(tr) in self.previous and self.previous[int(tr)][0][chosen]!=self.previous[int(tr)][1][chosen]
                          and (int(chosen),int(tr)) not in self.checked for tr in tracks],int)
        j=eligible[np.lexsort((tracks[eligible],-variance[chosen,eligible],-disputed[eligible]))[0]]
        queries=queries.copy();persons=persons.copy()
        queries[-1],persons[-1]=chosen,j
        return queries,persons

    def observe(self, frame, tracks, queries, persons, y, densities):
        before=self.trust
        for qi,k,answer in zip(queries,persons,y,strict=True):
            qi=int(qi);track=int(tracks[k]);key=(qi,track)
            if track in self.previous and key not in self.checked:
                old,wide=self.previous[track]
                base,scene=float(old[qi]),float(wide[qi])
                if base!=scene:
                    dx=scene-base
                    self.numerator[qi]+=dx*(answer-base)
                    self.precision[qi]+=dx*dx
                    self.checked.add(key)
                    self.receipts.append(dict(frame=int(frame),q=qi,track=track,base=base,scene=scene,y=float(answer),before=float(before[qi])))
        for qi in np.unique(queries):
            ix=np.flatnonzero(queries==qi)
            self.calls[qi]+=len(ix)
            # Numerically equivalent prefixes can differ slightly under batched BF16 kernels.
            density=np.asarray(densities[ix[0]],float)
            assert density.shape==(len(tracks),) and np.isfinite(density).all()
            signal=(rankdata(density)-.5)/len(tracks)
            for j,track in enumerate(tracks):
                tr=int(track)
                if tr not in self.accum:self.accum[tr]=np.zeros((2,self.nq))
                self.accum[tr][:,qi]+=(signal[j],1)

    def outputs(self, members, old_order, tracks):
        visual,covered=self.history(tracks)
        n=members.shape[1]
        prior=(np.argsort(np.argsort(old_order,axis=1),axis=1)+.5)/n
        eligible_k=(members&covered).sum(1)
        tie=np.broadcast_to(tracks,members.shape)
        outputs={'LOCAL':members}
        for name,w in [('SCENE',1.),('HALF',.5),('RSI',self.trust[:,None])]:
            score=prior+w*(visual-prior)
            ordered=np.lexsort((tie,-score,~covered),axis=1)
            rank=np.argsort(ordered,axis=1)
            out=(members&~covered)|(rank<eligible_k[:,None])
            assert np.array_equal(out.sum(1),members.sum(1))
            outputs[name]=out
        self.previous={int(tr):(members[:,j].copy(),outputs['SCENE'][:,j].copy()) for j,tr in enumerate(tracks)}
        self.stats.update(candidates=members.size,eligible=int(covered.sum()),switchable_lists=int(((eligible_k>0)&(eligible_k<covered.sum(1))).sum()),
                          scene_changes=int((outputs['SCENE']!=members).sum()),adaptive_changes=int((outputs['RSI']!=members).sum()))
        return outputs

