"""Calibrate signed cross-expression observations only at the actually inspected candidate."""
import numpy as np
from scipy.special import expit

from flex_uda.active.contrast_fixation import score_with_count
from flex_uda.active.foveated_closed_form_core import build_v4_signed_query_kernel
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.active.schur_fixation import SchurFixation


class ConditionalTransfer:
    def __init__(self, kernel, conflict):
        self.positive = np.where(conflict, 0., np.maximum(kernel, 0.)**2)
        self.exclusion = np.where(conflict, np.abs(kernel), 0.)
        np.fill_diagonal(self.positive, 0.)
        np.fill_diagonal(self.exclusion, 0.)
        self.q = np.arange(len(kernel))
        shape = (len(kernel), 2)
        self.self_y = np.zeros(shape)
        self.self_n = np.zeros(shape)
        self.rel_y = np.zeros(shape)
        self.rel_n = np.zeros(shape)
        self.checked = set()
        self.precision = 1.
        self.cross_product = 0.
        self.receipts = []

    @classmethod
    def from_queries(cls,texts,pcd):
        kernel, conflict, _, _ = build_v4_signed_query_kernel(texts,pcd)
        return cls(kernel,conflict)

    @property
    def weight(self):
        return float(np.clip(self.cross_product/self.precision, 0., 1.))

    def estimates(self, prior, bins):
        ix = self.q[:, None], bins
        numerator = prior + self.self_y[ix]
        denominator = 1 + self.self_n[ix]
        return numerator/denominator, (numerator+self.rel_y[ix])/(denominator+self.rel_n[ix])

    def observe(self, frame, tracks, source, q, k, y):
        bins = (source>0).astype(int)
        self_pred, rel_pred = self.estimates(expit(source),bins)
        b = bins[q,k]
        a, r = self_pred[q,k], rel_pred[q,k]
        delta = r-a
        # Each distinct question in a simultaneous batch is forecast from the same past.
        pairs = [(int(i),int(tracks[j])) for i,j in zip(q,k)]
        assert len(set(pairs))==len(pairs)
        fresh = np.array([pair not in self.checked for pair in pairs])
        supported = self.rel_n[q,b]>0
        first_q = self.self_n[q].sum(axis=1)==0
        weight = self.weight
        for i,(qi,track) in enumerate(pairs):
            self.receipts.append(dict(frame=int(frame),q=qi,track=track,first_pair=bool(fresh[i]),
                first_query=bool(first_q[i]),supported=bool(supported[i]),self=float(a[i]),relation=float(r[i]),
                mixed=float(a[i]+weight*delta[i]),teacher=float(y[i]),weight_before=weight,
                effective_other=float(self.rel_n[qi,b[i]])))
        eligible = fresh & supported
        self.precision += float(delta[eligible] @ delta[eligible])
        self.cross_product += float(delta[eligible] @ (y-a)[eligible])
        self.checked.update(pairs)
        np.add.at(self.self_n,(q,b),1.)
        np.add.at(self.self_y,(q,b),y)
        for qi,ki,answer in zip(q,k,y):
            dst = self.q, bins[:,ki]
            self.rel_n[dst] += self.positive[:,qi] + self.exclusion[:,qi]*answer
            self.rel_y[dst] += self.positive[:,qi]*answer

    def counts(self, source, direct):
        a,r = self.estimates(direct>0,(source>0).astype(int))
        return {name:np.floor(x.sum(axis=1)+.5).astype(int) for name,x in
                [('SELF',a),('RELATION',r),('VERIFIED',a+self.weight*(r-a))]}


class VerifiedGaze(SchurFixation):
    def __init__(self,texts,pcd,cap,**kwargs):
        super().__init__(texts,pcd,cap,**kwargs)
        self.transfer=ConditionalTransfer.from_queries(texts,pcd)
        self.proposed=0
        self.replaced=0

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        bins=(margin>0).astype(int)
        a,r=self.transfer.estimates(expit(margin),bins)
        support=self.transfer.rel_n[self.transfer.q[:,None],bins]>0
        if not support.any():
            return q,k
        discrepancy=(r-a)**2/self.transfer.precision
        protected=set(zip(q[:-1],k[:-1]))
        original=(int(q[-1]),int(k[-1]))
        eligible=np.where(support,discrepancy,-1.).ravel()
        order=np.argsort(-eligible,kind='stable')
        candidates=[original]
        for flat in order:
            if eligible[flat]<=0 or len(candidates)>=65:
                break
            qi,ki=map(int,np.unravel_index(flat,margin.shape))
            if (qi,ki) not in protected and (qi,ki)!=original and (qi,int(tracks[ki])) not in self.transfer.checked:
                candidates.append((qi,ki))
        if len(candidates)==1:
            return q,k
        self.proposed+=1
        qi,ki=np.asarray(candidates).T
        var=sum(w*s.variance(c,qi,ki) for w,s,c in zip(mix,self.streams,crosses))
        p=prediction[qi,ki]
        bonus=discrepancy[qi,ki].copy()
        if (original[0],int(tracks[original[1]])) in self.transfer.checked:
            bonus[0]=0.
        winner=self.last_slot(4*p*(1-p)*var,bonus)
        if winner:
            q,k=q.copy(),k.copy()
            q[-1],k[-1]=candidates[winner]
            retained=set(zip(q,k))
            self.selected_pairs=[(i,j,l) for i,j,l in self.selected_pairs if (i,j) in retained and (i,l) in retained]
            self.replaced+=1
        return q,k

    def last_slot(self,risk,bonus):
        return int(np.argmax(risk+bonus))

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        super().check_evidence(frame,tracks,q,k,margin,prediction,y)
        self.transfer.observe(frame,tracks,margin,q,k,y)

    def emit(self,margin,prediction):
        direct=PrefixRanker.emit(self,margin,prediction)
        counts=self.transfer.counts(margin,direct)
        self.readouts={'DIRECT':direct}
        self.readouts.update({name:score_with_count(direct,v) for name,v in counts.items() if name!='VERIFIED'})
        return score_with_count(direct,counts['VERIFIED'])
