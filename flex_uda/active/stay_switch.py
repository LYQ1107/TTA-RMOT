"""Randomized choice of a fresh identity in a known versus unopened expression."""
import copy
import hashlib

import numpy as np
from scipy.special import expit, softmax

from flex_uda.active.conditional_query_transfer import VerifiedGaze
from flex_uda.active.contrast_fixation import score_with_count
from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from flex_uda.active.prefix_rkhs import PrefixRanker


def snapshot_transfer(transfer):
    other = copy.copy(transfer)
    for field in ('self_y','self_n','rel_y','rel_n'):
        setattr(other, field, getattr(transfer,field).copy())
    other.checked = transfer.checked.copy()
    other.receipts = []
    return other


def decisions(transfer, margin, prediction):
    direct = PrefixRanker.emit(None, margin, prediction)
    return score_with_count(direct, transfer.counts(margin,direct)['VERIFIED'])


class StaySwitchGaze(VerifiedGaze):
    appearance_for_frame = FastBalancedGaze.appearance_for_frame

    def __init__(self, texts, pcd, cap, *, policy, key):
        super().__init__(texts,pcd,cap,device='cpu')
        self.policy = policy
        self.key = key
        self.seen = set()
        self.yes = np.zeros(len(texts),bool)
        self.num = np.ones(3)
        self.den = np.full(3,2.)
        self.events = []
        self.counter = None
        self.counter_weights = None

    def descriptors_for_frame(self, frame, tracks, boxes, features, valid):
        self.descriptors = super().descriptors_for_frame(frame,tracks,boxes,features,valid)
        self.tracks = tracks
        return self.descriptors

    def without_last(self, margin, crosses=None):
        if self.counter_weights is None:
            # For (K+lambda I)^-1=P the other coefficients on deleting j are
            # alpha_-j - P_-j,j * alpha_j / P_jj. Here j is the last paid slot.
            self.counter_weights = []
            for s in self.streams:
                alpha = s.alpha[:-1] - s.precision[:-1,-1] * (s.alpha[-1]/s.precision[-1,-1])
                self.counter_weights.append((s.kernel[:,s.query[:-1]]*alpha).contiguous())
        if crosses is None:
            crosses = [s.track_cross(self.tracks,x) for s,x in zip(self.streams,self.descriptors)]
        logits = np.stack([margin+(w@K[:,:-1].T).numpy() for w,K in zip(self.counter_weights,crosses)])
        return np.einsum('s,sij->ij',self.counter_mix,expit(logits))

    def best(self, valid, need, crosses, mix):
        ids = np.flatnonzero(valid)
        if not len(ids):
            return None
        short = ids[np.argsort(-need.ravel()[ids],kind='stable')[:32]]
        q,k = np.unravel_index(short,need.shape)
        variance = sum(w*s.variance(K,q,k) for w,s,K in zip(mix,self.streams,crosses))
        value = need[q,k]*variance
        j = np.argmax(value)
        return int(q[j]),int(k[j]),float(value[j])

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        original = (int(q[-1]),int(k[-1]))
        direct = decisions(self.transfer,margin,prediction)>0
        a,b = self.transfer.estimates(expit(margin),(margin>0).astype(int))
        yes = a+self.transfer.weight*(b-a)
        need = np.where(direct,1-yes,yes)
        checked = self.transfer.checked
        valid = np.ones(margin.shape,bool)
        for j,tr in enumerate(tracks):
            valid[:,j] = [(i,int(tr)) not in checked for i in range(self.nq)]
        valid[q[:-1],k[:-1]] = False
        known = np.zeros(self.nq,bool)
        if self.seen:
            known[list(self.seen)] = True
        unopened = ~known
        unopened[q[:-1]] = False
        switch = self.best(valid & unopened[:,None],need,crosses,mix)
        stay = self.best(valid & self.yes[:,None],need,crosses,mix)
        stay_group = 1
        if stay is None:
            stay = self.best(valid & known[:,None],need,crosses,mix)
            stay_group = 2
        both = stay is not None and switch is not None
        prob = .5
        draw = int.from_bytes(hashlib.sha256(f'{self.key}/{frame}'.encode()).digest()[:8],'big')/2**64
        group = -1
        selected = original
        weights = self.num/self.den
        if both:
            if self.policy!='COIN':
                compare = np.array([switch[2],stay[2]])
                if self.policy=='FEEDBACK':
                    compare *= weights[[0,stay_group]]
                prob += .25*np.sign(compare[0]-compare[1])
            group = 0 if draw<prob else stay_group
            selected = (switch if group==0 else stay)[:2]
        if selected!=original:
            q,k=q.copy(),k.copy()
            q[-1],k[-1]=selected
            retained=set(zip(q,k))
            self.selected_pairs=[(i,j,l) for i,j,l in self.selected_pairs if (i,j) in retained and (i,l) in retained]
        def physical(proposal):
            if proposal is None:return None
            i,j,value=proposal
            return [i,int(tracks[j]),value]
        self.pending=dict(frame=int(frame),randomized=both,group=group,stay_group=stay_group,
            switch=physical(switch),stay=physical(stay),p_switch=float(prob) if both else None,
            draw=draw,weights=weights.tolist(),original=[original[0],int(tracks[original[1]])],
            selected=[int(q[-1]),int(tracks[k[-1]])],changed=selected!=original)
        self.old_bits = None
        if self.counter is not None:
            minus = decisions(self.counter,margin,self.without_last(margin,crosses))>0
            independent=[(i,int(tracks[j])) not in checked and tracks[j]!=self.events[-1]['selected'][1]
                         for i,j in zip(q,k)]
            self.old_bits=(direct[q,k],minus[q,k],np.asarray(independent,bool))
        self.last_pre_logits=logits[:,q[-1],k[-1]]
        return q,k

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        if self.old_bits is not None:
            full,minus,valid=self.old_bits
            previous=self.events[-1]
            change=full.astype(float)-minus
            outcome=change*(2*y-1.)
            previous['next_check']=[[int(i),int(tracks[j]),int(f),int(m),float(v)]
                for i,j,f,m,v,take in zip(q,k,full,minus,y,valid) if take]
            previous['next_check_frame']=int(frame)
            if previous['randomized'] and valid.any():
                g=previous['group']
                self.num[g]+=(1+outcome[valid].mean())/2
                self.den[g]+=1
        self.counter=snapshot_transfer(self.transfer)
        if len(q)>1:
            self.counter.observe(frame,tracks,margin,q[:-1],k[:-1],y[:-1])
        self.counter_weights=None
        self.removed_loss=np.logaddexp(0,self.last_pre_logits)-self.last_pre_logits*y[-1]
        self.counter_mix=None
        super().check_evidence(frame,tracks,q,k,margin,prediction,y)
        self.seen.update(map(int,q))
        self.yes[q[y>=.5]]=True
        self.pending.update(teacher=float(y[-1]),next_check=[],next_check_frame=None)
        self.events.append(self.pending)

    def emit(self,margin,prediction):
        full=decisions(self.transfer,margin,prediction)
        minus=full
        if self.counter is not None:
            if self.counter_mix is None:
                self.counter_mix=softmax(-self.loss+self.removed_loss)
            minus=decisions(self.counter,margin,self.without_last(margin))
        self.readouts={'OMIT_LAST':minus}
        return full

