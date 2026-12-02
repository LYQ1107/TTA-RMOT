"""Use one causal fixation stream for count updates and protected membership ranking."""
from collections import Counter

import numpy as np
import torch
from scipy.special import expit, logit, softmax

from flex_uda.active.contrast_fixation import score_with_count
from flex_uda.active.representative_fixation import RepresentativeFixation
from flex_uda.active.schur_fixation import SchurStream


def count_design(grams, projected, weights, slots, ridge, points):
    """Reduce uncertainty in sums of membership probabilities, conditional on the batch."""
    used, gains = [], []
    for pool in slots:
        free = torch.tensor([j for j in pool if j not in used], dtype=torch.long, device=grams.device)
        assert free.numel()
        noise = grams.diagonal(dim1=1, dim2=2)[:, free] + ridge[:, None]
        improvements = ((projected[:, :, free].square().sum(1) / noise) * weights[:, None]).sum(0)
        i = int(improvements.argmax())
        j = int(free[i])
        gains.append(float(improvements[i]))
        column = grams[:, j, :]
        d = grams[:, j, j] + ridge
        projected = projected - projected[:, :, j, None] * column[:, None, :] / d[:, None, None]
        grams = grams - column[:, :, None] * column[:, None, :] / d[:, None, None]
        used.append(j)
    return points[used].T, gains


def count_projection(points, predicted, seen):
    """Linearize each visible expression's soft count at its causal posterior."""
    q,k = points.T
    unique,inverse = np.unique(q,return_inverse=True)
    out = np.zeros((len(unique),len(points)))
    p = predicted[q,k]
    normalization = np.sqrt(np.bincount(inverse))[inverse]
    out[inverse,np.arange(len(points))] = 4*p*(1-p)*np.where(seen[q,k],.5,1.)/normalization
    return out


def projected_covariance(stream, tracks, desc, cross, points, candidates, projection):
    """Project the count support without forming its full covariance matrix."""
    q,k=stream.ids(points).T
    a=stream.ids(candidates)
    q2,k2=q[a],k[a]
    x=stream.tensor(desc)
    t=stream.ids(tracks)
    kin=stream.track_kernel(t,x,t,x,x.square().sum(1))
    left=stream.joint_cross(cross,q,k)
    right=left[a]
    pre=stream.kernel[q[:,None],q2]*kin[k[:,None],k2]
    correction=left @ (stream.precision @ right.T)
    cond=pre-correction
    matrix=cond[a]
    return (matrix+matrix.T)*.5, projection @ cond


class SplitFixation(RepresentativeFixation):
    def __init__(self,*args,types,dorsal_cap=None,device='cuda'):
        super().__init__(*args,types=types,enabled=False,device=device)
        kernel=self.streams[0].kernel.cpu().numpy()
        self.rank_streams=[SchurStream(kernel,device) for _ in self.streams]
        self.anchor_loss=np.zeros(len(self.rank_streams))
        self.routed=0
        self.tally=Counter()
        self.dorsal_left=dorsal_cap

    def descriptors_for_frame(self,frame,tracks,boxes,features,valid):
        self.frame_tracks=tracks
        self.frame_descriptors=super().descriptors_for_frame(frame,tracks,boxes,features,valid)
        return self.frame_descriptors


    def fit_aperture_budget(self,q,k,prediction):
        """At an exhausted dual-view slot, choose an affordable visible address."""
        if self.dorsal_left is None:
            return q,k
        q,k=q.copy(),k.copy()
        n=len(prediction[0])
        active=set(zip(q,k))
        cheap=np.flatnonzero(np.repeat(self.types=='FOVEAL_CLEAN',n))
        weight=prediction.ravel()[cheap]
        ranked=cheap[np.argsort(-weight*(1-weight),kind='stable')]
        for i,cell in enumerate(zip(q,k)):
            if self.types[cell[0]]=='FOVEAL_CLEAN':
                continue
            if self.dorsal_left:
                self.dorsal_left-=1
                continue
            alternative=next(pair for x in ranked if (pair:=divmod(int(x),n)) not in active)
            active.remove(cell)
            active.add(alternative)
            q[i],k[i]=alternative
        self.selected_pairs=[(a,b,c) for a,b,c in self.selected_pairs if (a,b) in active and (a,c) in active]
        return q,k

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        q,k=self.fit_aperture_budget(q,k,prediction)
        self.anchor=self.routed%2==0
        self.routed+=1
        if self.anchor:
            self.acquisitions.append(dict(frame=int(frame),role='anchor',calls=len(q)))
            return q,k
        initial=list(zip(q.tolist(),k.tolist(),strict=True))
        n=len(tracks)
        seen=np.zeros_like(prediction,dtype=bool)
        for i,tr in enumerate(tracks):
            seen[list(self.observed.get(int(tr),())),i]=True
        # Couple the count linearization to the visual novelty prior from the previous pilot.
        ambiguity=4*prediction*(1-prediction)
        risk=(ambiguity + np.abs(prediction-expit(margin.astype(float))))*np.where(seen,.5,1.)
        order=np.argsort(-risk.ravel(),kind='stable')
        ranked={r:[divmod(int(i),n) for i in order[self.types[order//n]==r][:32]]
                for r in sorted(set(self.types[q]))}
        seed_queries={i for i,_ in initial}
        seed_queries.update(i//n for i in order[:64])
        for addresses in ranked.values():
            seed_queries.update(i for i,_ in addresses)
        # Each selected expression contributes all its currently visible members.
        points=np.array([(i,j) for i in sorted(seed_queries) for j in range(n)])
        lookup={tuple(p):i for i,p in enumerate(points)}
        pools=[]
        for pos,(i,j) in enumerate(initial):
            reserved=set(initial[pos+1:])
            cells=[key for key in ranked[self.types[i]] if key not in reserved]
            if (i,j) not in cells:
                cells.append((i,j))
            pools.append([lookup[address] for address in cells])
        options=sorted({j for p in pools for j in p})
        col={j:i for i,j in enumerate(options)}
        pools=[[col[j] for j in own] for own in pools]
        tensor=self.streams[0].tensor
        projection=tensor(count_projection(points,prediction,seen))
        matrices=[projected_covariance(s,tracks,x,K,points,options,projection)
                  for s,x,K in zip(self.streams,descriptors,crosses,strict=True)]
        grams,projected=(torch.stack(m) for m in zip(*matrices,strict=True))
        chosen,gains=count_design(grams,projected,tensor(mix),pools,
                                 tensor([s.regularization for s in self.streams]),points[options])
        selected=set(map(tuple,chosen.T))
        self.selected_pairs=[(a,b,c) for a,b,c in self.selected_pairs if (a,b) in selected and (a,c) in selected]
        assert len(selected)==len(initial) and np.array_equal(self.types[chosen[0]],self.types[q])
        self.acquisitions.append(dict(frame=int(frame),role='count',calls=len(q),
                                      nodes=len(points),gains=gains,changed=len(set(initial)-selected)))
        return chosen

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        super().check_evidence(frame,tracks,q,k,margin,prediction,y)
        self.tally['anchor' if self.anchor else 'count']+=len(q)
        if self.anchor:
            base=margin[q,k]
            features=self.frame_descriptors
            before=np.stack([base+s.residuals(s.track_cross(tracks,x))[q,k]
                             for s,x in zip(self.rank_streams,features,strict=True)])
            self.anchor_loss += (np.logaddexp(0,before)-before*y).sum(1)
            residual=logit(y.clip(expit(-6),expit(6)))-base
            for s,x in zip(self.rank_streams,features,strict=True):
                s.append(q,tracks[k],x[k],residual)

    def emit(self,margin,prediction):
        count=(prediction>.5).sum(1)
        all_scores=logit(prediction.clip(1e-8,1-1e-8))
        streams=self.rank_streams
        pre=np.stack([margin+s.residuals(s.track_cross(self.frame_tracks,x))
                      for s,x in zip(streams,self.frame_descriptors,strict=True)])
        anchor=np.einsum('s,sqt->qt',softmax(-self.anchor_loss),expit(pre)).astype(np.float32)
        # The score returned for tracking is rank plus cardinality; raw causal
        # order is retained separately for exact count-matched comparisons.
        dual=score_with_count(anchor,count)
        self.readouts=dict(ANCHOR_ORDER=anchor,ALL_ORDER=all_scores.astype(np.float32))
        return dual
