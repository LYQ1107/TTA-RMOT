"""Decide between equally expensive gaze proposals by posterior variance reduction."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, logit, softmax

from flex_uda.active.contrast_fixation import ContrastFixation
from flex_uda.active.prefix_rkhs import PrefixRanker


def conditional_gain(query_kernel, track_cov, history_cross, factor, points, actions, left, right, risk, noise):
    """Weighted trace reduction for single-point and pairwise-difference functionals."""
    q, k = points.T
    u, v = actions.T
    a = solve_triangular(factor, history_cross(q,k).T, lower=True, check_finite=False)
    b = solve_triangular(factor, history_cross(u,v).T, lower=True, check_finite=False)
    cov = query_kernel[q[:,None],u] * track_cov[k[:,None],v] - a.T @ b
    conditional = query_kernel[u[:,None],u] * track_cov[v[:,None],v] - b.T @ b
    delta = cov[left].copy()
    paired = right >= 0
    delta[paired] -= cov[right[paired]]
    projected = solve_triangular(np.linalg.cholesky(conditional + noise*np.eye(len(u))),delta.T,lower=True,check_finite=False)
    return float((projected**2).sum(axis=0) @ risk)


class CostedFixation(ContrastFixation):
    def __init__(self, *args):
        super().__init__(*args)
        self.action_stats = dict(single_only=0, distributed=0, boundary=0, identical=0)

    @staticmethod
    def proposal_gains(s, tracks, descriptors, cross, points, proposals, left, right, risk):
        track_cov = s.track_kernel(tracks,descriptors,tracks,descriptors)
        def against_paid(q,k):
            return s.query_kernel[q[:,None],s.queries]*cross[k]
        return np.array([conditional_gain(s.query_kernel,track_cov,against_paid,s.factor,
            points,cells,left,right,risk,s.regularization) for cells in proposals])

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        self.selected_pairs = []
        args = (frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        single = np.column_stack(PrefixRanker.choose(self,*args))
        if batch < 2 or len(tracks)<2:
            self.action_stats['single_only'] += 1
            return single.T
        w = softmax(-self.rank_loss)[1]
        count = (prediction>.5).sum(axis=1)
        interior = (count>0) & (count<len(tracks))
        if not interior.any():
            self.action_stats['single_only'] += 1
            return single.T
        pairs = self.best_pairs(tracks,margin,prediction,crosses,mix,descriptors,w,self.nq)
        valid_pairs = [(q,i,j) for q,i,j in pairs if interior[q]]
        chosen = valid_pairs[:batch//2]
        alternative = [(q,k) for q,i,j in chosen for k in (i,j)]
        for cell in map(tuple,single):
            if len(alternative)==batch:
                break
            if cell not in alternative:
                alternative.append(cell)
        alt = np.asarray(alternative,dtype=int)
        if set(map(tuple,single))==set(alternative):
            self.action_stats['identical'] += 1
            self.selected_pairs = chosen
            return alt.T

        uncertainty = prediction*(1-prediction)
        top = np.argsort(-uncertainty.ravel(),kind='stable')[:64]
        absolute = np.column_stack(np.unravel_index(top,margin.shape))
        swaps = np.array(valid_pairs[:64],dtype=int)
        n, m = len(absolute),len(swaps)
        points = np.vstack((absolute,swaps[:,:2],swaps[:,[0,2]]))
        left = np.arange(n+m)
        right = np.r_[np.full(n,-1),np.arange(n+m,n+2*m)]
        q,i,j = swaps.T
        ordinal = (1-w)*margin + w*logit(prediction.clip(1e-8,1-1e-8))
        rel = expit(ordinal[q,i]-ordinal[q,j])
        risk = np.r_[uncertainty.ravel()[top], rel*(1-rel)]**2
        # In the fused ordinal, an evidence-stream residual enters with coefficient w.
        risk[n:] *= w*w
        gains = np.zeros(2)
        for s,K,x,weight in zip(self.streams,crosses,descriptors,mix):
            gains += weight*self.proposal_gains(s,tracks,x,K,points,(single,alt),left,right,risk)
        if gains[1]>gains[0]:
            self.action_stats['boundary'] += 1
            self.selected_pairs = chosen
            return alt.T
        self.action_stats['distributed'] += 1
        return single.T
