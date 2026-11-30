"""Choose a boundary competitor and verify relative predictions on fresh track pairs."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, logit, ndtr, softmax

from flex_uda.active.prefix_rkhs import PrefixRanker


def score_with_count(ordinal, count):
    order = np.argsort(-ordinal, axis=1, kind='stable')
    rank = np.argsort(order, axis=1)
    return (count[:,None] - rank - .5).astype(np.float32)


class ContrastFixation(PrefixRanker):
    def __init__(self, *args):
        super().__init__(*args)
        self.rank_loss = np.zeros(2)
        self.checked = set()
        self.trace = []
        self.selected_pairs = []
        self.next_changed = 0
        self.pair_actions = 0
        self.readouts = {}

    def emit(self, margin, prediction):
        mass = (prediction > .5).sum(axis=1)
        correction = logit(prediction.clip(1e-8,1-1e-8)) - margin
        self.readouts = {key:score_with_count(margin+w*correction,mass) for key,w in
                         [('NATIVE_RANK',0.),('FIXED_RANK',.5),('EVIDENCE_RANK',softmax(-self.rank_loss)[1])]}
        return self.readouts['EVIDENCE_RANK']

    @staticmethod
    def relative_variance(stream, cross, q, i, j, prior):
        delta = stream.query_kernel[q[:,None],stream.queries] * (cross[i]-cross[j])
        projected = solve_triangular(stream.factor,delta.T,lower=True,check_finite=False)
        return np.maximum(prior-(projected*projected).sum(axis=0),0)

    def best_pairs(self, tracks, margin, prediction, crosses, mix, descriptors, w, n):
        calibrated = logit(prediction.clip(1e-8,1-1e-8))
        score = margin + w*(calibrated-margin)
        count = (prediction>.5).sum(axis=1)
        # Boundary at this query's actual output count, including empty/all-selected frames.
        order = np.argsort(-score,axis=1,kind='stable')
        boundary = count.clip(1, len(tracks)-1)
        q = np.arange(self.nq)
        i, j = order[q,boundary-1], order[q,boundary]
        mid = .5*(prediction[q,i]+prediction[q,j])
        ambiguity = 4*mid*(1-mid)
        gap = score[q,i]-score[q,j]
        variance = np.zeros(self.nq)
        for s,K,x,weight in zip(self.streams,crosses,descriptors,mix):
            # For distinct tracks the ID term is zero. k(i,i)=k(j,j)=1.
            prior = 2-np.exp(-.5*((x[i]-x[j])**2).sum(axis=1))
            variance += weight*self.relative_variance(s,K,q,i,j,prior)
        value = ambiguity * ndtr(-gap / np.sqrt(np.maximum(variance,1e-12)))
        winners = np.argsort(-value,kind='stable')[:n]
        return [(int(qi),int(i[qi]),int(j[qi])) for qi in winners]

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        self.selected_pairs = []
        if len(tracks)==1:
            return super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        pairs = min(self.nq, batch//2)
        cells=[]
        if pairs:
            common = (tracks,margin,prediction,crosses,mix,descriptors)
            self.selected_pairs = self.best_pairs(*common,softmax(-self.rank_loss)[1],pairs)
            fixed = self.best_pairs(*common,.5,pairs)
            canon=lambda ps: {(q,min(a,b),max(a,b)) for q,a,b in ps}
            self.next_changed += int(canon(fixed) != canon(self.selected_pairs))
            self.pair_actions += 1
            cells = [(q,k) for q,i,j in self.selected_pairs for k in (i,j)]
        if len(cells)<batch and available==self.cap and self.cap-self.count<=batch:
            priority = 4*prediction*(1-prediction) + np.abs(probs[0]-probs[1])
            for q,k in cells:
                priority[q,k]=-np.inf
            cells.append(np.unravel_index(int(np.argmax(priority)),margin.shape))
        if not cells:
            return np.empty(0,dtype=int),np.empty(0,dtype=int)
        return np.array(cells,dtype=int).T

    def check_evidence(self, frame, tracks, q, k, margin, prediction, y):
        by_cell = dict(zip(zip(q,k),y))
        for qi,i,j in self.selected_pairs:
            key=(qi,min(tracks[i],tracks[j]),max(tracks[i],tracks[j]))
            a,b=by_cell[qi,i],by_cell[qi,j]
            fresh=key not in self.checked
            self.checked.add(key)
            native_gap = margin[qi,i]-margin[qi,j]
            z=logit(prediction[qi,[i,j]].clip(1e-8,1-1e-8))
            gaps = np.array([native_gap,z[0]-z[1]])
            before=softmax(-self.rank_loss)[1]
            if fresh:
                self.rank_loss += abs(a-b)*(np.logaddexp(0,gaps)-(a>b)*gaps)
            self.trace.append(dict(frame=int(frame),query=int(qi),tracks=list(map(int,tracks[[i,j]])),
                                   p_a=float(a),p_b=float(b),fresh=bool(fresh),
                                   predicted_a_above_b=expit(gaps).tolist(),
                                   weight_before=float(before),weight_after=float(softmax(-self.rank_loss)[1])))
