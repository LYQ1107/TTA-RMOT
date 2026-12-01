"""Posterior risk of buying physical-identity evidence for a referring-expression roster."""
import numpy as np
from scipy.special import softmax


def hypotheses(base, margin, kernel, tracks):
    """The 36 hypotheses keep their identity across changing candidate counts."""
    count = np.floor(np.arange(17) * len(tracks) / 16 + .5).astype(int)
    options = [base[:, None, :], (margin > 0)[:, None, :]]
    for score in (margin, kernel):
        order = np.lexsort((np.broadcast_to(tracks, score.shape), -score), axis=1)
        ranks = np.argsort(order, axis=1)
        options.append(ranks[:, None, :] < count[None, :, None])
    return np.concatenate(options, axis=1)


def expected_gain(weights, h, baseline, trust):
    """Binary Bayes error, integrated over both answers before the gaze is purchased."""
    h = h.astype(float)
    weighted = weights[:, :, None] * h
    mean = weighted.sum(axis=1)
    joint = np.swapaxes(h, 1, 2) @ weighted
    yes = .2 + .6 * mean
    marginal = trust * mean + (1 - trust) * baseline
    pos_yes = trust * (.2 * mean[:, :, None] + .6 * joint) + (1 - trust) * baseline[:, :, None] * yes[:, None, :]
    pos_no = marginal[:, :, None] - pos_yes
    remaining = (np.minimum(pos_yes, yes[:, None, :] - pos_yes)
                 + np.minimum(pos_no, 1 - yes[:, None, :] - pos_no))
    before = np.minimum(marginal, 1 - marginal).sum(axis=1)
    return np.maximum(0, before[:, None] - remaining.sum(axis=1))


class Roster:
    def __init__(self, nq):
        prior = np.array([.5, .125] + [.375 / 34] * 34)
        self.log_weights = np.tile(np.log(prior), (nq, 1))
        self.seen = set()
        self.seen_by_track = {}
        self.asked = np.zeros(nq, bool)
        self.numerator = 0.
        self.denominator = 1.
        self.records = []

    def trust(self, optimistic=False):
        return float(np.clip((self.numerator + (np.sqrt(self.denominator) if optimistic else 0)) /
                             self.denominator, 0, 1))

    def choose(self, frame, tracks, h, parent_q, parent_k, active):
        weights = softmax(self.log_weights, axis=1)
        baseline = .2 + .6 * h[:, 0]
        mean = np.einsum('qh,qht->qt', weights, h)
        gain = expected_gain(weights, h, baseline, self.trust(True))
        # Physical IDs are shared across frames. Zero-gain questions fall back to
        # the original visual coverage policy, within the identical frame budget.
        if active:
            allowed = gain.copy()
            for k, track in enumerate(tracks):
                for q in self.seen_by_track.get(int(track), ()):
                    allowed[q, k] = 0
            candidates = []
            order = np.argsort(tracks, kind='stable')
            for q in range(len(h)):
                k = int(order[np.argmax(allowed[q,order])])
                if allowed[q,k] > 1e-10:
                    candidates.append((-allowed[q,k], q, int(tracks[k]), k))
            selected = [(q,k) for _,q,_,k in sorted(candidates)[:len(parent_q)]]
            for q,k in zip(parent_q, parent_k):
                if len(selected) == len(parent_q):break
                if (q,k) not in selected:selected.append((int(q),int(k)))
            q,k = np.asarray(selected).T
        else:
            q,k = parent_q,parent_k
        moved = len(set(zip(q,k))-set(zip(parent_q,parent_k)))
        picks = []
        prior = self.trust()
        for a,b in zip(q,k):
            picks.append(dict(frame=int(frame),q=int(a),track=int(tracks[b]),gain=float(gain[a,b]),
                              base=float(baseline[a,b]),posterior=float(mean[a,b]),trust=prior,
                              fresh=(a,tracks[b]) not in self.seen, parent=bool((a,b) in set(zip(parent_q,parent_k)))))
        self.pending = (q.copy(),k.copy(),h[q,:,k].copy(),picks)
        return q,k,moved

    def update(self, q, k, values):
        pq,pk,hs,rows=self.pending
        np.testing.assert_array_equal(pq,q)
        np.testing.assert_array_equal(pk,k)
        for mask,r,y in zip(hs,rows,values):
            r['p_teacher']=float(y)
            if r['fresh']:
                a=r['q'];track=r['track']
                self.seen.add((a,track));self.seen_by_track.setdefault(track,set()).add(a)
                delta=r['posterior']-r['base']
                self.numerator+=delta*(y-r['base']);self.denominator+=delta*delta
                self.log_weights[a]+=np.log(4.)*(2*y-1)*mask
                self.log_weights[a]-=self.log_weights[a].max()
                self.asked[a]=True
            self.records.append(r)

    def outputs(self, base, margin, kernel, tracks):
        post,feedback=base.copy(),base.copy()
        used=self.asked
        if used.any():
            h=hypotheses(base[used],margin[used],kernel[used],tracks)
            p=np.einsum('qh,qht->qt',softmax(self.log_weights[used],axis=1),h)
            with_feedback=(1-self.trust())*(.2+.6*base[used])+self.trust()*p
            def decide(s):return np.where(np.abs(s-.5)<1e-12,base[used],s>.5)
            post[used]=decide(p);feedback[used]=decide(with_feedback)
        return post,feedback


def contract():
    h=np.array([[[1,0,0],[0,1,1],[0,1,0]]],bool)
    w=np.array([[.3,.4,.3]])
    baseline=np.array([[.8,.2,.2]])
    for trust in (0,.4,1.):
        scores=expected_gain(w,h,baseline,trust)[0]
        p=w[0]@h[0]
        risk=lambda z:np.minimum(z,1-z).sum()
        for k in range(3):
            after=0.
            for yes in (False,True):
                likelihood=np.where(h[0,:,k]==yes,.8,.2)
                s=w[0]@likelihood
                after+=s*risk((1-trust)*baseline[0]+trust*(w[0]*likelihood)@h[0]/s)
            np.testing.assert_allclose(scores[k],risk((1-trust)*baseline[0]+trust*p)-after,atol=1e-12)
    state=Roster(2);tracks=np.array([5,2,9]);base=np.array([[False,True,False],[True,False,True]])
    margin=np.array([[1.,2,-1],[2,1,-1.]])
    h=hypotheses(base,margin,-margin,tracks)
    assert h.shape==(2,36,3)
    np.testing.assert_array_equal(h,hypotheses(base[:,::-1],margin[:,::-1],-margin[:,::-1],tracks[::-1])[:,:,::-1])
    q,k,_=state.choose(1,tracks,h,np.array([0,1]),np.array([0,0]),True)
    state.update(q,k,[.9,.8]);w=state.log_weights.copy()
    state.choose(2,tracks,h,q,k,False);state.update(q,k,[.1,.2])
    np.testing.assert_array_equal(w,state.log_weights)
    np.testing.assert_array_equal(expected_gain(np.ones((1,1)),h[:1,:1],baseline,1),np.zeros((1,3)))

