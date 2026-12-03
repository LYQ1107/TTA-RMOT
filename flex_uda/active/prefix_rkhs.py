"""Streaming soft evidence over a signed query kernel and prefix-only track kernels."""
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import expit, logit, softmax

from flex_uda.active.causal_appearance import PrefixAppearance
from flex_uda.active.foveated_closed_form_core import build_v4_signed_query_kernel


class EvidenceStream:
    """Exact kernel ridge posterior on the paid observations for one feature stream."""

    def __init__(self, query_kernel, regularization=.15):
        self.query_kernel = query_kernel
        self.regularization = regularization
        self.queries = np.empty(0, dtype=int)
        self.tracks = np.empty(0, dtype=int)
        self.descriptors = None
        self.targets = np.empty(0)
        self.factor = np.zeros((0, 0))
        self.alpha = np.empty(0)

    @staticmethod
    def track_kernel(track_ids, x, other_ids, y):
        distance = np.maximum((x*x).sum(1)[:, None] + (y*y).sum(1) - 2*x@ y.T, 0)
        return .5 * ((track_ids[:, None] == other_ids) + np.exp(-distance / 2))

    def track_cross(self, tracks, features):
        if len(self.tracks) == 0:
            return np.zeros((len(tracks), 0))
        return self.track_kernel(tracks, features, self.tracks, self.descriptors)

    def residuals(self, cross):
        return (self.query_kernel[:, self.queries] * self.alpha) @ cross.T

    def variance(self, cross, q, k):
        query_cross = self.query_kernel[q[:, None], self.queries] * cross[k]
        projected = solve_triangular(self.factor, query_cross.T, lower=True, check_finite=False)
        return np.maximum(0, 1 - (projected * projected).sum(axis=0))

    def append(self, q, tracks, x, target):
        cross = self.query_kernel[q[:, None], self.queries] * self.track_cross(tracks, x)
        base = self.query_kernel[q[:, None], q] * self.track_kernel(tracks, x, tracks, x)
        n = len(self.queries)
        new = np.zeros((n + len(q), n + len(q)))
        new[:n,:n] = self.factor
        if n:
            block = solve_triangular(self.factor, cross.T, lower=True, check_finite=False).T
            new[n:,:n] = block
            base -= block @ block.T
        new[n:,n:] = cholesky(base + self.regularization*np.eye(len(q)), lower=True)
        self.factor = new
        self.queries = np.r_[self.queries, q]
        self.tracks = np.r_[self.tracks, tracks]
        self.descriptors = x.copy() if self.descriptors is None else np.vstack([self.descriptors, x])
        self.targets = np.r_[self.targets, target]
        self.alpha = cho_solve((new, True), self.targets, check_finite=False)


class PrefixRanker:
    def __init__(self, texts, first_pcd, full_quarter_budget):
        kernel = build_v4_signed_query_kernel(texts, first_pcd)[0]
        self.streams = [EvidenceStream(kernel), EvidenceStream(kernel)]
        self.appearance = PrefixAppearance()
        self.positions = {}
        self.count = 0
        self.cap = full_quarter_budget
        self.loss = np.zeros(2)
        self.nq = len(texts)

    def appearance_for_frame(self,frame,tracks,features,valid):
        return self.appearance.update(frame,tracks,features,valid)[:,3076:]

    def descriptors_for_frame(self, frame, tracks, boxes, features, valid):
        appearance = self.appearance_for_frame(frame,tracks,features,valid).astype(float)
        appearance /= np.linalg.norm(appearance, axis=1, keepdims=True).clip(1e-8)
        motion = np.zeros((len(tracks), 8))
        motion[:,:4] = boxes
        for i, t in enumerate(tracks):
            if t in self.positions:
                before, xywh = self.positions[t]
                motion[i,4:] = (boxes[i] - xywh) / (frame - before)
            self.positions[t] = frame, boxes[i].copy()
        return appearance, motion

    def available_questions(self):
        available = max(1, round(.075 * self.nq * len(self.positions)))
        return min(self.cap, available) if self.cap is not None else available

    def step(self, frame, tracks, boxes, features, valid, margin, ask):
        """Consume one frame, ask its questions and emit its final scores."""
        descriptors = self.descriptors_for_frame(frame, tracks, boxes, features, valid)
        crosses = [s.track_cross(tracks, x) for s, x in zip(self.streams, descriptors)]
        # Both models have the same frozen source margin as their zero-evidence prior.
        logits = np.stack([margin + s.residuals(K) for s, K in zip(self.streams, crosses)])
        probs = expit(logits)
        mix = softmax(-self.loss)
        prediction = np.einsum('s,sqt->qt', mix, probs)
        if hasattr(self, 'record_before_questions'):
            self.record_before_questions(frame, tracks, margin, prediction)
        available = self.available_questions()
        batch = min(4, available-self.count, margin.size)
        if batch:
            q, k = self.choose(frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors)
        if batch and len(q):
            y = np.asarray(ask(q,k), dtype=float)
            assert y.shape == q.shape and np.isfinite(y).all() and ((y>=0)&(y<=1)).all()
            paid = len(q)
            q, k, y = self.local_evidence(frame, tracks, q, k, y)
            if len(q):
                answered_logits = logits[:,q,k]
                self.check_evidence(frame, tracks, q, k, margin, prediction, y)
                self.loss += (np.logaddexp(0, answered_logits)-answered_logits*y).sum(axis=1)
                residual = logit(y.clip(expit(-6),expit(6))) - margin[q,k]
                for s, x in zip(self.streams, descriptors):
                    s.append(q, tracks[k], x[k], residual)
            self.count += paid
            probs = np.stack([expit(margin+s.residuals(s.track_cross(tracks,x))) for s,x in zip(self.streams,descriptors)])
            prediction = np.einsum('s,sqt->qt', softmax(-self.loss), probs)
        return self.emit(margin, prediction)

    def local_evidence(self, frame, tracks, queries, persons, answers):
        """The original observer asks one identity question for each paid sample."""
        return queries, persons, answers

    def emit(self, margin, prediction):
        return logit(prediction.clip(1e-8,1-1e-8)).astype('float32')

    def check_evidence(self, frame, tracks, q, k, margin, prediction, y):
        pass

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        priority = 4*prediction*(1-prediction) + np.abs(probs[0]-probs[1])
        # Exact posterior variances on the 64 most uncertain/disagreed-on current cells.
        shortlist = np.argsort(-priority.ravel(), kind='stable')[:64]
        q, k = np.unravel_index(shortlist, margin.shape)
        variance = sum(w*s.variance(K, q, k) for w,s,K in zip(mix,self.streams,crosses))
        chosen = np.argsort(-priority[q,k]*variance, kind='stable')[:batch]
        q, k = q[chosen], k[chosen]
        return q, k
