"""Causal probability-sample audits of the mass assigned to each expression."""
import numpy as np
from scipy.special import softmax

from flex_uda.active.contrast_fixation import score_with_count
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.active.schur_fixation import SchurFixation


class QueryMassAudit:
    def __init__(self, queries):
        self.total = np.zeros(queries)
        self.samples = np.zeros(queries, dtype=int)
        self.loss = np.zeros(2)
        self.rng = np.random.RandomState(0)

    def estimates(self, direct):
        mean = direct.mean(axis=1)
        rate = (self.total + mean) / (self.samples + 1)
        # Interpolate towards the all-negative or all-positive vector to achieve
        # the specified mean without changing the within-query ordering.
        down = rate / np.maximum(mean, np.finfo(float).tiny)
        up = (1 - rate) / np.maximum(1 - mean, np.finfo(float).tiny)
        corrected = np.where((rate <= mean)[:, None], direct * down[:, None],
                             1 - (1-direct) * up[:, None])
        corrected[self.samples == 0] = direct[self.samples == 0]
        return corrected, rate

    def weight(self):
        return softmax(-self.loss)[1]

    def observe(self, direct, corrected, q, k, y):
        pred = np.stack((direct[q,k], corrected[q,k]))
        self.loss += ((pred - y) ** 2).sum(axis=1)
        np.add.at(self.total, q, y)
        np.add.at(self.samples, q, 1)


class CountAuditFixation(SchurFixation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mass = QueryMassAudit(self.nq)
        self.batches = 0
        self.audit_rows = []
        self.action_stats['audits'] = 0

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        self.batches += 1
        self.is_audit = self.batches % 2 == 1
        if self.is_audit:
            self.selected_pairs = []
            self.action_stats['audits'] += batch
            cells = self.mass.rng.choice(prediction.size, batch, replace=False)
            return np.unravel_index(cells, prediction.shape)
        corrected, _ = self.mass.estimates(prediction)
        w = self.mass.weight()
        gaze = (1-w)*prediction + w*corrected
        return super().choose(frame, tracks, margin, logits, probs, gaze,
                              crosses, mix, batch, available, descriptors)

    def check_evidence(self, frame, tracks, q, k, margin, prediction, y):
        if not self.is_audit:
            return super().check_evidence(frame, tracks, q, k, margin, prediction, y)
        corrected, _ = self.mass.estimates(prediction)
        weight = self.mass.weight()
        self.audit_rows.extend(dict(frame=int(frame), query=int(i), track=int(tracks[j]),
                                    direct=float(prediction[i,j]), corrected=float(corrected[i,j]),
                                    teacher=float(value), weight_before=float(weight))
                               for i,j,value in zip(q,k,y))
        self.mass.observe(prediction, corrected, q, k, y)

    def emit(self, margin, prediction):
        _, rate = self.mass.estimates(prediction)
        hard = (prediction > .5).sum(axis=1)
        estimated = np.where(self.mass.samples, rate * prediction.shape[1], hard)
        w = self.mass.weight()
        rank = PrefixRanker.emit(self, margin, prediction)
        def readout(count):
            return score_with_count(prediction, np.floor(count + .5).astype(int))
        self.readouts = dict(SAME_DIRECT=rank, COUNT_ONLY=readout(estimated))
        return readout((1-w)*hard + w*estimated)

