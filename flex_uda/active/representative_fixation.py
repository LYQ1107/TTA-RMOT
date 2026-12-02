"""Choose a batch for its conditional uncertainty reduction on visible decisions."""

from collections import defaultdict

import numpy as np
import torch
from scipy.special import expit

from flex_uda.active.schur_fixation import SchurFixation


def weighted_design(grams, risk, weights, eligible, indices, fallback, ridge):
    """Condition on each selected address with its observation noise, before buying labels."""
    actions, gains = [], []
    for pool, default in zip(eligible, fallback, strict=True):
        free = torch.tensor([j for j in pool if j not in actions], dtype=torch.long, device=risk.device)
        if free.numel():
            cols = grams[:, :, free]
            noise = grams.diagonal(dim1=1, dim2=2)[:, free] + ridge[:, None]
            scores = (weights[:, None] * ((cols.square() * risk[None, :, None]).sum(1) / noise)).sum(0)
            best = int(scores.argmax())
            index = int(free[best])
            gains.append(float(scores[best]))
        else:
            # Reserve all unscheduled original addresses in earlier slots.
            index = default
            assert index not in actions
            gains.append(0.)
        cov = grams[:, :, index]
        variance = grams[:, index, index] + ridge
        grams = grams - cov[:, :, None] * cov[:, None, :] / variance[:, None, None]
        actions.append(index)
    return indices[actions].T, gains


def covariance(s, tracks, descriptors, cross, points):
    row, col = s.ids(points).T
    xy = s.tensor(descriptors)
    kin = s.track_kernel(s.ids(tracks), xy, s.ids(tracks), xy, xy.square().sum(1))
    past = s.joint_cross(cross,row,col)
    signal = s.kernel[row[:, None],row] * kin[col[:, None],col]
    conditioned = signal - (past @ s.precision) @ past.T
    return (conditioned + conditioned.T) * .5


class RepresentativeFixation(SchurFixation):
    def __init__(self, *args, types, enabled, device='cuda'):
        super().__init__(*args,device=device)
        self.types = np.asarray(types)
        self.enabled = enabled
        self.observed = defaultdict(set)
        self.acquisitions = []

    def local_evidence(self, frame, tracks, queries, persons, answers):
        for q,k in zip(queries,persons,strict=True):
            self.observed[int(tracks[k])].add(int(q))
        return super().local_evidence(frame,tracks,queries,persons,answers)

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if not self.enabled:
            return q,k
        initial = tuple(zip(map(int,q),map(int,k),strict=True))
        seen = np.zeros_like(prediction,dtype=bool)
        for col,track in enumerate(tracks):
            seen[list(self.observed.get(int(track),())),col] = True
        source = expit(margin.astype(np.float64))
        uncertainty = 4*prediction*(1-prediction)
        risk = np.square(uncertainty + np.abs(prediction-source))
        # A directly observed address still matters as context, while uncertain
        # never-queried addresses receive most of the available design mass.
        risk *= np.where(seen,.25,1.)
        order = np.argsort(-risk.ravel(),kind='stable')
        by_type = {}
        for r in sorted(set(self.types[q])):
            rr = order[self.types[order//len(tracks)]==r]
            by_type[r] = rr[:32]
        opts = set(np.ravel_multi_index(np.asarray(initial).T,risk.shape).tolist())
        nodes = sorted(opts | set(order[:64]) | {int(j) for rr in by_type.values() for j in rr})
        points = np.column_stack(np.unravel_index(nodes,risk.shape))
        at = {tuple(p):j for j,p in enumerate(points)}
        pool = []
        for j, i in enumerate(initial):
            reserve = set(initial[j+1:])
            candidates = [divmod(int(flat),len(tracks)) for flat in by_type[self.types[i[0]]]]
            choices = [at[point] for point in candidates if point not in reserve]
            pool.append(choices + [at[i]] if at[i] not in choices else choices)
        assert len(opts)==len(initial)
        streams = self.streams
        grams = torch.stack([covariance(s,tracks,f,c,points) for s,f,c in zip(streams,descriptors,crosses,strict=True)])
        tensor = streams[0].tensor
        chosen,gains = weighted_design(grams,tensor(risk[tuple(points.T)]),tensor(mix),pool,
                                        points,[at[p] for p in initial],tensor([s.regularization for s in streams]))
        selected = set(map(tuple,chosen.T))
        self.selected_pairs = [(a,b,c) for a,b,c in self.selected_pairs if (a,b) in selected and (a,c) in selected]
        assert len(selected)==len(initial) and np.array_equal(self.types[chosen[0]],self.types[q])
        self.acquisitions.append(dict(frame=int(frame),size=len(nodes),gains=gains,changed=len(set(initial)-selected)))
        return chosen

    def emit(self, margin, prediction):
        # Both study arms use the existing direct threshold readout.
        from flex_uda.active.prefix_rkhs import PrefixRanker
        return PrefixRanker.emit(self,margin,prediction)
