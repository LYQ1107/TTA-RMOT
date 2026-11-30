"""Cross-track predictions validated against subsequent paid fixations."""
import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logit


class OnlineRidge:
    def __init__(self, dim, ridge=.15):
        self.precision = np.eye(dim) / ridge
        self.coef = np.zeros(dim)
        self.answers = 0

    def update(self, x, residual):
        projected = self.precision @ x.T
        gain = solve(np.eye(len(x)) + x @ projected, projected.T,
                     assume_a='pos', check_finite=False).T
        self.coef += gain @ (residual - x @ self.coef)
        self.precision -= gain @ projected.T
        self.answers += len(x)


class IdentityWitness:
    def __init__(self, first_features):
        first = first_features.reshape(-1, first_features.shape[-1]).astype(np.float64)
        self.center = first.mean(0).astype('float32')
        self.scale = first.std(0).clip(.01).astype('float32')
        self.folds = [OnlineRidge(first.shape[-1]+1) for _ in range(3)]
        self.local = {}
        self.trust_num = .5
        self.trust_den = 1.
        self.checked = 0
        self.eligible = 0

    @property
    def trust(self):
        return float(np.clip(self.trust_num / self.trust_den, 0., 1.))

    def encode(self, features):
        z = (features.astype('float32') - self.center) / self.scale
        z /= np.linalg.norm(z, axis=-1, keepdims=True).clip(1e-8)
        return np.concatenate((z, np.ones_like(z[..., :1])), axis=-1) / np.float32(np.sqrt(2))

    def forecasts(self, x, tracks, native):
        # Fold exclusion applies even when the current ID was seen in an earlier frame.
        fold = np.asarray(tracks, dtype=int) % 3
        weights = np.stack([r.coef for r in self.folds], axis=1).astype('float32')
        all_votes = x @ weights
        col = np.arange(len(fold))
        v1 = all_votes[:, col, (fold+1) % 3]
        v2 = all_votes[:, col, (fold+2) % 3]
        agree = v1 * v2 > 0
        correction = np.where(agree, np.sign(v1)*np.minimum(abs(v1),abs(v2)), 0.)
        fixed = expit(native+correction)
        src = expit(native)
        learned = logit(np.clip(src+self.trust*(fixed-src),1e-8,1-1e-8))
        dispute = abs(expit(native+v1) - expit(native+v2))
        return learned, native+correction, agree, dispute

    def observe(self, x, tracks, native, q, k, answer):
        _, fixed, agree, _ = self.forecasts(x, tracks, native)
        pairs = [(int(i),int(tracks[j])) for i,j in zip(q,k)]
        fresh = np.array([p not in self.local for p in pairs])
        valid = fresh & agree[q,k]
        source = expit(native[q,k][valid])
        gain = expit(fixed[q,k][valid])-source
        self.trust_num += float(gain @ (answer[valid]-source))
        self.trust_den += float(gain @ gain)
        self.eligible += int(valid.sum())
        self.checked += int(fresh.sum())
        residual = logit(answer.clip(expit(-6),expit(6))) - native[q,k]
        samples = x[q,k].astype(np.float64)
        for pair, row, d in zip(pairs, samples, residual):
            if pair not in self.local:
                self.local[pair] = [row.copy(), float(d), 1]
            else:
                mem = self.local[pair]
                mem[0] += row
                mem[1] += d
                mem[2] += 1
        splits = tracks[k] % 3
        for j, ridge in enumerate(self.folds):
            chosen = splits==j
            if np.any(chosen):
                ridge.update(samples[chosen],residual[chosen])

    def personal(self, x, tracks, native):
        corrected = native.copy()
        covered = np.zeros_like(native, dtype=bool)
        columns = {int(track):j for j,track in enumerate(tracks)}
        for (q,track),(feature_sum,delta_sum,n) in self.local.items():
            if track in columns:
                k = columns[track]
                cosine = (x[q,k] @ feature_sum) / max(np.linalg.norm(feature_sum)*np.linalg.norm(x[q,k]),1e-8)
                corrected[q,k] += max(0.,cosine)**2 * delta_sum/(n+.15)
                covered[q,k] = True
        return corrected, covered

