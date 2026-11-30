"""Buy a peripheral question only when it can revise several current decisions."""
import numpy as np
from scipy.special import expit

from flex_uda.active.scene_gate import SceneGate


class VerifiedGazeMemory(SceneGate):
    def __init__(self, queries):
        super().__init__(queries)
        self.last_local = {}
        self.last_proposal = {}
        self.winner = np.full(self.nq, -1, int)
        self.sign_numerator = np.full(2, .5)
        self.sign_denominator = np.ones(2)
        self.audited = set()

    def sign_trust(self):
        return np.clip(self.sign_numerator / self.sign_denominator, 0., 1.)

    def choose(self, policy, spent, tracks, margin, q, k):
        q, k = q.copy(), k.copy()
        probability = expit(margin.astype(float))
        wide = np.zeros(len(q), bool)
        eligible_slots = np.flatnonzero((spent + np.arange(len(q))) % 4 == 0)
        if len(eligible_slots):
            slot = eligible_slots[0]
            count = np.zeros(self.nq, int)
            expected = np.zeros(self.nq)
            for j, tr in enumerate(tracks):
                previous = self.last_local.get(int(tr))
                if previous is None:
                    continue
                eligible = previous.copy()
                if int(tr) in self.wide:
                    eligible &= self.wide[int(tr)][0] < 0
                count += eligible
                expected += eligible * (1-probability[:, j])
            expected[count < 2] = 0.
            if policy == 'FEEDBACK':
                expected *= self.sign_trust()[0]
            best = np.lexsort((self.order, -expected))[0]
            incumbent = probability[q[slot],k[slot]]
            if expected[best] > min(incumbent, 1-incumbent):
                q[slot], k[slot], wide[slot] = best, np.argmin(tracks), True
        loc = np.flatnonzero(~wide)
        if policy == 'FEEDBACK' and len(loc):
            forbidden = set(zip(q[loc[:-1]], k[loc[:-1]]))
            options = []
            for j, tr in enumerate(tracks):
                prior = self.last_proposal.get(int(tr))
                if prior is None:
                    continue
                base, proposed = prior
                for i in np.flatnonzero(base != proposed):
                    sign = int(proposed[i])
                    if (i,int(tr),sign) in self.audited or (i,j) in forbidden:
                        continue
                    u = min(probability[i,j], 1-probability[i,j])
                    options.append((self.sign_denominator[sign],-u,self.order[i],tr,i,j))
            if options:
                *_, q[loc[-1]], k[loc[-1]] = min(options)
        assert len(set(zip(q[loc], k[loc]))) == len(loc)
        return q,k,wide

    def observe(self, frame, tracks, q, k, answers, wide, maps):
        trust = self.sign_trust()
        for i,j,y in zip(q[~wide], k[~wide], answers[~wide]):
            tr=int(tracks[j])
            ev=self.last_proposal.get(tr)
            if ev is None or ev[0][i]==ev[1][i]:
                continue
            sign=int(ev[1][i])
            key=(int(i),tr,sign)
            if key in self.audited:
                continue
            self.audited.add(key)
            base=float(ev[0][i])
            gap=sign-base
            self.sign_numerator[sign] += gap*(y-base)
            self.sign_denominator[sign] += gap*gap
            self.receipts.append(dict(frame=int(frame),q=int(i),id=tr,base=base,gate=sign,
                                      y=float(y),before=float(trust[sign])))
        # The inherited method stores causal focal answers and scene coverage. The
        # signed feedback above owns the trust update, so no generic disagreement is supplied.
        super().observe(frame,tracks,q,k,answers,wide,maps)
        for j in np.flatnonzero(wide):
            order=np.lexsort((tracks,-np.asarray(maps[j])))
            self.winner[q[j]]=int(tracks[order[0]])

    def emit(self, base, old_order, tracks):
        drop=np.zeros_like(base)
        nomination=np.zeros_like(base)
        confirmed=np.zeros_like(base)
        for j,tr in enumerate(tracks):
            scan=self.wide.get(int(tr))
            if scan is None:
                continue
            when,present,_=scan
            hist=self.focal.get(int(tr))
            last_no,last_yes=hist if hist is not None else (-1,-1)
            drop[:,j]=base[:,j] & (when>=0) & (present==0) & (last_yes<when)
            nominate=(~base[:,j]) & (self.winner==tr) & self.last_present & (when==self.last_scan) & (when>=0)
            nomination[:,j]=nominate & (last_no<=when)
            confirmed[:,j]=nominate & (last_yes>when) & (last_yes>last_no)
        proposed=(base & ~drop) | nomination | confirmed
        self.last_proposal={int(tr):(base[:,j].copy(),proposed[:,j].copy()) for j,tr in enumerate(tracks)}
        self.last_local={int(tr):base[:,j].copy() for j,tr in enumerate(tracks)}
        trust=self.sign_trust()
        pruned=base & ~drop
        certified=pruned | confirmed
        accepted=(base & ~(drop & (trust[0]>=.5))) | (confirmed & (trust[1]>=.5))
        self.stats.update(removed=int(drop.sum()),nominated=int(nomination.sum()),added=int(confirmed.sum()),
                          accepted_changes=int((accepted!=base).sum()))
        return dict(LOCAL=base,DROP=pruned,CERT=certified,RSI=accepted)

