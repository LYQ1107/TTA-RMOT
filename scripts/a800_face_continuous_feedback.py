"""Bayesian averaging over continuous source weights, scored strictly before observing each batch."""
import argparse

import numpy as np
from scipy.special import logsumexp

from flex_uda.active.source_trust import SourceTrust
from scripts import a800_face_source_trust as experiment


class Mixture:
    def __init__(self):
        nodes, weights = np.polynomial.legendre.leggauss(32)
        self.nodes = (1+nodes)/2
        self.log_mass = np.log(weights/2)

    def source_weight(self):
        return float(self.nodes @ np.exp(self.log_mass))

    def observe(self, source, neutral, y):
        p = self.nodes[:,None]*source + (1-self.nodes[:,None])*neutral
        p = p.clip(1e-12,1-1e-12)
        self.log_mass += (y*np.log(p) + (1-y)*np.log1p(-p)).sum(axis=1)
        self.log_mass -= logsumexp(self.log_mass)


class ContinuousFeedback(SourceTrust):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.portfolio=Mixture()

    def forecasts(self, tracks, features, margin):
        z, forecasts = super().forecasts(tracks, features, margin)
        w = self.portfolio.source_weight()
        self.current = forecasts
        forecasts['CONTINUOUS'] = w*forecasts['SOURCE']+(1-w)*forecasts['NEUTRAL']
        return z, forecasts

    def step(self, frame, tracks, boxes, features, valid, margin, ask):
        prior = self.portfolio.source_weight()
        def observe(q,k):
            source, neutral = self.current['SOURCE'][q,k].copy(), self.current['NEUTRAL'][q,k].copy()
            y=np.asarray(ask(q,k))
            self.portfolio.observe(source,neutral,y)
            return y
        out=super().step(frame,tracks,boxes,features,valid,margin,observe)
        if self.trace and self.trace[-1]['frame']==frame:
            self.trace[-1].update(continuous_weight_before=prior,continuous_weight_after=self.portfolio.source_weight())
        return out


def contract():
    m=Mixture()
    one,zero=np.ones(1),np.zeros(1)
    assert abs(m.source_weight()-.5)<1e-12
    m.observe(one,zero,one)
    assert abs(m.source_weight()-2/3)<1e-12
    m.observe(one,zero,zero)
    assert abs(m.source_weight()-.5)<1e-12
    n=Mixture()
    n.observe(np.ones(2),np.zeros(2),np.array([1,0]))
    assert np.allclose(n.log_mass,m.log_mass,atol=1e-12,rtol=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    phase=parser.parse_args().phase
    experiment.OUT=experiment.V6.parent/'face_continuous_feedback_20261201'
    if phase=='contract':
        contract()
    elif phase=='generate':
        experiment.generate(ContinuousFeedback,offset=1,expected=60)
    else:
        experiment.evaluate('face_continuous_feedback_20261201.json')
