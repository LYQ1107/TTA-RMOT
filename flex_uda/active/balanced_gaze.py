"""Causal, expression-balanced visual sampling and propensity-corrected count forecasts."""
from collections import defaultdict
import hashlib

import numpy as np
from scipy.special import expit, logit, softmax

from flex_uda.active.contrast_fixation import score_with_count
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.active.schur_fixation import SchurFixation


def rank_bands(source):
    order = np.argsort(-source, axis=1, kind='stable')
    rank = np.argsort(order, axis=1)
    return (rank >= (source.shape[1]+1)//2).astype(int)


def fixation_value(stream, cross, tracks, features, query, probability):
    """One observation may reduce both count error and error at a true selection boundary."""
    import torch
    ids = stream.ids(tracks)
    x = stream.tensor(features)
    covariance = stream.track_kernel(ids,x,ids,x,x.square().sum(1))
    if stream.query.numel():
        history = stream.kernel[query,stream.query]*cross
        covariance = covariance - (history @ stream.precision) @ history.T
    c = covariance.cpu().numpy()
    noise = np.maximum(c.diagonal(),0.) + stream.regularization
    sensitivity = probability*(1-probability)/len(tracks)
    value = ((sensitivity @ c)**2)/noise
    k = int((probability>.5).sum())
    if 0<k<len(tracks):
        order = np.argsort(-probability,kind='stable')
        i,j = order[k-1:k+1]
        l = logit(probability[[i,j]].clip(1e-10,1-1e-10))
        pref = expit(l[0]-l[1])
        value += (pref*(1-pref)*(c[i]-c[j]))**2/noise
    return value


class BalancedGaze(SchurFixation):
    def __init__(self,texts,pcd,cap,*,video,policy,device='cuda'):
        super().__init__(texts,pcd,cap,device=device)
        self.policy=policy
        assert policy in ('SURVEY','FOCUS')
        seed=int.from_bytes(hashlib.sha256(('balanced-gaze/0/'+video).encode()).digest()[:4],'little')
        self.rng=np.random.RandomState(seed)
        self.order=self.rng.permutation(self.nq)
        self.first_band=self.rng.randint(2,size=self.nq)
        self.band_mass=np.zeros((self.nq,2))
        self.band_yes=np.zeros_like(self.band_mass)
        self.query_mass=np.zeros(self.nq)
        self.query_yes=np.zeros(self.nq)
        self.sign_mass=np.zeros_like(self.band_mass)
        self.sign_yes=np.zeros_like(self.band_mass)
        self.forecast_loss=np.zeros(4)
        self.verified_pairs=set()
        self.cross_sum=0.
        self.square_sum=1.
        self.journal=[]
        self.queries=np.arange(self.nq)[:,None]

    @property
    def trust(self):
        return float(np.clip(self.cross_sum/self.square_sum,0,1))

    def experts(self,prior,bands):
        ix=self.queries,bands
        sy=self.band_yes[ix]
        sn=self.band_mass[ix]
        own=(prior+self.query_yes[:,None])/(1+self.query_mass[:,None])
        band=(prior+sy)/(1+sn)
        others_n=self.band_mass.sum(0)[bands]-sn
        others_y=self.band_yes.sum(0)[bands]-sy
        external=others_n>1e-9
        population=(prior+sy+others_y/np.maximum(others_n,1e-9))/(1+sn+external)
        return np.stack((prior,own,band,population))

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        bands=rank_bands(margin)
        self.batch=[]
        cells=defaultdict(set)
        for offset in range(batch):
            turn=self.count+offset
            q=int(self.order[turn%self.nq])
            b=int((self.first_band[q]+turn//self.nq)%2) if len(tracks)>1 else 0
            full=np.flatnonzero(bands[q]==b)
            allowed=np.array([j for j in full if j not in cells[q]],int)
            if not len(allowed):
                allowed=np.array([j for j in range(len(tracks)) if j not in cells[q]],int)
                assert len(allowed)>0
            complete=np.array_equal(allowed,full)
            probability=np.full(len(allowed),1/len(allowed))
            if self.policy=='FOCUS' and self.trust>0 and len(allowed)>1:
                value=sum(w*fixation_value(s,k,tracks,x,q,prediction[q])
                          for w,s,k,x in zip(mix,self.streams,crosses,descriptors))[allowed]
                if value.sum()>0:
                    fraction=.5*self.trust
                    probability=(1-fraction)*probability+fraction*value/value.sum()
            uniform_draw=self.rng.rand()
            local=min(int(np.searchsorted(np.cumsum(probability),uniform_draw,side='right')),len(allowed)-1)
            chosen=int(allowed[local])
            cells[q].add(chosen)
            self.batch.append(dict(q=q,k=chosen,band=int(bands[q,chosen]),planned_band=b,full_support=complete,
                band_size=len(full),available_size=len(allowed),pi=float(probability[local]),draw=float(uniform_draw),
                weight=float(1/(len(allowed)*probability[local])),trust_before=self.trust))
        return np.array([(r['q'],r['k']) for r in self.batch]).T

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        bands=rank_bands(margin)
        predictions=self.experts(prediction,bands)
        fresh=np.array([(int(i),int(tracks[j])) not in self.verified_pairs for i,j in zip(q,k)])
        weights=np.array([r['weight'] for r in self.batch])
        complete=np.array([r['full_support'] for r in self.batch])
        eligible=fresh & complete
        source=expit(margin[q,k])
        diff=prediction[q,k]-source
        self.cross_sum+=float(np.sum(weights[eligible]*diff[eligible]*(y-source)[eligible]))
        self.square_sum+=float(np.sum(weights[eligible]*diff[eligible]**2))
        self.forecast_loss+=np.sum(weights[None,eligible]*(predictions[:,q,k][:,eligible]-y[None,eligible])**2,axis=1)
        self.verified_pairs.update((int(i),int(tracks[j])) for i,j in zip(q,k))
        sign=(margin[q,k]>0).astype(int)
        np.add.at(self.sign_mass,(q,sign),1.)
        np.add.at(self.sign_yes,(q,sign),y)
        for index,row in enumerate(self.batch):
            qi,j=row['q'],row['k']
            assert q[index]==qi and k[index]==j
            b=row['band']
            wt=row['weight']
            if row['full_support']:
                self.band_mass[qi,b]+=wt
                self.band_yes[qi,b]+=wt*y[index]
                share=(2 if len(tracks)>1 else 1)*row['band_size']/len(tracks)
                self.query_mass[qi]+=share*wt
                self.query_yes[qi]+=share*wt*y[index]
            self.journal.append(dict(**row,frame=int(frame),track=int(tracks[j]),fresh=bool(fresh[index]),
                forecast=predictions[:,qi,j].tolist(),source=float(source[index]),teacher=float(y[index])))

    def emit(self,margin,prediction):
        direct=PrefixRanker.emit(self,margin,prediction)
        bits=(direct>0).astype(float)
        forecasts=self.experts(bits,rank_bands(margin))
        expected=forecasts.sum(-1)
        names=('DIRECT','QUERY','BAND','POPULATION')
        self.readouts={m:score_with_count(direct,np.floor(k+.5).astype(int)) for m,k in zip(names,expected)}
        ix=self.queries,(margin>0).astype(int)
        sign_count=((bits+self.sign_yes[ix])/(1+self.sign_mass[ix])).sum(1)
        self.readouts['OWN_SIGN']=score_with_count(direct,np.floor(sign_count+.5).astype(int))
        return score_with_count(direct,np.floor(softmax(-self.forecast_loss)@expected+.5).astype(int))
