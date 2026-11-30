"""Separate the cardinality and identity coordinates of a two-candidate verification."""
import numpy as np


def nominate(members, alternative, tracks):
    """Select an incumbent and challenger, or the two boundary candidates on a single side."""
    order = np.argsort(tracks,kind='stable')
    bits = members[:,order]
    prob = alternative[:,order]
    lowest = np.argsort(np.where(bits,prob,np.inf),axis=1,kind='stable')
    highest = np.argsort(np.where(~bits,-prob,np.inf),axis=1,kind='stable')
    n_in = bits.sum(1)
    a = np.where(n_in==0,highest[:,0],lowest[:,0])
    b = np.where(n_in==len(tracks),lowest[:,1],np.where(n_in==0,highest[:,1],highest[:,0]))
    return order[np.stack([a,b],axis=1)]


def coordinates(values):
    return np.stack([values.mean(axis=-1),(values[...,0]-values[...,1])/2],axis=-1)


class PairCalibration:
    def __init__(self):
        self.numerator = np.full(2,.5)
        self.precision = np.ones(2)
        self.checked = set()
        self.history = {}

    @property
    def weight(self):
        return np.clip(self.numerator/self.precision,0.,1.)

    def visual(self, current, tracks):
        result = current.copy()
        for col,track in enumerate(tracks):
            past = self.history.get(int(track))
            if past is not None:
                soft,count = past
                result[:,col] = (current[:,col]+soft)/(1+count)
        return result

    def receive(self, tracks, q, k, y, n_queries):
        for row,col,p in zip(q,k,y):
            key=int(tracks[col])
            if key not in self.history:self.history[key]=np.zeros((2,n_queries))
            self.history[key][:,row] += (p,1)

    def update(self, base, visual, answers):
        d = visual-base
        self.numerator += d*(answers-base)
        self.precision += d*d


def corrected(members, pairs, alternative, weights, tracks):
    row=np.arange(len(members))[:,None]
    bits=members[row,pairs]
    base=coordinates(bits.astype(float))
    z=base+weights*(coordinates(alternative[row,pairs])-base)
    expected=np.clip(2*z[:,0],0.,2.)
    lower=np.floor(expected).astype(int)
    tie=(expected-lower)==.5
    count=np.where(tie,np.clip(bits.sum(1),lower,lower+1),np.floor(expected+.5)).astype(int)
    tied_first=np.where(bits[:,0]!=bits[:,1],bits[:,0],tracks[pairs[:,0]]<tracks[pairs[:,1]])
    first=(z[:,1]>0)|((z[:,1]==0)&tied_first)
    output=members.copy()
    output[row,pairs]=np.column_stack([(count==2)|((count==1)&first),(count==2)|((count==1)&~first)])
    return output

