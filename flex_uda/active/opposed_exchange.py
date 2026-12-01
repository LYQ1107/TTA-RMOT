"""Exchange only identities with opposite, purchased whole-expression evidence."""
import numpy as np
from numba import njit


class Trust:
    def __init__(self):
        self.num,self.den=.5,1.
        self.n=0

    @property
    def weight(self):
        return float(np.clip(self.num/self.den,0.,1.))

    def update(self,base,alternate,y):
        diff=np.asarray(alternate)-base
        self.num+=float(np.sum(diff*(y-base)))
        self.den+=float(np.sum(diff*diff))
        self.n+=np.size(diff)


@njit(cache=True)
def exchanges(base,student,last,tracks,weight):
    out=base.copy()
    for q in range(len(base)):
        add=[]
        rem=[]
        for j in range(len(tracks)):
            obs=last[q,j]
            if np.isnan(obs):
                continue
            value=student[q,j]+weight*(obs-student[q,j])
            if not base[q,j] and obs>.5 and value>.5:
                add.append((-value,tracks[j],j))
            if base[q,j] and obs<.5 and value<.5:
                rem.append((value,tracks[j],j))
        if add and rem:
            add.sort()
            rem.sort()
            for i in range(min(len(add),len(rem))):
                out[q,add[i][2]]=True
                out[q,rem[i][2]]=False
    return out


class LatestAnswers:
    def __init__(self,nq):
        self.nq=nq
        self.tracks=np.empty(0,dtype=np.int64)
        self.last=np.empty((nq,0))
        self.frame=None
        self.trust=Trust()

    def advance(self,frame,tracks):
        adjacent=self.frame is not None and self.frame+1==frame
        if not adjacent or not np.array_equal(self.tracks,tracks):
            new=np.full((self.nq,len(tracks)),np.nan)
            if adjacent:
                _,old,present=np.intersect1d(self.tracks,tracks,assume_unique=True,return_indices=True)
                new[:,present]=self.last[:,old]
            self.last=new
        self.frame=frame
        self.tracks=tracks.copy()

    def observe(self,q,k,student,y):
        prior=self.last[q,k].copy()
        supported=np.isfinite(prior)
        if supported.any():
            self.trust.update(student[supported],prior[supported],y[supported])
        self.last[q,k]=y
        return prior

    def decode(self,base,student):
        bits={'BASE':base}
        for m,w in [('STRICT',1.),('HALF',.5),('ADAPT',self.trust.weight)]:
            bits[m]=exchanges(base,student,self.last,self.tracks,w)
        return bits


def options(base,source,pred,tracks,completed):
    ids=np.argsort(tracks,kind='stable')
    result=[]
    for q in np.flatnonzero(base.any(axis=1)&(~base).any(axis=1)):
        inside=ids[base[q,ids]]
        outside=ids[~base[q,ids]]
        a=outside[np.argmax(source[q,outside])]
        b=inside[np.argmin(source[q,inside])]
        key=(int(q),*sorted((int(tracks[a]),int(tracks[b]))))
        if key not in completed:
            result.append((key,int(a),int(b),source[q,a]*(1-source[q,b]),pred[q,a]*(1-pred[q,b])))
    return result


def contract():
    tracks=np.array([9,1,3,4])
    mem=LatestAnswers(2)
    mem.advance(1,tracks)
    base=np.array([[1,1,0,0],[0,0,1,1]],bool)
    student=np.where(base,.6,.4)
    q=np.array([0,0,0])
    k=np.array([0,2,3])
    mem.observe(q,k,student[q,k],np.array([.1,.9,.9]))
    for m,bits in mem.decode(base,student).items():
        np.testing.assert_array_equal(bits.sum(1),base.sum(1))
        if m!='BASE':
            assert bits[0].tolist()==[False,True,True,False]
    assert mem.trust.n==0
    mem.advance(2,tracks[::-1])
    assert mem.last[0,1]==.9
    mem.observe(np.array([0]),np.array([1]),np.array([.4]),np.array([.8]))
    assert mem.trust.n==1 and mem.trust.weight>.5
    mem.advance(4,tracks)
    assert np.isnan(mem.last).all()
    for o in options(base,np.full(base.shape,.5),student,tracks,set()):
        key,a,b,*_=o
        assert not base[key[0],a] and base[key[0],b]
    assert not options(base,np.full(base.shape,.5),student,tracks,
                       {o[0] for o in options(base,np.full(base.shape,.5),student,tracks,set())})
