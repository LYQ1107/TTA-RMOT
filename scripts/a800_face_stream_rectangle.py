"""Streaming empirical matrix minors on the actual frozen paid gaze schedule."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
import torch
from flex_uda.active.rectangular_witness import solve
from flex_uda.active.identity_edge import student_probability
from flex_uda.active.opposed_exchange import Trust
from scripts.a800_face_opposed_exchange import (EDGE,INPUT,PAIRS,EdgeGaze,Reader,pre_visual,cohort,read,file_sha,
    atomic_json,verify,generation_guard,subset_metadata,stream,seal_mask,verify_predictions,mask_from_seal)

ROOT=INPUT.parent/'face_stream_rectangle_20261201'
MODES=('ADD','MINOR','SHAM','HALF','ADAPT')


class RectMemory:
    def __init__(self,nq):
        self.nq=nq
        self.records={}
        self.cache=None
        self.keys={}

    def update(self,q,tracks,residual):
        self.records.update({(int(i),int(t)):float(x) for i,t,x in zip(q,tracks,residual,strict=True)})
        self.cache=None

    def rebuild(self):
        items=sorted(self.records.items())
        self.keys={t:j for j,t in enumerate(sorted({t for (_,t),_ in items}))}
        q=np.array([k[0] for k,_ in items],dtype=int)
        tr=np.array([self.keys[k[1]] for k,_ in items],dtype=int)
        val=np.array([x for _,x in items])
        shape=self.nq,len(self.keys)
        x=csr_matrix((val,(q,tr)),shape=shape)
        m=x.copy()
        m.data[:]=1.
        wrong=x.copy()
        for lo,hi in zip(x.indptr[:-1],x.indptr[1:]):
            if hi-lo>1:
                wrong.data[lo:hi]=np.roll(x.data[lo:hi],-1)
        n=(m@(m.T@m)).toarray()
        den=(m@(x.power(2).T@m)).toarray()+.25*n
        good=n>0
        def divided(a,d):
            return np.divide(a,d,out=np.zeros(shape),where=good)
        r=divided((x@(x.T@x)).toarray(),den)
        add=divided((x@(m.T@m)+m@(m.T@x)-m@(x.T@m)).toarray(),n)
        sham=divided((wrong@(wrong.T@wrong)).toarray(),(m@(wrong.power(2).T@m)).toarray()+.25*n)
        free=good&(m.toarray()==0)
        self.cache=np.stack((add*free,r*free,sham*free,free.astype(float),
                             (m.toarray()==0).astype(float)))

    def current(self,tracks):
        # A never-observed physical identity cannot close a three-edge rectangle.
        if self.cache is None:
            self.rebuild()
        out=np.zeros((5,self.nq,len(tracks)))
        out[4]=1
        pos=[(j,self.keys[t]) for j,t in enumerate(tracks) if t in self.keys]
        if pos:
            dst,src=zip(*pos)
            out[:,:,list(dst)]=self.cache[:,:,list(src)]
        return out


def contract():
    rng=np.random.RandomState(19)
    m=rng.rand(7,9)>.5
    x=rng.rand(7,9)-.5
    q,j=np.nonzero(m)
    ids=np.arange(9)*13+10
    mem=RectMemory(7)
    assert not mem.current(ids)[3].any()
    mem.update(q,ids[j],x[q,j])
    values=mem.current(ids)
    minor,add,n=solve(x,m)
    valid=(n>0)&~m
    np.testing.assert_allclose(values[0],np.where(valid,add,0),atol=1e-12)
    np.testing.assert_allclose(values[1],np.where(valid,minor,0),atol=1e-12)
    np.testing.assert_equal(values[3],valid)
    np.testing.assert_equal(values[4],~m)
    shuffled=x.copy()
    for i,mask in enumerate(m):
        shuffled[i,mask]=np.roll(x[i,mask],-1)
    np.testing.assert_allclose(values[2],np.where(valid,solve(shuffled,m)[0],0),atol=1e-12)


class RectGaze(EdgeGaze):
    def __init__(self,*args,c,folder):
        super().__init__(*args,reader=Reader(c),policy='RSI',dest=folder)
        self.rect=RectMemory(self.nq)
        self.rect_trust=Trust()
        self.rect_records=[]
        self.rect_counts=Counter()
        self.rect_key=None

    def descriptors_for_frame(self,frame,tracks,*args):
        self.rect_tracks=tracks
        return super().descriptors_for_frame(frame,tracks,*args)

    def current(self):
        key=(self.rect.cache is None,tuple(self.rect_tracks))
        if key[0] or self.rect_key!=key[1]:
            self.rect_values=self.rect.current(self.rect_tracks)
            self.rect_key=key[1]
        return self.rect_values

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        parent,_=pre_visual(self,margin,prediction)
        strong=self.comparisons.decode(self.edge_ids,parent,prediction)['LEARNED']
        self.rect_before=student_probability(strong[q,k],prediction[q,k])
        self.rect_was=self.current()[:,q,k]
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        prior=self.rect_before
        add,minor,wrong,has,unseen=self.rect_was
        m=np.clip(prior+minor,0,1)
        w=self.rect_trust.weight
        for idx in range(len(y)):
            self.rect_records.append([int(frame),int(q[idx]),int(tracks[k[idx]]),int(unseen[idx]),int(has[idx]),
                prior[idx],np.clip(prior[idx]+add[idx],0,1),m[idx],np.clip(prior[idx]+wrong[idx],0,1),
                .5*(prior[idx]+m[idx]),prior[idx]+w*(m[idx]-prior[idx]),y[idx]])
        keep=has.astype(bool)
        if keep.any():
            self.rect_trust.update(prior[keep],m[keep],y[keep])
        self.rect.update(q,tracks[k],y-prior)
        return super().local_evidence(frame,tracks,q,k,y)

    def emit(self,margin,pred):
        base=super().emit(margin,pred)>0
        b=student_probability(base,pred)
        add,r,sham,valid,free=self.current()
        pred_r=np.clip(b+r,0,1)
        pred_a=np.clip(b+add,0,1)
        pred_sham=np.clip(b+sham,0,1)
        self.rect_counts.update(rows=int(base.size),unknown=int(free.sum()),supported=int(valid.sum()))
        self.readouts={'BASE':np.where(base,1.,-1.)}
        for name,prob in zip(MODES,[pred_a,pred_r,pred_sham,(b+pred_r)/2,b+self.rect_trust.weight*(pred_r-b)]):
            bits=np.where(prob==.5,base,prob>.5)
            self.readouts[name]=np.where(bits,1.,-1.)
        return self.readouts['ADAPT']


def run(c):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=ROOT/p/v
    d.mkdir(parents=True,exist_ok=True)
    ref=EDGE/'RSI'/p/v
    src=verify(ref)
    if (d/'sealed.json').exists():
        verify(d)
        return
    actions=read(ref/'actions.json')
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in actions)
    holder=[]
    def build(*args):
        g=RectGaze(*args,c=c,folder=d)
        holder.append(g)
        return g
    reads={}
    start=time.perf_counter()
    _,_,stats=stream(c,None,d,journal=actions,ranker_class=build,extra_readouts=reads,external_budget=False,feature_root=INPUT/'student'/p)
    wall=time.perf_counter()-start
    md=subset_metadata(t,v)
    g,=holder
    assert g.comparisons.events==read(ref/'events.json') and len(g.rect_records)==stats['actual_calls']==src['calls']
    np.testing.assert_array_equal(reads['BASE']>0,mask_from_seal(ref/'LEARNED',md))
    tasks=[]
    for m in MODES:
        dest=d/m
        dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(reads[m]>0).ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(method=m,pair=p,video=v,folder=str(dest)))
    np.save(d/'prequential.npy',np.asarray(g.rect_records))
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,files={'prequential.npy':file_sha(d/'prequential.npy')},fresh_files={},
                cost=dict(g.rect_counts),GT_open_attempts=0,calls=len(actions),source=file_sha(ref/'sealed.json'),
                wall=wall,weight=g.rect_trust.weight,episodes=len(md['episodes'])))


def main(scope):
    contract()
    data=cohort(scope)
    with ProcessPoolExecutor(min(12,len(data))) as pool:
        list(pool.map(run,data))
    hs,ts={},[]
    for c in data:
        d=ROOT/c['pair']/c['evaluated_video']
        ts.extend(verify(d)['tasks'])
        hs[str(d)]=file_sha(d/'sealed.json')
    atomic_json(ROOT/(scope+'_seal.json'),dict(units=hs,tasks=ts))


if __name__=='__main__':
    main(sys.argv[1])
