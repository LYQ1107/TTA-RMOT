"""Maximize a causal, fixed-identity soft association/detection proxy per frame."""
import numpy as np
from numba import njit


@njit(cache=True)
def contribution(tp,union):
    return tp*tp/union if union>0. else 0.


@njit(cache=True)
def solve_frame(n0,d0,dn,dd):
    # For a fixed ratio each member contributes independently. Dinkelbach's
    # update crosses a finite sequence of membership breakpoints.
    ratio=0.
    for _ in range(len(dd)+3):
        gain=dn-ratio*dd
        selected=gain>0.
        num=n0+np.sum(dn[selected])
        den=d0+np.sum(dd[selected])
        new=num/den if den>0. else 0.
        if new==ratio or np.array_equal(dn-new*dd>0.,selected):
            gain=dn-new*dd
            return gain>0.,gain
        ratio=new
    raise ValueError('finite membership solve did not converge')


@njit(cache=True)
def decode(probabilities,track_ids,order,stops,weights):
    nids=track_ids.max()+1
    mask=np.empty(probabilities.shape,np.bool_)
    priority=np.empty(probabilities.shape,np.float64)
    for q in range(len(probabilities)):
        gt=np.zeros(nids)
        dt=np.zeros(nids)
        hits=np.zeros(nids)
        acc_a=0.;acc_u=0.;acc_t=0.;start=0
        for frame,end in enumerate(stops):
            rows=order[start:end]
            people=track_ids[rows]
            b=probabilities[q,rows]
            w=weights[frame]
            delta=np.empty(len(b))
            old_a=np.empty(len(b))
            absent_a=np.empty(len(b))
            new_u=acc_u+b.sum()
            new_a=acc_a
            for j,tr in enumerate(people):
                u=gt[tr]+dt[tr]-hits[tr]
                old_a[j]=contribution(hits[tr],u)
                absent_a[j]=contribution(hits[tr],u+b[j])
                new_a+=absent_a[j]-old_a[j]
                on=contribution(hits[tr]+b[j],u+1.)
                delta[j]=on-absent_a[j]
            dn=w*delta+(1-w)*b
            dd=1.-b
            chosen,gain=solve_frame(w*new_a+(1-w)*acc_t,new_u,dn,dd)
            mask[q,rows]=chosen
            priority[q,rows]=gain
            acc_u=new_u;acc_a=new_a
            for j,tr in enumerate(people):
                gt[tr]+=b[j]
                if chosen[j]:
                    acc_a+=delta[j];acc_u+=dd[j];acc_t+=b[j]
                    hits[tr]+=b[j];dt[tr]+=1.
            start=end
    return mask,priority


def contract():
    import itertools
    rng=np.random.RandomState(17)
    for n in range(1,6):
        bits=np.asarray(list(itertools.product((False,True),repeat=n)))
        for w in (0.,.5,1.):
            for _ in range(25):
                g,d,t=rng.uniform(0,8,(3,n))
                t=np.minimum(t,np.minimum(g,d))
                b=rng.rand(n);u=g+d-t
                assoc0=t*t/(u+b)
                assoc1=(t+b)**2/(u+1)
                dn=w*(assoc1-assoc0)+(1-w)*b;dd=1-b
                n0=w*assoc0.sum()+(1-w)*t.sum();d0=(u+b).sum()
                keep,_=solve_frame(n0,d0,dn,dd)
                vals=(n0+bits@dn)/(d0+bits@dd)
                assert abs((n0+keep@dn)/(d0+keep@dd)-vals.max())<1e-12
    p=np.array([[.3,.8,.4,.9,.5,.1]])
    ids=np.array([0,1,0,1,0,1]);order=np.arange(6);end=np.array([2,4,6])
    a=decode(p,ids,order,end,np.array([0.,.5,1.]))
    prefix=decode(p[:,:4],ids[:4],order[:4],end[:2],np.array([0.,.5]))
    for full,part in zip(a,prefix):
        np.testing.assert_array_equal(full[:,:4],part)
    empty=solve_frame(0.,0.,np.zeros(2),np.ones(2))[0]
    assert not np.any(empty)
