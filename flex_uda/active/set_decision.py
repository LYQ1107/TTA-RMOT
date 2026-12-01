"""Exact set-F1 decision and value of an additional binary observation."""
import itertools
import numpy as np


def joint(p):
    """Return P(i belongs,K=k), plus the mass of the empty set."""
    n=len(p)
    left=[np.ones(1)]
    for x in p:
        left.append(np.convolve(left[-1],[1-x,x]))
    right=np.ones(1)
    mass=np.zeros((n,n+1))
    for i in range(n-1,-1,-1):
        mass[i,1:]=p[i]*np.convolve(left[i],right)
        right=np.convolve([1-p[i],p[i]],right)
    return mass,float(left[-1][0])


def decision(mass,empty):
    n=len(mass)
    size=np.arange(1,n+1)
    contribution=mass[:,1:] @ (2./(size[:,None]+size[None,:]))
    order=np.argsort(-contribution,axis=0,kind='stable')
    values=np.cumsum(np.take_along_axis(contribution,order,axis=0),axis=0).diagonal()
    m=int(np.argmax(np.r_[empty,values]))
    chosen=np.zeros(n,bool)
    if m:chosen[order[:m,m-1]]=True
    return chosen, float(values[m-1] if m else empty)


def mixture(weights,components):
    moments=[joint(row) for row in components]
    return sum(w*a for w,(a,_) in zip(weights,moments)),sum(w*e for w,(_,e) in zip(weights,moments))


def observe(weights,components,j,yes):
    pos,neg=(.8,.2) if yes else (.2,.8)
    pj=components[:,j]
    likelihood=pos*pj+neg*(1-pj)
    conditional=components.copy()
    conditional[:,j]=pos*pj/likelihood
    probability=float(weights@likelihood)
    return weights*likelihood/probability,conditional,probability


def inspect_candidate(weights,components,j,held):
    branches=[];expected=0.
    for yes in (False,True):
        w,p,prob=observe(weights,components,j,yes)
        chosen,utility=decision(*mixture(w,p))
        expected+=prob*utility
        branches.append((float(w@p[:,held]),int(chosen.sum()),bool(chosen[held])))
    return expected,branches


def contract():
    for seed,n in enumerate((1,3,5)):
        rng=np.random.RandomState(seed)
        p=rng.uniform(.01,.99,(2,n));w=np.array([.3,.7])
        states=np.array(list(itertools.product((False,True),repeat=n)))
        prob=sum(weight*np.where(states,x,1-x).prod(1) for weight,x in zip(w,p))
        counts=states.sum(1)
        def brute(post):
            utility=[]
            for action in states:
                f=np.divide(2*(states&action).sum(1),counts+sum(action),out=np.ones(len(states)),where=(counts+sum(action))!=0)
                utility.append(post@f)
            return max(utility)
        np.testing.assert_allclose(decision(*mixture(w,p))[1],brute(prob),atol=1e-12)
        for j in range(n):
            value,branches=inspect_candidate(w,p,j,(j+1)%n)
            expected=0.
            for yes,(held,_,_) in enumerate(branches):
                likelihood=np.where(states[:,j],.8,.2)
                if not yes:likelihood=1-likelihood
                post=prob*likelihood
                expected+=post.sum()*brute(post/post.sum())
                np.testing.assert_allclose(held,(post@states[:,(j+1)%n])/post.sum(),atol=1e-12)
            np.testing.assert_allclose(value,expected,atol=1e-12)

