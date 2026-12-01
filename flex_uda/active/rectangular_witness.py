"""Recover a query-person residual from three independently observed cells."""
import numpy as np

def solve(residual,mask):
    x=np.where(mask,residual,0.).astype(float)
    m=mask.astype(float)
    n=np.rint(m@(m.T@m))
    numerator=x@(x.T@x)
    denom=m@((x*x).T@m)+.25*n
    z=np.divide(numerator,denom,out=np.zeros_like(x),where=denom>0)
    additive=x@(m.T@m)+m@(m.T@x)-m@(x.T@m)
    add=np.divide(additive,n,out=np.zeros_like(x),where=n>0)
    return z,add,n.astype(int)


def initial(p,budget,arm,rng):
    q,t=p.shape
    frozen=np.zeros_like(p,dtype=bool)
    if budget==0:
        return frozen
    if arm=='UNIFORM':
        frozen.flat[rng.choice(p.size,budget,replace=False)]=True
        return frozen
    var=p*(1-p)
    if arm=='CROSS':
        rows=np.argsort(-var.mean(1),kind='stable')
        cols=np.argsort(-var.mean(0),kind='stable')
    else:
        rows=rng.permutation(q)
        cols=rng.permutation(t)
    sizes=[(s*min(t-1,budget-1-s),s+min(t-1,budget-1-s),-s) for s in range(min(q-1,budget-1)+1)]
    _,used,minus_s=max(sizes)
    s=-minus_s
    frozen[rows[:s+1],cols[0]]=True
    frozen[rows[0],cols[:used-s+1]]=True
    free=np.flatnonzero(~frozen)
    fill=free[np.argsort(-var.ravel()[free],kind='stable')[:budget-frozen.sum()]]
    frozen.flat[fill]=True
    return frozen


def predictions(source,mask,answers,w):
    residual=np.where(mask,answers-source,0.)
    z,add,n=solve(residual,mask)
    wrong=residual.copy()
    for q,selected in enumerate(mask):
        wrong[q,selected]=np.roll(wrong[q,selected],-1)
    sham=solve(wrong,mask)[0]
    cross=np.clip(source+z,0,1)
    methods=np.stack([source,np.clip(source+add,0,1),cross,np.clip(source+sham,0,1),
                      (source+cross)/2,source+w*(cross-source)],axis=-1)
    return np.where(mask[:,:,None],answers[:,:,None],methods),n


def contract():
    x=np.array([[.4,-.8,.2],[-.2,.4,-.1]])
    m=np.array([[1,1,0],[1,0,0]],bool)
    z,add,n=solve(x,m)
    assert n[1,1]==1 and n[0,2]==0
    np.testing.assert_allclose(z[1,1],-.2*(-.8)*.4/(.4**2+.25))
    np.testing.assert_allclose(add[1,1],-.2-.8-.4)
    rng=np.random.RandomState(0)
    for shape in [(2,2),(17,4),(5,20)]:
        p=rng.rand(*shape)
        for b in range(p.size):
            for arm in ('CROSS','RAND_CROSS','UNIFORM'):
                assert initial(p,b,arm,rng).sum()==b
    m=rng.rand(6,7)>.4
    x=rng.rand(*m.shape)-.5
    zs,ad,nn=solve(x,m)
    for q,t in zip(*np.nonzero(~m)):
        terms=[(x[q,j],x[i,t],x[i,j]) for i in range(len(x)) for j in range(x.shape[1]) if m[q,j] and m[i,t] and m[i,j]]
        assert len(terms)==nn[q,t]
        if terms:
            a,b,c=np.array(terms).T
            np.testing.assert_allclose(zs[q,t],sum(a*b*c)/(sum(c*c)+.25*len(c)))
            np.testing.assert_allclose(ad[q,t],np.mean(a+b-c))
