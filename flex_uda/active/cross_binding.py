"""Equal-mass residual transfer with simultaneous expression and identity holdout."""
import numpy as np
from numba import njit


@njit(cache=True)
def offsets(qids, identities, residuals, order, current_id, similarity):
    n_queries = len(similarity)
    answer = np.zeros((2,n_queries))
    for q in range(n_queries):
        n = 0
        total = 0.
        weight = 0.
        weighted = 0.
        for ix in order:
            if qids[ix]==q or identities[ix]==current_id:
                continue
            n += 1
            total += residuals[ix]
            w = similarity[q,qids[ix]]/n
            weight += w
            weighted += w*residuals[ix]
        if n:
            answer[0,q] = total/(1+n)
            answer[1,q] = (n/(1+n))*weighted/weight if weight else answer[0,q]
    return answer


def decode(b, shifts, theta, trust):
    flat = np.clip(b+shifts[0],0,1)
    joint = np.clip(b+shifts[1],0,1)
    sham = np.clip(b+shifts[2],0,1)
    content = flat+theta*(joint-flat)
    return dict(FLAT=flat,JOINT=joint,SHAM=sham,HALF=(flat+joint)/2,CONTENT=content,
                SHRUNK_FLAT=b+trust*(flat-b),RECURSIVE=b+trust*(content-b))


def update(stat,old,new,y):
    diff = new-old
    stat[0] += diff@(y-old)
    stat[1] += diff@diff


def contract():
    from scripts.a800_face_cross_binding_mass import forecast
    rng = np.random.RandomState(13)
    mem = {(q,tr):(rng.uniform(-.7,.7),rng.normal(size=6)) for q in range(4) for tr in range(3) if (q+tr)%2==0}
    items = sorted(mem)
    qr,ids = np.array(items).T
    ds = np.array([mem[k][1] for k in items])
    vals = np.array([mem[k][0] for k in items])
    sim = rng.uniform(size=(4,4))
    sim[0,:] = 0
    for tr in range(4):
        x = rng.normal(size=6)
        order = np.argsort(-(ds@x),kind='stable')
        out = offsets(qr,ids,vals,order,tr,sim)
        for q in range(4):
            expected,_ = forecast(mem,q,tr,.25,x,x,sim,.5)
            np.testing.assert_allclose(np.clip(.25+out[:,q],0,1),expected[:2],rtol=1e-12,atol=1e-12)
    b = np.array([.32,.77])
    got = decode(b,np.zeros((3,2)),.4,.3)
    for v in got.values():
        np.testing.assert_array_equal(v,b)
    s = np.array([0.,1.])
    update(s,b,np.array([.4,.6]),b)
    assert s[0]==0 and s[1]>1
