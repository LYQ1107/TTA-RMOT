"""Budgeted identity profiles and leave-one-person-out confidence in their transfer."""
import numpy as np
from scipy.spatial.distance import cdist


def identity_kernel(source):
    distance = cdist(source.T, source.T, 'sqeuclidean') / len(source)
    nonzero = distance[np.triu_indices(len(distance), 1)]
    nonzero = nonzero[nonzero > 0]
    if not len(nonzero):
        return np.ones_like(distance)
    return np.exp(-distance/np.median(nonzero))


def representatives(kernel, ids, size):
    covariance = kernel.copy()
    available = np.ones(len(ids), dtype=bool)
    order = []
    for step in range(size):
        gain = kernel.sum(axis=0) if step == 0 else (covariance**2).sum(axis=0)/(1+covariance.diagonal())
        j = int(np.lexsort((ids,-gain,~available))[0])
        order.append(j)
        direction = covariance[:,j].copy()
        covariance -= np.outer(direction,direction)/(1+covariance[j,j])
        available[j] = False
    return order


def purchase_mask(policy, kernel, ids, shape, rng, w):
    q,n = shape
    budget = q*n//4
    bought = np.zeros(shape, dtype=bool)
    if policy == 'SCATTER':
        bought.flat[rng.permutation(q*n)[:budget]] = True
        return bought
    start = rng.randint(q)
    count, tail = divmod(budget,q)
    size = count+bool(tail)
    if policy == 'UNIFORM_COLUMN':
        order = rng.permutation(n)[:size]
    else:
        scale = w if policy=='FEEDBACK_COLUMN' else 1.
        order = representatives(scale*kernel+(1-scale)*np.eye(n),ids,size)
    bought[:, order[:count]] = True
    if tail:
        bought[(np.arange(tail)+start)%q, order[-1]] = True
    return bought


def reconstruct(prior, kernel, bought, answers, trust):
    """Return three pre-update forecasts and held-out evidence for the next frame."""
    local = prior.copy()
    fixed = prior.copy()
    learned = prior.copy()
    numerator = denominator = 0.
    evidence = []
    for i, selected in enumerate(bought):
        s = np.flatnonzero(selected)
        if not len(s):
            continue
        actual = answers[i,s]
        residual = actual-prior[i,s]
        gram = kernel[np.ix_(s,s)]+np.eye(len(s))
        inverse = np.linalg.solve(gram,np.eye(len(s)))
        coeff = inverse @ residual
        fixed[i] = np.clip(prior[i]+kernel[:,s]@coeff,0.,1.)
        learned[i] = (1-trust)*prior[i]+trust*fixed[i]
        if len(s)>1:
            # Ridge PRESS identity gives the forecast made without this person's soft answer.
            loo = np.clip(actual-coeff/np.diag(inverse),0.,1.)
            shift = loo-prior[i,s]
            numerator += shift @ residual
            denominator += shift @ shift
            evidence.extend(zip(prior[i,s].tolist(),loo.tolist(),actual.tolist()))
        local[i,s] = fixed[i,s] = learned[i,s] = actual
    return np.stack([local,fixed,learned]), float(numerator), float(denominator), evidence


def contract():
    rng=np.random.RandomState(37)
    for n in [1,3,8]:
        prior=rng.rand(5,n); ids=np.arange(n)[::-1]
        kernel=identity_kernel(prior);actual=rng.rand(5,n)
        for policy in ['SCATTER','UNIFORM_COLUMN','PIVOT_COLUMN','FEEDBACK_COLUMN']:
            paid=purchase_mask(policy,kernel,ids,prior.shape,rng,.4)
            assert paid.sum()==prior.size//4
            reads,numerator,denominator,evidence=reconstruct(prior,kernel,paid,actual,.4)
            censored=actual.copy();censored[~paid]=np.nan
            other=reconstruct(prior,kernel,paid,censored,.4)
            np.testing.assert_array_equal(reads,other[0])
            assert (numerator,denominator,evidence)==other[1:]
            checks=[]
            for i in range(len(prior)):
                selected=np.flatnonzero(paid[i])
                if len(selected)<2:continue
                for j in selected:
                    s=selected[selected!=j]
                    p=prior[i,j]+kernel[j,s]@np.linalg.solve(kernel[np.ix_(s,s)]+np.eye(len(s)),actual[i,s]-prior[i,s])
                    checks.append([prior[i,j],np.clip(p,0,1),actual[i,j]])
            np.testing.assert_allclose(evidence,checks,atol=1e-12)
            order=representatives(kernel,ids,n)
            assert len(set(order))==n
