"""Exact Bayes actions for a finite dictionary of observable semantic states."""
from itertools import combinations
import numpy as np
from flex_uda.active.query_entailment import SPORTS,TOP,BOTTOM


def family(tags):
    return next(k for k in ('person','vehicle','player') if k in tags)


def compatible(tags):
    opposites=[('male','female'),('moving','stationary'),('team:left','team:right'),
               ('team:light','team:dark'),('position:left','position:right'),('body:light','body:dark')]
    if any(a in tags and b in tags for a,b in opposites) or len(SPORTS&tags)>1:
        return False
    if 'skirt' in tags and tags & {'pants','shorts','jeans'}:
        return False
    slots={}
    for word in tags:
        prefix,sep,value=word.partition(':')
        if not sep:continue
        if prefix in TOP:key='upper'
        elif prefix in BOTTOM:key='lower'
        elif prefix=='body' and value not in ('light','dark'):key='body'
        elif prefix=='all':key='all'
        else:continue
        slots.setdefault(key,set()).add(value)
    if any(len(v)>1 for v in slots.values()):return False
    return 'all' not in slots or all(w[5:] in slots['all'] for w in tags if w.startswith('worn:'))


def dictionary(tags, use_union):
    concepts=sorted(set(tags),key=lambda s:tuple(sorted(s)))
    choices=set(concepts)
    if use_union:
        choices.update(a|b for a,b in combinations(concepts,2) if family(a)==family(b) and compatible(a|b))
    states={tuple(t<=c for t in tags) for c in choices}
    states.add((False,)*len(tags))
    return np.asarray(sorted(states,key=lambda s:(sum(s),s)),dtype=bool)


def select(states,prob):
    """Use bounded blocks to avoid allocating a states-by-video tensor."""
    result=np.empty(prob.shape,dtype=bool)
    matrix=states.astype(float)
    for start in range(0,prob.shape[1],256):
        block=slice(start,start+256)
        utility=matrix@(2*prob[:,block]-1)
        result[:,block]=states[np.argmax(utility,axis=0)].T
    return result


def contract():
    tags=[frozenset(('person','female')),frozenset(('person','position:left')),
          frozenset(('person','position:right'))]
    d=dictionary(tags,True)
    assert (d==[True,True,False]).all(axis=1).any() and not (d[:,1]&d[:,2]).any()
    assert not select(d,np.full((3,1),.5)).any()
    assert compatible(frozenset(('vehicle','body:light','body:red')))
    assert not compatible(frozenset(('person','shirt:white','tshirt:blue')))
    p=np.array([[.76,.30],[.68,.95],[.09,.92]])
    chosen=select(d,p)
    for j in range(p.shape[1]):
        risk=np.where(d,1-p[:,j],p[:,j]).sum(1)
        np.testing.assert_array_equal(chosen[:,j],d[np.argmin(risk)])
    assert len(dictionary(tags,False))<=len(d)
