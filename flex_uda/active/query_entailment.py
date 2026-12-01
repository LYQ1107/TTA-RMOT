"""Conservative query implications and an exact minimax isotonic readout on a poset."""
import re
import numpy as np

COLORS=set('red blue black white green brown purple yellow grey silver pink orange'.split())
FILL=set('the a an in on at to of that who which wearing dressed clothed donning wears with are is has have located positioned situated and their color colored side'.split())
CARS=set('car cars auto autos automobile automobiles'.split())
VEHICLES={'vehicle','vehicles'}
PEOPLE=set('person persons people individual individuals pedestrian pedestrians man men male males woman women female females lady ladies'.split())
BOTTOM={'shorts','pants','jeans','skirt'}
TOP={'shirt','tshirt','jersey','coat','jacket'}
SPORTS={'basketball','football','soccer','volleyball'}


def describe(text):
    words=re.findall('[a-z]+',text.lower().replace('t-shirt','tshirt').replace('gray','grey').replace('dacning','dancing'))
    w=set(words)
    if not w:
        return None
    tags=set();allowed=set(FILL)
    if w & (CARS|VEHICLES):
        tags.add('vehicle')
        if w&CARS:tags.add('car')
        allowed|=CARS|VEHICLES|{'parked','moving','motion','stationary','transit','light','dark'}
        if w&{'parked','stationary'}:tags.add('stationary')
        if w&{'motion','moving','transit'}:tags.add('moving')
        if {'stationary','moving'}<=tags:return None
        for c in w&(COLORS|{'light','dark'}):tags.add('body:'+c)
    elif w&{'player','players','goalkeeper','goalie','libero'}:
        tags.add('player')
        allowed|=SPORTS|{'player','players','goalkeeper','goalie','libero','team','clothes','clothing'}|TOP|BOTTOM
        tags.update(w&SPORTS)
        if w&{'goalkeeper','goalie'}:tags.add('goalkeeper')
        if 'libero' in w:tags.add('libero')
        # Team color and camera side have different referents.
        if 'team' in w:
            if not re.search(r'\b(left|right|light|dark)[ -]side team\b',text.lower()):return None
            tags.add('team:'+next(a for a in words if a in {'left','right','light','dark'}))
            allowed|={'left','right','light','dark'}
    elif w&PEOPLE:
        tags.add('person');allowed|=PEOPLE|TOP|BOTTOM|{'dancing','all','clothes','clothing'}
        if w&{'male','males','man','men'}:tags.add('male')
        if w&{'female','females','woman','women','lady','ladies'}:tags.add('female')
        if 'dancing' in w:tags.add('dancing')
    else:
        return None
    allowed|=COLORS
    if 'player' not in tags:
        allowed|={'right','left'}
        for side in w&{'right','left'}:tags.add('position:'+side)
    if w-allowed:return None
    if 'vehicle' not in tags:
        for j,word in enumerate(words):
            if word in COLORS:
                tags.add('worn:'+word)
                if 'all' in w:tags.add('all:'+word)
                after=words[j+1] if j+1<len(words) else ''
                if after in TOP|BOTTOM:
                    tags.add(after+':'+word)
                    if after=='tshirt':tags.add('shirt:'+word)
            if word in TOP|BOTTOM:
                tags.add(word)
                if word=='tshirt':tags.add('shirt')
    return frozenset(tags)


def relations(texts, strict=False):
    tags=[describe(t) for t in texts]
    edges=[(i,j) for i,a in enumerate(tags) if a for j,b in enumerate(tags)
           if i!=j and b and (a>b or (a==b and not strict))]
    return tags,edges


def project(prob,edges):
    """For every x=>y require fitted[x]<=fitted[y]; edges include all transitive pairs."""
    low=prob.copy();high=prob.copy()
    for i,j in edges:
        np.maximum(low[j],prob[i],out=low[j])
        np.minimum(high[i],prob[j],out=high[i])
    return (low+high)*.5


def contract():
    texts=['basketball player in red clothes','player','basketball player','player in red','referee']
    tags,edges=relations(texts)
    assert {(0,1),(0,2),(0,3),(2,1),(3,1)}==set(edges)
    assert describe('blue cars going faster than our car') is None
    assert describe('red cars on the left')>describe('cars in red')
    assert describe('dancing person with white tshirt and blue pants')>describe('dancing person with white shirt and blue pants')
    assert not describe('player in black shorts')>=describe('player in white clothes')
    rng=np.random.RandomState(3)
    a=rng.rand(len(tags),17);p=project(a,edges)
    assert all(np.all(p[i]<=p[j]) for i,j in edges)
    violation=np.maximum(0,np.max([a[i]-a[j] for i,j in edges],axis=0))
    np.testing.assert_allclose(abs(a-p).max(axis=0),violation/2)
    np.testing.assert_allclose(project(p,edges),p)
    np.testing.assert_array_equal(project(a,[]),a)
    for first in [0.,.5,1.]:
        for last in [0.,.5,1.]:
            v=np.array([[first],[last]])
            best=min(max(abs(x-first),abs(y-last)) for x in np.linspace(0,1,5) for y in np.linspace(0,1,5) if x<=y)
            assert np.abs(v-project(v,[(0,1)])).max()==best
