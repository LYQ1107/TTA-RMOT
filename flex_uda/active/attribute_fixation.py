"""Ask once about a visible attribute, then use it for all applicable referring expressions."""
import numpy as np
from scipy.special import softmax
from flex_uda.active.chromatic_evidence import MeasuredQueries

COLORS=('white','black','gray or silver','red, maroon or pink','blue, navy or cyan','green','yellow, gold or orange','brown or tan','purple or violet')
BRIGHT=('light','dark')
SUBJECT={'upper':'upper garment of the tracked person','lower':'lower garment of the tracked person','body':'painted body of the tracked vehicle',
         'upper_light':'upper garment of the tracked person','body_light':'painted body of the tracked vehicle','swatch':'central color swatch'}


def query_rules(texts):
    result=[]
    for ds in MeasuredQueries(texts).dims:
        rules=[]
        for zone,colors,brightness in ds:
            name=('upper','lower','body')[zone]
            if brightness:
                rules.append((name+'_light',(0 if brightness>0 else 1,)))
            else:
                rules.append((name,colors))
        result.append(rules)
    return result


def vocabulary(field):
    return (*(BRIGHT if field.endswith('_light') else COLORS),'other, unclear, or not applicable')


def prompt(field,reverse=False):
    words=vocabulary(field)
    order=np.arange(len(words))
    if reverse:order=order[::-1]
    options='\n'.join(f'{chr(65+j)}. {words[k]}' for j,k in enumerate(order))
    question='How light or dark is' if field.endswith('_light') else 'What is the main color of'
    return f'{question} the {SUBJECT[field]} in the center of this crop?\n{options}\nAnswer with exactly one letter.',order


def canonical(logits,field,reverse):
    _,order=prompt(field,reverse)
    values=np.asarray(logits)[:len(order)]
    prob=np.empty(len(order))
    prob[order]=softmax(values)
    return prob


def evidence(rules,attributes,n):
    upper=np.ones((len(rules),n));logratio=np.zeros_like(upper)
    for i,predicates in enumerate(rules):
        for field,options in predicates:
            a=attributes[field]
            requested=a[:,list(options)].sum(1)
            upper[i]=np.minimum(upper[i],requested+a[:,-1])
            support=(requested+.5*a[:,-1]).clip(1e-10,1)
            if n>1:
                others=((support.sum()-support)/(n-1)).clip(1e-10,1)
                logratio[i]+=np.log(support/others)
    return upper,np.clip(logratio,-2,2)


def contract():
    assert query_rules(['person with white shirt and black pants','white cars'])==[[('upper',(0,)),('lower',(1,))],[('body',(0,))]]
    for field in SUBJECT:
        raw=np.arange(len(vocabulary(field)),dtype=float)
        np.testing.assert_allclose(canonical(raw,field,False),canonical(raw[::-1],field,True))
    p=np.zeros((2,10));p[0,0]=1;p[1,-1]=1
    u,r=evidence([[('upper',(1,))],[]],{'upper':p},2)
    np.testing.assert_array_equal(u,[[0,1],[1,1]])
    assert r[0,0]<0<r[0,1] and not r[1].any()

