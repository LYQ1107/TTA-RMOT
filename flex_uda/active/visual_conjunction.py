"""Online soft supervision of visual conjunctions, sharing evidence across queries."""
import numpy as np
from scipy.special import expit, log_expit
from flex_uda.active.query_entailment import describe


def atoms(text):
    raw = describe(text)
    if not raw:
        return ['sentence/' + text]
    tags = set(raw)
    if 'car' in tags:
        tags.discard('vehicle')
    if any(t.startswith('tshirt:') for t in tags):
        tags.discard('shirt')
    for tag in raw:
        if ':' in tag:
            part, value = tag.split(':',1)
            if part not in ('worn','all','body','position','team'):
                tags.discard('worn:'+value)
                tags.discard(part)
                if part=='tshirt':
                    tags.discard('shirt:'+value)
    return sorted(tags)


def log_odds(log_probability):
    return log_probability - np.log(-np.expm1(np.minimum(log_probability,-1e-15)))


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.)


def visual_features(obs, boxes, size, hist):
    """Use the actual person, the peripheral surround and only earlier motion."""
    x,y,w,h=boxes.T
    u,v=x+.5*w,y+.5*h
    width,height=size
    geom=np.column_stack((2*u/width-1,2*v/height-1,
        np.tanh(np.log(np.maximum(w/np.maximum(h,1.),1e-6))),np.sqrt(w*h/(width*height)),
        np.zeros((len(obs),3))))
    prev={}
    for i in np.lexsort((obs[:,1],obs[:,0])):
        frame,tr=obs[i]
        if tr in prev:
            j=prev[tr];dt=float(frame-obs[j,0])
            assert dt>0
            geom[i,4:]=np.tanh([(u[i]-u[j])/(max(w[j],1.)*dt),(v[i]-v[j])/(max(h[j],1.)*dt),
                                 np.log(max(w[i]*h[i],1.)/max(w[j]*h[j],1.))/dt])
        prev[tr]=i
    freq=(hist[:,:,:9]+.5)/(hist[:,:,10:11]+4.5)
    light=(hist[:,:,9]+.5)/(hist[:,:,10]+1.)
    colour=np.concatenate(((np.sqrt(freq[:,:3])-np.sqrt(freq[:,3:4])).reshape(len(obs),-1),
                           light[:,:3]-light[:,3:4]),axis=1)
    return np.column_stack((np.ones(len(obs)),normalize(geom),normalize(colour)))


class Conjunction:
    def __init__(self,texts,dim,share=True):
        keys=[atoms(t) if share else ['independent/'+str(i)] for i,t in enumerate(texts)]
        universe=sorted({a for row in keys for a in row})
        lookup={a:i for i,a in enumerate(universe)}
        self.group=[np.array([lookup[a] for a in row],int) for row in keys]
        self.inc=np.zeros((len(texts),len(universe)))
        for q,g in enumerate(self.group):
            self.inc[q,g]=1
        self.log0=-np.log(2)*self.inc.sum(1)
        self.theta=np.zeros((len(universe),dim))
        self.cov=np.tile(np.eye(dim),(len(universe),1,1))

    def correction(self,features):
        evidence=log_expit(self.theta @ features.T)+np.log(2)
        logf=self.log0[:,None]+self.inc @ evidence
        return log_odds(logf)-log_odds(self.log0)[:,None]

    def observe(self,qs,features,logits,answer):
        """One shared innovation matrix per paid batch; preserve marginal covariance blocks."""
        batch=len(qs)
        active=sorted({int(a) for q in qs for a in self.group[q]})
        design={a:np.zeros_like(features) for a in active}
        pred=np.zeros(batch)
        for i,(q,x) in enumerate(zip(qs,features,strict=True)):
            abstract=self.group[q]
            z=self.theta[abstract] @ x
            logf=np.sum(log_expit(z))
            delta=log_odds(logf)-log_odds(self.log0[q])
            pred[i]=expit(logits[i]+delta)
            derivative=expit(-z)/max(-np.expm1(logf),1e-15)
            for a,w in zip(abstract,derivative,strict=True):
                design[a][i]=w*x
        variance=np.maximum(pred*(1-pred),1e-12)
        innovation=np.eye(batch)
        gains={}
        for a,jac in design.items():
            h=np.sqrt(variance)[:,None]*jac
            gains[a]=self.cov[a] @ h.T
            innovation+=h @ gains[a]
        residual=np.linalg.solve(innovation,(np.asarray(answer)-pred)/np.sqrt(variance))
        for a,g in gains.items():
            self.theta[a]+=g @ residual
            self.cov[a]-=g @ np.linalg.solve(innovation,g.T)
            self.cov[a]=(self.cov[a]+self.cov[a].T)*.5
        return pred


def contract():
    texts=['red cars','cars','blue cars','pedestrians next to a van']
    c=Conjunction(texts,2)
    f=np.array([[1.,.5],[1.,-.5]])
    np.testing.assert_array_equal(c.correction(f),np.zeros((4,2)))
    assert atoms('red cars')==['body:red','car']
    before=c.observe([0],f[:1],np.zeros(1),[1.])
    assert before[0]==.5
    shift=c.correction(f)
    assert shift[0,0]>shift[1,0]>0 and shift[2,0]>0 and np.all(shift[3]==0)
    assert np.linalg.eigvalsh(c.cov).min()>0
    isolated=Conjunction(texts,2,share=False)
    isolated.observe([0],f[:1],np.zeros(1),[1.])
    np.testing.assert_array_equal(isolated.correction(f)[1:],np.zeros((3,2)))
    grouped=Conjunction(texts,2);grouped.observe([0,1],f,np.array([.8,-.2]),[.1,.9])
    reverse=Conjunction(texts,2);reverse.observe([1,0],f[::-1],np.array([-.2,.8]),[.9,.1])
    np.testing.assert_allclose(grouped.theta,reverse.theta)
    np.testing.assert_allclose(grouped.cov,reverse.cov)
    # Finite-difference the derivative of the whole-conjunction odds at nonzero weights.
    q=0;a=grouped.group[q][0];x=f[0];dx=1e-5
    z=grouped.theta[grouped.group[q]] @ x
    expected=(expit(-grouped.theta[a]@x)/(-np.expm1(log_expit(z).sum())))*x
    for j,number in enumerate(expected):
        grouped.theta[a,j]+=dx;high=grouped.correction(f)[q,0]
        grouped.theta[a,j]-=2*dx;low=grouped.correction(f)[q,0]
        grouped.theta[a,j]+=dx
        np.testing.assert_allclose((high-low)/(2*dx),number,atol=1e-8)
