"""Validate source and neutral prior logits on the same independently supplied soft answers."""
import numpy as np
from scipy.special import expit,logit,softmax

from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.active.schur_fixation import SchurStream


class TwoMeans(SchurStream):
    def __init__(self,kernel,device):
        super().__init__(kernel,device)
        self.alpha=self.alpha.reshape(0,2)

    def means(self,cross,margin):
        query=self.kernel[:,self.query]
        a,b=[((query*self.alpha[:,i]) @ cross.T).cpu().numpy() for i in range(2)]
        return np.stack((margin+a,b))


class SourceTrust(PrefixRanker):
    def __init__(self,texts,first_pcd,cap,*,actions,device='cuda'):
        super().__init__(texts,first_pcd,cap)
        kernel=self.streams[0].query_kernel
        self.streams=[TwoMeans(kernel,device) for _ in range(2)]
        self.actions=actions
        self.loss=np.zeros((2,2))
        self.trace=[]
        self.next_changed=self.pair_actions=0
        self.readouts={}

    def forecasts(self,tracks,features,margin):
        z=np.stack([s.means(s.track_cross(tracks,x),margin) for s,x in zip(self.streams,features)])
        prob=expit(z)
        by_prior=np.einsum('sm,smqt->mqt',softmax(-self.loss,axis=0),prob)
        adapt=np.einsum('sm,smqt->qt',softmax(-self.loss.ravel()).reshape(2,2),prob)
        return z,dict(SOURCE=by_prior[0],NEUTRAL=by_prior[1],EQUAL=by_prior.mean(0),FEEDBACK=adapt)

    def step(self,frame,tracks,boxes,features,valid,margin,ask):
        x=self.descriptors_for_frame(frame,tracks,boxes,features,valid)
        z,p=self.forecasts(tracks,x,margin)
        cells=self.actions.get(frame,[])
        if cells:
            col={t:i for i,t in enumerate(tracks)}
            q,k=np.array([(qi,col[tid]) for qi,tid in cells]).T
            # All forecasts precede receipt of the current batch, including other cells in this batch.
            before={name:value[q,k].clip(1e-12,1-1e-12).copy() for name,value in p.items()}
            y=np.array(ask(q,k))
            preloss={name:float((-y*np.log(a)-(1-y)*np.log1p(-a)).sum()) for name,a in before.items()}
            self.trace.append(dict(frame=int(frame),n=len(y),loss=preloss,
                                   source_weight=float(softmax(-self.loss.ravel()).reshape(2,2)[:,0].sum())))
            logits=z[:,:,q,k]
            self.loss+=(np.logaddexp(0,logits)-y*logits).sum(2)
            target=logit(y.clip(expit(-6),expit(6)))
            both=np.column_stack((target-margin[q,k],target))
            for model,desc in zip(self.streams,x):
                model.append(q,tracks[k],desc[k],both)
            self.count+=len(q)
            _,p=self.forecasts(tracks,x,margin)
        self.readouts={name:logit(value.clip(1e-8,1-1e-8)).astype('float32') for name,value in p.items()}
        return self.readouts['SOURCE']
