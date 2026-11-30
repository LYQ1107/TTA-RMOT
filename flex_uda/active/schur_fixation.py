"""Exact FP64 dual updates for the paid-prefix kernel and cost-matched gaze."""
import numpy as np
import torch

from flex_uda.active.costed_fixation import CostedFixation


class SchurStream:
    """Maintain (K_paid + lambda I)^-1 and its product with the targets."""
    def __init__(self, kernel, device, regularization=.15):
        self.device = torch.device(device)
        self.kernel = self.tensor(kernel)
        self.regularization = regularization
        self.query = self.ids([])
        self.track = self.ids([])
        self.features = None
        self.norms = None
        self.alpha = self.tensor([])
        self.storage = self.kernel.new_empty((0, 0))

    def ids(self, value):
        return torch.as_tensor(value, device=self.device, dtype=torch.long)

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=torch.float64)

    @property
    def precision(self):
        n = self.query.numel()
        return self.storage[:n,:n]

    def reserve(self, size):
        if size > len(self.storage):
            cap = max(size, 2*len(self.storage), 32)
            new = self.kernel.new_empty((cap,cap))
            n = self.query.numel()
            new[:n,:n] = self.precision
            self.storage = new

    def track_kernel(self, tracks, x, other, y, y_norm):
        distance = (x.square().sum(1)[:,None] + y_norm - 2*(x @ y.T)).clamp_min(0)
        return .5*((tracks[:,None] == other) + torch.exp(-.5*distance))

    def track_cross(self, tracks, x):
        if not self.query.numel():
            return self.kernel.new_empty((len(tracks),0))
        return self.track_kernel(self.ids(tracks),self.tensor(x),self.track,self.features,self.norms)

    def residuals(self, cross):
        return ((self.kernel[:,self.query]*self.alpha) @ cross.T).cpu().numpy()

    def joint_cross(self, cross, q, k):
        return self.kernel[q[:,None],self.query]*cross[k]

    def variance(self,cross,q,k):
        b = self.joint_cross(cross,self.ids(q),self.ids(k))
        return (1 - ((b @ self.precision)*b).sum(1)).clamp_min(0).cpu().numpy()

    def append(self,q,tracks,x,target):
        n,m=self.query.numel(),len(q)
        self.reserve(n+m)
        old_cross=self.track_cross(tracks,x)
        q,tracks,x,target=self.ids(q),self.ids(tracks),self.tensor(x),self.tensor(target)
        norm=x.square().sum(1)
        gram=self.kernel[q[:,None],q]*self.track_kernel(tracks,x,tracks,x,norm)
        gram.diagonal().add_(self.regularization)
        b=(self.kernel[q[:,None],self.query]*old_cross).T
        w=self.precision @ b
        schur=gram - b.T @ w
        # Positive definite by the strictly positive ridge penalty.
        factor=torch.linalg.cholesky(schur)
        inv=torch.cholesky_inverse(factor)
        increment=inv @ (target-b.T @ self.alpha)
        self.alpha=torch.cat((self.alpha-w @ increment,increment))
        off=w @ inv
        self.precision.addmm_(off,w.T)
        self.storage[:n,n:n+m]=-off
        self.storage[n:n+m,:n]=-off.T
        self.storage[n:n+m,n:n+m]=inv
        self.query=torch.cat((self.query,q))
        self.track=torch.cat((self.track,tracks))
        self.features=x if self.features is None else torch.cat((self.features,x))
        self.norms=norm if self.norms is None else torch.cat((self.norms,norm))

    def contrast_variance(self,cross,q,i,j,prior):
        q,i,j=self.ids(q),self.ids(i),self.ids(j)
        b=self.kernel[q[:,None],self.query]*(cross[i]-cross[j])
        return (self.tensor(prior)-((b @ self.precision)*b).sum(1)).clamp_min(0).cpu().numpy()

    def reductions(self,tracks,x,cross,points,proposals,left,right,risk):
        x,tracks=self.tensor(x),self.ids(tracks)
        track_cov=self.track_kernel(tracks,x,tracks,x,x.square().sum(1))
        q,k=self.ids(points).T
        u,v=self.ids(np.concatenate(proposals)).T
        b=self.joint_cross(cross,u,v)
        # Only invert/project the proposed observations, at most eight columns.
        projected=self.precision @ b.T
        cov=self.kernel[q[:,None],u]*track_cov[k[:,None],v] - self.joint_cross(cross,q,k) @ projected
        gram=self.kernel[u[:,None],u]*track_cov[v[:,None],v] - b @ projected
        left=self.ids(left)
        valid=right>=0
        diff=cov[left].clone()
        diff[self.ids(np.flatnonzero(valid))]-=cov[self.ids(right[valid])]
        m=len(proposals[0])
        blocks=torch.stack((gram[:m,:m],gram[m:,m:]))
        blocks.diagonal(dim1=1,dim2=2).add_(self.regularization)
        factors=torch.linalg.cholesky(blocks)
        projected=torch.linalg.solve_triangular(factors,diff.T.reshape(2,m,-1),upper=False)
        return (projected.square().sum(1) @ self.tensor(risk)).cpu().numpy()


class SchurFixation(CostedFixation):
    def __init__(self,*args,device='cuda'):
        super().__init__(*args)
        kernel=self.streams[0].query_kernel
        self.streams=[SchurStream(kernel,device),SchurStream(kernel,device)]

    @staticmethod
    def relative_variance(stream,cross,q,i,j,prior):
        return stream.contrast_variance(cross,q,i,j,prior)

    @staticmethod
    def proposal_gains(stream,tracks,descriptors,cross,points,proposals,left,right,risk):
        return stream.reductions(tracks,descriptors,cross,points,proposals,left,right,risk)
