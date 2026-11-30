"""Separate evidence about an observed physical identity from its population prior."""
import numpy as np
from scipy.special import logit

from flex_uda.active.conditional_query_transfer import VerifiedGaze
from flex_uda.active.contrast_fixation import score_with_count
from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from flex_uda.active.prefix_rkhs import PrefixRanker


class IdentityScope:
    def __init__(self, pool):
        self.pool=pool
        self.local={}
        self.zero=np.zeros((4,len(pool.q),2))
        self.precision=1.
        self.numerator=.5
        self.audit=[]

    @property
    def weight(self):
        return float(np.clip(self.numerator/self.precision,0.,1.))

    def update(self,track_ids,q,k,bins,y):
        state=self.pool
        for i,j,answer in zip(q,k,y):
            track=int(track_ids[j])
            if track not in self.local:self.local[track]=self.zero.copy()
            loc=self.local[track]
            loc[0,i,bins[i,j]]+=answer
            loc[1,i,bins[i,j]]+=1
            ix=state.q,bins[:,j]
            loc[2][ix]+=state.positive[:,i]*answer
            loc[3][ix]+=state.positive[:,i]+state.exclusion[:,i]*answer

    def stats(self,tracks,margin):
        bins=(margin>0).astype(int)
        q=self.pool.q
        pool=np.stack([x[q[:,None],bins] for x in
            (self.pool.self_y,self.pool.self_n,self.pool.rel_y,self.pool.rel_n)])
        local=np.stack([self.local.get(int(tr),self.zero)[:,q,bins[:,j]] for j,tr in enumerate(tracks)],axis=-1)
        return pool,local

    def forecasts(self,prior,stats):
        pool,local=stats
        rel=self.pool.weight
        def combine(Y,N,R,D):
            own=(prior+Y)/(1+N)
            both=(prior+Y+R)/(1+N+D)
            return own,both
        a,b=combine(*pool)
        other_a,other_b=combine(*(pool-local))
        ly,ln,ry,rn=local
        local_a=(other_a+ly)/(1+ln)
        local_b=(other_b+ly+ry)/(1+ln+rn)
        old=a+rel*(b-a)
        focused=local_a+rel*(local_b-local_a)
        return old,focused

    def learn(self,frame,q,tracks,old,new,support,y):
        delta=new-old
        keep=support>1e-12
        wt=self.weight
        self.audit.extend(dict(frame=int(frame),q=int(i),track=int(t),old=float(u),focus=float(v),
            support=float(n),w=wt,y=float(a)) for i,t,u,v,n,a in zip(q,tracks,old,new,support,y))
        self.numerator+=float(delta[keep]@(y-old)[keep])
        self.precision+=float(delta[keep]@delta[keep])


class ScopedGaze(VerifiedGaze):
    appearance_for_frame=FastBalancedGaze.appearance_for_frame

    def __init__(self,texts,pcd,cap,*,batches):
        super().__init__(texts,pcd,cap,device='cpu')
        self.scope=IdentityScope(self.transfer)
        self.batches=batches
        self.switched=0

    def descriptors_for_frame(self,frame,tracks,boxes,features,valid):
        self.tracks=tracks
        self.frame_stats=None
        return super().descriptors_for_frame(frame,tracks,boxes,features,valid)

    def stats(self,margin):
        if self.frame_stats is None:self.frame_stats=self.scope.stats(self.tracks,margin)
        return self.frame_stats

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        if self.batches is not None:
            choices=self.batches.get(frame,[])
            col={int(track):j for j,track in enumerate(tracks)}
            assert len(choices)<=batch
            self.selected_pairs=[]
            return np.array([q for q,_ in choices],int),np.array([col[t] for _,t in choices],int)
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        i,j=int(q[-1]),int(k[-1])
        a,b=self.scope.forecasts(prediction,self.stats(margin))
        delta2=(self.scope.weight*(b-a))**2
        delta2[q[:-1],k[:-1]]=0
        delta2[i,j]=0
        ids=np.flatnonzero(delta2>1e-15)
        if not len(ids):return q,k
        ids=ids[np.argsort(-delta2.ravel()[ids],kind='stable')[:32]]
        u,v=np.unravel_index(np.r_[i*margin.shape[1]+j,ids],margin.shape)
        variance=sum(w*s.variance(c,u,v) for s,c,w in zip(self.streams,crosses,mix))
        # Include the original slot's own scope gain in the same comparison.
        gain=(self.scope.weight*(b[u,v]-a[u,v]))**2
        t=prediction[u,v]
        pick=int(np.argmax(variance*(4*t*(1-t)+gain)))
        if pick:
            self.switched+=1
            q,k=q.copy(),k.copy()
            q[-1],k[-1]=u[pick],v[pick]
            selected=set(zip(q,k))
            self.selected_pairs=[(row,x,y) for row,x,y in self.selected_pairs if (row,x) in selected and (row,y) in selected]
        return q,k

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        stats=self.stats(margin)
        a,b=self.scope.forecasts(prediction,stats)
        local=stats[1]
        support=local[1]+self.transfer.weight*local[3]
        self.scope.learn(frame,q,tracks[k],a[q,k],b[q,k],support[q,k],y)
        if self.batches is None:
            super().check_evidence(frame,tracks,q,k,margin,prediction,y)
        else:
            self.transfer.observe(frame,tracks,margin,q,k,y)
        self.scope.update(tracks,q,k,(margin>0).astype(int),y)
        self.frame_stats=None

    def emit(self,margin,prediction):
        direct=PrefixRanker.emit(self,margin,prediction)
        stats=self.stats(margin)
        old,new=self.scope.forecasts((direct>0).astype(float),stats)
        soft0,soft1=self.scope.forecasts(prediction,stats)
        def odds(p):return logit(np.clip(p,1e-8,1-1e-8))
        w=self.scope.weight
        local_rank=direct+odds(soft1)-odds(soft0)
        learned_rank=direct+odds(soft0+w*(soft1-soft0))-odds(soft0)
        def count(p):return np.floor(p.sum(1)+.5).astype(int)
        k0,k1,kw=count(old),count(new),count(old+w*(new-old))
        self.readouts=dict(BASE=score_with_count(direct,k0),FIXED=score_with_count(local_rank,k1),
            NEW_RANK_OLD_COUNT=score_with_count(learned_rank,k0),OLD_RANK_NEW_COUNT=score_with_count(direct,kw))
        return score_with_count(learned_rank,kw)

