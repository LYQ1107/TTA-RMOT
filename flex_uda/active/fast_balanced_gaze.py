"""Compute only the consumed anchor pool and share the exact rank across count readouts."""
import numpy as np
from scipy.special import softmax
from flex_uda.active.balanced_gaze import BalancedGaze,rank_bands
from flex_uda.active.prefix_rkhs import PrefixRanker


class FastBalancedGaze(BalancedGaze):
    def appearance_for_frame(self,frame,tracks,features,valid):
        history=self.appearance.history
        assert self.appearance.frame is None or self.appearance.frame<frame
        self.appearance.frame=frame
        raw=np.asarray(features,dtype=np.float32)
        keep=np.asarray(valid,dtype=bool)
        current=raw/np.sqrt(np.square(raw).mean(axis=1,keepdims=True)).clip(min=1e-8)
        current[~keep]=0
        pooled=np.empty_like(current)
        for i,tid in enumerate(tracks):
            seen=history.setdefault(int(tid),[])
            seen.append((current[i].copy(),int(keep[i])))
            n=len(seen)
            if n==1:
                pooled[i]=current[i]
                continue
            first,v0=seen[0]
            last,v2=seen[-1]
            if n==2:
                pooled[i]=(first+last)/max(1,v0+v2)
            else:
                mid,v1=seen[round((n-1)/2)]
                pooled[i]=(first+mid+last)/max(1,v0+v1+v2)
        return pooled

    def emit(self,margin,prediction):
        direct=PrefixRanker.emit(self,margin,prediction)
        bits=(direct>0).astype(float)
        expected=self.experts(bits,rank_bands(margin)).sum(-1)
        rank=np.argsort(np.argsort(-direct,axis=1,kind='stable'),axis=1)
        def readout(k):
            return (np.floor(k+.5)[:,None]-rank-.5).astype(np.float32)
        self.readouts={m:readout(k) for m,k in zip(('DIRECT','QUERY','BAND','POPULATION'),expected)}
        ix=self.queries,(margin>0).astype(int)
        self.readouts['OWN_SIGN']=readout(((bits+self.sign_yes[ix])/(1+self.sign_mass[ix])).sum(1))
        return readout(softmax(-self.forecast_loss)@expected)
