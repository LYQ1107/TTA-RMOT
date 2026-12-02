"""Prefix-only foreground/surround colour measurements and prequential fusion."""
import numpy as np
from PIL import ImageColor
from scipy.special import expit,logit

from flex_uda.active.foveated_closed_form_core import _V4_COLOR_MAP, parse_v4_query_semantics
from flex_uda.active.conditional_query_transfer import VerifiedGaze
from flex_uda.active.contrast_fixation import score_with_count
from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from flex_uda.active.prefix_rkhs import PrefixRanker


def lab(rgb):
    v=np.asarray(rgb,dtype=float)/255
    lin=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
    xyz=(lin@np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],
                       [.0193339,.1191920,.9503041]]).T)/[.95047,1.,1.08883]
    d=6/29
    f=np.where(xyz>d**3,np.cbrt(xyz),xyz/(3*d*d)+4/29)
    return np.stack((116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])),-1)


def palette():
    names=list(_V4_COLOR_MAP)
    codes=np.arange(32768)
    rgb=np.stack((codes//1024,(codes//32)%32,codes%32),1)*8+3.5
    table=lab(rgb);refs=lab([ImageColor.getrgb(s) for s in names])
    idx=np.argmin(((table[:,None]-refs)**2).sum(2),1)
    return np.array([_V4_COLOR_MAP[n] for n in names])[idx],table[:,0]/100


BIN,LIGHT=palette()


def grid(x0,x1,y0,y1,ring=False):
    mid=(np.arange(9)+.5)/9
    u,v=np.meshgrid(x0+(x1-x0)*mid,y0+(y1-y0)*mid)
    if ring:
        take=(u<0)|(v<0)|(u>1)|(v>1)
        return u[take],v[take]
    return u.ravel(),v.ravel()


GRIDS=[grid(.25,.75,.20,.52),grid(.25,.75,.55,.85),grid(.25,.75,.25,.75),grid(-.25,1.25,-.25,1.25,True)]


def observe(rgb,boxes):
    """Nine named-colour counts, sum of L*/100, and the number of in-image pixels."""
    boxes=np.asarray(boxes,float)
    out=np.zeros((len(boxes),4,11),dtype='float32')
    for ch,(u,v) in enumerate(GRIDS):
        x=np.floor(boxes[:,0,None]+boxes[:,2,None]*u).astype(int)
        y=np.floor(boxes[:,1,None]+boxes[:,3,None]*v).astype(int)
        rows,pix=np.nonzero((x>=0)&(x<rgb.shape[1])&(y>=0)&(y<rgb.shape[0]))
        c=rgb[y[rows,pix],x[rows,pix]].astype(int)//8
        codes=c[:,0]*1024+c[:,1]*32+c[:,2]
        out[:,ch,:9]=np.bincount(rows*9+BIN[codes],minlength=len(boxes)*9).reshape(-1,9)
        out[:,ch,9]=np.bincount(rows,weights=LIGHT[codes],minlength=len(boxes))
        out[:,ch,10]=np.bincount(rows,minlength=len(boxes))
    return out


class MeasuredQueries:
    def __init__(self,texts):
        at=parse_v4_query_semantics(texts)
        self.dims=[]
        self.group=np.full(len(at),-1,int)
        self.veto=np.array([bool(a['side'] or a['mot'] or a['hdir']) for a in at])
        for q,a in enumerate(at):
            rules=[]
            if a['ent']>0:
                if a['all_cols']:rules=[(2,tuple(sorted(a['all_cols'])),0)]
            else:
                for j,zone in enumerate(('top_cols','bot_cols')):
                    if a[zone]:rules.append((j,tuple(sorted(a[zone])),0))
            if rules:self.group[q]=int(len(rules)>1)
            elif a['bri']:
                rules=[(2 if a['ent']>0 else 0,(),a['bri'])]
                self.group[q]=2
            self.dims.append(rules)
        self.unique=set(r for rs in self.dims for r in rs)

    def values(self,h):
        n=len(h)
        cache={}
        for channel,colors,bri in self.unique:
            obs,bg=h[:,channel],h[:,3]
            neutral=.5 if bri else len(colors)/9
            def freq(row):
                if bri:
                    signal=row[:,9] if bri>0 else row[:,10]-row[:,9]
                    return (signal+.5)/(row[:,10]+1)
                return (row[:,list(colors)].sum(1)+.5*len(colors))/(row[:,10]+4.5)
            surround=np.where(bg[:,10]>0,.5*(freq(bg)+neutral),neutral)
            cache[channel,colors,bri]=expit(logit(np.clip(freq(obs),1e-7,1-1e-7))-logit(surround)),obs[:,10]>0
        score=np.full((len(self.dims),n),.5)
        valid=np.zeros(score.shape,bool)
        for q,rs in enumerate(self.dims):
            if rs:
                score[q]=np.minimum.reduce([cache[r][0] for r in rs])
                valid[q]=np.logical_and.reduce([cache[r][1] for r in rs])
        return score,valid


class ColorTrust:
    def __init__(self):
        self.num=np.full(3,.5);self.den=np.ones(3)

    @property
    def w(self):
        return np.clip(self.num/self.den,0.,1.)

    def update(self,groups,old,cue,y):
        d=cue-old
        np.add.at(self.num,groups,d*(y-old))
        np.add.at(self.den,groups,d*d)


class ChromaticGaze(VerifiedGaze):
    appearance_for_frame=FastBalancedGaze.appearance_for_frame
    schur_device = 'cpu'

    def __init__(self,texts,pcd,cap,*,reader,batches):
        super().__init__(texts,pcd,cap,device=self.schur_device)
        self.reader=reader;self.batches=batches
        self.rules=MeasuredQueries(texts)
        self.trust={k:ColorTrust() for k in ('REAL','SHAM')}
        self.audit=[]
        self.switched=0

    def descriptors_for_frame(self,frame,tracks,boxes,features,valid):
        hist=self.reader(frame,tracks)
        score,available=self.rules.values(hist)
        order=np.argsort(tracks,kind='stable')
        perm=np.empty(len(order),int);perm[order]=np.roll(order,1)
        self.cues={'REAL':(score,available),'SHAM':(score[:,perm],available[:,perm])}
        return super().descriptors_for_frame(frame,tracks,boxes,features,valid)

    def old(self,prior,margin):
        a,b=self.transfer.estimates(prior,(margin>0).astype(int))
        return a+self.transfer.weight*(b-a)

    def expert(self,mode,base):
        raw,valid=self.cues[mode]
        return np.where(valid,np.where(self.rules.veto[:,None],np.minimum(base,raw),raw),base)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        if self.batches is not None:
            choices=self.batches.get(frame,[])
            ix={int(t):j for j,t in enumerate(tracks)}
            self.selected_pairs=[]
            return np.array([q for q,_ in choices],int),np.array([ix[t] for _,t in choices],int)
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        old=self.old(prediction,margin)
        gain=(self.trust['REAL'].w[self.rules.group,None]*(self.expert('REAL',old)-old))**2
        i,j=q[-1],k[-1]
        allowed=gain>0
        allowed[q,k]=False
        for col,tr in enumerate(tracks):
            allowed[:,col]&=np.array([(r,int(tr)) not in self.transfer.checked for r in range(len(margin))])
        ids=np.flatnonzero(allowed)
        if not len(ids):return q,k
        ids=ids[np.argsort(-gain.ravel()[ids],kind='stable')[:32]]
        u,v=np.unravel_index(np.r_[i*len(tracks)+j,ids],margin.shape)
        var=sum(w*s.variance(c,u,v) for s,c,w in zip(self.streams,crosses,mix))
        t=prediction[u,v]
        win=int(np.argmax(var*(4*t*(1-t)+gain[u,v])))
        if win:
            self.switched+=1;q,k=q.copy(),k.copy()
            q[-1],k[-1]=u[win],v[win]
            selected=set(zip(q,k))
            self.selected_pairs=[(r,x,y) for r,x,y in self.selected_pairs if (r,x) in selected and (r,y) in selected]
        return q,k

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        base=self.old(prediction,margin)
        old=base[q,k]
        fresh=np.array([(int(i),int(tracks[j])) not in self.transfer.checked for i,j in zip(q,k)])
        records=[dict(frame=int(frame),q=int(i),track=int(tracks[j]),group=int(self.rules.group[i]),fresh=bool(z),
            old=float(o),y=float(t)) for i,j,z,o,t in zip(q,k,fresh,old,y)]
        for mode,trust in self.trust.items():
            expert=self.expert(mode,base)[q,k]
            valid=self.cues[mode][1][q,k]
            w=trust.w[self.rules.group[q]]
            for r,s,t,b in zip(records,expert,w,valid):
                r[mode]=[float(s),float(t),bool(b)]
            ok=valid&fresh
            trust.update(self.rules.group[q[ok]],old[ok],expert[ok],y[ok])
        self.audit+=records
        if self.batches is None:super().check_evidence(frame,tracks,q,k,margin,prediction,y)
        else:self.transfer.observe(frame,tracks,margin,q,k,y)

    def emit(self,margin,pred):
        direct=PrefixRanker.emit(self,margin,pred)
        p0=self.old(pred,margin);mass=self.old((direct>0).astype(float),margin)
        def count(x):return np.floor(x.sum(1)+.5).astype(int)
        k0=count(mass)
        self.readouts={'BASE':score_with_count(direct,k0)}
        def odds(x):return logit(np.clip(x,1e-8,1-1e-8))
        for key,mode in [('FIXED','REAL'),('SHAM','SHAM'),('COLOR','REAL')]:
            available=self.cues[mode][1]
            w=available*(.5 if key=='FIXED' else self.trust[mode].w[self.rules.group,None])
            soft=self.expert(mode,p0)
            # Partial descriptions may veto a decision but cannot increase its expected count.
            hard=self.expert(mode,mass)
            k=count(mass+w*(hard-mass))
            rank=direct+odds(p0+w*(soft-p0))-odds(p0)
            bits=score_with_count(rank,k)
            if key=='COLOR':
                self.readouts['NEW_RANK_OLD_COUNT']=score_with_count(rank,k0)
                self.readouts['OLD_RANK_NEW_COUNT']=score_with_count(direct,k)
            else:self.readouts[key]=bits
        return bits

