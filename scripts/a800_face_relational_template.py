"""Apply query-response signatures to previously unexamined physical identities."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from flex_uda.a100.mechanism import PAIRS, metadata, margin_bank
from flex_uda.active.opposed_exchange import Trust
from scripts.a800_face_word_counts import top,table
from scripts.a800_face_stream_rectangle import EDGE, cohort, read, file_sha, atomic_json, generation_guard
from scripts.a800_face_word_sensor import ROOT as WORD, PUBLIC

ROOT=WORD.parent/'face_relational_template_20261201'
NAMES=('BASE','MEAN','SELF','OTHER','SHAM','HALF','ADAPT')


def features(centered,q):
    other=centered.T.copy()
    other[:,q]=0
    norm=np.linalg.norm(other,axis=1)
    return np.divide(other,norm[:,None],out=np.zeros_like(other),where=norm[:,None]>0)


def regression(x,y):
    return x.T@np.linalg.solve(x@x.T+np.eye(len(y)),y)


class Template:
    def __init__(self):
        self.seen=set()
        self.data=[]
        self.coeffs=None

    def add(self,track,x,own,y):
        if track not in self.seen:
            self.seen.add(track)
            self.data.append((x.copy(),own,y))
            self.coeffs=None

    def predict(self,base,own,x,shuffle,w):
        if not self.data:
            return np.tile(base[:,None],(1,len(NAMES)))
        if self.coeffs is None:
            xs,ss,ys=zip(*self.data)
            y=np.array(ys)
            one=np.ones(len(y))
            self.coeffs=(y.sum()/(len(y)+1),regression(np.column_stack((one,ss)),y),
                        regression(np.column_stack((one,np.stack(xs))),y))
        mean,a,b=self.coeffs
        project=x@b[1:]
        intercept=np.clip(base+mean,0,1)
        other=np.clip(base+b[0]+project,0,1)
        return np.column_stack((base,intercept,np.clip(base+a[0]+own*a[1],0,1),other,
                 np.clip(base+b[0]+project[shuffle],0,1),(intercept+other)/2,intercept+w*(other-intercept)))


def check():
    z=np.array([[.2,-.2],[.1,-.1],[.3,-.3]])
    x=features(z,0)
    assert np.all(x[:,0]==0)
    z[0]*=10
    np.testing.assert_array_equal(features(z,0),x)
    a=np.c_[np.ones(2),x]
    y=np.array([.7,-.2])
    np.testing.assert_allclose(regression(a,y),np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@y))
    mem=Template()
    mem.add(2,x[0],.2,.5)
    mem.add(2,x[1],-.2,-.5)
    assert len(mem.seen)==len(mem.data)==1


@lru_cache(None)
def probe():
    f=WORD/'forecast_input.json'
    assert file_sha(f)==read(WORD/'ledger.json')['forecast_input.json']
    return read(f)


def run(c):
    guard=generation_guard()
    direction,video=c['pair'],c['evaluated_video']
    model,t=PAIRS[direction]
    full=metadata(t)
    eps=[e for e in full['episodes'] if e['video_id']==video]
    starts=np.array([e['start'] for e in eps])
    qs={e['expression_id']:i for i,e in enumerate(eps)}
    obs=np.array(full['videos'][video]['observations'])
    bank=margin_bank(t,model)
    d=EDGE/'RSI'/direction/video
    journal=read(d/'actions.json')
    assert file_sha(d/'actions.json')==read(d/'sealed.json')['files']['actions.json']
    paid=defaultdict(list)
    for a in journal:
        assert max(a['causal_frames'])<=a['frame_id']
        paid[a['frame_id']].append(a)
    frames={f['t']:f for f in probe()['frames'] if f['target']==t and f['video']==video}
    counts={}
    if frames:
        path=WORD/'count'/direction/(video+'.json')
        assert file_sha(path)==read(WORD/'count_seal.json')['seals'][direction+'/'+video]
        counts={r['key']:len(r['indices'][0]) for r in read(path) if r['view']=='CROP'}
    memory=defaultdict(Template)
    trust=Trust()
    purchases,dense=[],[]
    for f in sorted(set(frames)|set(paid)):
        ix=np.flatnonzero(obs[:,0]==f)
        ids=obs[ix,1]
        pos={v:j for j,v in enumerate(ids)}
        native=expit(bank[starts[:,None]+ix].astype(float))
        centered=native-native.mean(1,keepdims=True)
        order=np.argsort(ids)
        shuffle=np.empty(len(ids),int)
        shuffle[order]=np.roll(order,1)
        planned={(qs[r['query_id']],r['track_id']) for r in paid[f]}
        probe_queries={qs[q['query']]:q for q in frames[f]['queries']} if f in frames else {}
        active=sorted({q for q,k in planned}|set(probe_queries))
        states={}
        for q in active:
            mem=memory[q]
            x=features(centered,q)
            s=mem.predict(native[q],centered[q],x,shuffle,trust.weight)
            supported=bool(mem.seen)
            states[q]=(x,s,supported)
            if q in probe_queries:
                group=frames[f]
                key=probe_queries[q]['id']
                ks=np.array([pos[i] for i in group['track_ids']])
                np.testing.assert_allclose(native[q,ks],expit(np.array(probe()['margins'][key][model])),atol=2e-6)
                flags=[(int(i) in mem.seen,(q,int(i)) in planned) for i in ids[ks]]
                sub=s[ks].copy()
                # Already measured identities retain their original probabilities in the full list.
                sub[[old for old,now in flags]]=native[q,ks][[old for old,now in flags],None]
                rank=[np.flatnonzero(top(col,ids[ks],counts[key])).tolist() for col in sub.T]
                dense.append(dict(key=key,flags=flags,supported=supported,score=sub.tolist(),rank=rank))
        training=[]
        feedback=[]
        for a in paid[f]:
            q,tr=qs[a['query_id']],a['track_id']
            j=pos[tr]
            x,s,h=states[q]
            fresh=tr not in memory[q].seen
            purchases.append(dict(f=f,q=q,tr=tr,seen=not fresh,supported=h,score=s[j].tolist(),answer=a['probability']))
            if fresh:
                training.append((q,tr,x[j],centered[q,j],a['probability']-native[q,j]))
                if h:
                    feedback.append((s[j,1],s[j,3],a['probability']))
        for q,tr,x,own,y in training:
            memory[q].add(tr,x,own,y)
        if feedback:
            trust.update(*np.array(feedback).T)
    assert len(purchases)==len(journal) and not guard
    dest=ROOT/direction/(video+'.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    atomic_json(dest,dict(paid=purchases,dense=dense,gt=len(guard),source=file_sha(d/'sealed.json'),weight=trust.weight))
    return direction+'/'+video,file_sha(dest)


def launch(scope):
    check()
    cases=cohort(scope)
    probe()
    with ProcessPoolExecutor(min(8,len(cases))) as pool:
        result=dict(pool.map(run,cases))
    atomic_json(ROOT/(scope+'_seal.json'),dict(units=result,probe=file_sha(WORD/'forecast_input.json'),gt=0))


if __name__=='__main__':
    launch(sys.argv[1])
