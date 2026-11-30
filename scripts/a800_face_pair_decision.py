"""Run two-person corrections on the registered 20 real direction-video units."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
from flex_uda.active.pair_decision import PairCalibration, nominate, coordinates, corrected
from scripts.a800_face_parent_gaze import (VerifyingGaze, ChromaticGaze, Reader, stream, FEATURES, EXPECTED_WEIGHT_SHA,
    read,file_sha,atomic_json,generation_guard,subset_metadata,seal_mask,mask_from_seal,verify_predictions,PAIRS,configure_worker,CurrentFrameTeacher)
from scripts.a800_face_parent_gaze_full import OUT as LIVE,PILOT,SEEN
from scripts.a800_face_chromatic import sample,cases
from scripts.a800_face_conditional_transfer import PUBLIC,KD,CONTROLS

OUT=LIVE.parent/'face_pair_decision_20261201'
ARMS=('BASE','VISUAL','HALF','COUNT','RANK','JOINT')


class PairGaze(VerifyingGaze):
    def __init__(self,*args,paired,**kwargs):
        super().__init__(*args,active=True,**kwargs)
        self.paired=paired
        self.calibration=PairCalibration()
        self.pair_trace=[]
        self.replaced_pairs=0

    def descriptors_for_frame(self,*args):
        self.proposals=None
        self.tested=[]
        return super().descriptors_for_frame(*args)

    def visual(self,margin,pred):
        old=self.old(pred,margin)
        arr,valid=self.cues['REAL']
        w=valid*self.trust['REAL'].w[self.rules.group,None]
        return self.calibration.visual(old+w*(self.expert('REAL',old)-old),self.tids)

    def initial_mask(self,margin,pred):
        color=ChromaticGaze.emit(self,margin,pred)>0
        votes=self.parents.edge@color.astype(int)
        add=(votes>0)&~color
        order=np.lexsort((np.broadcast_to(self.tids,color.shape),-margin,-np.where(add,votes,0)),axis=1)
        rank=np.argsort(order,axis=1)
        k=np.floor(add.sum(1)*self.parents.num/self.parents.den+.5).astype(int)
        return color|(add&(rank<k[:,None]))

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if len(tracks)<2:return q,k
        base=self.initial_mask(margin,prediction)
        alt=self.visual(margin,prediction)
        pairs=nominate(base,alt,tracks)
        self.proposals=pairs
        if batch<2:return q,k
        rows=np.arange(len(base))[:,None]
        u=coordinates(base[rows,pairs].astype(float));v=coordinates(alt[rows,pairs])
        keys=[(i,*sorted(map(int,tracks[pair]))) for i,pair in enumerate(pairs)]
        if self.paired:
            used=set(zip(q[:-2],k[:-2]))
            allowed=np.array([key not in self.calibration.checked and all((i,j) not in used for j in pair)
                              for i,(key,pair) in enumerate(zip(keys,pairs))])
            scores=((v-u)**2*(self.calibration.weight/self.calibration.precision)).sum(1)
            # Variance evaluation is needed only for eligible queries. No GT or future answer is visible here.
            ids=np.flatnonzero(allowed & (scores>0))
            if len(ids):
                rr=np.repeat(ids,2);cc=pairs[ids].ravel()
                var=sum(w*s.variance(x,rr,cc) for s,x,w in zip(self.streams,crosses,mix)).reshape(-1,2).mean(1)
                value=scores[ids]*var
                if value.max()>0:
                    qi=ids[value.argmax()]
                    self.replaced_pairs+=set(zip(q[-2:],k[-2:]))!={(qi,j) for j in pairs[qi]}
                    q=q.copy();k=k.copy();q[-2:]=qi;k[-2:]=pairs[qi]
                    paid=set(zip(q,k))
                    self.selected_pairs=[(a,b,c) for a,b,c in self.selected_pairs if (a,b) in paid and (a,c) in paid]
                    self.pending=[dict(frame=int(frame),q=int(a),track=int(tracks[b]),
                        proposed=bool(self.parents.prev.get(tracks[b],np.zeros(len(margin),bool))[a]),
                        fresh=(int(a),int(tracks[b])) not in self.parents.checked,
                        parent_mean=float(self.parents.num[a]/self.parents.den[a])) for a,b in zip(q,k)]
        paid={key:j for j,key in enumerate(zip(q,k))}
        for i in np.unique(q):
            ka,kb=pairs[i]
            if (i,ka) in paid and (i,kb) in paid and keys[i] not in self.calibration.checked:
                self.tested.append((keys[i],paid[i,ka],paid[i,kb],u[i].copy(),v[i].copy(),self.calibration.weight.copy()))
        return q,k

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        for key,a,b,base,alt,w in self.tested:
            response=coordinates(y[[a,b]])
            self.pair_trace.append(dict(frame=int(frame),q=key[0],tracks=[int(tracks[k[a]]),int(tracks[k[b]])],
                base=base.tolist(),visual=alt.tolist(),weight=w.tolist(),teacher=y[[a,b]].tolist()))
            self.calibration.update(base,alt,response)
            self.calibration.checked.add(key)
        self.calibration.receive(tracks,q,k,y,self.nq)
        super().check_evidence(frame,tracks,q,k,margin,prediction,y)

    def emit(self,margin,pred):
        output=super().emit(margin,pred)
        base=output>0
        self.color_score=self.readouts['COLOR']
        self.readouts={'BASE':output}
        w=self.calibration.weight
        specs={'VISUAL':(1.,1.),'HALF':(.5,.5),'COUNT':(w[0],0.),'RANK':(0.,w[1]),'JOINT':w}
        if len(self.tids)>1:
            alt=self.visual(margin,pred)
            pair=self.proposals if self.proposals is not None else nominate(base,alt,self.tids)
            self.final_pair,self.final_visual=pair,alt
        for name,weights in specs.items():
            mask=corrected(base,pair,alt,np.asarray(weights),self.tids) if len(self.tids)>1 else base
            self.readouts[name]=np.where(mask,1.,-1.)
        return self.readouts['JOINT']


def unit(case,paired,teacher,guard):
    p,v=case['pair'],case['evaluated_video']
    src=(PILOT if (p,v) in SEEN else LIVE)/'active'/p/v
    folder=OUT/('pair' if paired else 'original')/p/v
    folder.mkdir(exist_ok=True,parents=True)
    receipt=folder/'sealed.json'
    if receipt.exists():
        data=read(receipt)
        for path,h in data['files'].items():assert file_sha(folder/path)==h
        for t in data['tasks']:verify_predictions(Path(t['folder']))
        return data['calls']
    old=read(src/'sealed.json');raw=src/'answers.jsonl'
    assert file_sha(raw)==old['files']['answers.jsonl'] and not old['GT_open_attempts'] and old['weight']==EXPECTED_WEIGHT_SHA
    rows=[json.loads(line) for line in raw.read_text().splitlines()];extra={};held=[]
    def build(*args):
        h=PairGaze(*args,reader=Reader(case),batches=None,paired=paired);held.append(h);return h
    if teacher:teacher.batches=[]
    start=time.perf_counter()
    z,paid,stats=stream(case,teacher,folder,journal=None if teacher else rows,ranker_class=build,
        external_budget=False,feature_root=FEATURES,extra_readouts=extra)
    elapsed=time.perf_counter()-start
    assert not guard and len(rows)==stats['actual_calls']==old['calls']
    h,=held;md=subset_metadata(case['target'],v);files={}
    if paired:
        assert len(paid)==len(rows) and [a['frame_id'] for a in rows]==[a['frame_id'] for a in paid]
        assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in paid)
        assert [a['key'] for a in paid]==[k for b in teacher.batches for k in b['keys']]
        (folder/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in paid))
        atomic_json(folder/'batches.json',teacher.batches)
        files.update({k:file_sha(folder/k) for k in ('answers.jsonl','batches.json')})
    else:
        assert not paid
        np.testing.assert_array_equal(extra['BASE']>0,mask_from_seal(src/'LEARN',md))
    tasks=[]
    np.testing.assert_array_equal(z,extra['JOINT'])
    for name in ARMS:
        path=folder/name;path.mkdir(exist_ok=True)
        seal_mask(path,md,(extra[name]>0).ravel(),target=case['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=name,folder=str(path)))
    atomic_json(folder/'pairs.json',h.pair_trace);files['pairs.json']=file_sha(folder/'pairs.json')
    atomic_json(receipt,dict(files=files,tasks=tasks,calls=len(rows),new_calls=len(paid),source=file_sha(src/'sealed.json'),
        previous_journal=file_sha(raw),replaced_pairs=h.replaced_pairs,tested=len(h.pair_trace),seconds=elapsed,
        forward_seconds=sum(x['batch_forward_sec'] for x in teacher.batches) if teacher else old['forward'],
        weights=h.calibration.weight.tolist(),GT_open_attempts=len(guard),weight_sha=EXPECTED_WEIGHT_SHA))
    return len(rows)


def replay(case):
    torch.set_num_threads(1)
    return unit(case,False,None,generation_guard())


def work(shard,n):
    configure_worker();g=generation_guard();client=CurrentFrameTeacher(OUT/f'worker_{shard}.sqlite')
    bins=[[] for _ in range(n)];cost=np.zeros(n)
    for c in sorted(sample(),key=lambda c:-c['logical_budget']):
        i=cost.argmin();bins[i].append(c);cost[i]+=80+c['logical_budget']
    for c in bins[shard]:
        print(c['pair'],c['evaluated_video'],unit(c,True,client,g),flush=True)
    if client.client:client.client.close()


def seal():
    tasks=[];files={};tot=Counter()
    for c in sample():
        p,v=c['pair'],c['evaluated_video']
        for arm in ('pair','original'):
            d=OUT/arm/p/v;s=read(d/'sealed.json');files[str(d)]=file_sha(d/'sealed.json')
            for f,h in s['files'].items():assert file_sha(d/f)==h
            for t in s['tasks']:verify_predictions(Path(t['folder']))
            tot[arm]+=s['calls'];tasks+=s['tasks']
    assert tot['pair']==tot['original']==3204 and len(tasks)==240
    atomic_json(OUT/'before_GT.json',dict(units=files,tasks=tasks,totals=tot))


def contract():
    from flex_uda.active.chromatic_evidence import observe
    hist=observe(np.full((64,64,3),60,np.uint8),np.array([[2+i*10,4,9,19] for i in range(6)]))
    def run(n,paired):
        rng=np.random.RandomState(9);texts=['player in red','player','referee']*5
        h=PairGaze(texts,rng.rand(15,4,64),None,reader=lambda t,ids:hist,batches=None,paired=paired)
        record=[];outputs=[]
        for frame in range(1,n+1):
            def ask(q,k):
                assert len(q)==len(set(zip(q,k)))
                record.append((frame,list(zip(q.tolist(),k.tolist()))))
                return np.where(k%2,(q%3)/2,.8)
            h.step(frame,np.arange(6)+frame//2,rng.rand(6,4),rng.randn(6,768),np.ones(6,bool),rng.randn(15,6),ask)
            outputs.append({k:v.copy() for k,v in h.readouts.items()})
            assert np.all((h.readouts['RANK']>0).sum(1)==(h.readouts['BASE']>0).sum(1))
        return outputs,record,h
    full,old,h=run(18,True);small,prefix,_=run(7,True);_,ref,_=run(18,False)
    assert prefix==[x for x in old if x[0]<=7]
    for a,b in zip(small,full):
        assert all(np.array_equal(a[k],b[k]) for k in ARMS)
    assert [len(x[1]) for x in ref]==[len(x[1]) for x in old] and h.pair_trace


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['contract','original','live','seal','eval']);a.add_argument('--shard',type=int);a.add_argument('--workers',type=int,default=6);args=a.parse_args()
    if args.phase=='contract':contract()
    elif args.phase=='original':
        with ProcessPoolExecutor(6) as pool:assert sum(pool.map(replay,sample()))==3204
    elif args.phase=='live':work(args.shard,args.workers)
    elif args.phase=='seal':seal()
    else:
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        master=read(OUT/'before_GT.json')
        assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
        atomic_json(OUT/'official_eval.json',evaluate_many(master['tasks'],max_workers=10))

