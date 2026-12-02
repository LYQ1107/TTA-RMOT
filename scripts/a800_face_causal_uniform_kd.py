"""Causal 9352-D, fixed-step ordinary KD and probability-pooled controls."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit,logit
import torch

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,generation_guard
from flex_uda.active.causal_full_features import CausalFullFeatures
from flex_uda.active.dual_transduct_coevol import RegularizedMLP
from flex_uda.presence.predictions import seal_mask
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_prefix_pilot import CASES,V6,OnlineTeacher
from scripts.a800_face_contrast_pilot import PUBLIC
from scripts.a800_face_matched_visual_control import SingleCropTeacher

OUT=V6.parent/'face_causal_uniform_kd_20261130'


def read(p):
    return json.loads(p.read_text())


class UniformSchedule:
    def __init__(self,nq,cap,full,*,release=None,frame_limit=None):
        self.rng=np.random.RandomState(0)
        self.nq,self.cap,self.full=nq,cap,full
        self.release=(.3 if full else .075) if release is None else release
        self.frame_limit=(16 if full else 4) if frame_limit is None else frame_limit
        self.seen=set()
        self.per_query=np.zeros(nq,dtype=int)
        self.per_pair=Counter()

    def step(self,tracks):
        self.seen.update(map(int,tracks))
        available=min(self.cap,max(1,round(self.release*self.nq*len(self.seen))))
        n=min(self.frame_limit,available-int(self.per_query.sum()),self.nq*len(tracks))
        chosen=[]
        for _ in range(n):
            allowed=[q for q in range(self.nq) if sum(i==q for i,_ in chosen)<len(tracks)]
            m=min(self.per_query[q] for q in allowed)
            q=int(self.rng.choice([q for q in allowed if self.per_query[q]==m]))
            kk=[i for i,t in enumerate(tracks) if (q,i) not in chosen]
            counts=[self.per_pair[q,int(tracks[i])] for i in kk]
            k=int(self.rng.choice([i for i,c in zip(kk,counts) if c==min(counts)]))
            chosen.append((q,k))
            self.per_query[q]+=1
            self.per_pair[q,int(tracks[k])]+=1
        return chosen


class OnlineKD:
    def __init__(self,f,hp,cap):
        q,k=np.indices((len(f.query_ids),len(f.current)))
        first=f.rows(q.ravel(),k.ravel())
        torch.manual_seed(0)
        self.net=RegularizedMLP(first.mean(0,dtype=np.float64).astype('float32'),
                               first.std(0,dtype=np.float64).astype('float32'),
                               width=hp['width'],dropout=hp['dropout']).cuda()
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=hp['learning_rate'],weight_decay=hp['weight_decay'])
        self.lr=torch.optim.lr_scheduler.CosineAnnealingLR(self.opt,4800,eta_min=.1*hp['learning_rate'])
        self.generator=torch.Generator(device='cpu').manual_seed(0)
        self.cap=cap
        self.x=[]
        self.y=[]
        self.q=[]
        self.steps=0

    def update(self,x,y,q):
        self.x.append(torch.as_tensor(x,device='cuda'))
        self.y.extend(y)
        self.q.extend(q)
        data=torch.cat(self.x)
        yv=torch.tensor(self.y,device='cuda',dtype=torch.float32)
        n=len(yv)
        bs=min(n,512 if n>2048 else 256)
        counts=np.bincount(self.q)
        weight=torch.tensor(1/counts[self.q],device='cuda',dtype=torch.float32)
        all_ids=torch.arange(n,device='cuda')
        self.net.train()
        for _ in range(4800*n//self.cap-self.steps):
            ids=all_ids if bs==n else torch.randint(0,n,(bs,),generator=self.generator).cuda()
            self.opt.zero_grad(set_to_none=True)
            z=self.net(data[ids])
            loss=((torch.nn.functional.softplus(z)-yv[ids]*z)*weight[ids]).sum()/weight[ids].sum()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Causal KD loss diverged')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(),5.)
            self.opt.step()
            self.lr.step()
            self.steps+=1

    @torch.no_grad()
    def emit(self,f):
        self.net.eval()
        shape=(len(f.query_ids),len(f.current))
        indices=np.arange(np.prod(shape))
        out=np.empty(len(indices),np.float32)
        for group in np.array_split(indices,max(1,(len(indices)+511)//512)):
            q,k=np.unravel_index(group,shape)
            out[group]=self.net(torch.as_tensor(f.rows(q,k),device='cuda')).cpu().numpy()
        return out.reshape(shape)


def run(case,view,budget,hp,guard):
    pair,v=case['pair'],case['evaluated_video']
    path=OUT/pair/v/budget/view
    path.mkdir(exist_ok=True,parents=True)
    if (path/'receipt.json').is_file():return
    cap=case['logical_budget'] if budget=='FULL' else max(1,round(.25*case['logical_budget']))
    if view=='CROP':
        ref=[json.loads(s) for s in (path.parent/'FACE/answers.jsonl').read_text().splitlines()]
        teacher=SingleCropTeacher(path/'teacher.sqlite',ref)
    else:
        teacher=OnlineTeacher(path/'teacher.sqlite')
    t0=time.perf_counter()
    f=CausalFullFeatures(pair,v)
    queries=read(Path(case['temporal_queries']))['queries']
    assert f.query_ids==[q['query_id'] for q in queries]
    schedule=UniformSchedule(len(queries),cap,budget=='FULL')
    by=defaultdict(list)
    for i,(t,track) in enumerate(f.obs):
        by[t].append(i)
    history=[]
    spec=dict(target=f.target,video_id=v,image_root=f.bank['image_root'],observations=history,
              image_offset=0,extension='.jpg' if f.target=='SportsMOT' else '.png',delta=f.stride)
    model=None
    answers=[]
    score=np.full((len(queries),len(f.obs)),np.nan,dtype='float32')
    pooled=np.full_like(score,np.nan)
    running={}
    count=Counter()
    teacher_s=fit_s=0.
    for t,indices in sorted(by.items()):
        ids=np.array(indices)
        f.ingest(t,ids)
        if model is None:model=OnlineKD(f,hp,cap)
        history.extend(dict(frame_id=int(t),track_id=int(track),
                            bbox_xywh=list(map(float,f.bank['lines'][i].split(',')[2:6]))) for i,track in zip(ids,f.tracks))
        cells=schedule.step(f.tracks)
        if cells:
            q,k=np.array(cells).T
            reqs=[dict(target=f.target,video_id=v,frame_id=int(t),track_id=int(f.tracks[col]),
                       query_text=queries[qi]['query_text'],query_id=queries[qi]['query_id'],view=queries[qi]['view'])
                  for qi,col in cells]
            entered=time.perf_counter()
            p=[]
            for start in range(0,len(reqs),4):
                group=reqs[start:start+4]
                result=teacher.ask(spec,group)
                for req,a in zip(group,result):
                    p.append(a['yes_probability'])
                    answers.append(dict(**req,key=a['request_id'],probability=a['yes_probability'],
                                       cache_hit=a['cache_hit'],causal_frames=a['clip']['causal_frames']))
                    assert max(a['clip']['causal_frames'])<=t
            teacher_s+=time.perf_counter()-entered
            entered=time.perf_counter()
            model.update(f.rows(q,k),p,q)
            torch.cuda.synchronize()
            fit_s+=time.perf_counter()-entered
        assert model.steps>0
        score[:,ids]=model.emit(f)
        for col,(i,track) in enumerate(zip(ids,f.tracks)):
            if track not in running:running[track]=np.zeros(len(queries))
            count[track]+=1
            running[track]+=expit(score[:,i].astype(float))
            pooled[:,i]=logit((running[track]/count[track]).clip(1e-4,1-1e-4))
    elapsed=time.perf_counter()-t0
    base=teacher.client.close()
    assert len(answers)==cap and model.steps==4800,(v,budget,len(answers),cap,model.steps)
    if view=='CROP':
        assert [(r['frame_id'],r['query_id'],r['track_id']) for r in ref]==[(r['frame_id'],r['query_id'],r['track_id']) for r in answers]
    (path/'answers.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in answers))
    tasks=[]
    for kind,arr in [('KD',score),('POOLED',pooled)]:
        label='_'.join((kind,view,budget))
        dest=path/kind
        dest.mkdir(exist_ok=True)
        assert np.isfinite(arr).all()
        np.save(dest/'scores.npy',arr)
        seal_mask(dest,subset_metadata(f.target,v),arr.ravel()>0,target=f.target,model=PAIRS[pair][0],
                  method=label,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=v,method=label,folder=str(dest)))
    assert not guard
    atomic_json(path/'receipt.json',dict(tasks=tasks,actual_calls=cap,steps=model.steps,features=9352,
        GT_open_attempts=0,wall_seconds=elapsed,fit_seconds=fit_s,teacher_seconds=teacher_s,
        sha256_answers=file_sha(path/'answers.jsonl'),teacher=base,
        same_input_reused=getattr(teacher,'same',0)))
    print(pair,v,view,budget,cap,model.steps,elapsed,flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    tasks=[]
    times={}
    for pair,v in CASES:
        for b in ('25','FULL'):
            for view in ('FACE','CROP'):
                r=read(OUT/pair/v/b/view/'receipt.json')
                tasks.extend(r['tasks'])
                times['/'.join((pair,v,b,view))]={k:r[k] for k in ('steps','features','actual_calls','wall_seconds','fit_seconds','teacher_seconds','same_input_reused')}
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks,GT_open_attempts=0))
    evaluate_many(tasks,max_workers=8)
    results={p:{t['method']:read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded'] for t in tasks if t['pair']==p} for p,_ in CASES}
    atomic_json(PUBLIC/'face_causal_uniform_kd_20261130.json',dict(videos=results,times=times))
    print(results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    p.add_argument('--pair',choices=['C1','C2','C3'])
    p.add_argument('--budget',choices=['25','FULL'])
    p.add_argument('--view',choices=['FACE','CROP'])
    arg=p.parse_args()
    if arg.phase=='evaluate':
        evaluate()
    else:
        from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
        configure_before_cuda()
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.15)
        guard=generation_guard()
        doc=read(V6/'registration.json')
        target=next(v for pair,v in CASES if pair==arg.pair)
        case=next(c for c in doc['cases'] if c['pair']==arg.pair and c['evaluated_video']==target)
        import gc
        for b in ([arg.budget] if arg.budget else ('25','FULL')):
            for view in ([arg.view] if arg.view else ('FACE','CROP')):
                gc.collect()
                torch.cuda.empty_cache()
                run(case,view,b,doc['hyperparams'],guard)
