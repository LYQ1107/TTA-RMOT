"""Measure colour from real camera frames then validate adaptation and gaze separately."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from flex_uda.active.chromatic_evidence import observe,MeasuredQueries,ChromaticGaze,ColorTrust
from scripts.a800_face_identity_scope import (V6,FEATURES,atomic_json,file_sha,read,cases,source,stream,
    subset_metadata,generation_guard,seal_mask,verify_predictions,mask_from_seal,EXPECTED_WEIGHT_SHA,PAIRS)
from scripts.a800_face_conditional_transfer import CurrentFrameTeacher,configure_worker,metadata
from scripts.a800_face_stay_switch_trial import sample

OUT=V6.parent/'face_chromatic_20261201'
FPS={'KITTI-V2':10,'SportsMOT':25,'Dance':20}


def extract(item):
    g=generation_guard()
    target,v=item;f=OUT/'measurements'/target/v
    f.mkdir(parents=True,exist_ok=True)
    if (f/'sealed.json').exists():
        s=read(f/'sealed.json')
        assert file_sha(f/'measurements.npz')==s['sha']
        return s['exposures']
    start=time.perf_counter()
    bank=metadata(target)['videos'][v]
    obs=np.array(bank['observations'])
    boxes=np.array([s.split(',')[2:6] for s in bank['lines']],float)
    by=defaultdict(list)
    for j,(t,_) in enumerate(obs):by[int(t)].append(j)
    last={};touch=-10**9;index=np.empty(len(obs),np.int32);tables=[];pos=0
    times=[];hashes={}
    for t,ix in sorted(by.items()):
        tracks=obs[ix,1]
        if t-touch>=FPS[target] or any(tr not in last for tr in tracks):
            img=Path(bank['image_root'])/(f'{t:06d}.jpg' if target=='SportsMOT' else f'{t:06d}.png')
            with Image.open(img) as handle:rgb=np.asarray(handle.convert('RGB'))
            hist=observe(rgb,boxes[ix]);tables.append(hist)
            last.update({tr:pos+k for k,tr in enumerate(tracks)})
            times.extend([t]*len(tracks));touch=t;pos+=len(tracks)
            hashes[str(t)]=file_sha(img)
        index[ix]=[last[tr] for tr in tracks]
    raw=np.concatenate(tables)
    ts=np.array(times)
    assert (ts[index]<=obs[:,0]).all() and not g
    np.savez_compressed(f/'measurements.npz',obs=obs,index=index,times=ts,hist=raw)
    atomic_json(f/'sealed.json',dict(sha=file_sha(f/'measurements.npz'),images=hashes,exposures=len(hashes),
        frames=len(by),observations=len(obs),track_samples=len(times),wall=time.perf_counter()-start,GT_open_attempts=0))
    return len(hashes)


class Reader:
    def __init__(self,c):
        f=OUT/'measurements'/c['target']/c['evaluated_video']
        self.sha=read(f/'sealed.json')['sha']
        assert file_sha(f/'measurements.npz')==self.sha
        with np.load(f/'measurements.npz') as d:
            self.obs=d['obs'];self.index=d['index'];self.times=d['times'];self.hist=d['hist']
        self.by=defaultdict(list)
        for j,(t,_) in enumerate(self.obs):self.by[int(t)].append(j)

    def __call__(self,frame,tracks):
        ix=self.by[frame]
        assert np.array_equal(self.obs[ix,1],tracks)
        ids=self.index[ix]
        assert np.all(self.times[ids]<=frame)
        return self.hist[ids]


def one(c,mode,teacher,guard):
    p,v=c['pair'],c['evaluated_video']
    path=OUT/mode/p/v;path.mkdir(exist_ok=True,parents=True)
    if (path/'sealed.json').exists():
        s=read(path/'sealed.json')
        for f,sha in s['files'].items():assert file_sha(path/f)==sha
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        return s['calls']
    old=source(c);receipt=read(old/'sealed.json')
    assert receipt['weight_sha']==EXPECTED_WEIGHT_SHA and not receipt['GT_open_attempts']
    assert file_sha(old/'answers.jsonl')==receipt['answers_sha'] and file_sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
    md=subset_metadata(c['target'],v);qi={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    rows=[json.loads(l) for l in (old/'answers.jsonl').read_text().splitlines()]
    schedule=defaultdict(list)
    for r in rows:
        assert max(r['causal_frames'])<=r['frame_id']
        schedule[r['frame_id']].append((qi[r['query_id']],r['track_id']))
    reader=Reader(c);held=[];extra={}
    def build(*args):
        h=ChromaticGaze(*args,reader=reader,batches=schedule if mode=='replay' else None)
        held.append(h);return h
    if teacher:teacher.batches=[]
    start=time.perf_counter()
    score,new,stats=stream(c,teacher,path,journal=rows if mode=='replay' else None,ranker_class=build,
        external_budget=False,feature_root=FEATURES,extra_readouts=extra)
    elapsed=time.perf_counter()-start
    extra.pop('diagnostic');extra['COLOR']=score
    assert not guard and stats['actual_calls']==receipt['calls']
    if mode=='replay':
        ref=next(t for t in receipt['tasks'] if t['method']=='VERIFIED')
        np.testing.assert_array_equal(extra['BASE']>0,mask_from_seal(Path(ref['folder']),md))
        assert not new
    else:
        assert len(new)==len(rows) and all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in new)
        assert [a['frame_id'] for a in new]==[a['frame_id'] for a in rows]
        assert [a['key'] for a in new]==[k for b in teacher.batches for k in b['keys']]
        (path/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in new))
        atomic_json(path/'batches.json',teacher.batches)
    tasks=[]
    for name,z in extra.items():
        assert np.isfinite(z).all()
        dest=path/name;dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(z>0).ravel(),target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
        tasks.append(dict(method=name,video=v,pair=p,folder=str(dest)))
    h,=held
    (path/'forecasts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in h.audit))
    assert len(h.audit)==len(rows)
    files=['forecasts.jsonl']+(['answers.jsonl','batches.json'] if new else [])
    atomic_json(path/'sealed.json',dict(tasks=tasks,files={f:file_sha(path/f) for f in files},calls=len(rows),fresh=len(new),
        wall=elapsed,stats=stats,weight=EXPECTED_WEIGHT_SHA,GT_open_attempts=len(guard),cache_hits=0,
        switched=h.switched,weights={k:x.w.tolist() for k,x in h.trust.items()},measurement_sha=reader.sha,
        input_answers_sha=receipt['answers_sha'],forward=sum(b['batch_forward_sec'] for b in teacher.batches) if teacher else 0))
    return len(rows)


def replay(c):
    torch.set_num_threads(1)
    return one(c,'replay',None,generation_guard())


def live(shard,workers):
    configure_worker();g=generation_guard()
    teacher=CurrentFrameTeacher(OUT/f'worker_{shard}.sqlite')
    bins=[[] for _ in range(workers)];load=np.zeros(workers)
    for c in sorted(sample(),key=lambda c:-c['logical_budget']):
        j=load.argmin();bins[j].append(c);load[j]+=c['logical_budget']+100
    for c in bins[shard]:
        n=one(c,'live',teacher,g)
        print(c['pair'],c['evaluated_video'],n,flush=True)
    if teacher.client:teacher.client.close()


def seal(mode):
    items=cases() if mode=='replay' else sample()
    paths=[OUT/mode/c['pair']/c['evaluated_video'] for c in items]
    tasks=[]
    for f in paths:
        s=read(f/'sealed.json')
        for n,sha in s['files'].items():assert file_sha(f/n)==sha
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        assert not s['GT_open_attempts'];tasks+=s['tasks']
    assert len(tasks)==len(items)*6
    atomic_json(OUT/(mode+'_before_GT.json'),dict(tasks=tasks,files={str(d):file_sha(d/'sealed.json') for d in paths}))


def contract():
    raw=np.full((100,100,3),110,np.uint8)
    raw[20:53,25:76]=[0,0,255];raw[55:86,25:76]=[255,0,0]
    h=observe(raw,[(0,0,100,100),(-120,0,20,30)])
    rules=MeasuredQueries(['blue shirt and red pants','red shirt and blue pants','players'])
    f,ok=rules.values(h)
    assert f[0,0]>.9 and f[1,0]<.2 and ok[:,0].tolist()==[True,True,False] and not ok[:,1].any()
    trust=ColorTrust();old=np.array([.2,.7]);cue=np.array([.7,.4]);y=np.array([.9,.3])
    trust.update(np.array([0,0]),old,cue,y)
    assert np.isclose(trust.w[0],np.clip((.5+(cue-old)@(y-old))/(1+(cue-old)@(cue-old)),0.,1.))
    def run(n):
        rng=np.random.RandomState(3)
        r=ChromaticGaze(['blue shirt','red shirt','car'],rng.rand(3,4,6),None,reader=lambda f,tr:np.repeat(h[:1],len(tr),0),batches=None)
        results=[]
        for t in range(1,n+1):
            tr=np.arange(8)+t//2
            z=r.step(t,tr,rng.rand(8,4),rng.rand(8,9),np.ones(8,bool),rng.randn(3,8),lambda q,k:((q+k)%4)/3.)
            np.testing.assert_array_equal(r.readouts['BASE'][2],z[2])
            results.append(z)
        return results,r.audit
    z,a=run(24);t,b=run(12)
    assert b==[r for r in a if r['frame']<=12] and all(np.array_equal(l,k) for l,k in zip(z,t))
    print('PASS absolute colours, garment order, missing pixels, closed-form update, unchanged unmeasured queries, causal prefix')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('phase',choices=['contract','extract','replay','live','seal','evaluate'])
    args.add_argument('--mode',choices=['replay','live'],default='replay')
    args.add_argument('--workers',type=int,default=8);args.add_argument('--shard',type=int,default=0)
    a=args.parse_args()
    if a.phase=='contract':contract()
    elif a.phase=='extract':
        unique=sorted({(c['target'],c['evaluated_video']) for c in cases()})
        assert len(unique)==74
        with ProcessPoolExecutor(a.workers) as ex:print('physical frames',sum(ex.map(extract,unique)),flush=True)
    elif a.phase=='replay':
        with ProcessPoolExecutor(a.workers) as ex:assert sum(ex.map(replay,cases()))==14038
    elif a.phase=='live':live(a.shard,a.workers)
    elif a.phase=='seal':seal(a.mode)
    else:
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        m=read(OUT/(a.mode+'_before_GT.json'))
        assert all(file_sha(Path(d)/'sealed.json')==s for d,s in m['files'].items())
        evaluate_many(m['tasks'],max_workers=12)

