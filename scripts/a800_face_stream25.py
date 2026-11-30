"""148 independent causal streams at nominal quarter budget, with sealed official evaluation."""
import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,generation_guard,metadata,margin_bank
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.active.schur_fixation import SchurFixation
from flex_uda.presence.predictions import seal_mask,verify_predictions
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_kitti_prefix_confirmation import PUBLIC,V6,read
from scripts.a800_face_prefix_pilot import OnlineTeacher,stream
from scripts.a800_face_trail_control import original

OUT=V6.parent/'face_stream25_20261130'


class DirectSchur(SchurFixation):
    emit=PrefixRanker.emit


class ArchiveCache:
    """Look up only the exact already-built request; publish new answers locally."""
    def __init__(self,active,archives):
        self.active=active
        self.readers=[sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) for p in archives]
    def get_or_claim(self,key,wait=True):
        for db in self.readers:
            row=db.execute('select payload from outputs where key=? and payload is not null',(key,)).fetchone()
            if row:
                value=json.loads(row[0])
                assert value['request_id']==key and value['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
                return value
        return self.active.get_or_claim(key,wait)
    def put(self,key,value):
        self.active.put(key,value)
    def stats(self):
        return self.active.stats()


class SharedTeacher(OnlineTeacher):
    def __init__(self,path):
        super().__init__(path)
        self.archives=sorted((V6/'worker_caches').glob('teacher_phaseB_*.sqlite'))
        self.archives += [original(v)[0]/'teacher.sqlite' for v in ('0011','0013','0019')]
        self.archives.append(original('0005')[0].parent.parent/'teacher.sqlite')
    def ask(self,spec,requests):
        if self.client is None:
            from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealTeacher
            from scripts.a800_face_prefix_pilot import ROOT
            self.client=PeripheralFovealTeacher(ROOT,[spec],self.cache_path,pf_mode='FACE_V6')
            self.client.cache=ArchiveCache(self.client.cache,self.archives)
        return super().ask(spec,requests)


class CurrentFrameTeacher(OnlineTeacher):
    """Every response is computed in its actual causal batch; never consult cached outputs."""
    def __init__(self,path):
        super().__init__(path)
        self.batches=[]
    def ask(self,spec,requests):
        from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealTeacher
        from scripts.a800_face_prefix_pilot import ROOT
        if self.client is None:
            self.client=PeripheralFovealTeacher(ROOT,[spec],self.cache_path,pf_mode='FACE_V6')
        else:
            self.client.set_videos([spec])
        assert 1<=len(requests)<=4 and len({(r['target'],r['video_id'],r['frame_id']) for r in requests})==1
        keys,images,prompts,info=zip(*(self.client.prepare(r) for r in requests))
        raw=self.client.backend.forward(list(images),list(prompts))
        assert len(raw)==len(keys)
        result=[]
        for i,item in enumerate(raw):
            assert item['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA and item['batch_size']==len(requests)
            assert max(info[i]['clip']['causal_frames'])<=requests[i]['frame_id']
            result.append(dict(item,request_id=keys[i],cache_hit=False,clip=info[i]['clip']))
        self.batches.append(dict(frame=requests[0]['frame_id'],keys=keys,
            logits=[[r['yes_logit'],r['no_logit']] for r in raw],batch_forward_sec=raw[0]['batch_forward_seconds']))
        stats=self.client.stats
        stats['new_calls']+=len(raw)
        stats['logical_calls']+=len(raw)
        stats['batches']+=1
        stats['forward_seconds']+=raw[0]['batch_forward_seconds']
        stats['equivalent_forward_seconds']+=raw[0]['batch_forward_seconds']
        return result


def cases():
    items=read(V6/'registration.json')['cases']
    assert len({(c['pair'],c['evaluated_video']) for c in items})==len(items)==148
    return items


def generate(shard,workers,fresh):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    guard=generation_guard()
    OUT.mkdir(exist_ok=True,parents=True)
    teacher=(CurrentFrameTeacher if fresh else SharedTeacher)(OUT/f'worker_{shard}.sqlite')
    groups=[[] for _ in range(workers)]
    costs=np.zeros(workers)
    for c in sorted(cases(),key=lambda x:-x['logical_budget']):
        i=int(np.argmin(costs))
        groups[i].append(c)
        costs[i]+=100+c['logical_budget']
    for c in groups[shard]:
        pair,v=c['pair'],c['evaluated_video']
        root=OUT/pair/v
        root.mkdir(parents=True,exist_ok=True)
        if (root/'sealed.json').is_file():
            receipt=read(root/'sealed.json')
            assert receipt['answers_sha']==file_sha(root/'answers.jsonl')
            for t in receipt['tasks']:
                verify_predictions(Path(t['folder']))
            continue
        assert file_sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
        if fresh:
            teacher.batches=[]
        old=dict(teacher.client.stats) if teacher.client else {}
        model,target=PAIRS[pair]
        start=time.perf_counter()
        # Duration, terminal candidate count and budget are not exposed to the ranker.
        scores,answers,stats=stream(c,teacher,root,ranker_class=DirectSchur,external_budget=False)
        wall=time.perf_counter()-start
        cost={k:value-old.get(k,0) for k,value in teacher.client.stats.items()}
        assert cost['cache_hits']+cost['new_calls']==cost['logical_calls']==len(answers)==stats['actual_calls']
        assert stats['calls_cap'] is None
        md=subset_metadata(target,v)
        obs=np.asarray(md['videos'][v]['observations'])
        avg=np.empty_like(scores)
        for tr in np.unique(obs[:,1]):
            idx=np.flatnonzero(obs[:,1]==tr)
            assert np.all(np.diff(obs[idx,0])>0)
            avg[:,idx]=np.cumsum(expit(scores[:,idx].astype(float)),axis=1)/np.arange(1,len(idx)+1)-.5
        bank=margin_bank(target,model)
        native=np.stack([bank[e['start']:e['stop']] for e in metadata(target)['episodes'] if e['video_id']==v])
        tasks=[]
        (root/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
        if fresh:
            assert cost['cache_hits']==0 and [k for b in teacher.batches for k in b['keys']]==[a['key'] for a in answers]
            atomic_json(root/'batches.json',teacher.batches)
        np.save(root/'scores.npy',scores)
        for name,values in [('DIRECT',scores),('PREFIX_MEAN',avg),('NATIVE',native)]:
            p=root/name
            p.mkdir(exist_ok=True)
            seal_mask(p,md,values.ravel()>0,target=target,model=model,method=name,GT_open_attempts=len(guard))
            tasks.append(dict(pair=pair,video=v,method=name,folder=str(p)))
        assert not guard
        atomic_json(root/'sealed.json',dict(tasks=tasks,stats=stats,cost=cost,GT_open_attempts=0,
            fresh_same_frame=fresh,batches_sha=file_sha(root/'batches.json') if fresh else None,
            weight_sha=EXPECTED_WEIGHT_SHA,answers_sha=file_sha(root/'answers.jsonl'),scores_sha=file_sha(root/'scores.npy'),
            stream_wall_seconds=wall,episodes=len(md['episodes'])))
        print(pair,v,len(answers),cost['new_calls'],round(wall,1),flush=True)
    if teacher.client is not None:
        cost=teacher.client.close()
        atomic_json(OUT/f'worker_{shard}_done.json',cost)


def seal_all():
    tasks=[]
    counts={}
    for c in cases():
        pair,v=c['pair'],c['evaluated_video']
        p=OUT/pair/v
        r=read(p/'sealed.json')
        assert r['answers_sha']==file_sha(p/'answers.jsonl') and r['scores_sha']==file_sha(p/'scores.npy')
        assert not r['GT_open_attempts'] and r['weight_sha']==EXPECTED_WEIGHT_SHA
        if r.get('fresh_same_frame'):
            assert r['batches_sha']==file_sha(p/'batches.json') and r['cost']['cache_hits']==0
        counts[pair,v]=r['episodes']
        for t in r['tasks']:
            verify_predictions(Path(t['folder']))
        tasks.extend(r['tasks'])
    assert sum(counts.values())==3506 and len(tasks)==444
    atomic_json(OUT/'all_sealed_before_GT.json',dict(tasks=tasks,units=len(counts),episodes=sum(counts.values())))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    tasks=read(OUT/'all_sealed_before_GT.json')['tasks']
    evaluate_many(tasks,max_workers=10)
    result=pool(tasks)
    totals={}
    for pair in PAIRS:
        receipts=[read(OUT/pair/c['evaluated_video']/'sealed.json') for c in cases() if c['pair']==pair]
        totals[pair]=dict(videos=len(receipts),episodes=sum(r['episodes'] for r in receipts),
            calls=sum(r['stats']['actual_calls'] for r in receipts),new_calls=sum(r['cost']['new_calls'] for r in receipts),
            cached=sum(r['cost']['cache_hits'] for r in receipts),stream_wall_sum=sum(r['stream_wall_seconds'] for r in receipts),
            adapt_and_emit_sec=sum(r['stats']['adapt_and_emit_sec'] for r in receipts))
    atomic_json(PUBLIC/(OUT.name+'.json'),dict(results=result,cost=totals,GT_open_attempts=0,
        seal=str(OUT/'all_sealed_before_GT.json'),seal_sha=file_sha(OUT/'all_sealed_before_GT.json')))
    print({k:r['HOTA'] for k,r in result.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','seal','evaluate'])
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--fresh',action='store_true')
    args=p.parse_args()
    if args.fresh:
        OUT=V6.parent/'face_stream25_fresh_20261130'
    if args.phase=='generate':generate(args.shard,args.workers,args.fresh)
    elif args.phase=='seal':seal_all()
    else:evaluate()
