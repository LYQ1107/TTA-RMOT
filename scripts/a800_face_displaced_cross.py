"""Separate the contribution of the initial fixation from altered subsequent observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from scripts.a800_face_displaced_gaze import (Intervention, Reader, INPUT, OUT as PAIRED, PAIRS, READS,
    sample, stream, read, generation_guard, subset_metadata, atomic_json, file_sha,
    seal_mask, mask_from_seal, verify_unit, verify_predictions, contract)
from scripts.a800_face_shared_scene_report import metrics, task, PUBLIC
from scripts.a800_face_measurement_tables import table

OUT=PAIRED.parent/'face_displaced_cross_20261201'
ARMS=('PP','RP','PR','RR')


def merge_journals(parent, forked, t, arm):
    assert len(parent)==len(forked)
    merged={}
    for left,right in zip(parent,forked,strict=True):
        f=left['frame']
        assert f==right['frame'] and len(left['p'])==len(right['p'])
        if t is None or f<t:
            assert left==right
            src=left
        else:
            src=right if arm[int(f>t)]=='R' else left
        assert f not in merged and all(r['frame_id']==f for r in src['requests'])
        merged[f]=src
    return merged


class FixedSuffix(Intervention):
    def __init__(self,*args,reader,initial,schedule,qids,f):
        super().__init__(*args,reader=reader,mode='FORK' if initial=='R' else 'AUDIT')
        self.schedule=schedule
        self.qids=qids
        self.initial_frame=f
        self.forced_batches=0

    def choose(self,*args):
        frame,tracks,margin=args[:3]
        q,k=super().choose(*args)
        original=list(zip(q,k))
        reqs=self.schedule[int(frame)]['requests']
        paid=[(self.qids[r['query_id']],self.review.col[r['track_id']]) for r in reqs]
        assert len(set(paid))==len(original)==len(paid)
        if original==paid:
            return q,k
        assert self.initial_frame is not None and frame>self.initial_frame
        self.forced_batches+=1
        slots={cell:j for j,cell in enumerate(paid)}
        self.selected_pairs=[(i,j,h) for i,j,h in self.selected_pairs if (i,j) in slots and (i,h) in slots]
        retained=[]
        for key,a,b,u,v,w in self.tested:
            if original[a] in slots and original[b] in slots:
                retained.append((key,slots[original[a]],slots[original[b]],u,v,w))
        self.tested=retained
        self.pending=[]
        for i,j in paid:
            tr=int(tracks[j])
            prior=self.parents.prev.get(tr)
            self.pending.append(dict(frame=int(frame),q=i,track=tr,proposed=bool(prior[i]) if prior is not None else False,
                fresh=(i,tr) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i])))
        q,k=np.asarray(paid,dtype=int).T
        return q,k


def one(case):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=case['pair'],case['evaluated_video']
    paths=[PAIRED/m/p/v for m in ('AUDIT','FORK')]
    refs=[verify_unit(d) for d in paths]
    fork=refs[1]['prefix_fork']
    logs=[read(d/'measurements.json') for d in paths]
    md=subset_metadata(case['target'],v)
    qids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    for arm in ARMS:
        d=OUT/arm/p/v
        if (d/'sealed.json').exists():continue
        d.mkdir(parents=True,exist_ok=True)
        schedule=merge_journals(*logs,fork,arm)
        journal=[dict(r,probability=y) for row in schedule.values()
                 for r,y in zip(row['requests'],row['p'],strict=True)]
        held=[]
        def build(*args):
            g=FixedSuffix(*args,reader=Reader(case),initial=arm[0],schedule=schedule,qids=qids,f=fork)
            held.append(g)
            return g
        reads={}
        _,_,s=stream(case,None,d,ranker_class=build,extra_readouts=reads,journal=journal,
            external_budget=False,feature_root=INPUT/'student'/p)
        assert s['actual_calls']==len(journal) and not guard
        diagonal=arm=='PP' or arm=='RR'
        if diagonal:assert not held[0].forced_batches
        tasks=[]
        for r in READS:
            mask=reads[r]>0
            if diagonal or fork is None:
                keep=paths[int(arm=='RR')]
                np.testing.assert_array_equal(mask,mask_from_seal(keep/r,md))
            dest=d/r
            dest.mkdir(exist_ok=True)
            seal_mask(dest,md,mask.ravel(),target=case['target'],model=PAIRS[p][0],method=r,GT_open_attempts=len(guard))
            verify_predictions(dest)
            tasks.append(dict(pair=p,video=v,method=r,folder=str(dest)))
        atomic_json(d/'sealed.json',dict(tasks=tasks,reference=[file_sha(f/'sealed.json') for f in paths],
            fork=fork,logical=len(journal),new_teacher_calls=0,cpu_seconds=s['adapt_and_emit_sec'],
            forced_batches=held[0].forced_batches,GT_open_attempts=len(guard)))


def evaluate():
    index=read(OUT/'before_eval.json')
    for d,h in index['units'].items():
        assert file_sha(Path(d)/'sealed.json')==h
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(index['tasks'],max_workers=8))
    results={};display=[]
    for p in PAIRS:
        vids=[c['evaluated_video'] for c in sample() if c['pair']==p]
        by={a:{r:metrics([task(OUT/a/p/v,r) for v in vids]) for r in READS} for a in ARMS}
        dic={}
        for r in READS:
            pp,rp,pr,rr=(by[a][r]['HOTA'] for a in ARMS)
            first=rp-pp
            suffix=pr-pp
            inter=rr-rp-pr+pp
            first_avg=.5*((rp-pp)+(rr-pr))
            suffix_avg=.5*((pr-pp)+(rr-rp))
            assert abs(first_avg+suffix_avg-(rr-pp))<1e-10
            x=[pp,rp,pr,rr,first,suffix,inter,first_avg,suffix_avg,rr-pp]
            if r=='CONFIRMED':
                display.append([p,*x])
            dic[r]=x
        results[p]=dict(raw=by,decomposition=dic)
    means=np.mean([row[1:] for row in display],axis=0).tolist()
    name='face_displaced_cross_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=results,means=means,root=str(OUT),seal=file_sha(OUT/'before_eval.json'),
        columns=['PP','RP','PR','RR','first_only','suffix_only','interaction','first_avg','suffix_avg','total']))
    (PUBLIC/(name+'.md')).write_text('# 首次回答与随后选题的交叉归因\n\n'+
        'P 表示原注视序列，R 表示首次改问后的实际在线序列。第一位是分歧点的回答，第二位是之后的实际问答。相同前缀与相同名额逐项核对，两个对角的三种读出均逐行复现。交叉序列只用于离线诊断，新增教师调用为零。\n\n'+
        table(['方向','P/P','R/P','P/R','R/R','仅改首次','仅改后续','交互','首次次序均摊','后续次序均摊','总差'],display+[['六向均值',*means]])+
        '\n\n同一套 HOTA 同时依赖名单与轨迹关联，首次和后续的单独差值可被强交互抵消。均摊贡献取交换次序的平均；这两项精确加回观测总效果。各方向两个视频，均为开发结果。后续一栏囊括该外部轨迹上的提问身份、表达和真实软回答。\n\n[干预协议](face_displaced_cross_protocol_20261201.md) · [完整读出](face_displaced_cross_20261201.json) · [付费配对实验](face_displaced_results_20261201.md)\n')
    print(means,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['run','evaluate'])
    a=parser.parse_args()
    if a.mode=='evaluate':
        evaluate()
    else:
        contract()
        with ProcessPoolExecutor(8) as workers:list(workers.map(one,sample()))
        units={};tasks=[]
        for c in sample():
            for arm in ARMS:
                d=OUT/arm/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
                assert not s['GT_open_attempts'] and not s['new_teacher_calls']
                for t in s['tasks']:verify_predictions(Path(t['folder']))
                units[str(d)]=file_sha(d/'sealed.json')
                tasks.extend(s['tasks'])
        assert (len(units),len(tasks))==(48,144)
        atomic_json(OUT/'before_eval.json',dict(units=units,tasks=tasks))
        subprocess.run([sys.executable,'-m','scripts.a800_face_displaced_cross','evaluate'],check=True)
