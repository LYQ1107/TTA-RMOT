"""Surgical readouts from the exact query/ID whose paid answer changed the decision."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
import numpy as np
from scripts.a800_face_set_online import (SetGaze, MemberMemory, OUT as FULL, PAIRS, cohort, Reader, stream, FEATURES,
    subset_metadata, generation_guard, seal_mask, verify_predictions, read, file_sha, atomic_json, mask_from_seal)
from scripts.a800_face_shared_scene_report import PUBLIC,metrics,task
from scripts.a800_face_measurement_tables import table

OUT=FULL.parent/'face_set_direct_20261201'
TAGS=('DIRECT_NOW','DIRECT_HOLD','DIRECT_RECHECK')


class Direct(SetGaze):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.direct=MemberMemory();self.confirmed=MemberMemory()
        self.last_answers={};self.last_time=None;self.counts=Counter()

    def emit(self,margin,pred):
        parent=super().emit(margin,pred)
        visual=self.readouts['VISUAL']>0
        t=self.set_frame
        ids={int(tr):j for j,tr in enumerate(self.tids)}
        if self.last_time!=t-1:self.last_answers={}
        self.last_answers={k:v for k,v in self.last_answers.items() if k[1] in ids}
        self.last_time=t
        direct={};gated={}
        for q,(before,after) in self.set_edits.items():
            slot=self.set_observations[q][0]
            record=self.set_record['forecasts'][slot]
            tr=record['track'];j=ids[tr]
            assert record['q']==q
            value=after[j];y=record['answer']
            change=before.copy();change[j]=value
            direct[q]=(before,change)
            last=self.last_answers.get((q,tr))
            reliable=last is not None and ((min(last,y)>.5 and value) or (max(last,y)<.5 and not value))
            gated[q]=(before,change if reliable else before)
            effect=(before[j]!=value and visual[q,j]!=value)
            self.counts.update(verified_queries=1,repeated=int(last is not None),direct_edits=int(effect),confirmed_edits=int(effect and reliable))
        if self.set_edits:
            for r in self.set_record['forecasts']:
                self.last_answers[r['q'],r['track']]=r['answer']
        immediate,hold=self.direct.apply(t,self.tids,visual,direct)
        _,verified=self.confirmed.apply(t,self.tids,visual,gated)
        verified=np.where(immediate!=visual,immediate,verified)
        for name,mask in zip(TAGS,(immediate,hold,verified)):
            self.readouts[name]=np.where(mask,1.,-1.)
        return parent


def one(c):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video']
    d=OUT/p/v
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():return read(d/'sealed.json')
    ref=FULL/'RECURSIVE'/p/v
    source=read(ref/'sealed.json');journal=read(ref/'actions.json')
    assert file_sha(ref/'actions.json')==source['files']['actions.json']
    live=[]
    def build(*args):
        g=Direct(*args,reader=Reader(c),arm='RECURSIVE');live.append(g);return g
    extra={}
    original,_,stats=stream(c,None,d,journal=journal,ranker_class=build,extra_readouts=extra,feature_root=FEATURES,external_budget=False)
    md=subset_metadata(c['target'],v)
    assert live[0].set_history==read(ref/'forecasts.json') and len(journal)==stats['actual_calls']
    np.testing.assert_array_equal(original>0,mask_from_seal(ref/'MEMORY',md))
    tasks=[]
    for tag in TAGS:
        dest=d/tag;dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(extra[tag]>0).ravel(),target=c['target'],model=PAIRS[p][0],method=tag,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=p,video=v,method=tag,folder=str(dest)))
    assert not guard
    seal=dict(tasks=tasks,events=dict(live[0].counts),source=file_sha(ref/'sealed.json'),calls=len(journal),GT_open_attempts=0)
    atomic_json(d/'sealed.json',seal)
    return seal


def run():
    units=[c for p in PAIRS for c in cohort(p,False)]
    with ProcessPoolExecutor(6) as workers:seals=list(workers.map(one,units))
    tasks=[t for s in seals for t in s['tasks']]
    assert len(seals)==12 and len(tasks)==36
    atomic_json(OUT/'before_GT.json',dict(seals=seals,GT_open_attempts=0))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(tasks,max_workers=4))


def report():
    e=read(OUT/'official_eval.json');summaries={};rows=[]
    for p in PAIRS:
        cs=cohort(p,False)
        methods={}
        for name in ('VISUAL','MEMORY',*TAGS):
            parent=FULL/'RECURSIVE' if name in ('VISUAL','MEMORY') else OUT
            tasks=[task(parent/p/c['evaluated_video'],name) for c in cs]
            methods[name]=metrics(tasks)
        counts=Counter()
        for c in cs:counts.update(read(OUT/p/c['evaluated_video']/'sealed.json')['events'])
        rows.append([p,*[methods[name]['HOTA'] for name in methods],counts['direct_edits'],counts['confirmed_edits']])
        summaries[p]=dict(metrics=methods,counts=dict(counts))
    atomic_json(PUBLIC/'face_set_direct_20261201.json',dict(results=summaries,root=str(OUT),seal=file_sha(OUT/'before_GT.json'),evaluation=e))
    (PUBLIC/'face_set_direct_20261201.md').write_text('# 只修正实际付费核查的身份\n\n'+table(
        ['方向','原视觉','全名单记忆','本帧亲证','亲证记忆','二次确认后记忆','当前纠错次数','有二次确认的纠错'],rows)+
        '\n\n12 个预先指定方向–视频。每个数按该方向的两个视频精确合并。本轮 36 份诊断读出都重放相同的真实回答，全动作及全名单记忆逐项核对，新增教师调用为零。完整 148 单元结果另见主表。[口径](face_set_direct_protocol_20261201.md)\n')
    print(rows,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['run','report']);a=ap.parse_args()
    if a.mode=='run':run()
    else:report()
