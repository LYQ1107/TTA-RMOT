"""Real same-budget second looks with frozen FlexHook PCD and frozen Qwen."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import numpy as np
from flex_uda.active.revisit_disagreement import Revisit,contract
from scripts.a800_face_set_online import (OrderedPair,Reader,Teacher,PAIRS,cohort,read,stream,subset_metadata,
    file_sha,atomic_json,seal_mask,verify_predictions,admit,configure_worker,generation_guard,HISTORY)
from scripts.a800_face_set_checks import OUT as INPUT,student_features
from scripts.a800_face_shared_scene_report import PUBLIC,metrics,task
from scripts.a800_face_measurement_tables import table

OUT=INPUT.parent/'face_directed_revisit_20261201'
ARMS=('PARENT','FIXED','RSI')
READS=('VISUAL','CARRY','CONFIRMED')


class Gaze(OrderedPair):
    def __init__(self,*args,reader,arm):
        super().__init__(*args,reader=reader,batches=None,paired=False)
        self.review=Revisit();self.arm=arm;self.batch_no=0
        self.records=[];self.stats=Counter()

    def descriptors_for_frame(self,frame,tracks,boxes,*args):
        self.now=frame;self.ids=tracks;self.boxes=boxes
        return super().descriptors_for_frame(frame,tracks,boxes,*args)

    def record_before_questions(self,frame,tracks,margin,prediction):
        f=getattr(super(),'record_before_questions',None)
        if f:f(frame,tracks,margin,prediction)
        self.review.frame(frame,tracks,self.boxes,margin)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        self.batch_no+=1
        parent=(int(q[-1]),int(tracks[k[-1]]))
        excluded={(int(a),int(tracks[b])) for a,b in zip(q[:-1],k[:-1])}
        fixed,rsi=self.review.choose(excluded) if self.batch_no%2==0 else (None,None)
        choice=self.select(parent,excluded,fixed,rsi)
        self.stats.update(eligible=int(fixed is not None),changed=int(choice!=parent),adaptive_disagrees=int(fixed!=rsi))
        if choice!=parent:
            q,k=q.copy(),k.copy();a,tr=choice;q[-1]=a;k[-1]=self.review.col[tr]
            paid=set(zip(q,k))
            self.selected_pairs=[(i,j,h) for i,j,h in self.selected_pairs if (i,j) in paid and (i,h) in paid]
            self.tested=[x for x in self.tested if len(q)-1 not in x[1:3]]
            prior=self.parents.prev.get(tr)
            self.pending[-1]=dict(frame=int(frame),q=a,track=tr,proposed=bool(prior[a]) if prior is not None else False,
                fresh=choice not in self.parents.checked,parent_mean=float(self.parents.num[a]/self.parents.den[a]))
        self.event=dict(frame=int(frame),parent=parent,fixed=fixed,rsi=rsi,selected=choice)
        return q,k

    def select(self,parent,excluded,fixed,rsi):
        return {'PARENT':None,'FIXED':fixed,'RSI':rsi}[self.arm] or parent

    def local_evidence(self,frame,tracks,q,k,y):
        keys=[(int(a),int(tracks[b])) for a,b in zip(q,k)]
        checked=self.review.answer(keys,y)
        self.records.append(dict(self.event,repeat=checked))
        self.stats.update(repeat=len(checked))
        return super().local_evidence(frame,tracks,q,k,y)

    def emit(self,margin,pred):
        parent=super().emit(margin,pred)>0
        carry,confirmed=self.review.emit(parent)
        self.stats.update(carry_rows=int(np.count_nonzero(carry!=parent)),confirmed_rows=int(np.count_nonzero(confirmed!=parent)))
        self.readouts={k:np.where(val,1.,-1.) for k,val in zip(READS,(parent,carry,confirmed))}
        return self.readouts['CONFIRMED']


def sample():
    return [c for p in PAIRS for c in cohort(p,False)]


def unit(c,arm,teacher,guard):
    p,v=c['pair'],c['evaluated_video'];d=OUT/arm/p/v
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').is_file():return
    held=[]
    def build(*args):
        g=Gaze(*args,reader=Reader(c),arm=arm);held.append(g);return g
    r={};teacher.begin(d)
    final,actions,stats=stream(c,teacher,d,ranker_class=build,extra_readouts=r,
                              feature_root=INPUT/'student'/p,external_budget=False)
    parent=HISTORY/'online/B0'/p/v
    clock=read(parent/'actions.json')
    assert [x['frame_id'] for x in actions]==[x['frame_id'] for x in clock]
    assert all(max(x['causal_frames'])<=x['frame_id'] for x in actions)
    md=subset_metadata(c['target'],v);tasks=[]
    np.testing.assert_array_equal(final,r['CONFIRMED'])
    for name in READS:
        dest=d/name;dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(r[name]>0).ravel(),target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=p,video=v,method=name,folder=str(dest)))
    assert not guard
    for name,data in [('actions',actions),('events',held[0].records)]:atomic_json(d/(name+'.json'),data)
    atomic_json(d/'sealed.json',dict(tasks=tasks,stats=dict(held[0].stats),calls=len(actions),hits=sum(x['cache_hit'] for x in actions),
        actions=file_sha(d/'actions.json'),events=file_sha(d/'events.json'),GT_open_attempts=len(guard),
        forward_seconds=sum(s['seconds'] for _,s in teacher.logs),fit_seconds=stats['adapt_and_emit_sec'],
        batches={f.name:file_sha(f) for f,_ in teacher.logs}))


def launch():
    contract()
    guard=generation_guard()
    sample_cases=sample()
    for c in sample_cases:student_features(c)
    assert not guard
    devices,snapshot=admit();assert devices
    jobs=sorted([(c,a) for c in sample_cases for a in ARMS],key=lambda x:-x[0]['logical_budget'])
    assignments={g:[] for g in devices}
    load=Counter()
    for c,a in jobs:
        p,v=c['pair'],c['evaluated_video']
        if (OUT/a/p/v/'sealed.json').exists():continue
        gpu=min(devices,key=lambda g:load[g])
        assignments[gpu].append([p,v,a]);load[gpu]+=c['logical_budget']
    log=OUT/'logs';log.mkdir(parents=True,exist_ok=True)
    atomic_json(log/'allocation.json',dict(schedule=assignments,snapshot=snapshot,cap=.16))
    def work(g):
        with (log/('gpu'+g+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_directed_revisit','worker','--gpu',g],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(devices)) as workers:list(workers.map(work,[g for g in devices if assignments[g]]))
    # The coordinator must release its GT-free guard before opening any evaluation data.
    subprocess.run([sys.executable,'-m','scripts.a800_face_directed_revisit','evaluate'],check=True)


def evaluate():
    seals={};tasks=[];data={};rows=[]
    for c in sample():
        p,v=c['pair'],c['evaluated_video']
        for a in ARMS:
            d=OUT/a/p/v;s=read(d/'sealed.json')
            assert s['GT_open_attempts']==0 and file_sha(d/'actions.json')==s['actions'] and file_sha(d/'events.json')==s['events']
            assert all(file_sha(d/'batches'/n)==h for n,h in s['batches'].items())
            for t in s['tasks']:verify_predictions(Path(t['folder']))
            seals[str(d)]=file_sha(d/'sealed.json');tasks.extend(s['tasks'])
    assert len(tasks)==108
    atomic_json(OUT/'before_GT.json',dict(units=seals,tasks=tasks))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(tasks,max_workers=8))
    for p in PAIRS:
        data[p]={}
        for a in ARMS:
            folders=[OUT/a/p/c['evaluated_video'] for c in cohort(p,False)]
            by={k:metrics([task(d,k) for d in folders]) for k in READS}
            total=Counter()
            for d in folders:
                s=read(d/'sealed.json');total.update(s['stats'])
                total.update({k:s[k] for k in ('calls','hits','forward_seconds','fit_seconds')})
            data[p][a]=dict(metrics=by,cost=dict(total))
            rows.append([p,a,*[by[k]['HOTA'] for k in READS],total['calls'],total['changed'],total['repeat'],total['adaptive_disagrees'],total['confirmed_rows']])
    mean=[[a,*np.mean([[data[p][a]['metrics'][k]['HOTA'] for k in READS] for p in PAIRS],0).tolist()] for a in ARMS]
    atomic_json(PUBLIC/'face_directed_revisit_20261201.json',dict(results=data,seal=file_sha(OUT/'before_GT.json'),root=str(OUT)))
    (PUBLIC/'face_directed_revisit_20261201.md').write_text('# 真实付费回访，冻结学生外观与教师\n\n'+table(['选题','原视觉','旧答沿用','两次确认'],mean)+
        '\n\n'+table(['方向','选题','原视觉','旧答沿用','两次确认','实问','替换原名额','冲突复核','递归与固定预选不同','确认后翻转的行数'],rows)+
        '\n\n12 个实际方向–视频。每个方向的两视频按官方统计合并，宏平均是六方向等权。3 条问答流使用同一逐帧时钟；真实前向与恢复命中见机器表。GT 在封存后独立评估。此结果属于已开发视频先导。[预注册](face_directed_revisit_protocol_20261201.md)\n')
    print(mean,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['launch','worker','evaluate','contract']);ap.add_argument('--gpu')
    a=ap.parse_args()
    if a.mode=='contract':contract()
    elif a.mode=='launch':launch()
    elif a.mode=='evaluate':evaluate()
    else:
        configure_worker();guard=generation_guard();group={(c['pair'],c['evaluated_video']):c for c in sample()}
        teacher=Teacher(OUT/'logs'/('gpu'+a.gpu+'.sqlite'))
        for p,v,arm in read(OUT/'logs/allocation.json')['schedule'][a.gpu]:unit(group[p,v],arm,teacher,guard)
        if teacher.client:teacher.client.close()
