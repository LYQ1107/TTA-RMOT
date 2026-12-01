"""Protect the native query schedule and verify trust on preassigned paid batches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import os
import subprocess
import sys

import numpy as np
from scipy.special import softmax

from flex_uda.active.membership_value import Roster, expected_gain
from scripts.a800_face_membership_value import (
    OUT as MAIN, Gaze, Reader, Teacher, configure_worker, FEATURES, cases, stream,
    subset_metadata, generation_guard, read, atomic_json, file_sha, PAIRS, METHODS, seal_mask,verify_predictions)
from scripts.a800_face_shared_scene import CORE
from scripts.a800_face_shared_scene_report import task,metrics
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_membership_cold import devices
from scripts.a800_face_conditional_transfer import PUBLIC

OUT=MAIN.parent/'face_membership_reference_20261201'


class ReferenceRoster(Roster):
    def __init__(self,nq):
        super().__init__(nq)
        self.batches=0
        self.audit=Counter()

    def choose(self,frame,tracks,h,parent_q,parent_k,active):
        self.batches+=1
        original=list(zip(parent_q,parent_k));choices=[]
        trust=self.trust()
        self.reserved=self.batches%2==1
        if not self.reserved and trust>0:
            w=softmax(self.log_weights,axis=1);base=.2+.6*h[:,0]
            mean=np.einsum('qh,qht->qt',w,h)
            marginal=base+trust*(mean-base)
            gain=expected_gain(w,h,base,trust)
            for j,(q,k) in enumerate(original):
                blocked=set(original[:j]+original[j+1:]+choices)
                opts=[c for c in np.argsort(tracks,kind='stable') if (q,c) not in blocked and
                      (q,int(tracks[c])) not in self.seen and marginal[q,c]>=marginal[q,k] and
                      gain[q,c]>gain[q,k]+1e-10]
                choices.append((q,max(opts,key=lambda c:gain[q,c]) if opts else k))
        else:
            choices=original
        qi,ki=np.asarray(choices).T
        assert np.array_equal(qi,parent_q) and len(set(choices))==len(choices)
        n=len(set(choices)-set(original))
        if self.reserved:assert not n
        self.audit['swaps']+=n
        self.audit['reserved_calls' if self.reserved else 'active_calls']+=len(qi)
        q,k,_=super().choose(frame,tracks,h,qi,ki,False)
        return q,k,n

    def update(self,q,k,values):
        previous=self.numerator,self.denominator
        fresh=sum(r['fresh'] for r in self.pending[-1])
        super().update(q,k,values)
        if self.reserved:self.audit['validation_fresh']+=fresh
        else:self.numerator,self.denominator=previous


def selection(p):
    rows=sorted((c for c in cases() if c['pair']==p),key=lambda c:c['evaluated_video'])
    core=CORE[rows[0]['target']]
    return [next(c for c in rows if c['evaluated_video']==core),next(c for c in rows if c['evaluated_video']!=core)]


def contract():
    h=np.array([[[1,0,0],[0,1,1],[0,1,0]]]*2,bool)
    tracks=np.array([3,2,9]);r=ReferenceRoster(2)
    r.log_weights=np.log(np.array([[.3,.4,.3]]*2))
    pq=np.array([0,1]);pk=np.array([0,0])
    for frame in range(1,7):
        before=r.numerator,r.denominator
        q,k,_=r.choose(frame,tracks,h,pq,pk,True)
        np.testing.assert_array_equal(q,pq)
        if frame%2:np.testing.assert_array_equal(k,pk)
        r.update(q,k,[.01,.99])
        if frame%2==0:assert (r.numerator,r.denominator)==before
    assert r.audit['reserved_calls']==r.audit['active_calls']==6


def worker(p):
    configure_worker();guard=generation_guard();OUT.mkdir(parents=True,exist_ok=True)
    teacher=Teacher(OUT/(p+'.sqlite'))
    for c in selection(p):
        v=c['evaluated_video'];d=OUT/p/v;d.mkdir(parents=True,exist_ok=True)
        if (d/'sealed.json').exists():continue
        held=[]
        def build(*args):
            g=Gaze(*args,reader=Reader(c),policy='VALUE');g.roster=ReferenceRoster(g.nq);held.append(g)
            return g
        teacher.begin(d)
        extra={}
        _,paid,stats=stream(c,teacher,d,ranker_class=build,external_budget=False,feature_root=FEATURES,extra_readouts=extra)
        roster=held[0].roster
        assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in paid)
        old=read(MAIN/'ORIGINAL'/p/v/'actions.json')
        assert [a['frame_id'] for a in paid]==[a['frame_id'] for a in old]
        md=subset_metadata(c['target'],v);tasks=[]
        for m in METHODS:
            f=d/m;f.mkdir(exist_ok=True)
            seal_mask(f,md,(extra[m]>0).ravel(),target=c['target'],model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
            tasks.append(dict(pair=p,video=v,method=m,folder=str(f)))
        files={}
        for name,data in [('actions.json',paid),('forecasts.json',roster.records)]:
            f=d/name;atomic_json(f,data);files[name]=file_sha(f)
        for f,_ in teacher.logs:files[str(f.relative_to(d))]=file_sha(f)
        assert not guard
        atomic_json(d/'sealed.json',dict(tasks=tasks,files=files,stats=stats,audit=roster.audit,final_trust=roster.trust(),
                    different_readout_rows=int(np.count_nonzero((extra['RSI']>0)!=(extra['VISUAL']>0))),GT_open_attempts=0))
    if teacher.client:teacher.client.close()


def launch():
    contract();OUT.mkdir(exist_ok=True,parents=True)
    snapshot=devices();cards=[]
    for row in snapshot['cards']:
        n,uid,free,util=row.split(', ')
        if n!='4' and int(free)>25000:
            cards.append((sum(x.startswith(uid+',') for x in snapshot['apps']),int(util),-int(free),n))
    selected=[c[-1] for c in sorted(cards)[:6]];assert selected
    atomic_json(OUT/'admission.json',dict(devices=selected,snapshot=snapshot,limit=.16))
    jobs=list(PAIRS)
    def run(i):
        for p in jobs[i::len(selected)]:
            with (OUT/(p+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-m','scripts.a800_face_membership_reference','work','--pair',p],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=selected[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(selected)) as pool:list(pool.map(run,range(len(selected))))
    tasks=[];units={}
    for p in PAIRS:
        for c in selection(p):
            d=OUT/p/c['evaluated_video'];s=read(d/'sealed.json')
            assert not s['GT_open_attempts'] and all(file_sha(d/k)==h for k,h in s['files'].items())
            units[str(d)]=file_sha(d/'sealed.json')
            for t in s['tasks']:verify_predictions(Path(t['folder']))
            tasks+=s['tasks']
    assert len(tasks)==36 and len(units)==12
    atomic_json(OUT/'before_GT.json',dict(tasks=tasks,units=units,GT_open_attempts=0))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(tasks,max_workers=6))
    rows=[];results={}
    for p in PAIRS:
        vids=[c['evaluated_video'] for c in selection(p)]
        for group in [[v] for v in vids]+[vids]:
            def measures(root,method):return metrics([task(root/p/v,method) for v in group])
            h={pol+'/'+m:measures(root,m) for pol,root in [('ORIGINAL',MAIN/'ORIGINAL'),('VALUE',MAIN/'VALUE'),('REFERENCE',OUT)] for m in METHODS}
            audit=Counter()
            for v in group:
                s=read(OUT/p/v/'sealed.json');audit.update(s['audit']);audit['calls']+=s['stats']['actual_calls']
                audit['readout_changes']+=s['different_readout_rows']
            k=p+'/'+(','.join(group));results[k]=dict(metrics=h,audit=audit)
            rows.append([p,','.join(group),audit['calls'],audit['reserved_calls'],audit['validation_fresh'],audit['swaps'],audit['readout_changes'],
                         *[h[i]['HOTA'] for i in ('ORIGINAL/VISUAL','ORIGINAL/RSI','VALUE/RSI','REFERENCE/VISUAL','REFERENCE/POSTERIOR','REFERENCE/RSI')]])
    atomic_json(PUBLIC/'face_membership_reference_20261201.json',results)
    (PUBLIC/'face_membership_reference_20261201.md').write_text('# 原生句子调度、句内机会成本与预留观察反馈\n\n'+table(
        ['方向','视频','调用','预留调用','新身份验证','实际换人','递归改行','原VISUAL','原动作+融合','换双坐标+融合','本轮VISUAL','本轮后验','本轮递归'],rows)+
        '\n\n每个方向两个完整开发视频；两视频合计行按官方 TP 加权。参考批更新信任，全部答案均更新名单后验。固定坐标来自当帧学生的实时提议。教师实际调用，进程保持 GT 打开为零，每个预测均先封存。\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cmd',choices=['work','launch','contract']);parser.add_argument('--pair')
    a=parser.parse_args()
    if a.cmd=='work':worker(a.pair)
    elif a.cmd=='launch':launch()
    else:contract()

