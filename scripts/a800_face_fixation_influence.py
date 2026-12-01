"""Forecast unit-level influence by advancing four copies of the same causal state once."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from scripts.a800_face_displaced_gaze import (OUT as PAIRED, ORIGINAL, INPUT, PAIRS, Gaze, Reader, sample,
    stream, read, atomic_json, generation_guard, file_sha, subset_metadata, mask_from_seal)
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table

OUT=PAIRED.parent/'face_fixation_influence_20261201'


class Probe(Gaze):
    def __init__(self,*args,reader,frames,folder,observer):
        super().__init__(*args,reader=reader,arm='PARENT')
        self.frames=frames
        self.folder=folder
        self.observer=observer
        self.measures=[]

    def counterfactual(self,args,arm,kind,expected=None):
        twin=copy.deepcopy(self,{id(self.reader):self.reader,id(self.observer):self.observer,
                                id(self.measures):self.measures,id(self.frames):self.frames})
        twin.arm=arm
        keys=[]
        confidence=[]
        def read_batch(q,k):
            during=[(int(a),int(twin.ids[b])) for a,b in zip(q,k,strict=True)]
            keys.extend(during)
            p=float(twin.review.source[q[-1],k[-1]])
            if during[-1] in twin.review.records:
                s,old,_,w=twin.review.forecast(during[-1]);p=(1-w)*s+w*old
            confidence.append(p)
            if expected is None:
                y=twin.review.source[q,k].copy()
                y[-1]=kind
            else:
                wanted,y=expected
                assert during==wanted
            return y
        output=Gaze.step(twin,*args,read_batch)>0
        assert len(confidence)==1
        return output,keys,confidence[0]

    def step(self,frame,tracks,boxes,features,valid,margin,ask):
        base_args=(frame,tracks,boxes,features,valid,margin)
        if frame not in self.frames:return super().step(*base_args,ask)
        quote={}
        proposals={}
        for role,arm in [('parent','PARENT'),('rsi','RSI')]:
            no,keys,p=self.counterfactual(base_args,arm,0.)
            yes,same,p2=self.counterfactual(base_args,arm,1.)
            assert same==keys and p2==p
            changed=no!=yes
            n=int(changed.sum())
            proposals[role]=keys
            q,tr=keys[-1]
            quote[role]=dict(q=q,tr=tr,p=p,changeable=n,own=int(changed[q,self.review_col(tracks,tr)]),
                same_query=int(changed[q].sum()),value=float(p*(1-p)*n))
        assert proposals['parent'][:-1]==proposals['rsi'][:-1] and proposals['parent'][-1]!=proposals['rsi'][-1]
        f=self.folder/'forecasts'/(str(frame)+'.json')
        atomic_json(f,quote)
        # Only the independent measurement reader has current physical answers.
        outcomes=self.observer(frame,proposals)
        masks={}
        for role,arm in [('parent','PARENT'),('rsi','RSI')]:
            masks[role],_,_=self.counterfactual(base_args,arm,None,(proposals[role],outcomes[role]))
        output=super().step(*base_args,ask)
        np.testing.assert_array_equal(output>0,masks['parent'])
        qi,ix=np.nonzero(masks['parent']!=masks['rsi'])
        self.measures.append(dict(frame=int(frame),forecast=file_sha(f),q=qi.tolist(),tr=tracks[ix].tolist(),
            to=masks['rsi'][qi,ix].astype(int).tolist()))
        return output

    @staticmethod
    def review_col(tracks,track):
        return int(np.flatnonzero(tracks==track)[0])


def one(c):
    torch.set_num_threads(1)
    guard=generation_guard();p,v=c['pair'],c['evaluated_video']
    dest=OUT/p/v
    if (dest/'sealed.json').exists():return
    (dest/'forecasts').mkdir(exist_ok=True,parents=True)
    src=PAIRED/'AUDIT'/p/v
    s=read(src/'sealed.json')
    assert all(file_sha(src/name)==s['files'][name] for name in ('pairs.json','measurements.json'))
    opportunities=read(src/'pairs.json')
    events={r['frame']:r for r in opportunities}
    batches={r['frame']:r for r in read(src/'measurements.json')}
    original=ORIGINAL/'PARENT'/p/v
    assert file_sha(original/'actions.json')==read(original/'sealed.json')['actions']
    paid=read(original/'actions.json')
    md=subset_metadata(c['target'],v)
    qids={ep['expression_id']:i for i,ep in enumerate(md['episodes'])}
    def measure(t,positions):
        batch=batches[t];ev=events[t]
        keys=[(qids[r['query_id']],r['track_id']) for r in batch['requests']]
        assert keys==positions['parent']
        assert all(positions[k][-1]==(ev['options'][k]['q'],ev['options'][k]['track']) for k in positions)
        return {'parent':batch['p'],'rsi':[*batch['p'][:-1],ev['rsi_answer']]}
    held=[]
    def build(*args):
        g=Probe(*args,reader=Reader(c),folder=dest,frames=set(events),observer=measure)
        held.append(g);return g
    start=time.perf_counter()
    bits,_,stats=stream(c,None,dest,journal=paid,ranker_class=build,external_budget=False,feature_root=INPUT/'student'/p)
    np.testing.assert_array_equal(bits>0,mask_from_seal(original/'CONFIRMED',md))
    rows=held[0].measures
    assert [r['frame'] for r in rows]==list(events) and stats['actual_calls']==len(paid) and not guard
    atomic_json(dest/'events.json',rows)
    atomic_json(dest/'sealed.json',dict(events=file_sha(dest/'events.json'),opportunities=len(rows),
        forecasts={str(r['frame']):r['forecast'] for r in rows},GT_open_attempts=0,physical_teacher=0,seconds=time.perf_counter()-start))


def score(c):
    from scripts.a800_face_delayed_diagnose import Truth
    p,v=c['pair'],c['evaluated_video']
    truth=Truth(c['target'],v)
    d=OUT/p/v
    count=Counter()
    for r in read(d/'events.json'):
        fr=r['frame'];pred=read(d/'forecasts'/(str(fr)+'.json'));cache={}
        choose=pred['rsi']['value']>pred['parent']['value']
        asked={(s['q'],s['tr']) for s in pred.values()}
        net=0
        for q,tr,yes in zip(r['q'],r['tr'],r['to'],strict=True):
            if q not in cache:cache[q]=truth.matches(q,fr)
            change=1 if (tr in cache[q])==bool(yes) else -1
            net+=change
            k='paid' if (q,tr) in asked else 'other'
            count[k+'_always']+=change
            count[k+'_policy']+=int(choose)*change
        count['all']+=1
        count['revisit_chosen']+=int(choose)
        count['actual_R_advantage']+=int(net>0)
        count['actual_P_advantage']+=int(net<0)
        count['strict_forecast_hit']+=int((net>0 and choose) or (net<0 and not choose))
        count['net_always']+=net
        count['net_policy']+=int(choose)*net
        count['perfect_choice_ceiling']+=max(0,net)
        for role,z in pred.items():
            count[role+'_changeable']+=z['changeable']
            count[role+'_changes_own']+=z['own']
    return p,v,dict(count)


def evaluate():
    seal=read(OUT/'before_eval.json')
    for loc,h in seal['units'].items():
        d=Path(loc);s=read(d/'sealed.json')
        assert file_sha(d/'sealed.json')==h and file_sha(d/'events.json')==s['events']
        assert all(file_sha(d/'forecasts'/(t+'.json'))==sha for t,sha in s['forecasts'].items())
    per={};stats={p:Counter() for p in PAIRS}
    with ProcessPoolExecutor(6) as pool:
        for p,v,counts in pool.map(score,sample()):
            stats[p].update(counts);per[p+'/'+v]=counts
    rows=[];tot=Counter()
    for p in PAIRS:tot.update(stats[p])
    for p,s in list(stats.items())+[('总计',tot)]:
        n=s['all']
        rows.append([p,n,s['revisit_chosen'],s['actual_R_advantage'],s['actual_P_advantage'],
            s['strict_forecast_hit'],s['net_always'],s['net_policy'],s['paid_policy'],s['other_policy'],s['perfect_choice_ceiling'],
            s['parent_changeable']/n,s['rsi_changeable']/n])
    name='face_fixation_influence_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(units=per,stats=stats,total=dict(tot),seal=file_sha(OUT/'before_eval.json'),root=str(OUT)))
    (PUBLIC/(name+'.md')).write_text('# 从问前的状态预测回答会牵动哪些成员\n\n'+
        '在父策略的同一个前缀上，以同一批其他槽位的源概率作预报，分别模拟最后一问为 Yes 和 No。以 e(1−e) 乘两份名单的差异行数衡量当前帧名单的敏感度。预报写盘后用两套实测答案计算真正的名单。比较起点均为保留原问题，净值为当帧多判对的成员行数。\n\n'+
        table(['方向','机会','预测选回访','实际回访优','实际原题优','非平局命中','总回访净值','依预报选净值','其中两对象','其余对象','事后理想选择','原题可变行均值','回访可变行均值'],rows)+
        '\n\n“事后理想选择”读取了已封存预测的 GT，只用于量化当前帧放弃的潜在收益。原序列每行均复现。仅比较同一帧与父学习器的决策历史，跨帧、跨域泛化及独立部署收益仍需相应实验。\n\n[协议](face_fixation_influence_protocol_20261201.md) · [逐视频计数](face_fixation_influence_20261201.json)\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        evaluate()
    else:
        with ProcessPoolExecutor(8) as pool:list(pool.map(one,sample()))
        units={};n=0
        for c in sample():
            d=OUT/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
            assert s['physical_teacher']==s['GT_open_attempts']==0
            n+=s['opportunities'];units[str(d)]=file_sha(d/'sealed.json')
        assert len(units)==12 and n==381
        atomic_json(OUT/'before_eval.json',dict(units=units,count=n))
        subprocess.run([sys.executable,'-m','scripts.a800_face_fixation_influence','evaluate'],check=True)
