"""Predict the first later answer from each of two states with identical downstream evidence."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from scripts.a800_face_displaced_cross import (OUT as CROSS, PAIRED, FixedSuffix,merge_journals,
    Reader, INPUT, PAIRS, READS, sample, stream, read, generation_guard, subset_metadata, atomic_json,
    file_sha, mask_from_seal, PUBLIC,table)
from scripts.a800_face_count_witness import pre_visual

OUT=CROSS.parent/'face_count_witness_fork_20261201'


def plans(left,right,t,qids,suffix):
    if t is None:return [],set()
    a={r['frame']:r for r in left}
    b={r['frame']:r for r in right}
    def position(req):return qids[req['query_id']],req['track_id']
    questions={position(z[t]['requests'][-1])[0] for z in (a,b)}
    forbidden={r['track_id'] for z in (a,b) for r in z[t]['requests']}
    seen=set()
    confirmed={}
    by=a if suffix=='P' else b
    for fr,batch in by.items():
        if fr<=t:
            for z in (a,b):
                seen.update(position(r) for r in z[fr]['requests'])
            continue
        slots=defaultdict(list)
        global_seen={tr for _,tr in seen}
        for j,r in enumerate(batch['requests']):
            q,tr=position(r)
            if q in questions and q not in confirmed and tr not in forbidden and (q,tr) not in seen:
                slots[q].append((tr,j))
        for q,opts in slots.items():
            tr,j=min(opts)
            confirmed[q]=dict(q=q,frame=fr,track=tr,slot=j,global_new=tr not in global_seen)
        seen.update(position(r) for r in batch['requests'])
    return list(confirmed.values()),questions


class Forecast(FixedSuffix):
    def __init__(self,*args,witnesses,dest,**kwargs):
        super().__init__(*args,**kwargs)
        self.witnesses=witnesses
        self.dest=dest
        self.witness_records=[]
    def choose(self,*args):
        q,k=super().choose(*args)
        fr,tracks,margin=args[:3]
        if fr in self.witnesses:
            pred=args[5]
            base,_=pre_visual(self,margin,pred)
            _,before=self.review.emit(base)
            records=[]
            for w in self.witnesses[fr]:
                i,j=w['q'],w['slot']
                assert q[j]==i and int(tracks[k[j]])==w['track']
                records.append(dict(w,bit=int(before[i,k[j]]),prob=float(pred[i,k[j]])))
            atomic_json(self.dest/(str(fr)+'.json'),records)
            self.witness_records.extend(records)
        return q,k


def one(c):
    torch.set_num_threads(1)
    guard=generation_guard();p,v=c['pair'],c['evaluated_video']
    d=OUT/p/v
    if (d/'sealed.json').is_file():return
    md=subset_metadata(c['target'],v)
    qids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    dirs=[PAIRED/a/p/v for a in ('AUDIT','FORK')]
    logs=[]
    for path in dirs:
        s=read(path/'sealed.json')
        f=path/'measurements.json'
        assert file_sha(f)==s['files'][f.name]
        logs.append(read(f))
    first=read(dirs[1]/'sealed.json')['prefix_fork']
    group={}
    for suffix in 'PR':
        anchors,qs=plans(*logs,first,qids,suffix)
        group[suffix]=dict(anchors=anchors,candidates=sorted(qs))
        for first_arm in 'PR':
            arm=first_arm+suffix
            dest=d/arm;dest.mkdir(parents=True,exist_ok=True)
            schedule=merge_journals(*logs,first,arm)
            journal=[dict(r,probability=y) for row in schedule.values() for r,y in zip(row['requests'],row['p'],strict=True)]
            by=defaultdict(list)
            for w in anchors:by[w['frame']].append(w)
            held=[]
            def build(*args):
                g=Forecast(*args,reader=Reader(c),initial=first_arm,schedule=schedule,qids=qids,f=first,witnesses=by,dest=dest)
                held.append(g);return g
            score,_,stats=stream(c,None,d,journal=journal,ranker_class=build,external_budget=False,feature_root=INPUT/'student'/p)
            np.testing.assert_array_equal(score>0,mask_from_seal(CROSS/arm/p/v/'CONFIRMED',md))
            assert len(held[0].witness_records)==len(anchors) and stats['actual_calls']==len(journal)
    assert not guard
    atomic_json(d/'anchors.json',group)
    atomic_json(d/'sealed.json',dict(first=first,files={str(f.relative_to(d)):file_sha(f) for f in [d/'anchors.json',*sorted(d.glob('*/*.json'))]},
        new_calls=0,GT_open_attempts=0))


def score(c):
    from scripts.a800_face_delayed_diagnose import Truth
    p,v=c['pair'],c['evaluated_video']
    d=OUT/p/v
    first=read(d/'sealed.json')['first']
    group=read(d/'anchors.json')
    truth=Truth(c['target'],v);md=truth.md
    qids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    questions={}
    for arm in ('AUDIT','FORK'):
        logs=read(PAIRED/arm/p/v/'measurements.json')
        questions[arm]={b['frame']:b for b in logs}
    out=[]
    for suffix in 'PR':
        src=questions['AUDIT' if suffix=='P' else 'FORK']
        normal=mask_from_seal(CROSS/('P'+suffix)/p/v/'CONFIRMED',md)
        trial=mask_from_seal(CROSS/('R'+suffix)/p/v/'CONFIRMED',md)
        for w in group[suffix]['anchors']:
            q,t,tr,j=(w[n] for n in ('q','frame','track','slot'))
            saved=[next(a for a in read(d/(a+suffix)/(str(t)+'.json')) if a['q']==q) for a in 'PR']
            soft=src[t]['p'][j]
            bit=[a['bit'] for a in saved];prob=[a['prob'] for a in saved]
            diff=lambda z:(z[0]-soft)**2-(z[1]-soft)**2
            seen=set();net=0;nchanged=0;future_other=0
            for fr,idx in truth.ix.items():
                if fr in src:
                    batches=[src[fr]] if fr!=first else [b[fr] for b in questions.values()]
                    seen.update(r['track_id'] for b in batches for r in b['requests'] if qids[r['query_id']]==q)
                if fr<=t:continue
                different=idx[normal[q,idx]!=trial[q,idx]]
                if len(different)==0:continue
                candidates=[l for l in different if truth.obs[l,1] not in seen]
                if not candidates:continue
                match=truth.matches(q,fr);future_other+=len(candidates)
                for l in candidates:
                    net+=1 if trial[q,l]==(int(truth.obs[l,1]) in match) else -1
                nchanged+=len(candidates)
            gt=int(tr in truth.matches(q,t))
            out.append(dict(w,suffix=suffix,teacher=soft,witness_gt=gt,bit=bit,prob=prob,hard_gain=diff(bit),soft_gain=diff(prob),
                later_unasked_net=net,changed_unasked=nchanged,admit_net=net if diff(bit)>0 else 0))
    return p,v,group,out


def evaluate():
    seal=read(OUT/'before_eval.json')
    for loc,h in seal.items():
        d=Path(loc);s=read(d/'sealed.json')
        assert file_sha(d/'sealed.json')==h and all(file_sha(d/f)==z for f,z in s['files'].items())
    rows=[];units={};stats=defaultdict(Counter)
    with ProcessPoolExecutor(6) as pool:
        for p,v,g,obs in pool.map(score,sample()):
            units[p+'/'+v]=obs
            for suffix in 'PR':
                stats[p,suffix]['eligible_queries']+=len(g[suffix]['candidates'])
            for w in obs:
                a=stats[p,w['suffix']]
                a.update(witnesses=1,global_new=int(w['global_new']),disagree=int(w['bit'][0]!=w['bit'][1]),
                    admit=int(w['hard_gain']>0),reject=int(w['hard_gain']<0),ties=int(w['hard_gain']==0),
                    changed=w['changed_unasked'],always_net=w['later_unasked_net'],gated_net=w['admit_net'],
                    correct_sign=int(w['hard_gain']*w['later_unasked_net']>0),
                    identifiable=int(w['hard_gain']!=0 and w['later_unasked_net']!=0),
                    soft_identifiable=int(w['soft_gain']!=0 and w['later_unasked_net']!=0),
                    soft_correct_sign=int(w['soft_gain']*w['later_unasked_net']>0))
    keys=['eligible_queries','witnesses','global_new','disagree','admit','reject','ties','changed','always_net','gated_net','correct_sign','identifiable']
    for p in PAIRS:
        for suffix in 'PR':
            a=stats[p,suffix];rows.append([p,suffix,*[a[k] for k in keys]])
    summed={z:Counter() for z in 'PR'}
    for (_,suf),a in stats.items():summed[suf].update(a)
    for suf,a in summed.items():rows.append(['合计',suf,*[a[k] for k in keys]])
    name='face_count_witness_fork_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(units=units,totals=summed,seal=file_sha(OUT/'before_eval.json'),root=str(OUT)))
    (PUBLIC/(name+'.md')).write_text('# 第一个真实回访能否由另一身份验证\n\n同一套后续实问下，对首次分歧两种状态进行问前预报。原件的 48 份 CONFIRMED 预测逐行复现。每条受影响表达仅取第一次合格的不同物理身份，排除分歧批次两边的身份。两条后续问答流相关，分开报告。未来净值只衡量当时仍未问过的同句其他身份。\n\n'+
        table(['方向','后续流','涉及查询','有见证者','全视频首次身份','硬预测不同','采纳','拒绝','不分胜负','后续变化行','总采纳净值','按证据采纳净值','符号正确','符号可辨'],rows)+
        '\n\n严选子集标志及连续预报列在机器记录。此项是稀疏证据的可用性检验，两段 Sports 片段同源。\n\n[协议](face_count_witness_protocol_20261201.md) · [逐项预报](face_count_witness_fork_20261201.json)\n')


if __name__=='__main__':
    if len(sys.argv)>1:evaluate()
    else:
        with ProcessPoolExecutor(8) as pool:list(pool.map(one,sample()))
        units={}
        for c in sample():
            d=OUT/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
            assert not s['new_calls'] and not s['GT_open_attempts']
            units[str(d)]=file_sha(d/'sealed.json')
        atomic_json(OUT/'before_eval.json',units)
        subprocess.run([sys.executable,'-m','scripts.a800_face_count_witness_fork','evaluate'],check=True)
