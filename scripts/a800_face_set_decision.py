"""Prospectively replay ordered pairs of actual paid answers for joint set decisions."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from scipy.special import expit

from flex_uda.active.set_decision import contract,decision,mixture,inspect_candidate
from scripts.a800_face_count_gaze import HISTORY,PAIRS,generation_guard,read,file_sha,atomic_json
from scripts.a800_face_membership_value import mask_from_seal,subset_metadata,cases
from flex_uda.a100.mechanism import metadata,margin_bank
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table


OUT=HISTORY.parent/'face_set_decision_20261201'


def generate(c):
    guard=generation_guard()
    pair,v,t=c['pair'],c['evaluated_video'],c['target']
    d=OUT/pair/v;d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        assert file_sha(d/'forecasts.json')==read(d/'sealed.json')['sha']
        return str(d),file_sha(d/'sealed.json')
    src=HISTORY/'online'/'B0'/pair/v
    assert file_sha(src/'actions.json')==read(src/'sealed.json')['files']['actions.json']
    md=subset_metadata(t,v);obs=np.asarray(md['videos'][v]['observations'])
    base=mask_from_seal(src/'VISUAL',md)
    episodes=[e for e in metadata(t)['episodes'] if e['video_id']==v]
    qix={e['expression_id']:i for i,e in enumerate(episodes)}
    starts=np.array([e['start'] for e in episodes])
    source=margin_bank(t,PAIRS[pair][0])
    payments=defaultdict(lambda:defaultdict(list))
    for a in read(src/'actions.json'):
        assert max(a['causal_frames'])<=a['frame_id']
        payments[a['frame_id']][qix[a['query_id']]].append(a)
    frames=defaultdict(list)
    for ix,(f,tr) in enumerate(obs):frames[int(f)].append(ix)
    previous={};numer=.5;den=1.;verified=set();data=[];start=time.perf_counter()
    for f,indices in sorted(frames.items()):
        ix=np.asarray(indices);tracks=obs[ix,1];cols={int(tr):j for j,tr in enumerate(tracks)}
        locks=[]
        for q,paid in payments.get(f,{}).items():
            if len(paid)<2:continue
            source_prob=expit(np.asarray(source[starts[q]+ix],float)).clip(1e-8,1-1e-8)
            temporal=np.array([.2+.6*base[q,previous[tr]] if tr in previous else source_prob[j] for j,tr in enumerate(tracks)])
            comp=np.stack([source_prob,temporal])
            for a,b in zip(paid[::2],paid[1::2]):
                ids=[cols[a['track_id']],cols[b['track_id']]]
                assert ids[0]!=ids[1]
                lock={}
                for arm,w in [('FIXED',.5),('RECURSIVE',np.clip(numer/den,0,1))]:
                    weights=np.array([1-w,w])
                    mask,prior_utility=decision(*mixture(weights,comp))
                    results=[inspect_candidate(weights,comp,ids[j],ids[1-j]) for j in (0,1)]
                    asked=min((0,1),key=lambda j:(-results[j][0],tracks[ids[j]]))
                    expected,branches=results[asked]
                    assert expected>=prior_utility-1e-9
                    hold=ids[1-asked]
                    lock[arm]=dict(slot=asked,weight=float(w),utility=prior_utility,expected=expected,prior_k=int(mask.sum()),
                        prior=float(weights@comp[:,hold]),source=float(comp[0,hold]),temporal=float(comp[1,hold]),
                        no=branches[0],yes=branches[1],competing_expected=results[1-asked][0])
                locks.append((q,a,b,lock))
        # No response from this frame has entered the forecasts above.
        updates=[]
        for q,a,b,lock in locks:
            paid=[a,b]
            for arm,r in lock.items():
                first=paid[r['slot']];second=paid[1-r['slot']]
                soft=float(first['probability'])
                after=(1-soft)*r['no'][0]+soft*r['yes'][0]
                observed=float(second['probability'])
                r.update(asked=int(first['track_id']),held=int(second['track_id']),answer=soft,
                         verification=observed,posterior=after)
                if arm=='RECURSIVE' and (q,r['held']) not in verified:
                    verified.add((q,r['held']))
                    delta=.6*(r['temporal']-r['source'])
                    updates.append((delta*(observed-(.2+.6*r['source'])),delta**2))
            data.append(dict(q=int(q),frame=int(f),models=lock))
        for n,d0 in updates:numer+=n;den+=d0
        previous={int(obs[i,1]):i for i in ix}
    assert not guard
    atomic_json(d/'forecasts.json',data)
    atomic_json(d/'sealed.json',dict(sha=file_sha(d/'forecasts.json'),source=file_sha(src/'actions.json'),
        new_teacher_calls=0,GT_open_attempts=0,verified_pairs=len(verified),seconds=time.perf_counter()-start))
    return str(d),file_sha(d/'sealed.json')


def audit(c):
    from scripts.a800_face_delayed_diagnose import Truth
    pair,v,t=c['pair'],c['evaluated_video'],c['target']
    d=OUT/pair/v
    raw=read(d/'forecasts.json')
    counts=defaultdict(Counter);truth=Truth(t,v) if raw else None
    for rec in raw:
        m=truth.matches(rec['q'],rec['frame'])
        models=rec['models']
        for arm,r in models.items():
            z=counts[arm];z['pairs']+=1
            z['different_action']+=int(r['asked']!=models['FIXED']['asked'])
            z['expected_gain']+=r['expected']-r['utility']
            z['posterior_can_change_k']+=int(r['yes'][1]!=r['no'][1])
            z['posterior_can_change_held']+=int(r['yes'][2]!=r['no'][2])
            gt=float(r['held'] in m)
            for k in ('prior','posterior'):
                p=r[k]
                z['teacher_'+k]+=((.2+.6*p)-r['verification'])**2
                z['GT_'+k]+=(p-gt)**2
    return v,{k:dict(x) for k,x in counts.items()}


def main(mode):
    sample=cases();master=OUT/'before_GT.json'
    if mode=='generate':
        contract()
        with ProcessPoolExecutor(10) as pool:s=dict(pool.map(generate,sample))
        assert len(s)==148
        atomic_json(master,dict(seals=s,new_teacher_calls=0,GT_open_attempts=0))
        return
    assert len(read(master)['seals'])==148 and all(file_sha(Path(p)/'sealed.json')==h for p,h in read(master)['seals'].items())
    result={};rows=[]
    for pair in PAIRS:
        selected=[c for c in sample if c['pair']==pair]
        with ProcessPoolExecutor(8) as pool:units=dict(pool.map(audit,selected))
        result[pair]=dict(units=units,summary={})
        for arm in ('FIXED','RECURSIVE'):
            z=Counter()
            for trace in units.values():z.update(trace.get(arm,{}))
            n=z['pairs'];assert n
            vals=[z[k]/n for k in ('teacher_prior','teacher_posterior','GT_prior','GT_posterior')]
            rows.append([pair,arm,n,z['different_action'],z['posterior_can_change_k'],z['posterior_can_change_held'],*vals])
            result[pair]['summary'][arm]=dict(z)
    assert sum(r[2] for r in rows if r[1]=='FIXED')==1291
    stem=PUBLIC/'face_set_decision_20261201'
    atomic_json(stem.with_suffix('.json'),dict(results=result,seal=file_sha(master),new_teacher_calls=0))
    stem.with_suffix('.md').write_text('\n\n'.join(['# 一眼能否改变对另一个人的判断',
        '148 个方向–视频的原付费流组成 1,291 个不重叠同句双人对。模型在获得当前回答前选先看的人，并分别计算 Yes 或 No 时的完整集合决定；另一人的真实回答用于核验。两份回答均已付费。全程新增教师调用零，GT 在独立汇总进程读入。',
        table(['方向','权重','双人对','与固定异选','两分支人数不同','两分支留出人成员不同','问前教师Brier','问后教师Brier','问前GT Brier','问后GT Brier'],rows),
        '前三项行为计数来自模型的两种反事实决定；末四列检验真实回答能否改善另一人的预报。教师 Brier 使用预报的教师概率，GT Brier 使用潜在成员概率。同臂前后比较使用完全相同的留出对象；两臂可能选中不同对象。该结果检验双人之间的信息传递，尚未衡量改变在线选题后的官方 HOTA。', '[算法、论文与预注册](face_set_decision_protocol_20261201.md)'])+'\n')
    print(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['generate','audit'])
    main(ap.parse_args().mode)

