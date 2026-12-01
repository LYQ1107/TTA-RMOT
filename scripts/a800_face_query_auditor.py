"""Lock an independent person before a real purchase, and buy one shared later observation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import hashlib
from itertools import groupby
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from scripts.a800_face_identity_edge import (OUT,INPUT,OrderedPair,EdgeGaze,Reader,PAIRS,cases,
    read,file_sha,atomic_json,generation_guard,subset_metadata,stream,admit,Teacher,configure_worker)
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_boundary_witness import EXPECTED_WEIGHT_SHA

DEST=OUT/'prospective_audit'
NAME='face_query_auditor_20261201'


def prepare(c):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video']
    target=c['target']
    d=DEST/p/v
    d.mkdir(parents=True,exist_ok=True)
    src=OUT/'PARENT'/p/v
    folders=[Path(read(src/'sealed.json').get('reference',src)),OUT/'RSI'/p/v]
    logs=[]
    for folder in folders:
        assert file_sha(folder/'actions.json')==read(folder/'sealed.json')['files']['actions.json']
        logs.append(read(folder/'actions.json'))
    schedules=[{f:list(g) for f,g in groupby(rows,key=lambda r:r['frame_id'])} for rows in logs]
    key=lambda r:(r['query_id'],r['track_id'])
    frames=list(schedules[0])
    md=subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    indices={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    data=dict(status='identical',sources=[file_sha(folder/'actions.json') for folder in folders])
    for i,f in enumerate(frames):
        original,new=[ts[f] for ts in schedules]
        if list(map(key,original))==list(map(key,new)):
            continue
        all_rows=original+new
        people=sorted(set(int(t) for t in obs[obs[:,0]==f,1])-{r['track_id'] for r in all_rows})
        queries=sorted({r['query_id'] for r in all_rows})
        options=[(q,tr) for q in queries for tr in people]
        data.update(status='no_candidate',fork=f,eligible=len(options))
        if not options:
            break
        def digest(k):
            return hashlib.sha256(f'{p}/{v}/{f}/{k[0]}/{k[1]}'.encode()).hexdigest()
        q,tr=min(options,key=digest)
        # Persist the chosen question before consulting the next clock or visibility.
        atomic_json(d/'nomination.json',dict(fork=f,expression=q,track=tr,eligible=len(options),digest=digest((q,tr))))
        data.update(status='no_next',nomination=file_sha(d/'nomination.json'),q=indices[q],expression=q,track=tr)
        if i+1==len(frames):
            break
        t=frames[i+1]
        data.update(next=t,status='departed')
        if np.count_nonzero((obs[:,1]==tr)&(obs[:,0]>f)&(obs[:,0]<=t))!=t-f:
            break
        seen=any(key(r)==(q,tr) for ts in schedules for ff,rows in ts.items() if ff<t for r in rows)
        data.update(status='ready',seen=seen)
        for arm,rows in zip(('PARENT','RSI'),logs):
            dest=d/arm
            dest.mkdir(exist_ok=True)
            def make(*args):
                ranker=(OrderedPair(*args,reader=Reader(c),batches=None,paired=False) if arm=='PARENT' else
                        EdgeGaze(*args,reader=Reader(c),policy='RSI',dest=dest))
                previous=getattr(ranker,'record_before_questions',None)
                def record(frame,tracks,margin,pred):
                    if previous:
                        previous(frame,tracks,margin,pred)
                    if frame==t:
                        col,=np.flatnonzero(tracks==tr)
                        atomic_json(dest/'forecast.json',dict(frame=t,q=indices[q],track=tr,p=float(pred[indices[q],col])))
                ranker.record_before_questions=record
                return ranker
            _,paid,_=stream(c,None,d,cutoff=t,journal=rows,ranker_class=make,external_budget=False,feature_root=INPUT/'student'/p)
            assert not paid
            data[arm]=file_sha(dest/'forecast.json')
        break
    assert not guard
    atomic_json(d/'input.json',dict(**data,GT_open_attempts=0))
    return str(d),file_sha(d/'input.json')


def measure(c,teacher,guard):
    p,v,tgt=c['pair'],c['evaluated_video'],c['target']
    d=DEST/p/v
    row=read(d/'input.json')
    sha=file_sha(d/'input.json')
    assert sha==read(DEST/'before_teacher.json')['units'][str(d)] and row['status']=='ready'
    if (d/'measured.json').exists():
        s=read(d/'measured.json')
        assert s['input']==sha and file_sha(d/'fresh/batches'/(str(row['next'])+'.json'))==s['batch']
        return
    t=row['next']
    md=subset_metadata(tgt,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    history=[]
    for j in np.flatnonzero(obs[:,0]<=t):
        frame,tr=map(int,obs[j])
        box=list(map(float,bank['lines'][j].split(',')[2:6]))
        history.append(dict(frame_id=frame,track_id=tr,bbox_xywh=box))
    query=read(Path(c['temporal_queries']))['queries'][row['q']]
    assert query['query_id']==row['expression']
    request=dict(target=tgt,video_id=v,frame_id=t,track_id=row['track'],query_text=query['query_text'],query_id=query['query_id'],view=query['view'])
    spec=dict(target=tgt,video_id=v,image_root=bank['image_root'],observations=history,image_offset=0,
              extension='.jpg' if tgt=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[tgt])
    teacher.begin(d/'fresh')
    answer,=teacher.ask(spec,[request])
    assert not guard and max(answer['clip']['causal_frames'])<=t
    batch,values=teacher.logs[0]
    assert values['weight']==EXPECTED_WEIGHT_SHA
    atomic_json(d/'measured.json',dict(input=sha,batch=file_sha(batch),prob=answer['yes_probability'],cache_hit=answer['cache_hit'],
                forward_s=values['seconds'],tokens=values['tokens'][0],peak=values['peak'],GT_open_attempts=0))


def collect():
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(prepare,cases()))
    assert len(units)==148
    atomic_json(DEST/'before_teacher.json',dict(units=units))
    subset=[c for c in cases() if read(DEST/c['pair']/c['evaluated_video']/'input.json')['status']=='ready']
    # Each visible auditor requires one forward. Two cards suffice for this small panel.
    cards,snapshot=admit()
    selected=cards[:2]
    assert selected
    log=DEST/'logs'
    log.mkdir(exist_ok=True)
    atomic_json(log/'allocation.json',dict(snapshot=snapshot,workers={g:subset[i::len(selected)] for i,g in enumerate(selected)}))
    def worker(g):
        with (log/(g+'.log')).open('a') as fp:
            subprocess.run([sys.executable,'-m','scripts.a800_face_query_auditor','worker',g],env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),
                           stdout=fp,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(selected)) as pool:
        list(pool.map(worker,selected))
    seals={str(d):file_sha(d/'measured.json') for c in subset for d in [DEST/c['pair']/c['evaluated_video']]}
    assert len(seals)==len(subset)
    atomic_json(DEST/'before_GT.json',dict(inputs=file_sha(DEST/'before_teacher.json'),measurements=seals))


def report():
    from scripts.a800_face_delayed_diagnose import Truth
    master=read(DEST/'before_GT.json')
    assert file_sha(DEST/'before_teacher.json')==master['inputs']
    counts={p:Counter() for p in PAIRS}
    evidence={p:[] for p in PAIRS}
    for path,sha in read(DEST/'before_teacher.json')['units'].items():
        d=Path(path)
        p,v=d.parts[-2:]
        assert file_sha(d/'input.json')==sha
        s=read(d/'input.json')
        counts[p][s['status']]+=1
        if s['status']!='ready':
            continue
        assert file_sha(d/'nomination.json')==s['nomination']
        assert file_sha(d/'measured.json')==master['measurements'][path]
        r=read(d/'measured.json')
        assert r['input']==sha and not r['GT_open_attempts'] and file_sha(d/'fresh/batches'/(str(s['next'])+'.json'))==r['batch']
        a,b=[read(d/arm/'forecast.json')['p'] for arm in ('PARENT','RSI')]
        assert all(file_sha(d/arm/'forecast.json')==s[arm] for arm in ('PARENT','RSI'))
        y=int(s['track'] in Truth(PAIRS[p][1],v).matches(s['q'],s['next']))
        u,w=[(a-target)**2-(b-target)**2 for target in (r['prob'],y)]
        counts[p].update(hits=r['cache_hit'],tokens=r['tokens'],forward_s=r['forward_s'],seen=s['seen'],agree=int(u*w>0),informative=int(u*w!=0))
        evidence[p].append(dict(video=v,oracle=y,parent=a,active=b,teacher=r['prob'],teacher_gain=u,GT_gain=w))
    rows=[]
    ci={}
    for p in PAIRS:
        z=counts[p]
        e=evidence[p]
        assert len(e)==z['ready']
        gains=np.array([[item['teacher_gain'],item['GT_gain']] for item in e]).reshape(-1,2)
        rows.append([p,z['no_candidate'],z['departed'],len(e),z['seen'],*(gains.mean(0).tolist() if e else ['—','—']),z['agree'],z['informative'],
                     z['tokens'],float(z['forward_s'])])
        if p not in ('C2','C5') and len(e)>1:
            groups=sorted({r['video'].rsplit('_c',1)[0] for r in e})
            stats=np.stack([np.r_[gains[[i for i,r in enumerate(e) if r['video'].rsplit('_c',1)[0]==g]].sum(0),sum(r['video'].rsplit('_c',1)[0]==g for r in e)] for g in groups])
            draws=stats[np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))].sum(1)
            ci[p]=np.percentile(draws[:,:2]/draws[:,2,None],[2.5,97.5],axis=0).T.tolist()
    atomic_json(PUBLIC/(NAME+'.json'),dict(counts=counts,evidence=evidence,ci=ci,seal=file_sha(DEST/'before_GT.json'),archive=str(DEST)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(['# 换题之前锁定的共同观察：能否给下一轮分配预算',
        table(['方向','无其他身份','到下次付费前离场','实问数','其中过去已问过此对','对教师 Brier 改善','对 GT Brier 改善','改善同号','可辨','视觉token','前向秒'],rows),
        table(['方向','软答改善 95% 区间','GT 改善 95% 区间'],[[p,str(np.round(z[0],4).tolist()),str(np.round(z[1],4).tolist())] for p,z in ci.items()]),
        '新选题减原选题的收益以平方损失降低计。每视频至多一个见证人；在首次换题答案出现前锁定，在下次付费前两条分支各给出预报，再实际询问同一冻结教师。报告覆盖全部 148 个单元，包括离场与无其他人。软答与 GT 同号不意味着在真实跟踪 HOTA 上也同号；重复使用的数据仍属于开发域。',
        '[预注册](face_query_auditor_protocol_20261201.md) · [逐项配对与真实教师成本](face_query_auditor_20261201.json)'])+'\n')


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='worker':
        configure_worker()
        guard=generation_guard()
        g=sys.argv[2]
        teacher=Teacher(DEST/'logs'/(g+'.sqlite'))
        for c in read(DEST/'logs/allocation.json')['workers'][g]:
            measure(c,teacher,guard)
        if teacher.client:
            teacher.client.close()
    elif mode=='generate':
        collect()
    else:
        report()
