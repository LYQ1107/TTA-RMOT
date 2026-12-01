"""Correct an empty, full or intermediate roster with one real teacher observation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch

from scripts.a800_face_context_nomination import CLOCK, FPS, PRIOR, source_presence
from scripts.a800_face_local_evidence import PAIRS, admit, configure_worker
from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_stream25 import CurrentFrameTeacher
from scripts.a800_face_track_allocation import (
    atomic_json, cohort, file_sha, generation_guard, read, seal_mask, subset_metadata, verify_predictions,
)
from scripts.a800_face_identity_edge_full import official_part
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

OUT = PRIOR.parent/'face_single_admission_20261201'
MODES=('RAW','HARD','FEEDBACK')


def pick(parent,logits,tracks,budget,mode,audit_key,recent,counts):
    size = parent.sum(1)
    group = np.where(parent,np.where(size[:,None]==len(tracks),1,3),
                      np.where(size[:,None]==0,0,2))
    risk = np.where(parent,expit(-logits),expit(logits))
    val = risk*counts[group] if mode=='FEEDBACK' else risk
    q,j = np.indices(parent.shape).reshape(2,-1)
    old = recent.ravel()
    class_order = (group.ravel()>1) if mode=='HARD' else np.zeros(len(q),bool)
    rank = np.lexsort((tracks[j],q,-val.ravel(),class_order,old))
    plan,locked,queries = [],set(),set()
    if audit_key is not None:
        idx = np.random.RandomState(audit_key).randint(parent.size)
        p,k = int(q[idx]),int(j[idx])
        plan.append((p,k,True,int(group[p,k])))
        locked.add(int(idx))
        queries.add(p)
    for distinct in (True,False):
        for idx in rank:
            if len(plan)==budget:
                return plan
            p,k = int(q[idx]),int(j[idx])
            if idx not in locked and (not distinct or p not in queries):
                plan.append((p,k,False,int(group[p,k])))
                locked.add(int(idx))
                queries.add(p)
    assert len(plan)==budget
    return plan


def source(c):
    d,v = c['pair'],c['evaluated_video']
    model,target=PAIRS[d]
    md=subset_metadata(target,v)
    bank = md['videos'][v]
    obs=np.asarray(bank['observations'])
    eps=[r for r in metadata(target)['episodes'] if r['video_id']==v]
    assert [r['expression_id'] for r in eps]==[r['expression_id'] for r in md['episodes']]
    a=margin_bank(target,model)
    margins=np.asarray([a[r['start']:r['stop']] for r in eps],np.float32)
    frames=by_frame(obs)
    parent=source_presence(frames,margins,obs,d,v)
    qs=Path(c['temporal_queries'])
    assert file_sha(qs)==c['temporal_queries_sha256']
    queries=read(qs)['queries']
    assert [q['query_id'] for q in queries]==[r['expression_id'] for r in eps]
    donor=CLOCK/d/v/'sealed.json'
    assert read(CLOCK/'before_GT.json')['units'][str(donor.parent)]==file_sha(donor)
    raw=read(donor)
    assert raw['gt']==0
    clock={int(k):v for k,v in raw['clock'].items()}
    assert max(clock.values())<=4
    return md,obs,frames,margins,parent,queries,clock


def play(c,values,mode,teacher=None,journal=None,last_frame=None):
    assert (teacher is None)!=(journal is None)
    md,obs,frames,margins,base,queries,clock=values
    d,v=c['pair'],c['evaluated_video']
    target=PAIRS[d][1]
    images=md['videos'][v]
    boxes = np.asarray([x.split(',')[2:6] for x in images['lines']],float)
    history=[]
    spec=dict(target=target,video_id=v,image_root=images['image_root'],observations=history,
              image_offset=0,extension='.jpg',delta=3)
    feedback=np.ones((4,2),float)
    recent={}
    active={}
    calls=[]
    paid_frame=0
    ttl=int(.5*FPS[target])
    now,hold=base.copy(),base.copy()
    t0=perf_counter()
    forwards,teacher_wall,tokens,peak=0.,0.,0,0
    for t,ix in frames.items():
        if last_frame is not None and t>last_frame:
            break
        tracks=obs[ix,1]
        lookup={int(tr):j for j,tr in enumerate(tracks)}
        if teacher is not None:
            history.extend(dict(frame_id=t,track_id=int(tr),bbox_xywh=boxes[i].tolist())
                           for tr,i in zip(tracks,ix,strict=True))
        active={k:(accepted,end,t) for k,(accepted,end,past) in active.items()
                if k[1] in lookup and t<=end and past==t-1}
        budget=clock.get(t,0)
        if budget:
            recent={k:time for k,time in recent.items() if t-time<=ttl}
            blocked=np.zeros((len(queries),len(ix)),bool)
            for q,tr in recent:
                if tr in lookup:
                    blocked[q,lookup[tr]]=True
            key=sha256(f'0/{d}/{v}/{t}'.encode()).hexdigest() if paid_frame%4==0 else None
            ratios=feedback[:,0]/feedback.sum(1)
            plan=pick(base[:,ix],margins[:,ix],tracks,budget,mode,int(key[:8],16) if key else None,blocked,ratios)
            req=[dict(target=target,video_id=v,frame_id=t,track_id=int(tracks[k]),query_id=queries[q]['query_id'],
                      query_text=queries[q]['query_text'],view=queries[q]['view']) for q,k,_,_ in plan]
            if teacher is not None:
                start=perf_counter()
                raw=teacher.ask(spec,req)
                teacher_wall+=perf_counter()-start
                forwards+=raw[0]['batch_forward_seconds']
                peak=max(peak,raw[0]['allocated_peak_bytes'])
                tokens+=sum(a['visual_tokens'] for a in raw)
                responses=[dict(request=r,answer=a['yes_probability'],cache=a['cache_hit'],
                    frames=a['clip']['causal_frames'],weight=a['frozen_weight_sha256'],key=a['request_id'],
                    logits=[a['yes_logit'],a['no_logit']]) for r,a in zip(req,raw,strict=True)]
            else:
                responses=[x['measure'] for x in journal[len(calls):len(calls)+budget]]
                assert [r['request'] for r in responses]==req
            addition=np.zeros((4,2),float)
            for (q,k,audit,g),o in zip(plan,responses,strict=True):
                assert not o['cache'] and o['weight']==EXPECTED_WEIGHT_SHA and max(o['frames'])<=t
                orig=bool(base[q,ix[k]])
                p=float(o['answer'])
                tr=int(tracks[k])
                prior=bool(p>.5)
                flipped=p!=.5 and orig!=prior
                recent[q,tr]=t
                if flipped:
                    now[q,ix[k]]=prior
                    active[q,tr]=prior,t+ttl,t
                elif p!=.5:
                    active.pop((q,tr),None)
                calls.append(dict(measure=o,index=int(ix[k]),q=q,group=g,audit=audit,prior=orig,flipped=flipped,
                                  prefix_feedback=ratios.tolist() if audit else None))
                if audit:
                    support=1-p if orig else p
                    addition[g]+=support,1-support
            feedback+=addition
            paid_frame+=1
        for (q,tr),(bit,end,past) in active.items():
            hold[q,ix[lookup[tr]]]=bit
    return now,hold,calls,dict(wall=perf_counter()-t0,forwards=forwards,tokens=tokens,
                              teacher_wall=teacher_wall,peak=peak,posterior=feedback.tolist())


def unit(c,mode,teacher):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    root=OUT/mode/d/v
    save=root/'sealed.json'
    if save.exists():
        r=read(save)
        assert not r['gt'] and file_sha(root/'actions.json')==r['actions']
        for task in r['tasks']:
            verify_predictions(Path(task['folder']))
        return str(root),file_sha(save)
    root.mkdir(parents=True,exist_ok=True)
    values=source(c)
    md,obs,_,_,base,__,clock=values
    now,hold,actions,cost=play(c,values,mode,teacher=teacher)
    assert Counter(a['measure']['request']['frame_id'] for a in actions)==clock
    cutoff=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    n,h,pre,_=play(c,values,mode,journal=actions,last_frame=cutoff)
    assert pre==[a for a in actions if a['measure']['request']['frame_id']<=cutoff]
    for full,short in ((now,n),(hold,h)):
        np.testing.assert_array_equal(full[:,obs[:,0]<=cutoff],short[:,obs[:,0]<=cutoff])
    action_file=root/'actions.json'
    atomic_json(action_file,actions)
    tasks=[]
    for key,mask in (('BASE',base),('NOW',now),('HOLD',hold)):
        if key=='BASE' and mode!='RAW':
            continue
        name=key if key=='BASE' else mode+'_'+key
        path=root/key
        model,target=PAIRS[d]
        seal_mask(path,md,mask.ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
        verify_predictions(path)
        tasks.append(dict(pair=d,video=v,method=name,folder=str(path)))
    assert not guard
    atomic_json(save,dict(actions=file_sha(action_file),tasks=tasks,gt=len(guard),calls=len(actions),
                          cutoff=cutoff,cost=cost,seals={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    print(mode,d,v,len(actions),flush=True)
    return str(root),file_sha(save)


def work(i):
    configure_worker()
    torch.cuda.set_per_process_memory_fraction(.16)
    teacher=CurrentFrameTeacher(OUT/f'worker_{i}.sqlite')
    rows=[unit(c,m,teacher) for c,m in read(OUT/'plan.json')['shards'][i]]
    frozen=teacher.client.backend.seal_frozen() if teacher.client is not None else None
    if teacher.client:
        teacher.client.close()
    atomic_json(OUT/f'worker_{i}.json',dict(units=dict(rows),weight=frozen))


def launch():
    contract()
    guard=generation_guard()
    cases=cohort('full')
    panel=[c for d in ('C3','C4') for c in sorted((x for x in cases if x['pair']==d),
                                                    key=lambda c:c['evaluated_video'])[:8]]
    assert len(panel)==16
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/'plan.json'
    if plan.exists():
        conf=read(plan)
    else:
        cards,snapshot=admit()
        cards=cards[:6]
        assert cards
        tasks=[(c,m) for c in panel for m in MODES]
        conf=dict(gpus=cards,shards=[tasks[i::len(cards)] for i in range(len(cards))],meta=snapshot,
                  cases=[(c['pair'],c['evaluated_video']) for c in panel],gt=len(guard),
                  source=file_sha(CLOCK/'before_GT.json'))
        atomic_json(plan,conf)
    def worker(i):
        if (OUT/f'worker_{i}.json').exists():
            return
        with (OUT/f'worker_{i}.log').open('a') as fh:
            subprocess.run([sys.executable,'-m','scripts.a800_face_single_admission','worker',str(i)],
                          env=dict(os.environ,CUDA_VISIBLE_DEVICES=conf['gpus'][i]),
                          stdout=fh,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(conf['gpus'])) as pool:
        list(pool.map(worker,range(len(conf['gpus']))))
    files={}
    tasks=[]
    common=defaultdict(list)
    for i in range(len(conf['gpus'])):
        r=read(OUT/f'worker_{i}.json')
        assert r['weight']['frozen_parameters_unchanged']
        for p,h in r['units'].items():
            path=Path(p)
            assert file_sha(path/'sealed.json')==h
            u=read(path/'sealed.json')
            assert not u['gt'] and file_sha(path/'actions.json')==u['actions']
            j=read(path/'actions.json')
            common[path.parent.name+'/'+path.name].append((
                [a['measure']['request']['frame_id'] for a in j],
                [a['measure']['key'] for a in j if a['audit']]))
            files[p]=h
            tasks+=u['tasks']
    assert len(files)==48 and not guard
    assert all(len(u)==3 and u[0]==u[1]==u[2] for u in common.values())
    atomic_json(OUT/'before_GT.json',dict(units=files,tasks=tasks,plan=file_sha(plan),gt=0,common_audits=len(common)))


def contract():
    base=np.array([[0,0,0],[1,1,0],[1,1,1]],bool)
    margins=np.array([[1.,2.,.1],[2.,2.,-1.],[-2.,-.5,-.8]],float)
    tracks=np.array([4,1,9])
    recent=np.zeros_like(base)
    old=np.array([.99,.03,.4,.01])
    a=pick(base,margins,tracks,2,'RAW',123,recent,old)
    b=pick(base,margins,tracks,2,'FEEDBACK',123,recent,old)
    assert a[0]==b[0] and a[0][2]
    h=pick(base,margins,tracks,3,'HARD',None,recent,old)
    assert h[0][3]<2 and h[1][3]<2 and len({v[0] for v in h})==3
    assert len(pick(base,margins,tracks,9,'RAW',None,recent,old))==9
    print('audits, type-specific priorities and exact payments: PASS',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('contract','launch','official','worker'))
    cli.add_argument('shard',nargs='?',type=int)
    a=cli.parse_args()
    if a.mode=='worker':
        work(a.shard)
    elif a.mode=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[a.mode]()
