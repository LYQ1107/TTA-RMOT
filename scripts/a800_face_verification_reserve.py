"""Find causal verification replacements in the already-paid frame clock."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np

from scripts.a800_face_earlier_witness import EDGE
from scripts.a800_face_linked_fovea import FPS, OUT as BASE
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME='face_verification_reserve_20261202'
OUT=BASE.parent/NAME


def segment_entries(obs):
    """The backward endpoint only uses observations already in the prefix."""
    active={}
    starts={}
    for frame,track in obs:
        prev,start=active.get(track,(-100,frame))
        if frame-prev>2:
            start=frame
        active[track]=frame,start
        starts[frame,track]=start
    return starts


def reserve(actions,observations,fps,cutoff=None):
    lag,deadline=round(.6*fps),round(2.4*fps)
    prefix=[(f,tr) for f,tr in observations if cutoff is None or f<=cutoff]
    starts=segment_entries(sorted(prefix))
    slots=replacements=0
    pending={}
    picks=[]
    profiles=Counter()
    for frame,batch_ in groupby(actions,key=lambda x:x['frame_id']):
        if cutoff is not None and frame>cutoff:
            break
        batch=list(batch_)
        in_this_batch={(a['query_id'],a['track_id']) for a in batch}
        pending={key:value for key,value in pending.items() if frame-value[0]<=deadline}
        updates=[]
        for item in batch:
            slots+=1
            address=(item['query_id'],item['track_id'])
            tr=address[1]
            assert (frame,tr) in starts
            ready=(frame-lag,tr) in starts and starts[frame,tr]<=frame-lag
            if ready:
                profiles['has_history']+=1
            else:
                profiles['donors']+=1
            can_spend=not ready and replacements<slots//10
            if can_spend:
                profiles['donor_with_budget']+=1
                options=[(t,key[0],key[1],source) for key,(t,source) in pending.items()
                         if key not in in_this_batch and frame-t>lag and (frame,key[1]) in starts
                         and starts[frame,key[1]]<=t and (frame-lag,key[1]) in starts]
                if options:
                    t,q,tr,source=min(options)
                    del pending[q,tr]
                    in_this_batch.add((q,tr))
                    replacements+=1
                    picks.append(dict(frame=frame,slot=slots,donor=list(address),review=[q,tr],
                                      observed=t,initial_slot=source,earliest_image=frame-lag))
                    continue
            if ready:
                updates.append((address,(frame,slots)))
        for address,value in updates:
            pending.setdefault(address,value)
        assert replacements<=slots//10
    profiles.update(slots=slots,reserved=replacements,kept=slots-replacements)
    return picks,profiles


def contract():
    queries=[dict(frame_id=10,query_id='q',track_id=1)]
    queries.extend(dict(frame_id=f,query_id=f'q{f}',track_id=f) for f in range(11,23))
    obs=[(f,1) for f in range(4,27)]+[(f,f) for f in range(11,23)]
    out,stats=reserve(queries,obs,10)
    assert stats['reserved']==1 and out[0]['frame']==19 and out[0]['observed']==10
    assert out[0]['earliest_image']>10
    assert reserve(queries,obs,10,18)[0]==[]
    assert reserve(queries,[(f,tr) for f,tr in obs if tr!=1 or f<=12 or f>=16],10)[0]==[]
    print('verified strict time, continuity, budget prefix and cutoff invariance',flush=True)


def unit(argument):
    guard=generation_guard()
    case,master=argument
    d,v,t=(case[k] for k in ('pair','evaluated_video','target'))
    folder=EDGE/'RSI'/d/v
    pin=folder/'sealed.json'
    assert master[str(folder)]==file_sha(pin)
    source=folder/'actions.json'
    receipt=read(pin)
    assert not receipt['GT_open_attempts'] and receipt['files']['actions.json']==file_sha(source)
    old=read(source)
    obs=subset_metadata(t,v)['videos'][v]['observations']
    schedule,stat=reserve(old,obs,FPS[t])
    mid=(min(f for f,_ in obs)+max(f for f,_ in obs))//2
    lhs,_=reserve(old,obs,FPS[t],mid)
    assert lhs==[a for a in schedule if a['frame']<=mid]
    assert len(old)==stat['slots'] and all(a['observed']<a['earliest_image']<a['frame'] for a in schedule)
    assert not guard
    path=OUT/d/(v+'.json')
    waits=[(a['frame']-a['observed'])/FPS[t] for a in schedule]
    atomic_json(path,dict(pair=d,video=v,source=file_sha(source),stats=stat,plan=schedule,
                          GT_open_attempts=0,prefix_end=mid))
    return d,v,str(path),file_sha(path),stat,waits


def main():
    contract()
    guard=generation_guard()
    source=EDGE/'full_before_eval.json'
    root=read(source)['units']
    cases=cohort('full')
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(unit,[(c,root) for c in cases]))
    assert len(rows)==148 and not guard
    summary=defaultdict(Counter)
    delays=defaultdict(list)
    for d,v,path,h,stat,wait in rows:
        summary[d].update(stat)
        summary[d]['video_count']+=1
        summary[d]['video_with_check']+=bool(wait)
        delays[d].extend(wait)
    coverage=read(PUBLIC/'face_linked_fovea_coverage_20261202.json')['stats']
    columns=('slots','donors','donor_with_budget','kept','reserved','video_with_check','video_count')
    direction=[]
    for d,stat in sorted(summary.items()):
        assert stat['slots']==coverage[d]['full']['addresses']
        wait=delays[d]
        direction.append([d,*[stat[k] for k in columns],100*stat['reserved']/stat['slots'],
                          float(np.min(wait)) if wait else '—',float(np.median(wait)) if wait else '—',
                          coverage[d]['full'].get('continuous_independent/2.4',0)])
    index=OUT/'before_GT.json'
    atomic_json(index,dict(plans={p:h for _,_,p,h,_,_ in rows},source=file_sha(source),GT_open_attempts=0))
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(index),root=str(index),directions=direction,
                 per_video={d+'/'+v:s for d,v,_,_,s,_ in rows},GT_open_attempts=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 同一预算和出场时钟内的独立复核排程',
        '148 个方向–视频全部完成。所有候选仍为原 MOT，借用当前槽给此前仍可见、早先有有效历史的同一表达和身份。'
        '每个初问最多预约一次，任一前缀的替换数不超过原调用数的 10%。每次复核的最早图像严格晚于初问。'
        '跟踪观测间隔超过 2 帧即停止传播。各视频半程截断后的排程逐项一致。',
        table(['方向','原槽','候选供给槽','有预算供给槽','保留原问','计划复核','有计划录像','总录像',
               '替换率 %','最早等待秒','中位等待秒','原自然独立且连续 2.4 秒'],direction),
        'CPU 计划不计作真实答案、HOTA 或加速。下一步是用固定共享图形协议在双方真实测量机会成本及后验的连贯性。',
        '[预登记](face_verification_reserve_protocol_20261202.md) · [机器表](face_verification_reserve_20261202.json)',
    ])+'\n')
    print(direction,flush=True)


if __name__=='__main__':
    main()
