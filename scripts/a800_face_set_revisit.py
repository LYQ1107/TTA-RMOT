"""Estimate opportunities to re-inspect a paid disagreement on an uninterrupted identity."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit
from flex_uda.a100.mechanism import metadata,margin_bank,PAIRS,generation_guard
from scripts.a800_face_set_online import OUT as FULL,read,file_sha,atomic_json,cases
from scripts.a800_face_measurement_tables import table,PUBLIC

OUT=FULL.parent/'face_set_revisit_20261201'


def generate(c):
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video'];src,target=PAIRS[p]
    d=FULL/'RECURSIVE'/p/v
    assert file_sha(d/'forecasts.json')==read(d/'sealed.json')['files']['forecasts.json']
    steps={s['frame']:s['forecasts'] for s in read(d/'forecasts.json')}
    md=metadata(target)
    obs=np.asarray(md['videos'][v]['observations'])
    starts=np.array([q['start'] for q in md['episodes'] if q['video_id']==v])
    native=margin_bank(target,src)
    by=defaultdict(list)
    for i,(t,tr) in enumerate(obs):by[int(t)].append((int(tr),i))
    watch={};prev=None;proposed=[];natural=[]
    for t,entries in sorted(by.items()):
        if prev!=t-1:watch.clear()
        prev=t
        ix=dict(entries)
        valid={}
        for (q,tr),z in watch.items():
            if tr not in ix:continue
            prob=float(expit(float(native[starts[q]+ix[tr]])))
            if (prob>.5)==(z['teacher']>.5):continue
            valid[q,tr]=dict(z,current=prob)
        watch=valid
        if t not in steps:continue
        batch=steps[t]
        paid=[(r['q'],r['track']) for r in batch]
        used=set(paid[:-1])
        options=[k for k,z in watch.items() if k not in used and not z['spent']]
        if options:
            q,tr=min(options,key=lambda k:(-abs(watch[k]['teacher']-watch[k]['current']),*k))
            rec=dict(watch[q,tr],frame=t,query=q,track=tr,original_last=paid[-1]==(q,tr))
            assert rec['first_frame']<t
            proposed.append(rec);watch[q,tr]['spent']=True
        for r,k in zip(batch,paid):
            if k in watch:
                z=watch[k]
                natural.append(dict(first=z['first_frame'],frame=t,query=k[0],track=k[1],
                                    previous_teacher=z['teacher'],native=z['current'],answer=r['answer']))
            prob=r['source'];answer=r['answer']
            expected=expit(float(native[starts[k[0]]+ix[k[1]]]))
            assert abs(prob-expected)<2e-8
            if answer!=.5 and (prob>.5)!=(answer>.5):
                watch[k]=dict(teacher=answer,first_frame=t,spent=False)
            else:watch.pop(k,None)
    assert not guard
    path=OUT/p/(v+'.json')
    atomic_json(path,dict(proposals=proposed,natural=natural,batches=len(steps),calls=sum(map(len,steps.values())),
                          source=file_sha(d/'forecasts.json'),GT_open_attempts=0))
    return str(path),file_sha(path)


def evaluate(file):
    from scripts.a800_face_delayed_diagnose import Truth
    d=Path(file);p,v=d.parent.name,d.stem
    truth=Truth(PAIRS[p][1],v);rec=read(d)
    counts=Counter(batches=rec['batches'],calls=rec['calls'],offered=len(rec['proposals']),natural=len(rec['natural']))
    for s in rec['proposals']:
        gt=s['track'] in truth.matches(s['query'],s['frame'])
        counts['kept_old_slot']+=s['original_last']
        counts['teacher_correct']+=(s['teacher']>.5)==gt
        counts['student_correct']+=(s['current']>.5)==gt
    for s in rec['natural']:
        counts['old_teacher_loss']+=(s['answer']-s['previous_teacher'])**2
        counts['source_loss']+=(s['answer']-s['native'])**2
    assert counts['teacher_correct']+counts['student_correct']==counts['offered']
    return p,v,counts


def main():
    batch=cases()
    with ProcessPoolExecutor(6) as workers:seals=dict(workers.map(generate,batch))
    assert len(seals)==148 and all(file_sha(Path(f))==h for f,h in seals.items())
    atomic_json(OUT/'before_GT.json',seals)
    agg=defaultdict(Counter);units={}
    with ProcessPoolExecutor(6) as workers:
        for p,v,count in workers.map(evaluate,seals):
            agg[p].update(count);units[p+'/'+v]=dict(count)
    rows=[]
    for p in PAIRS:
        a=agg[p]
        brier=[a[k]/a['natural'] if a['natural'] else '—' for k in ('old_teacher_loss','source_loss')]
        rows.append([p,a['calls'],a['batches'],a['offered'],a['kept_old_slot'],a['teacher_correct'],a['student_correct'],a['natural'],*brier])
    atomic_json(PUBLIC/'face_set_revisit_20261201.json',dict(summary=agg,units=units,seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_set_revisit_20261201.md').write_text('# 同一物理身份的第二次注视机会\n\n'+table(
        ['方向','已付样本','付费批','可预约批','已是原末槽','旧教师判对','当前源模型判对','自然复核样本','旧教师预测下一回答 Brier','源模型预测下一回答 Brier'],rows)+
        '\n\n每个预约来自更早一帧的真实教师回答。阅览当前 GT 之前，已封存完整 148 个单元的预约。教师与学生在预约时的二元决策相反，因此两列正确数之和等于预约数。只有原轨迹上自然再次提问才有真实第二回答；预约数不能计为新调用，表中没有重新选题后的 HOTA。[预注册](face_set_revisit_protocol_20261201.md)\n')
    print(rows,flush=True)


if __name__=='__main__':main()
