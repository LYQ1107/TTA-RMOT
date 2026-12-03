"""Compare immutable earlier teacher replies and causal source forecasts on repeat visits."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_causal_association_gain as association

NAME='face_association_feedback_audit_20261203'
archive,gaze=association.archive,association.gaze
read,write,sha=association.read,association.write,association.sha
OUT=association.OUT.with_name(NAME)
PUBLIC=association.PUBLIC
ARMS=('SOURCE_NOW','SOURCE_HISTORY','TEACHER_PREVIOUS','TEACHER_DECAYED')
COHORTS=('FIRST','CONTIGUOUS_REPEAT','REAPPEARING_REPEAT')


def forecasts(obs,margin,paid,fps):
    events=defaultdict(list)
    for f,q,tr,*_,y in paid:
        events[f].append((q,tr,y))
    c=association.ProbabilityCalibration()
    prior={}
    clock=-2
    arrived={}
    recent={}
    out=[]
    decay=2**(-1/fps)
    for frame,cols in gaze.by_frame(obs).items():
        src=expit(margin[:,cols].astype(float))
        p=c.probability(src)
        pos={int(obs[j,1]):i for i,j in enumerate(cols)}
        previous=prior if clock==frame-1 else {}
        update={}
        past=np.empty_like(p)
        for tr,j in pos.items():
            total,count,entry=previous.get(tr,(0.,0.,frame))
            if count>0:
                past[:,j]=total/count
            else:
                past[:,j]=p[:,j]
            update[tr]=(decay*total+p[:,j],decay*count+1.,entry)
        for q,tr,y in events.get(frame,()):
            j=pos[tr]
            raw=[float(p[q,j]),float(past[q,j])]
            earlier=arrived.get((q,tr))
            kind=0
            since=None
            if earlier is not None:
                time,r=earlier
                kind=1 if time>=update[tr][2] else 2
                since=int(frame-time)
                w=2**(-since/fps)
                raw.extend([r,float(p[q,j]+w*(r-p[q,j]))])
            else:
                raw.extend([None,None])
            out.append([int(frame),q,tr,int(cols[j]),kind,since,y,*raw])
        for q,tr,y in events.get(frame,()):
            if (q,tr) not in arrived:
                c.observe(src[q,pos[tr]],y)
            arrived[q,tr]=(frame,y)
        prior=update
        clock=frame
    assert len(out)==len([x for x in paid if x[0]<=int(obs[-1,0])])
    return out


def generate_one(item):
    guard=gaze.generation_guard()
    f,pin=item
    path=Path(f)
    assert sha(path)==pin
    r=read(path)
    assert not r['GT_open_attempts']
    d,v,_,target,md,obs,base,scores=archive.bank(r['unit'])
    result=forecasts(obs,scores,r['paid'],archive.FPS[target])
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    short=obs[:,0]<=cut
    assert forecasts(obs[short],scores[:,short],r['paid'],archive.FPS[target])==[x for x in result if x[0]<=cut]
    assert not guard
    f=OUT/d/v/'forecasts.json'
    write(f,dict(direction=d,video=v,target=target,events=result,source=pin,GT_open_attempts=0))
    return str(f),sha(f)


def generate():
    guard=gaze.generation_guard()
    p=archive.OUT/'before_GT.json'
    before=read(p)
    assert not before['GT_open_attempts']
    assert all(sha(Path(v))==h for v,h in before['margin_hashes'].items())
    t=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        records=dict(pool.map(generate_one,before['plans'].items()))
    assert len(records)==148 and not guard
    total=sum(len(read(Path(v))['events']) for v in records)
    assert total==14038
    write(OUT/'before_GT.json',dict(records=records,source=sha(p),addresses=total,seconds=perf_counter()-t,GT_open_attempts=0))


def measure(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin=item
    f=Path(path)
    assert sha(f)==pin
    r=read(f)
    assert not r['GT_open_attempts']
    md=gaze.subset_metadata(r['target'],r['video'])
    y=truth(md,r['target'],r['video'])
    summary={}
    for kind,mode in enumerate(COHORTS):
        rows=[a for a in r['events'] if a[4]==kind]
        z=defaultdict(float)
        for frame,q,tr,col,_,lag,teacher,*variables in rows:
            value=y[q,col]
            for a,p in zip(ARMS,variables,strict=True):
                if p is not None:
                    z[a+'_teacher']+=(p-teacher)**2
                    z[a+'_gt']+=(p-value)**2
            if lag is not None:
                z['lag_sum']+=lag
        summary[mode]=dict(n=len(rows),queries=len({r[1] for r in rows}),tracks=len({r[2] for r in rows}),scores=dict(z))
    return r['direction'],r['video'],summary


def evaluate():
    p=OUT/'before_GT.json'
    m=read(p)
    assert not m['GT_open_attempts'] and m['source']==sha(archive.OUT/'before_GT.json')
    with ProcessPoolExecutor(10) as pool:
        videos=list(pool.map(measure,m['records'].items()))
    result={}
    table=[]
    for d in gaze.PAIRS:
        result[d]={}
        for mode in COHORTS:
            s=Counter()
            n,qs,ts=0,0,0
            for direction,_,z in videos:
                if direction==d:
                    row=z[mode]
                    s.update(row['scores'])
                    n+=row['n']
                    qs+=row['queries']
                    ts+=row['tracks']
            scored={k:v/n for k,v in s.items()} if n else {}
            result[d][mode]=dict(n=n,queries=qs,tracks=ts,scored=scored)
            vals=[scored.get(a+'_'+label,'—') for label in ('teacher','gt') for a in ARMS]
            table.append([d,mode,n,*vals])
    values=dict(source=sha(p),results=result,videos=videos,teacher_calls=0,GT_open_attempts=0)
    write(PUBLIC/(NAME+'.json'),values)
    labels=['方向','问答范围','答复数','当前源/教师','旧源/教师','上次答复/教师','衰减答复/教师',
            '当前源/GT','旧源/GT','上次答复/GT','衰减答复/GT']
    doc=['# 过去的真实教师答复与过去源分数',
         '148 个方向–视频，14,038 个原付费地址。预测先封存，独立进程才读 GT。下表为平方误差，越低越好。',
         association.fair.table(labels,table),
         '首问、连续轨迹内复问、断帧后复问分别汇总。旧答复只在重复访视有效。'
         '该对照的地址受主动选题影响，描述的是已访问候选，直接读 GT 的行仅作离线诊断。',
         f'[预登记]({NAME}_PROTOCOL.md) · [逐视频与支持数]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('RESULT',table,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
