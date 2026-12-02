"""Compute a row-coverage bound on the already frozen rebuttal clock."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts.a800_face_deferred_gaze import span_index
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_rebuttal_roster import OUT as EXPERIMENT, POSITIVE
from scripts.a800_face_causal_count_transport import load_unit
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, file_sha, generation_guard, read,
)

NAME='face_rebuttal_scope_20261202'
OUT=EXPERIMENT.parent/NAME


def prepare_unit(item):
    name,digest=item
    guard=generation_guard()
    path=Path(name)
    assert file_sha(path)==digest
    source=read(path)
    assert not source['GT_open_attempts'] and source['prefix']
    f,h=source['input']
    assert file_sha(Path(f))==h
    info=read(Path(f))
    d,v=info['direction'],info['video']
    _,target,md,qid,obs,base,_,_=load_unit(d,v,info['parent'])
    ttl=round(2.4*FPS[target])
    obs_index={(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
    frames=defaultdict(list)
    for f0,k0 in obs:
        frames[int(f0)].append(int(k0))
    journal=Path(info['journal'])
    assert file_sha(journal)==info['journal_sha']
    pos=defaultdict(list)
    reserved=defaultdict(set)
    for a in read(journal):
        t,q,k=a['frame_id'],qid[a['query_id']],a['track_id']
        if a['probability']>=POSITIVE:
            pos[q,k].append(t)
        reserved[t].add((q,k))
    for times in pos.values():
        times.sort()
    candidates=[]
    for slot in source['slots']:
        t,q,origin=slot['frame'],slot['q'],slot['tracks']['DONOR']
        pool=[]
        for k in frames[t]:
            i=obs_index.get((t-1,k))
            if i is None or not base[q,i] or (q,k) in reserved[t]:
                continue
            times=pos[q,k]
            pos_index=bisect_left(times,t)
            if pos_index and t-times[pos_index-1]<ttl:
                continue
            pool.append(k)
        assert len(pool)==slot['pool']
        candidates.append([t,q,origin,sorted(pool)])
    assert not guard
    dest=OUT/'plans'/d/(v+'.json')
    atomic_json(dest,dict(parent=[name,digest],clock=source['input'],target=target,video=v,case=d,
                          ordered_addresses=candidates,gt=0))
    return str(dest),file_sha(dest),len(candidates)


def prepare():
    now=perf_counter()
    parent=EXPERIMENT/'before_GT.json'
    r=read(parent)
    assert not r['gt']
    with ProcessPoolExecutor(10) as pool:
        units=list(pool.map(prepare_unit,r['plans'].items()))
    assert len(units)==148 and sum(x[2] for x in units)==14038
    atomic_json(OUT/'before_GT.json',dict(source=file_sha(parent),units={x[0]:x[1] for x in units},
                gt=0,wall=perf_counter()-now))
    print('all allowable negative query pools sealed',flush=True)


def evaluate_unit(item):
    from scripts.a800_face_proxy_risk import truth

    name,digest=item
    p=Path(name)
    assert file_sha(p)==digest
    r=read(p)
    assert not r['gt']
    d,v,t=r['case'],r['video'],r['target']
    ptr,h=r['clock']
    assert file_sha(Path(ptr))==h
    a=read(Path(ptr))
    _,_,md,ids,obs,base,_,_=load_unit(d,v,a['parent'])
    y=truth(md,t,v)
    index=span_index(obs)
    protected=defaultdict(list)
    for ev in read(Path(a['journal'])):
        if ev['probability']>=POSITIVE:
            protected[ids[ev['query_id']],ev['track_id']].append(ev['frame_id'])
    for times in protected.values():
        times.sort()
    ttl=round(2.4*FPS[t])
    touched=np.zeros_like(base)
    greedy=np.zeros_like(base)
    best=0
    slot_n=0
    use=0
    last=-1
    issued=set()
    for frame,q,donor,alternatives in r['ordered_addresses']:
        if frame!=last:
            issued.clear()
            last=frame
        current_best=0
        choose=None
        score=0
        for k in (donor,*alternatives):
            indexes=index[frame,k]
            if y[q,indexes[0]]:
                continue
            end=frame+ttl
            verify=protected[q,k]
            j=bisect_left(verify,frame)
            if j<len(verify):
                end=min(end,verify[j])
            selected=indexes[(obs[indexes,0]<end) & base[q,indexes]]
            misses=selected[~y[q,selected]]
            touched[q,misses]=True
            current_best=max(current_best,len(misses))
            new=selected[~greedy[q,selected]]
            value=len(new)-2*int(y[q,new].sum())
            if (q,k) not in issued and value>score:
                choose=k,new
                score=value
        best+=current_best
        slot_n+=int(current_best>0)
        if choose is not None:
            k,new=choose
            issued.add((q,k))
            greedy[q,new]=True
            use+=1
    false=int((base&~y).sum())
    union=int(touched.sum())
    false_greedy=int((greedy&~y).sum())
    assert false_greedy <= min(union,best) <= false
    return d,v,dict(calls=len(r['ordered_addresses']),affected_slots=slot_n,
           universe=false,union=union,sum_best=best,bound=min(union,best),greedy=false_greedy,
           greedy_lost=int((greedy&y).sum()),greedy_uses=use)


def report():
    now=perf_counter()
    master=OUT/'before_GT.json'
    s=read(master)
    assert not s['gt'] and len(s['units'])==148
    dut=read(PUBLIC/'face_rebuttal_roster_20261202.json')
    assert dut['plan']==s['source']
    with ProcessPoolExecutor(12) as pool:
        units=list(pool.map(evaluate_unit,s['units'].items()))
    all_rows={}
    for d in (*PAIRS,'ALL'):
        num=Counter()
        for a,_,b in units:
            if d in (a,'ALL'):
                num.update(b)
        nobs=num['universe']
        found=sum(r['events']['REBUTTAL']['false_removed'] for k,r in dut['detail'].items() if d in (k,'ALL'))
        assert found<=num['bound']
        all_rows[d]=dict(num,tested=found,scope_fraction=num['bound']/nobs,
                         tested_fraction=found/nobs,greedy_fraction=num['greedy']/nobs)
    now=perf_counter()-now
    atomic_json(PUBLIC/(NAME+'.json'),dict(results=all_rows,units=units,plan=file_sha(master),
               original=s['source'],cpu_plan=s['wall'],cpu_diagnostics=now))
    columns=['calls','affected_slots','universe','tested','union','sum_best','bound','greedy','greedy_lost',
             'greedy_uses','tested_fraction','scope_fraction']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 锁定时刻和句子的负例覆盖诊断',
        '全六方向，14,038 槽。逐条复现原候选池大小。事后 GT 用于判断所有候选地址的可删除行，'
        '不参与在线提议或阈值。宽松上界对应原时刻、原句、每槽一人、最长 2.4 秒与强肯定保护。'
        '各方向上界对视频分别求界后求和。',
        table(['方向',*columns],[[d,*[r[k] for k in columns]] for d,r in all_rows.items()]),
        f'CPU 生成与诊断 {s["wall"]:.2f} / {now:.2f} 秒。没有新增 VLM、GPU 数据或正式 HOTA。',
        '[预先登记](face_rebuttal_scope_protocol_20261202.md) · [机器结果](face_rebuttal_scope_20261202.json)',
    ])+'\n')
    print(all_rows['ALL'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('prepare','report'))
    globals()[cli.parse_args().phase]()
