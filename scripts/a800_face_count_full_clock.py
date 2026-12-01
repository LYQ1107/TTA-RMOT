"""Extrapolate support on the original real budget clock, with GT only in scoring."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_causal_count_transport import apply, clock_of, coverage, load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_generic_reassign import EDGE, OUT as SPORTS
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_spatial_count import adopted
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read

NAME='face_count_full_clock_20261202'
OUT=SPORTS.parent/NAME
MODES=('ANCHOR','CARRY','PER_LIST')
FIELDS=('added_true','lost_true','added_false','lost_false')


def prepare(entry):
    guard=generation_guard()
    (d,v),parent=entry
    m,t,md,ids,obs,base,cols,tracks=load_unit(d,v,parent)
    root=SPORTS/'FEEDBACK'/d/v if t=='SportsMOT' else EDGE/'RSI'/d/v
    source=root/'actions.json'
    pin=read(root/'sealed.json')
    assert not pin.get('gt',pin.get('GT_open_attempts')) and pin['files']['actions.json']==file_sha(source)
    saved=read(source)
    for row in saved:
        assert row['frame_id']>=max(row['causal_frames'])
    rows=[(row['frame_id'],row['query_id'],None) for row in saved]
    clock,_=clock_of(rows,ids,False)
    lag=round(2.4*FPS[t])
    full=coverage(clock,tracks,lag,None)
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    assert coverage(clock,tracks,lag,None,cut)==[x for x in full if x[1]<=cut]
    path=OUT/d/(v+'.json')
    assert not guard
    atomic_json(path,dict(direction=d,video=v,parent=parent,parent_sha=file_sha(Path(parent['folder'])/'predictions_seal.json'),
                          journal=str(source),journal_sha=pin['files']['actions.json'],calls=len(saved),
                          physical_lists=sum(len(set(a)) for a in clock.values()),coverage=full,
                          episodes=len(ids),GT_open_attempts=0))
    return str(path),file_sha(path)


def generate():
    guard=generation_guard()
    start=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        units=dict(pool.map(prepare,sorted(adopted().items())))
    leaves=[read(Path(p)) for p in units]
    calls=sum(x['calls'] for x in leaves)
    assert len(units)==148 and sum(x['episodes'] for x in leaves)==3506 and not guard
    assert calls==14038
    atomic_json(OUT/'before_GT.json',dict(units=units,calls=calls,episodes=3506,GT_open_attempts=0,
                                         wall=perf_counter()-start))
    print('sealed actual full teacher clock',calls,'queried slots',flush=True)


def score_unit(item):
    from scripts.a800_face_proxy_risk import truth

    name,sha=item
    path=Path(name)
    assert file_sha(path)==sha
    receipt=read(path)
    assert not receipt['GT_open_attempts']
    d,v=(receipt[k] for k in ('direction','video'))
    assert receipt['parent_sha']==file_sha(Path(receipt['parent']['folder'])/'predictions_seal.json')
    _,t,md,ids,obs,base,cols,_=load_unit(d,v,receipt['parent'])
    gold=truth(md,t,v)
    reach=np.zeros_like(base)
    events={}
    eligible=receipt['coverage']
    per_list=[]
    for q,t0,s,common,total in eligible:
        reach[q,cols[t0]]=True
        if s==t0:
            events[q,s]=int(gold[q,cols[s]].sum())
        per_list.append([q,t0,t0,1,1])
    result={}
    absolute={(q,f):int(gold[q,cols[f]].sum()) for q,f,_,_,_ in per_list}
    if eligible:
        native=native_scores(d,v,md)
        scenarios={'ANCHOR':(events,eligible,'NOW'), 'CARRY':(events,eligible,'RESIDUAL'),
                   'PER_LIST':(absolute,per_list,'NOW')}
        for key,(used,window,method) in scenarios.items():
            adjustment=apply(base,native,cols,obs,used,window,method)
            select=adjustment&~base
            remove=base&~adjustment
            result[key]=[int((select&gold).sum()),int((remove&gold).sum()),
                         int((select&~gold).sum()),int((remove&~gold).sum())]
            assert not (((select|remove)&~reach).any())
    assert len(events)==receipt['physical_lists']
    return d,v,Counter(slots=receipt['calls'],lists=len(events),reached=len(eligible),candidate_rows=int(reach.sum()),
              base_missed=int((gold&~base).sum()),base_false=int((~gold&base).sum()),
              touched_missed=int((reach&gold&~base).sum()),touched_false=int((reach&~gold&base).sum())),result


def evaluate():
    p=OUT/'before_GT.json'
    root=read(p)
    assert root['calls']==14038 and len(root['units'])==148 and not root['GT_open_attempts']
    start=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        rows=list(pool.map(score_unit,root['units'].items()))
    physical=defaultdict(Counter)
    stats=defaultdict(lambda:np.zeros(len(FIELDS),int))
    for d,v,z,group in rows:
        for label in (d,'合计'):
            physical[label].update(z)
            for method,x in group.items():
                stats[label,method]+=x
    keys=['slots','lists','reached','candidate_rows','base_missed','base_false','touched_missed','touched_false']
    scope=[[d,*[h[k] for k in keys],h['touched_missed']/max(1,h['base_missed']),h['touched_false']/max(1,h['base_false'])]
           for d,h in sorted(physical.items())]
    effects=[[d,m,*a.tolist(),int(a[0]-a[1]),int(a[0]-a[1]-a[2]+a[3])] for (d,m),a in sorted(stats.items())]
    sec=perf_counter()-start
    atomic_json(PUBLIC/(NAME+'.json'),dict(scope=scope,scope_fields=keys,candidate_effects=effects,replay_fields=FIELDS,
        per_video=rows,seal=file_sha(p),no_GT_generation=True,wall=root['wall'],diagnosis_wall=sec))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 14,038 个原问答槽的可修候选范围',
        '全 148 方向–视频、3,506 表达。只复用已封存时钟，并对同一帧–表达合并重复槽。'
        '原分片跟踪、候选和 ID 完全固定。计算并封存覆盖之前，目标 GT 打开 0 次。',
        table(['方向','物理旧问','可一次计数的列表','时间覆盖列表','范围内候选','基线候选漏选','基线候选误选','可触漏选',
               '可触误选','漏选可触比例','误选可触比例'],scope),
        '## 名单人数理想先验的离线归因',
        'ANCHOR 只在问答时刻设置正确人数。CARRY 仅观察这些人数，并用已登记残差往后传。'
        'PER_LIST 对每个覆盖列表有理想人数。原名单/冻结源排序相同。三项全部使用官方固定匹配作 ORACLE 诊断。',
        table(['方向','方法','新增真','损失真','新增误选','去掉误选','净真恢复','净修正候选'],effects),
        f'生成 {root["wall"]:.2f} 秒，独立诊断 {sec:.2f} 秒。新增教师和 GPU 均为 0。'
        '诊断以固定候选行计数，不能直接换算为 HOTA；实际付费计数和新端到端速度仍需实测。',
        '[预登记](face_count_full_clock_protocol_20261202.md) · [机器表](face_count_full_clock_20261202.json)',
    ])+'\n')
    print([x for x in scope+effects if x[0]=='合计'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
