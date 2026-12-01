"""Measure when the same paid clock can verify an unconfirmed Dance query."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_dance_early_presence import DIRECTIONS, OUT as PRESENCE
from scripts.a800_face_generic_reassign import EDGE
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME='face_dance_reallocation_capacity_20261202'
OUT=PRESENCE.parent/NAME


def opportunities(old, ids):
    by=defaultdict(list)
    for rec in old:
        by[rec['frame_id']].append(rec)
    latest=defaultdict(dict)
    for f,batch in sorted(by.items()):
        active={q for q,a in latest.items() if any(p>.5 for p in a.values())}
        allocated={r['query_id'] for r in batch}
        closed=[q for q in ids if q not in active|allocated]
        removable=[r for r in batch if r['query_id'] in active]
        if removable and closed:
            yield dict(frame=f,open=len(active),candidates=closed,
                       offered=len(removable),never=len([q for q in closed if q not in latest]),
                       duplicated=sum(r['track_id'] in latest[r['query_id']] for r in removable))
        for a in batch:
            latest[a['query_id']][a['track_id']]=a['probability']


def unit(case):
    g=generation_guard()
    d,v=case['pair'],case['evaluated_video']
    md=subset_metadata('Dance',v)
    ids=[a['expression_id'] for a in md['episodes']]
    previous=EDGE/'RSI'/d/v/'actions.json'
    prior=read(previous.with_name('sealed.json'))
    assert not prior['GT_open_attempts'] and file_sha(previous)==prior['files']['actions.json']
    actions=read(previous)
    pre=read(PRESENCE/d/v/'sealed.json')
    assert pre['source']==file_sha(previous) and not pre['gt']
    assert all(max(x['causal_frames'])<=x['frame_id'] for x in actions)
    found=list(opportunities(actions,ids))
    o=np.asarray(md['videos'][v]['observations'])
    cutoff=int((o[:,0].min()+o[:,0].max())//2)
    assert list(opportunities([x for x in actions if x['frame_id']<=cutoff],ids))==[x for x in found if x['frame']<=cutoff]
    assert not g
    f=OUT/d/(v+'.json')
    atomic_json(f,dict(queries=ids,opportunities=found,ever=pre['status'],calls=len(actions),gt=0))
    return str(f),file_sha(f)


def generate():
    panel=[c for c in cohort('full') if c['pair'] in DIRECTIONS]
    assert len(panel)==50
    with ProcessPoolExecutor(8) as p:
        verified=dict(p.map(unit,panel))
    atomic_json(OUT/'before_GT.json',dict(units=verified,gt=0))


def diagnose():
    from scripts.a800_face_proxy_risk import truth
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt

    p=OUT/'before_GT.json'
    z=read(p)
    assert not z['gt'] and len(z['units'])==50
    working=defaultdict(Counter)
    g={}
    for fn,h in z['units'].items():
        f=Path(fn)
        assert file_sha(f)==h
        row=read(f)
        assert not row['gt']
        v,d=f.stem,f.parent.name
        if v not in g:
            md=subset_metadata('Dance',v)
            y=truth(md,'Dance',v)
            valid=[bool(load_eval_gt(gt_root('Dance'),v,q)) for q in row['queries']]
            g[v]=(np.asarray(md['videos'][v]['observations']),y,valid)
        obs,y,present=g[v]
        qidx={q:j for j,q in enumerate(row['queries'])}
        missing={i for i,(good,decision) in enumerate(zip(present,row['ever'],strict=True)) if good and decision<2}
        up=set()
        n=working[d]
        n.update(calls=row['calls'],closed_true=len(missing))
        start=int(obs[:,0].min())
        for event in row['opportunities']:
            q={qidx[x] for x in event['candidates']} & missing
            f=event['frame']
            viable={x for x in q if np.any(y[x,obs[:,0]==f])}
            up.update(viable)
            n.update(frames=1,early=int(f<start+20),offered=event['offered'],repeat=event['duplicated'],
                     with_novel_query=int(event['never']>0),true_closed_candidates=len(viable),
                     with_closed_match=int(bool(viable)))
        n.update(reachable_closed_true=len(up))
    fields=('calls','frames','early','offered','repeat','with_novel_query','closed_true','reachable_closed_true','with_closed_match')
    rows=[[d,*[c[k] for k in fields]] for d,c in sorted(working.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=rows,counts=working,seal=file_sha(p)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 在原时钟上改问未确认的 Dance 表达',
        '离线容量诊断。固定两个方向各 25 视频的原始付费顺序。每个批开始时仅看过去回答。'
        '有已获肯定句子的原槽可腾给仍未确认且没在本批询问的句子。候选不需要另取未来图像。'
        '全部可替换地址先封存，再查同帧固定候选里是否存在真实匹配。',
        table(['方向','原问','可改问的帧','第一秒内','符合的原槽','其中已问过同一对','有未问句的帧',
               '始终未确认的正句','其中至少有一次可补问','有可补问真匹配的帧'],rows),
        '最后三列是真值诊断的上限，不能推算实际准确率。两组问答的未来状态可能因改问变化。'
        '这里只对原轨迹与原回答历史做容量检查，新增教师和 GPU 调用均为 0。',
    ))+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('generate','diagnose'))
    globals()[p.parse_args().phase]()
