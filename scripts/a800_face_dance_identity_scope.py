"""Measure how far one verified Dance identity may affect the current query roster."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_dance_early_presence import DIRECTIONS, NAME as CURRENT, OUT as PARENT
from scripts.a800_face_generic_reassign import EDGE
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_team_six_direction import NAME as SIX
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, official_part, read,
    seal_mask, subset_metadata, verify_predictions,
)

NAME='face_dance_identity_scope_20261202'
OUT=PARENT.parent/NAME
ARMS=('WITNESS_ONLY','VISIBLE_SCOPE')


def scope(base,obs,answers):
    truth=np.zeros_like(base)
    ordered=np.argsort(obs[:,1],kind='stable')
    spans=np.split(ordered,1+np.flatnonzero(np.diff(obs[ordered,1])))
    locations={int(obs[x[0],1]):x[np.argsort(obs[x,0])] for x in spans}
    for (q,tr),a in answers.items():
        if tr not in locations:
            continue
        j=locations[tr]
        frame=np.asarray([p[0] for p in a])
        vote=np.asarray([p[1] for p in a])
        t=np.searchsorted(frame,obs[j,0],side='right')-1
        known=t>=0
        truth[q,j[known]]=vote[t[known]]>.5
    assert not np.any(truth&~base)
    visible=np.zeros_like(truth)
    by=defaultdict(list)
    for i,f in enumerate(obs[:,0]):
        by[int(f)].append(i)
    for j in by.values():
        visible[:,j]=truth[:,j].any(1)[:,None]
    full=np.where(visible,truth,base)
    assert not np.any(full&~base)
    return (truth,full),dict(anchors=int(truth.sum()),visible_slots=int(visible.sum()),
                           removed_when_visible=int((base&visible&~truth).sum()),
                           retained_fallback=int((base&~visible).sum()))


def contract():
    z=np.ones((1,6),dtype=bool)
    o=np.array([[1,1],[1,2],[2,1],[2,2],[3,2],[3,3]])
    a={(0,1):[(1,.9),(2,.5)],(0,3):[(3,.1)]}
    out,info=scope(z,o,a)
    np.testing.assert_array_equal(out[0][0],[True,False,False,False,False,False])
    np.testing.assert_array_equal(out[1][0],[True,False,True,True,True,True])
    assert info['anchors']==1 and info['retained_fallback']==4
    short,_=scope(z[:,:2],o[:2],{k:[p for p in v if p[0]<=1] for k,v in a.items() if k[1]==1})
    np.testing.assert_array_equal(short[1],out[1][:,:2])


def unit(c):
    g=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    old=PARENT/d/v
    r=read(old/'sealed.json')
    h=file_sha(old/'sealed.json')
    assert not r['gt'] and read(PARENT/'before_GT.json')['units'][str(old)]==h
    f=EDGE/'RSI'/d/v/'actions.json'
    assert r['source']==file_sha(f)
    task=next(u for u in r['tasks'] if u['method']=='AFFIRMATIVE')
    md=subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    ids={x['expression_id']:i for i,x in enumerate(md['episodes'])}
    base=mask_from_seal(Path(task['folder']),md)
    calls=defaultdict(list)
    records=read(f)
    assert len(records)==r['calls']
    for a in records:
        assert max(a['causal_frames'])<=a['frame_id']
        calls[ids[a['query_id']],a['track_id']].append((a['frame_id'],a['probability']))
    assert all(all(x[0]<y[0] for x,y in zip(a,a[1:])) for a in calls.values())
    at=perf_counter()
    got,stats=scope(base,obs,calls)
    elapsed=perf_counter()-at
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    selected=obs[:,0]<=cut
    history={k:[p for p in a if p[0]<=cut] for k,a in calls.items() if a[0][0]<=cut}
    partial,_=scope(base[:,selected],obs[selected],history)
    output=OUT/d/v
    tasks=[]
    for arm,mask,clipped in zip(ARMS,got,partial,strict=True):
        np.testing.assert_array_equal(mask[:,selected],clipped)
        destination=output/arm
        seal_mask(destination,md,mask.ravel(),target='Dance',model=PAIRS[d][0],method=arm,GT_open_attempts=len(g))
        verify_predictions(destination)
        tasks.append(dict(pair=d,video=v,folder=str(destination),method=arm))
    assert not g
    atomic_json(output/'sealed.json',dict(gt=0,source=h,tasks=tasks,baseline=dict(task,method='BASE'),
        stats=stats,CPU_seconds=elapsed,calls=len(records),
        seals={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    return str(output),file_sha(output/'sealed.json'),tasks


def generate():
    contract()
    cases=[c for c in cohort('full') if c['pair'] in DIRECTIONS]
    assert len(cases)==50
    with ProcessPoolExecutor(12) as pool:
        results=list(pool.map(unit,cases))
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in results},
        tasks=[t for _,_,ts in results for t in ts],source=file_sha(PARENT/'before_GT.json')))


def report():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_proxy_risk import truth
    from scripts.analyze_pf_full_offline import load_eval_gt

    p=OUT/'before_GT.json'
    g=read(p)
    assert not g['gt'] and read(OUT/'official.json')['seal']==file_sha(p)
    assert g['source']==file_sha(PARENT/'before_GT.json')
    directions=defaultdict(dict)
    summary=defaultdict(Counter)
    references={}
    money=defaultdict(Counter)
    for name,h in g['units'].items():
        f=Path(name)
        assert file_sha(f/'sealed.json')==h
        ledger=read(f/'sealed.json')
        d,v=f.parts[-2:]
        assert ledger['source']==file_sha(PARENT/d/v/'sealed.json')
        assert all(file_sha(Path(t['folder'])/'predictions_seal.json')==ledger['seals'][t['method']] for t in ledger['tasks'])
        md=subset_metadata('Dance',v)
        if v not in references:
            references[v]=(np.array([bool(load_eval_gt(gt_root('Dance'),v,r['expression_id'])) for r in md['episodes']]),
                           truth(md,'Dance',v))
        present,y=references[v]
        t={u['method']:u for u in [ledger['baseline'],*ledger['tasks']]}
        directions[d][v]=t
        money[d].update(calls=ledger['calls'],CPU_seconds=ledger['CPU_seconds'],**ledger['stats'])
        for m,task in t.items():
            mask=mask_from_seal(Path(task['folder']),md)
            summary[d,m].update(present=int(present.sum()),emitted_true=int((mask.any(1)&present).sum()),
                emitted_empty=int((mask.any(1)&~present).sum()),empty_rows=int(mask[~present].sum()),
                matched=int((mask&y).sum()),unmatched=int((mask&~y).sum()))
    rows,groups,passes=[],[],{}
    data={}
    old=read(PUBLIC/(CURRENT+'.json'))
    baselines={r[0]:r for r in old['full']}
    for d,b in sorted(directions.items()):
        assert len(b)==25 and money[d]['calls']==883
        stat={v:{m:official([x]) for m,x in z.items()} for v,z in b.items()}
        ref=summary[d,'BASE']['emitted_true']
        data[d]={}
        for m in ('BASE',*ARMS):
            result=metrics([b[v][m] for v in b])
            move=intervals(stat,m,'BASE',False)
            if m=='BASE':
                assert abs(result['HOTA']-baselines[d][2])<1e-10
            recorded=summary[d,m]
            assert recorded['present']==40
            rows.append([d,m,*[result[key] for key in ('HOTA','DetA','AssA','IDF1')],move['delta'],ci(move['ci95'])])
            groups.append([d,m,*[recorded[k] for k in ('emitted_true','emitted_empty','empty_rows','matched','unmatched')]])
            if m=='VISIBLE_SCOPE':
                passes[d]=move['delta']>=.25 and move['ci95'][0]>0 and recorded['emitted_true']>=ref-2
            data[d][m]=dict(metrics=result,change=move)
    combined=[]
    if all(passes.values()):
        team=read(PUBLIC/(SIX+'.json'))['six_direction_sources']
        quantities=Counter()
        for d,tasks in sorted(team.items()):
            if d in DIRECTIONS:
                tasks=[t['VISIBLE_SCOPE'] for t in directions[d].values()]
            quantities.update(videos=len(tasks),queries=sum(read(Path(t['folder'])/'predictions_seal.json')['episode_count'] for t in tasks))
            a=metrics(tasks)['HOTA']
            old=baselines[d]
            combined.append([d,a,old[2],a-old[2],old[4],a-old[4],old[6],a-old[6],old[8],a-old[8]])
        assert quantities=={'videos':148,'queries':3506}
        combined.append(['六方向等权',*np.asarray([r[1:] for r in combined]).mean(0).tolist()])
    atomic_json(PUBLIC/(NAME+'.json'),dict(source=file_sha(p),data=data,passed=passes,combined=combined,coverage=groups,
                                         costs=money,gt=0))
    parts=[
        '# Dance 把确认缩小到可见身份',
        '两个方向各 25 视频、425 表达，保持已封存的每向 883 次教师回答。'
        'WITNESS_ONLY 只输出真实核对且最近答复肯定的可见身份。VISIBLE_SCOPE 在这些身份可见时约束原判断，'
        '失去全部见证时沿用旧 AFFIRMATIVE 判断。所有候选、视图、轨迹号保持不变。'
        '新增 VLM 调用与生成 GT 打开为零，半段因果前缀逐行一致。',
        f'六向组合作为更新候选的门槛{"两向均通过" if all(passes.values()) else "未一起通过"}。',
        table(['方向','策略','HOTA','DetA','AssA','IDF1','HOTA差','95%原录像区间'],rows),
        table(['方向','策略','有目标表达有输出','空表达有输出','空表达预测行','固定候选匹配行','固定候选未匹配行'],groups),
        table(['方向','已付费问答','CPU累计秒','见证行','删除可见见证之外的行','无见证时保留的行'],
              [[d,m['calls'],m['CPU_seconds'],m['anchors'],m['removed_when_visible'],m['retained_fallback']] for d,m in sorted(money.items())]),
        '生成后标签仅进入独立计量。没有由这轮统计选择的阈值。所有序列为 DEV。沿用历史问答预算，没有测量新硬件冷启动加速。',
        '[预登记](face_dance_identity_scope_protocol_20261202.md)',
    ]
    if combined:
        parts.append(table(['方向','新HOTA','原HOTA','增量','同调用最强','差值','满单框','差值','满预算最强','差值'],combined))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(parts)+'\n')
    print(rows,passes,combined,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('contract','generate','evaluate','report'))
    z=parser.parse_args().phase
    if z=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[z]()
