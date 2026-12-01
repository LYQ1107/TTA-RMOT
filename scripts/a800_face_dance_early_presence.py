"""Compare two causal sources of query activation under one sealed Dance transcript."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_dance_exclusive_pixels import DIRECTIONS
from scripts.a800_face_generic_reassign_report import NAME as FAIR
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_team_six_direction import NAME as PARENT, OUT as PARENT_RUN
from scripts.a800_face_track_allocation import (
    OUT as ROSTER, PAIRS, atomic_json, cohort, file_sha, generation_guard,
    official_part, read, seal_mask, subset_metadata, verify_predictions,
)
from scripts.a800_face_generic_reassign import EDGE

NAME='face_dance_early_presence_20261202'
OUT=PARENT_RUN.parent/NAME
ARMS=('BASE','SEEN','AFFIRMATIVE','TWO_NEG')


def gate(mask, obs, events):
    by=defaultdict(list)
    for j,f in enumerate(obs[:,0]):
        by[int(f)].append(j)
    values=defaultdict(dict)
    counters=np.zeros((len(mask),2),dtype=int)
    result={m:mask.copy() for m in ARMS[1:]}
    ever=np.zeros(len(mask),bool)
    for f,j in sorted(by.items()):
        for q,tr,p in events.get(f,()):
            prior=values[q].get(tr)
            values[q][tr]=p
            counters[q] += [int(p>.5)-int(prior is not None and prior>.5),
                            int(p<.5)-int(prior is not None and prior<.5)]
            ever[q] |= p>.5
        seen=np.fromiter((bool(values[q]) for q in range(len(mask))),bool,count=len(mask))
        active=counters[:,0]>0
        certain_no=(~active)&(counters[:,1]>=2)&(counters[:,1]==np.array([len(values[q]) for q in range(len(mask))]))
        for arm,keep in zip(ARMS[1:],(seen,active,~certain_no),strict=True):
            result[arm][:,j] &= keep[:,None]
    labels=np.array([2 if ever[q] else 1 if values[q] else 0 for q in range(len(mask))])
    return result,labels


def contract():
    base=np.ones((2,6),bool)
    obs=np.array([[f,t] for f in (1,2,3) for t in (3,7)])
    events={1:[(0,3,.7)],2:[(0,3,.1),(0,7,.1)],3:[(0,7,.8)]}
    z,seen=gate(base,obs,events)
    np.testing.assert_array_equal(z['AFFIRMATIVE'][0], [1,1,0,0,1,1])
    np.testing.assert_array_equal(z['AFFIRMATIVE'][1], [0]*6)
    np.testing.assert_array_equal(z['TWO_NEG'][0], [1,1,0,0,1,1])
    np.testing.assert_array_equal(z['TWO_NEG'][1], [1]*6)
    np.testing.assert_array_equal(seen,[2,0])


def unit(c):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    md=subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    old=ROSTER/'live'/d/v
    par=read(old/'sealed.json')
    assert not par['gt'] and file_sha(old/'sealed.json')==read(ROSTER/'before_GT.json')['units'][str(old)]
    base=mask_from_seal(old/'LAST',md)
    path=EDGE/'RSI'/d/v/'actions.json'
    seal=read(path.with_name('sealed.json'))
    assert not seal['GT_open_attempts'] and file_sha(path)==seal['files']['actions.json']
    acts=read(path)
    assert len(acts)==par['paid']
    qids={a['expression_id']:i for i,a in enumerate(md['episodes'])}
    events=defaultdict(list)
    for a in acts:
        assert max(a['causal_frames'])<=a['frame_id']
        events[a['frame_id']].append((qids[a['query_id']],a['track_id'],a['probability']))
    start=perf_counter()
    decoded,seen=gate(base,obs,events)
    elapsed=perf_counter()-start
    cut=obs[:,0]<=(obs[:,0].min()+obs[:,0].max())//2
    short,_=gate(base[:,cut],obs[cut],events)
    root=OUT/d/v
    tasks=[]
    for m,a in decoded.items():
        assert not (a & ~base).any()
        np.testing.assert_array_equal(a[:,cut],short[m])
        dst=root/m
        seal_mask(dst,md,a.ravel(),target='Dance',model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dst)
        tasks.append(dict(pair=d,video=v,folder=str(dst),method=m))
    was=next(dict(t,method='BASE') for t in par['tasks'] if t['method']=='LAST')
    assert not guard
    f=root/'sealed.json'
    atomic_json(f,dict(gt=0,source=file_sha(path),tasks=tasks,base=was,calls=len(acts),
                       status=seen.tolist(),elapsed=elapsed))
    return str(root),file_sha(f),tasks


def generate():
    contract()
    cases=[c for c in cohort('full') if c['pair'] in DIRECTIONS]
    assert len(cases)==50
    with ProcessPoolExecutor(12) as pool:
        all_=list(pool.map(unit,cases))
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in all_},calls=1766,
                                         tasks=[t for _,_,tasks in all_ for t in tasks]))


def report():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt
    from scripts.a800_face_proxy_risk import truth

    path=OUT/'before_GT.json'
    pin=read(path)
    assert not pin['gt'] and read(OUT/'official.json')['seal']==file_sha(path)
    by=defaultdict(dict)
    errors=defaultdict(Counter)
    stages=defaultdict(Counter)
    truth_cache={}
    costs=defaultdict(Counter)
    for folder,h in pin['units'].items():
        f=Path(folder)
        assert file_sha(f/'sealed.json')==h
        rec=read(f/'sealed.json')
        d,v=f.parts[-2:]
        md=subset_metadata('Dance',v)
        if v not in truth_cache:
            support=np.array([bool(load_eval_gt(gt_root('Dance'),v,ep['expression_id'])) for ep in md['episodes']])
            truth_cache[v]=(support,truth(md,'Dance',v))
        present,y=truth_cache[v]
        methods={t['method']:t for t in [rec['base'],*rec['tasks']]}
        by[d][v]=methods
        costs[d].update(calls=rec['calls'],CPU_seconds=rec['elapsed'])
        for i,status in enumerate(rec['status']):
            stages[d,status].update(sequences=1,present=int(present[i]))
        for m,t in methods.items():
            mask=mask_from_seal(Path(t['folder']),md)
            errors[d,m].update(gt_positive=int(present.sum()),emitted_true_sequence=int((mask.any(1)&present).sum()),
                gt_empty=int((~present).sum()),emitted_empty_sequence=int((mask.any(1)&~present).sum()),
                empty_rows=int(mask[~present].sum()),retained_match=int((mask & y).sum()),
                nonmatch=int((mask & ~y).sum()))
    summary={}
    rows,effects,coverage,retention=[],[],[],[]
    passed={}
    for d,units in sorted(by.items()):
        study={}
        assert len(units)==25 and costs[d]['calls']==883
        rerun={v:{n:official([t]) for n,t in ts.items()} for v,ts in units.items()}
        for m in ARMS:
            score=metrics([u[m] for u in units.values()])
            gain=intervals(rerun,m,'BASE',False)
            rows.append([d,m,*[score[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            effects.append([d,m,gain['delta'],ci(gain['ci95'])])
            x=errors[d,m]
            assert x['gt_positive']==40 and x['gt_empty']==385
            retention.append([d,m,*[x[k] for k in ('emitted_true_sequence','emitted_empty_sequence',
                                                   'empty_rows','retained_match','nonmatch')]])
            if m=='AFFIRMATIVE':
                passed[d]=gain['delta']>=.5 and gain['ci95'][0]>0
            study[m]=dict(score=score,gain=gain)
        summary[d]=study
        for i in range(3):
            x=stages[d,i]
            coverage.append([d,('从未复核','曾问未获肯定','曾获肯定')[i],x['sequences'],x['present'],x['sequences']-x['present']])
    combined=[]
    if all(passed.values()):
        old=read(PUBLIC/(PARENT+'.json'))
        refs=read(PUBLIC/(FAIR+'.json'))['results']
        assert old['source']==file_sha(PARENT_RUN/'before_GT.json')
        counts=Counter()
        for d,units in sorted(old['six_direction_sources'].items()):
            final=list(units) if d not in DIRECTIONS else [t['AFFIRMATIVE'] for t in by[d].values()]
            counts.update(directions=len(final),queries=sum(len(read(Path(t['folder'])/'predictions_seal.json')['episodes'])
                          for t in final))
            a=metrics(final)['HOTA']
            base=old['data'][d]['new']['HOTA']
            budget=max(refs[d]['matched'].values())
            single=refs[d]['full']['SINGLE']
            best=max(refs[d]['full'].values())
            combined.append([d,base,a,a-base,budget,a-budget,single,a-single,best,a-best])
        assert counts=={'directions':148,'queries':3506}
        combined.append(['六方向等权',*np.mean([r[1:] for r in combined],axis=0).tolist()])
    atomic_json(PUBLIC/(NAME+'.json'),dict(summary=summary,gate=passed,coverage=coverage,cost=costs,
                                          retention=retention,full=combined,seal=file_sha(path),gt=0))
    parts=[
        '# Dance 同问答预算下的因果句子门控',
        'C1/C6 各 25 视频、425 表达，所有方法使用同一 883 条既有真实教师回答。'
        '每帧只用截至当前的逐轨迹最近回答。预测不回填。SEEN 仅使用问答是否发生。AFFIRMATIVE 使用已收到的肯定回答。',
        table(['方向','读出','HOTA','DetA','AssA','IDF1','IDSW'],rows),
        table(['方向','读出','HOTA 增量','95% 视频聚类区间'],effects),
        table(['方向','读出','有目标句有输出 (40)','空句有输出 (385)','空句预测行','固定候选匹配行','固定候选未配对行'],retention),
        table(['方向','整段证据状态','总句','有目标句','空句'],coverage),
        f'两向主臂预设门槛{"均通过" if all(passed.values()) else "未一起通过"}。'
        '本轮实际采购为 0。对旧调用和位置的条件复用不会估计重新选题后的实时成本。生成 GT 打开 0，独立前缀逐行一致，全部数据为 DEV。',
    ]
    if combined:
        parts.extend((
            '## 保持旧预算的 148 单元复核',
            table(['方向','原组合','新组合','增量','最强同调用','同调用差','满单框','满单框差','最强满预算','满预算差'],combined),
            'C2–C5 使用同一旧封存结果。六向共 14,038 条已购问答和 3,506 表达。这是相同逻辑调用数的对照。'
            '没有将真实视觉 token 不同的历史 KD 宣称为新等渲染实验。',
        ))
    parts.append('[预登记](face_dance_early_presence_protocol_20261202.md) · [早期可用信号](face_dance_presence_witness_20261202.md)')
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(parts)+'\n')
    print(rows,combined,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('phase',choices=('contract','generate','evaluate','report'))
    phase=ap.parse_args().phase
    if phase=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[phase]()
