"""Test causal contradiction between clothing descriptions on the same purchased track."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import re

import numpy as np
from scipy.special import logit

from scripts.a800_face_dance_early_presence import DIRECTIONS, NAME as PARENT_NAME, OUT as PARENT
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

NAME='face_dance_compatibility_20261202'
OUT=PARENT.parent/NAME
ARMS=('RAW_3TO1','RAW_9TO1','COMPETE_HALF','COMPETE_3TO1','PERMUTED_3TO1')
COLORS=r'(black|white|brown|purple|green|blue|gr[ae]y|yellow|red|pink|orange)'
ALL=re.compile(r'\ball in '+COLORS+r'\b',re.I)
TOP=re.compile(r'\b'+COLORS+r' (?:t[ -]?)?shirt\b',re.I)
BOTTOM=re.compile(r'\b'+COLORS+r' (?:pants|skirt|shorts|trousers)\b',re.I)


def attire(text):
    def color(match):
        return match.group(1).lower().replace('grey','gray') if match else None
    whole=color(ALL.search(text))
    if whole:
        return whole,whole
    return color(TOP.search(text)),color(BOTTOM.search(text))


def graph(queries):
    colors=[attire(q) for q in queries]
    g=np.array([[any(a and b and a!=b for a,b in zip(x,y,strict=True)) for y in colors] for x in colors],bool)
    assert not np.diag(g).any() and np.array_equal(g,g.T)
    p=np.random.RandomState(0).permutation(len(g))
    sham=g[np.ix_(p,p)]
    assert np.array_equal(np.sort(g.sum(1)),np.sort(sham.sum(1)))
    return g,sham,colors


def decide(base, obs, answers, compatibility, permuted):
    """Update only on the paid frame, with all latest evidence keyed to its physical ID."""
    t=logit(np.array([.5,.75,.9]))
    tracks,columns=np.unique(obs[:,1],return_inverse=True)
    lookup={int(tr):c for c,tr in enumerate(tracks)}
    evidence=np.full((len(base),len(tracks)),-np.inf)
    seen={}
    table_by_frame=defaultdict(list)
    for j,f in enumerate(obs[:,0]):
        table_by_frame[int(f)].append(j)
    modes=('BASE',*ARMS)
    by_mode={m:base.copy() for m in modes}
    gates=np.zeros((len(modes),len(base)),bool)
    applied=Counter()
    for frame,ix in sorted(table_by_frame.items()):
        if frame in answers:
            for q,tr,p in answers[frame]:
                c=lookup[tr]
                evidence[q,c]=logit(np.clip(p,1e-7,1-1e-7))
                seen[q,tr]=p
            original=evidence.max(1)
            scored=[]
            for g in (compatibility,permuted):
                minus=np.zeros_like(evidence)
                for q,row in enumerate(g):
                    if row.any():
                        minus[q]=np.maximum(0.,evidence[row].max(0))
                scored.append((evidence-minus).max(1))
            scores=(original,original,original,scored[0],scored[0],scored[1])
            thresholds=(t[0],t[1],t[2],t[0],t[1],t[1])
            gates=np.stack([a>b for a,b in zip(scores,thresholds,strict=True)])
        for m,z in zip(modes,gates,strict=True):
            by_mode[m][:,ix]&=z[:,None]
        applied.update(frames=1,conflict_suppressed=int((gates[1]&~gates[4]).sum()))
    overlap={(q,tr) for (q,tr),p in seen.items() if p>.5 and any(
             compatibility[q,c] and seen.get((c,tr),0)>.5 for c in range(len(base)))}
    return by_mode,dict(applied,paid_pairs=len(seen),competing_positive_pairs=len(overlap))


def contract():
    g,s,colors=graph(['dancing person dressed all in black','dancing person with black shirt and blue pants',
                      'dancing person with BLACK T-shirt and blue skirt'])
    assert colors==[('black','black'),('black','blue'),('black','blue')]
    assert g[0,1] and not g[1,2]
    base=np.ones((3,4),bool)
    obs=np.array([[1,5],[1,6],[2,5],[2,6]])
    events={1:[(0,5,.9),(1,6,.8)],2:[(0,6,.99)]}
    z,_=decide(base,obs,events,g,s)
    assert z['COMPETE_3TO1'][1,:].tolist()==[True,True,False,False]
    assert z['RAW_3TO1'][1,:].all() and z['BASE'][0,:].all()
    trunc,_=decide(base[:,:2],obs[:2],{1:events[1]},g,s)
    assert all(np.array_equal(z[k][:,:2],a) for k,a in trunc.items())


def unit(c):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    root=PARENT/d/v
    pin=read(root/'sealed.json')
    assert not pin['gt'] and read(PARENT/'before_GT.json')['units'][str(root)]==file_sha(root/'sealed.json')
    ref=next(t for t in pin['tasks'] if t['method']=='AFFIRMATIVE')
    md=subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    texts=Path(c['temporal_queries'])
    assert file_sha(texts)==c['temporal_queries_sha256']
    catalog=read(texts)['queries']
    ids={a['expression_id']:i for i,a in enumerate(md['episodes'])}
    assert list(ids)==[x['query_id'] for x in catalog]
    meaning,sham,colors=graph([x['query_text'] for x in catalog])
    previous=EDGE/'RSI'/d/v/'actions.json'
    assert file_sha(previous)==pin['source']
    actions=read(previous)
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in actions) and len(actions)==pin['calls']
    timeline=defaultdict(list)
    for a in actions:
        timeline[a['frame_id']].append((ids[a['query_id']],a['track_id'],a['probability']))
    base=mask_from_seal(Path(pin['base']['folder']),md)
    started=perf_counter()
    results,counts=decide(base,obs,timeline,meaning,sham)
    seconds=perf_counter()-started
    np.testing.assert_array_equal(results['BASE'],mask_from_seal(Path(ref['folder']),md))
    cut=int((obs[:,0].max()+obs[:,0].min())//2)
    ok=obs[:,0]<=cut
    short,_=decide(base[:,ok],obs[ok],{a:b for a,b in timeline.items() if a<=cut},meaning,sham)
    folder=OUT/d/v
    tasks=[]
    for m in ARMS:
        assert not np.any(results[m]&~results['BASE'])
        np.testing.assert_array_equal(results[m][:,ok],short[m])
        p=folder/m
        seal_mask(p,md,results[m].ravel(),target='Dance',model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(p)
        tasks.append(dict(pair=d,video=v,folder=str(p),method=m))
    assert not guard
    atomic_json(folder/'sealed.json',dict(gt=0,source=file_sha(root/'sealed.json'),answers=pin['source'],
              tasks=tasks,base=dict(ref,method='BASE'),calls=pin['calls'],stats=counts,
              seconds=seconds,edges=int(meaning.sum()//2),colors=colors,
              pins={x['method']:file_sha(Path(x['folder'])/'predictions_seal.json') for x in tasks}))
    return str(folder),file_sha(folder/'sealed.json'),tasks


def generate():
    contract()
    work=[c for c in cohort('full') if c['pair'] in DIRECTIONS]
    assert len(work)==50
    with ProcessPoolExecutor(12) as pool:
        all_=list(pool.map(unit,work))
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in all_},
        tasks=[t for _,_,ts in all_ for t in ts],source=file_sha(PARENT/'before_GT.json')))


def report():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_proxy_risk import truth
    from scripts.analyze_pf_full_offline import load_eval_gt

    p=OUT/'before_GT.json'
    receipt=read(p)
    assert not receipt['gt'] and read(OUT/'official.json')['seal']==file_sha(p)
    assert receipt['source']==file_sha(PARENT/'before_GT.json')
    gallery=defaultdict(dict)
    targets={}
    observations=defaultdict(Counter)
    costs=defaultdict(Counter)
    old=read(PUBLIC/(PARENT_NAME+'.json'))
    bases={r[0]:r for r in old['full']}
    for loc,h in receipt['units'].items():
        f=Path(loc)
        assert file_sha(f/'sealed.json')==h
        r=read(f/'sealed.json')
        d,v=f.parts[-2:]
        assert not r['gt'] and r['source']==file_sha(PARENT/d/v/'sealed.json')
        costs[d].update(r['stats'])
        costs[d].update(calls=r['calls'],CPU_seconds=r['seconds'])
        md=subset_metadata('Dance',v)
        if v not in targets:
            present=np.array([bool(load_eval_gt(gt_root('Dance'),v,q['expression_id'])) for q in md['episodes']])
            targets[v]=present,truth(md,'Dance',v)
        present,y=targets[v]
        unit={m['method']:m for m in [r['base'],*r['tasks']]}
        gallery[d][v]=unit
        for arm,t in unit.items():
            if arm!='BASE':
                assert file_sha(Path(t['folder'])/'predictions_seal.json')==r['pins'][arm]
            mask=mask_from_seal(Path(t['folder']),md)
            observations[d,arm].update(valid=int(present.sum()),present_emitted=int((present&mask.any(1)).sum()),
                   empty_emitted=int((~present&mask.any(1)).sum()),empty_rows=int(mask[~present].sum()),
                   truth_rows=int((mask&y).sum()),false_rows=int((mask&~y).sum()))
    results={}
    qualified=defaultdict(dict)
    rows,gains,subsets=[],[],[]
    for d,clips in sorted(gallery.items()):
        assert len(clips)==25 and costs[d]['calls']==883
        suffix={v:{m:official([t]) for m,t in x.items()} for v,x in clips.items()}
        results[d]={}
        for arm in ('BASE',*ARMS):
            t=[m[arm] for m in clips.values()]
            res=metrics(t)
            vals={k:intervals(suffix,arm,k,False) for k in ('BASE','RAW_3TO1','PERMUTED_3TO1')}
            counts=observations[d,arm]
            assert counts['valid']==40
            if arm=='BASE':
                assert abs(res['HOTA']-bases[d][2])<1e-9
            rows.append([d,arm,*[res[k] for k in ('HOTA','DetA','AssA','IDF1')],vals['BASE']['delta'],ci(vals['BASE']['ci95'])])
            subsets.append([d,arm,*[counts[k] for k in ('present_emitted','empty_emitted','empty_rows','truth_rows','false_rows')]])
            results[d][arm]=dict(scores=res,comparisons=vals,counts=counts)
            if arm in ('RAW_3TO1','COMPETE_3TO1'):
                main=vals['BASE']
                pass_base=(main['delta']>=.25 and main['ci95'][0]>0 and
                    counts['present_emitted']>=observations[d,'BASE']['present_emitted']-2)
                if arm=='COMPETE_3TO1':
                    for k in ('RAW_3TO1','PERMUTED_3TO1'):
                        gains.append([d,k,vals[k]['delta'],ci(vals[k]['ci95'])])
                    pass_base=pass_base and vals['RAW_3TO1']['delta']>0 and vals['PERMUTED_3TO1']['delta']>0
                qualified[d][arm]=pass_base
    chosen=next((m for m in ('COMPETE_3TO1','RAW_3TO1') if all(qualified[d][m] for d in DIRECTIONS)),None)
    full=[]
    if chosen:
        six=read(PUBLIC/(SIX+'.json'))['six_direction_sources']
        coverage=Counter()
        for d,t in sorted(six.items()):
            if d in DIRECTIONS:
                t=[a[chosen] for a in gallery[d].values()]
            coverage.update(units=len(t),edges=sum(read(Path(x['folder'])/'predictions_seal.json')['episode_count'] for x in t))
            h=metrics(t)['HOTA']
            b=bases[d]
            full.append([d,h,b[2],h-b[2],b[4],h-b[4],b[6],h-b[6],b[8],h-b[8]])
        assert coverage=={'units':148,'edges':3506}
        full.append(['六方向等权',*np.asarray([r[1:] for r in full]).mean(0).tolist()])
    atomic_json(PUBLIC/(NAME+'.json'),dict(data=results,qualified=qualified,chosen=chosen,cost=costs,
         full=full,source=file_sha(p),gt=0))
    note=[
        '# Dance 用同身份的冲突确认来检验整句',
        '两个方向完整 25 视频和 425 表达。从原 883 条真实回答，只改变整句打开判断。'
        '候选位置、轨迹 ID 和被打开时采用的 LAST 名单逐行保持。BASE 与原 AFFIRMATIVE 精确一致。'
        '未提出新问题，生成 GT 打开与未来帧均为零，独立半段重放完全一致。所有数值是 DEV。',
        table(['方向','方式','HOTA','DetA','AssA','IDF1','相对 BASE','95% 原录像聚类区间'],rows),
        table(['方向','方式','有目标句有输出/40','空句有输出','空句预测行','固定候选已匹配行','无匹配预测行'],subsets),
        table(['方向','COMPETE_3TO1 参照','HOTA 差','区间'],gains),
        table(['方向','原问答数','处理累计秒','最新按查询身份的答案数','同时有反证的肯定身份对'],
              [[d,c['calls'],c['CPU_seconds'],c['paid_pairs'],c['competing_positive_pairs']] for d,c in sorted(costs.items())]),
        ('按已登记规则采用 '+chosen+'。' if chosen else '两种可晋升方法均未通过六方向替换门槛。'),
    ]
    if full:
        note.append(table(['方向','新HOTA','原HOTA','增量','同调用最强','差值','满单框','差值','满预算最强','差值'],full))
    note.append('[协议和固定门槛](face_dance_compatibility_protocol_20261202.md)')
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(note)+'\n')
    print(rows,qualified,chosen,full,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate','report'))
    phase=p.parse_args().phase
    if phase=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[phase]()
