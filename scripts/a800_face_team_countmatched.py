"""Test position evidence against the existing roster while matching each frame's count."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_generic_reassign import OUT as BASE, PAIRS, cohort, subset_metadata
from scripts.a800_face_team_side_diagnostic import OUT as SIGNALS, READS, atomic_json, file_sha, generation_guard, read
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC,ci,table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_scene_tracker_null import generic_metric
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_track_allocation import seal_mask,verify_predictions

NAME='face_team_countmatched_20261202'
OUT=BASE.parent/NAME


def project(base, obs, sig, query_sides, journal):
    projected=base.copy()
    known=defaultdict(set)
    frame_calls=defaultdict(list)
    for f,q,t in journal:
        if q in query_sides:
            frame_calls[f].append((q,t))
    for f in np.unique(obs[:,0]):
        ix=np.flatnonzero(obs[:,0]==f)
        for q,tr in frame_calls[f]:
            known[q].add(tr)
        for q,sign in query_sides.items():
            free=np.array([j for j in ix if obs[j,1] not in known[q]],dtype=int)
            k=int(base[q,free].sum())
            if k and k<len(free):
                order=np.lexsort((obs[free,1],-sign*sig[free]))
                projected[q,free]=False
                projected[q,free[order[:k]]]=True
        np.testing.assert_array_equal(projected[:,ix].sum(1),base[:,ix].sum(1))
    return projected


def unit(c):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    runtime=OUT/d/v
    old=BASE/'KEEP'/d/v
    pin=read(old/'sealed.json')
    assert not pin['gt'] and read(BASE/'before_GT.json')['units'][str(old)]==file_sha(old/'sealed.json')
    md=subset_metadata('SportsMOT',v)
    obs=np.asarray(md['videos'][v]['observations'])
    qs={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    f=old/'actions.json'
    assert file_sha(f)==pin['files']['actions.json']
    journal=[(a['frame_id'],qs[a['query_id']],a['track_id']) for a in read(f)]
    scope=mask_from_seal(old/'SCOPE',md)
    pin=SIGNALS/v/'sealed.json'
    s=read(pin)
    assert not s['gt'] and file_sha(pin)==read(SIGNALS/'before_GT.json')['outputs'][str(pin)]
    signal=pin.with_name('signals.npz')
    assert file_sha(signal)==s['data']
    choices={int(q):(-1 if a[0]=='left' else 1) for q,a in s['queries'].items() if a[1]=='team'}
    track=np.asarray(list(choices),dtype=int)
    qids={q for q,j in qs.items() if j in choices}
    baseline=next(x for x in read(old/'sealed.json')['tasks'] if x['method']=='KEEP_SCOPE')
    tasks=[]
    cut=obs[:,0]<=(int(obs[:,0].max())+int(obs[:,0].min()))//2
    with np.load(signal) as n:
        for m in READS:
            selected=project(scope,obs,n[m.lower()],choices,journal)
            np.testing.assert_array_equal(selected[:,cut],project(scope[:,cut],obs[cut],n[m.lower()][cut],choices,journal))
            assert int((selected!=scope).sum())==int((selected[track]!=scope[track]).sum())
            dest=runtime/m
            seal_mask(dest,md,selected.ravel(),target='SportsMOT',model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
            verify_predictions(dest)
            tasks.append(dict(pair=d,video=v,method=m,folder=str(dest)))
    assert not guard
    receipt=runtime/'sealed.json'
    atomic_json(receipt,dict(gt=0,selected=sorted(qids),baseline=baseline,tasks=tasks,
                             input_signal=file_sha(signal),source=file_sha(old/'sealed.json')))
    return str(runtime),file_sha(receipt),tasks


def generate():
    cases=[c for c in cohort('full') if c['pair'] in ('C3','C4')]
    assert len(cases)==90
    with ProcessPoolExecutor(10) as pool:
        vals=list(pool.map(unit,cases))
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in vals},
                   tasks=[t for _,_,q in vals for t in q]))


def report():
    p=OUT/'before_GT.json'
    g=read(p)
    assert not g['gt'] and file_sha(p)==read(OUT/'official.json')['seal']
    results,tabs,effects={},[],[]
    for d in ('C3','C4'):
        v={}
        count=0
        for f,h in g['units'].items():
            path=Path(f)
            if path.parent.name!=d:
                continue
            assert file_sha(path/'sealed.json')==h
            z=read(path/'sealed.json')
            v[path.name]=dict(tasks={t['method']:t for t in [z['baseline'],*z['tasks']]},selected=set(z['selected']))
            count+=len(z['selected'])
        methods=('KEEP_SCOPE',*READS)
        data={}
        v_totals=defaultdict(lambda:{m:np.zeros((2,19)) for m in methods})
        for video,payload in v.items():
            for m in methods:
                v_totals[video.rsplit('_c',1)[0]][m]+=official([payload['tasks'][m]])
        for m in methods:
            raw=metrics([r['tasks'][m] for r in v.values()])
            sides=generic_metric([(r['tasks'][m],r['selected']) for r in v.values()])
            data[m]=dict(official=raw,team_HOTA=sides)
            tabs.append([d,m,count,raw['HOTA'],raw['DetA'],raw['AssA'],sides])
            if m!=methods[0]:
                z=intervals(v_totals,m,methods[0],False)
                data[m]['vs_original']=z
                effects.append([d,m,z['delta'],ci(z['ci95'])])
        results[d]=data
    atomic_json(PUBLIC/(NAME+'.json'),dict(data=results,seal=file_sha(p),cost_new_teacher=0,gt=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 固定人数时球队方位证据能否挽回名单',
        'SportsMOT 两方向各 45 个剪辑。保留原名单的逐帧各表达数量、所有直接付费的身份决策和非球队表达。'
        '在其它同帧可用身份间比较像面横坐标、相对候选中位的坐标及其因果轨迹均值。无新调用。',
        table(['方向','排序信息','球队表达','全 HOTA','全 DetA','全 AssA','球队 HOTA'],tabs),
        table(['方向','排序信息','全 HOTA 差','95% 原录像区间'],effects),
        '固定的是原真实 SCOPE 名单的人数。这个试验只隔离排序，不评估独立数量估计或视觉输入优劣。'
        '新预测先封存，生成打开 GT 0。全部为开发数据。',
        '[球队归属诊断](face_team_side_diagnostic_20261202.md) · [实验口径](face_render_and_type_protocol_20261202.md)',
    ))+'\n')
    print(tabs,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('generate','official','report'))
    m=p.parse_args().mode
    if m=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[m]()
