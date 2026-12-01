"""A context-limited all-track control for exact, unqualified SportsMOT player queries."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from flex_uda.active.query_entailment import SPORTS, describe
from scripts.a800_face_scene_alias import OUT as ALIAS, ACTIVE, observations
from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, PAIRS, atomic_json, cohort, file_sha, generation_guard, input_data,
    read, seal_mask, verify_predictions,
)
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official

OUT=ALIAS.parent/'face_scene_tracker_null_20261201'
NAME='face_scene_tracker_null_20261201'
ARMS=('MOT_ALL','MOT_PROTECT','MOT_REJECT')


def readout(base,old,cover,obs,paid,generic,cutoff=None):
    emit={m:base.copy() for m in ARMS}
    events=observations(paid)
    seq=set(generic)
    recent=defaultdict(dict)
    for f,ix in by_frame(obs).items():
        if cutoff is not None and f>cutoff:
            break
        for q,tr,p in events.get(f,()):
            if q in seq:
                recent[tr][q]=p
        for j in ix:
            tr=obs[j,1]
            score=list(recent.get(tr,{}).values())
            vote=(not score) or (sum(score)>=.5*len(score))
            for q in generic:
                fixed=cover[q,j]
                emit['MOT_ALL'][q,j]=True
                emit['MOT_PROTECT'][q,j]=old[q,j] if fixed else True
                emit['MOT_REJECT'][q,j]=old[q,j] if fixed else vote
    return emit


def contract():
    obs=np.array([[1,5],[2,5],[4,5]])
    state=np.array([[False,False,True],[False,False,False],[True,False,False]])
    fixed=np.zeros_like(state)
    fixed[0]=True
    paid={(0,5):[(1,.1),(4,.9)]}
    u=readout(state,state,fixed,obs,paid,[0,1])
    s=readout(state,state,fixed,obs,paid,[0,1],cutoff=2)
    assert u['MOT_ALL'][0].all() and u['MOT_PROTECT'][1].all()
    np.testing.assert_array_equal(u['MOT_PROTECT'][fixed],state[fixed])
    np.testing.assert_array_equal(u['MOT_REJECT'][1],[False,False,True])
    for m in ARMS:
        np.testing.assert_array_equal(u[m][2],state[2])
        np.testing.assert_array_equal(u[m][:,:2],s[m][:,:2])
    print('unqualified scope, direct observation protection and answer chronology: PASS',flush=True)


def unit(z):
    guard=generation_guard()
    start=perf_counter()
    case,source_path,source_sha=z
    d,v=case['pair'],case['evaluated_video']
    p=Path(source_path)
    s=read(p/'sealed.json')
    assert s['gt']==0 and file_sha(p/'sealed.json')==source_sha
    md,obs,_,paid,_=input_data(case)
    packed=Path(case['temporal_queries'])
    assert file_sha(packed)==s['qhash']==case['temporal_queries_sha256']
    queries=read(packed)['queries']
    assert [q['query_id'] for q in queries]==[r['expression_id'] for r in md['episodes']]
    which=[]
    if s['scene']:
        for i,x in enumerate(queries):
            tag=describe(x['query_text'])
            if tag and tag-SPORTS=={'player'}:
                which.append(i)
    union=next(t for t in s['tasks'] if t['method']=='UNION')
    old=next(t for t in s['tasks'] if t['method']=='LAST')
    for t in (union,old):
        assert s['inputs'][t['method']]==file_sha(Path(t['folder'])/'predictions_seal.json')
    base=mask_from_seal(Path(union['folder']),md)
    hold=mask_from_seal(Path(old['folder']),md)
    ref=PRIOR/'live'/d/v/'coverage.npz'
    assert file_sha(ref)==read(ref.with_name('sealed.json'))['coverage']
    with np.load(ref) as data:
        cover=data['cover']
    cut=s['cut']
    arms=readout(base,hold,cover,obs,paid,which)
    prefix=readout(base,hold,cover,obs,paid,which,cutoff=cut)
    rest=sorted(set(range(len(queries)))-set(which))
    root=OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    tasks=[union,old]
    for m,x in arms.items():
        np.testing.assert_array_equal(x[rest],base[rest])
        np.testing.assert_array_equal(x[:,obs[:,0]<=cut],prefix[m][:,obs[:,0]<=cut])
        if m!='MOT_ALL':
            np.testing.assert_array_equal(x[cover],hold[cover])
        dest=root/m
        model,t=PAIRS[d]
        seal_mask(dest,md,x.ravel(),target=t,model=model,method=m,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=d,video=v,method=m,folder=str(dest)))
    assert not guard
    atomic_json(root/'sealed.json',dict(gt=0,tasks=tasks,source=source_sha,scope=[queries[i]['query_id'] for i in which],
               wall=perf_counter()-start,files={r['method']:file_sha(Path(r['folder'])/'predictions_seal.json') for r in tasks}))
    return str(root),file_sha(root/'sealed.json'),tasks


def seal():
    contract()
    p=ALIAS/'before_GT.json'
    a=read(p)
    assert a['gt']==0
    cases={(c['pair'],c['evaluated_video']):c for c in cohort('full') if c['pair'] in ACTIVE}
    inp=[(cases[Path(s).parent.name,Path(s).name],s,h) for s,h in a['units'].items()]
    with ProcessPoolExecutor(10) as pool:
        files=list(pool.map(unit,inp))
    assert len(files)==90
    atomic_json(OUT/'before_GT.json',dict(gt=0,source=file_sha(p),
                units={p:h for p,h,_ in files},tasks=[t for _,_,j in files for t in j if t['method'] in ARMS]))


def generic_metric(tasks):
    data=np.zeros((2,19))
    for t,qs in tasks:
        p=Path(t['folder'])/'results/pedestrian_detailed.csv'
        assert file_sha(p)==read(Path(t['folder'])/'official_completion.json')['detailed_sha256']
        with p.open() as f:
            for row in csv.DictReader(f):
                if row['seq']=='COMBINED' or row['seq'].split('+',1)[1] not in qs:
                    continue
                vals=np.array([[float(row[f'{q}___{a}']) for a in range(5,100,5)] for q in
                     ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')])
                tp,fp,fn,ass=vals
                data+=np.stack((tp*ass,tp+fp+fn))
    return float(100*np.sqrt(data[0]/np.maximum(1,data[1])).mean())


def report():
    g=OUT/'before_GT.json'
    data=read(g)
    assert data['gt']==0 and data['source']==file_sha(ALIAS/'before_GT.json')
    assert read(OUT/'official.json')['seal']==file_sha(g)
    indexed=defaultdict(dict)
    for path,h in data['units'].items():
        p=Path(path)
        x=read(p/'sealed.json')
        assert x['gt']==0 and file_sha(p/'sealed.json')==h
        for t in x['tasks']:
            assert x['files'][t['method']]==file_sha(Path(t['folder'])/'predictions_seal.json')
        indexed[p.parent.name][p.name]=x
    records=[]
    stats={}
    for d,z in sorted(indexed.items()):
        modes=('LAST','UNION')+ARMS
        maps={v:{r['method']:r for r in x['tasks']} for v,x in z.items()}
        by_source={}
        for v,t in maps.items():
            source=v.rsplit('_c',1)[0]
            rows=by_source.setdefault(source,{m:np.zeros((2,19)) for m in modes})
            for m in modes:
                rows[m]+=official([t[m]])
        shown={}
        for m in modes:
            r=metrics([t[m] for t in maps.values()])
            generic=generic_metric([(t[m],z[v]['scope']) for v,t in maps.items()])
            delta=intervals(by_source,m,'UNION',False)
            shown[m]=dict(metrics=r,generic=generic,vs_union=delta)
            records.append([d,m,r['HOTA'],r['DetA'],r['AssA'],generic,delta['delta'],ci(delta['ci95']),
                           sum(len(n['scope']) for n in z.values())])
        stats[d]=shown
    atomic_json(PUBLIC/(NAME+'.json'),dict(stats=stats,seal=file_sha(g),new_teacher=0,GT_open_attempts=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 全候选先验能解释多少场景泛称收益',
        '【域内任务协议对照】固定 SportsMOT tracker 候选，用原比赛项目和泛称规则对全部 90 个方向–视频评测。',
        '非泛称全部沿用同一别名并集。泛称与属性结果均是开发集。比较中没有新增老师，生成不读 GT。',
        table(['方向','读出','HOTA','DetA','AssA','泛称 HOTA','相对真实组并集','按录像聚类 95% CI','泛称序列'],records),
        '粗粒度全候选先验使用 SportsMOT 公开的任务范围。它不能替代属性或身份识别，也不能推广到当前另外两套数据。',
        '[对照规则](face_scene_tracker_null_protocol_20261201.md) · [真实别名组](face_scene_alias_20261201.md)',
    ))+'\n')
    print(records,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('contract','seal','official','report'))
    cmd=ap.parse_args().mode
    if cmd=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[cmd]()
