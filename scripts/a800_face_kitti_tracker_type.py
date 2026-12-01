"""Reuse the exact car/pedestrian source of each fixed KITTI tracker observation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re

import numpy as np

from flex_tta.mot_interface.trackers import load_kitti_class_split, merge_kitti_class_splits
from flex_uda.a100.runtime import relocate
from flex_uda.active.query_entailment import CARS, PEOPLE, VEHICLES
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_scene_tracker_null import OUT as SPORTS, generic_metric
from scripts.a800_face_shared_scene_report import metrics, task
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, PAIRS, atomic_json, cohort, file_sha, generation_guard, input_data, read,
    seal_mask, subset_metadata, verify_predictions,
)

NAME='face_kitti_tracker_type_20261201'
OUT=PRIOR.parent/NAME
TARGET='KITTI-V2'
ACTIVE=('C2','C5')
MODES=('TYPE_FILTER','TYPE_GENERIC')
AUTO=CARS|VEHICLES|{'truck','trucks','van','vans','bus','buses'}
FOOT=PEOPLE|{'walker','walkers'}
ABSTAIN=set('not no neither without except than between versus compared faster slower closest farthest'.split())
FILL={'a','an','the','all','some'}


def intent(query):
    words=set(re.findall(r'[a-z]+',query.lower()))
    car=bool(words&AUTO)
    person=bool(words&FOOT)
    if car==person or words&ABSTAIN:
        return 0, False
    nouns=AUTO if car else FOOT
    return 1 if car else 2, not bool(words-(nouns|FILL))


def typed_candidates(bank):
    refs=bank['tracker_files']
    f=[relocate(r['path']) for r in refs]
    assert [p.parent.name for p in f]==['car','pedestrian']
    assert all(file_sha(p)==r['sha256'] for p,r in zip(f,refs,strict=True))
    car=load_kitti_class_split(f[0])
    offset=max((r.track_id for r in car),default=0)
    foot=load_kitti_class_split(f[1],id_offset=offset)
    car_ids={r.track_id for r in car}
    foot_ids={r.track_id for r in foot}
    assert not car_ids&foot_ids
    combined=merge_kitti_class_splits(*f)
    assert [','.join(map(str,r.values)) for r in combined]==bank['lines']
    assert [(r.frame_id-1,r.track_id) for r in combined]==list(map(tuple,bank['observations']))
    return np.asarray([1 if r.track_id in car_ids else 2 for r in combined]),dict(
        car=len(car),foot=len(foot),car_ids=len(car_ids),foot_ids=len(foot_ids),refs=refs)


def apply(hold,protect,types,scope):
    choice={}
    typ=np.array([n for n,_ in scope])
    only=np.array([b for _,b in scope])
    ok=(typ[:,None]==0)|(typ[:,None]==types[None,:])
    filtered=hold&ok
    expanded=filtered | (only[:,None]&ok)
    for m,z in zip(MODES,(filtered,expanded),strict=True):
        choice[m]=np.where(protect,hold,z)
    return choice


def contract():
    assert intent('people')==(2,True) and intent('parked vehicles')==(1,False)
    assert intent('cars left of pedestrians')==(0,False) and intent('no cars left')==(0,False)
    x=np.array([[False,True,True],[True,False,True]],bool)
    m=np.array([[True,False,True],[False,True,True]],bool)
    got=apply(x,m,np.array([1,2,1]),[(1,True),(2,False)])
    np.testing.assert_array_equal(got['TYPE_FILTER'],[[False,False,True],[False,False,True]])
    np.testing.assert_array_equal(got['TYPE_GENERIC'],got['TYPE_FILTER'])
    alt=apply(x,~m,np.array([1,2,1]),[(1,True),(2,False)])
    assert alt['TYPE_GENERIC'][0,0] and alt['TYPE_GENERIC'][0,1]
    print('category abstention, direct protection and generic recovery: PASS',flush=True)


def unit(c):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    md=subset_metadata(TARGET,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    typ,kinds=typed_candidates(bank)
    p=PRIOR/'live'/d/v
    original=read(p/'sealed.json')
    assert not original['gt'] and read(PRIOR/'before_GT.json')['units'][str(p)]==file_sha(p/'sealed.json')
    hold=mask_from_seal(p/'LAST',md)
    q=Path(c['temporal_queries'])
    assert file_sha(q)==c['temporal_queries_sha256']
    queries=read(q)['queries']
    assert [t['query_id'] for t in queries]==[x['expression_id'] for x in md['episodes']]
    scope=[intent(x['query_text']) for x in queries]
    z=p/'coverage.npz'
    assert file_sha(z)==original['coverage']
    with np.load(z) as f:
        protect=f['cover']
    masks=apply(hold,protect,typ,scope)
    cut=obs[:,0]<=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    prefix=apply(hold[:,cut],protect[:,cut],typ[cut],scope)
    folder=OUT/'outputs'/d/v
    folder.mkdir(parents=True,exist_ok=True)
    tasks=[next(t for t in original['tasks'] if t['method']=='LAST')]
    for m,x in masks.items():
        np.testing.assert_array_equal(x[:,cut],prefix[m])
        dst=folder/m
        seal_mask(dst,md,x.ravel(),target=TARGET,model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dst)
        tasks.append(dict(pair=d,video=v,method=m,folder=str(dst)))
    assert not guard
    atomic_json(folder/'sealed.json',dict(gt=len(guard),kinds=kinds,scope=scope,tasks=tasks,
                 queries=[t['query_id'] for t in queries],clock=original['paid'],
                 pins={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    return str(folder),file_sha(folder/'sealed.json'),tasks[1:]


def seal():
    contract()
    selected=[c for c in cohort('full') if c['pair'] in ACTIVE]
    with ProcessPoolExecutor(8) as ex:
        u=list(ex.map(unit,selected))
    assert len(u)==8 and sum(len(read(Path(p)/'sealed.json')['queries']) for p,_,_ in u)==1724
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in u},
                tasks=[r for _,_,t in u for r in t]))


def report():
    src=OUT/'before_GT.json'
    g=read(src)
    assert g['gt']==0 and read(OUT/'official.json')['seal']==file_sha(src)
    tab=[];cats=[];edits=[];cat_prior=[];report={}
    series=defaultdict(dict)
    gains=defaultdict(Counter)
    route=defaultdict(Counter)
    budget=defaultdict(Counter)
    cases={(c['pair'],c['evaluated_video']):c for c in cohort('full') if c['pair'] in ACTIVE}
    for directory,h in g['units'].items():
        p=Path(directory)
        u=read(p/'sealed.json')
        assert not u['gt'] and file_sha(p/'sealed.json')==h
        d,v=p.parent.name,p.name
        where=subset_metadata(TARGET,v)
        truth_rows=truth(where,TARGET,v)
        true_type,_=typed_candidates(where['videos'][v])
        left=np.array([a for a,b in u['scope']])
        _,obs,_,paid,_=input_data(cases[d,v])
        location={tuple(x):i for i,x in enumerate(obs)}
        b=budget[d]
        for (q,tr),events in paid.items():
            a,pure=u['scope'][q]
            for frame,answer in events:
                at=location[frame,tr]
                wrong=bool(a and a!=true_type[at])
                b.update(paid=1,explicit=int(a!=0),other_type=int(wrong),
                         other_type_yes=int(wrong and answer>.5),other_type_match=int(wrong and truth_rows[q,at]),
                         pure_same_type=int(pure and not wrong))
        for a in (1,2):
            ids=left==a
            route[d,a].update(queries=int(ids.sum()),generic=sum(a==i and b for i,b in u['scope']),
                y=int(truth_rows[ids].sum()),wrong=int(truth_rows[ids][:,true_type!=a].sum()))
        ts={t['method']:t for t in u['tasks']}
        for m,t in ts.items():
            assert file_sha(Path(t['folder'])/'predictions_seal.json')==u['pins'][m]
        base=mask_from_seal(Path(ts['LAST']['folder']),where)
        for m in MODES:
            new=mask_from_seal(Path(ts[m]['folder']),where)
            gains[d,m].update(correction=int(((base!=truth_rows)&(new==truth_rows)).sum()),
                              error=int(((base==truth_rows)&(new!=truth_rows)).sum()),
                              add=int((~base&new).sum()),remove=int((base&~new).sum()))
        series[d][v]=dict(tasks=ts,scope=u['scope'],queries=u['queries'],types=u['kinds'])
    for d,unit in sorted(series.items()):
        data={}
        for m in ('LAST',)+MODES:
            a=metrics([r['tasks'][m] for r in unit.values()])
            tab.append([d,m,*[a[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            category={}
            for i,name in ((1,'车辆'),(2,'行人')):
                items=[(u['tasks'][m],{q for q,(s,_) in zip(u['queries'],u['scope'],strict=True) if s==i})
                       for u in unit.values()]
                category[name]=generic_metric(items)
                cats.append([d,m,name,route[d,i]['queries'],category[name]])
            data[m]=dict(official=a,subset=category,changed=gains[d,m])
            if m in MODES:
                edits.append([d,m,*[gains[d,m][k] for k in ('correction','error','add','remove')]])
        for i,key in ((1,'车辆'),(2,'行人')):
            w=route[d,i]
            cat_prior.append([d,key,*[w[k] for k in ('queries','generic','y','wrong')]])
        report[d]=data
    parent=read(PRIOR/'before_GT.json')
    full=[]
    for d in PAIRS:
        ts=[t for t in parent['tasks'] if t['method']=='LAST' and t['pair']==d]
        old=metrics(ts)['HOTA']
        if d in ACTIVE:
            newer=report[d]['TYPE_GENERIC']['official']['HOTA']
        elif d in ('C3','C4'):
            newer=metrics([task(SPORTS/'units'/d/t['video'],'MOT_PROTECT') for t in ts])['HOTA']
        else:
            newer=old
        full.append([d,old,newer,newer-old])
    full.append(['六方向平均',*np.asarray([r[1:] for r in full]).mean(0).tolist()])
    assert all(v['paid']==5228 for v in budget.values())
    atomic_json(PUBLIC/(NAME+'.json'),dict(results=report,macro=full,budget=budget,seal=file_sha(src),gt=0,
            types={d:{v:w['types'] for v,w in u.items()} for d,u in series.items()}))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 原预测轨迹类别对 KITTI 的贡献',
        '类别读自公开 tracker 的预测文件目录。完整合并行、框和身份逐行与冻结工件一致。'
        '只在明确单实体类的表达上处理未核验候选。生成 GT 打开 0，新增教师调用 0。',
        table(['方向','读出','HOTA','DetA','AssA','IDF1','IDSW'],tab),
        table(['方向','读出','明确类别','表达数','HOTA'],cats),
        table(['方向','读出','改对','改错','加行','去行'],edits),
        table(['方向','类别','同类语句','精确泛称','固定候选的真匹配','真匹配来自异类预测'],cat_prior),
        '该表依据封存后标签诊断 tracker 类别错误。KITTI 只有四个视频，以上均为点估计。',
        table(['方向','全部已付','明确类别问题','问到异类','异类答是','异类仍可匹配','同类精确泛称'],
              [[d,*[v[k] for k in ('paid','explicit','other_type','other_type_yes','other_type_match','pure_same_type')]]
               for d,v in sorted(budget.items())]),
        '旧提问的位置不因报告而变，也没有减少模型调用。异类可匹配仍需离线 GT 才能知道，'
        '不能把统计上的异类直接当作真实负例。',
        table(['方向','旧 HOLD','加入各自域内先验','差值'],full),
        '全量表在 KITTI 使用 TYPE_GENERIC，Sports 使用既有 MOT_PROTECT，Dance 沿用原输出。'
        '这是对公开 tracker 及任务先验的综合控制，不是通用闭环的正式精度结果。所有数据属于 DEV。',
        '[事前口径](face_kitti_tracker_type_protocol_20261201.md)',
    ))+'\n')
    print(full,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('contract','seal','official','report'))
    cmd=p.parse_args().mode
    if cmd=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[cmd]()
