"""Evaluate the already-tested occupancy rule on the fixed six-direction DEV composition."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from scripts.a800_face_generic_reassign import OUT as SPORTS
from scripts.a800_face_generic_reassign_report import NAME as PREVIOUS
from scripts.a800_face_kitti_tracker_type import OUT as KITTI
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_team_occupancy import atomic_json, cohort, file_sha, official_part, read, report, unit
from scripts.a800_face_track_allocation import OUT as TRACK
from scripts.a800_face_identity_edge import OUT as EDGE
from scripts.a800_face_identity_edge_report import visual_cost

NAME='face_team_six_direction_20261202'
OUT=SPORTS.parent/NAME


def generate():
    targets=[c for c in cohort('full') if c['pair'] in ('C3','C4')]
    with ProcessPoolExecutor(8) as pool:
        z=list(pool.map(partial(unit,destination=OUT,source_mode='FEEDBACK'),targets))
    assert len(z)==90
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in z},tasks=[t for _,_,items in z for t in items]))


def supplement():
    report(destination=OUT,source_mode='FEEDBACK',name=NAME+'_sports',
           title='将独立球队人数证据移植到另一条真实问答流',
           context='同一预注册人数和排序规则用于 FEEDBACK，而原验证以 KEEP 为父方案。')


def full_report():
    p=OUT/'before_GT.json'
    z=read(p)
    assert not z['gt'] and file_sha(p)==read(OUT/'official.json')['seal']
    old_full=PUBLIC/(PREVIOUS+'.json')
    refs=read(old_full)
    assert refs['seal']==file_sha(SPORTS/'before_GT.json')
    local=read(PUBLIC/(NAME+'_sports.json'))
    assert local['seal']==file_sha(p)
    rows,costs,receipt,balances=[],[],{},[]
    sources={}
    nqueries=0
    for d in ('C1','C2','C3','C4','C5','C6'):
        clips=sorted(c['evaluated_video'] for c in cohort('full') if c['pair']==d)
        adapt=[]
        base=[]
        money=Counter()
        for v in clips:
            paid=EDGE/'RSI'/d/v
            cursor=read(paid/'sealed.json')
            assert file_sha(paid/'actions.json')==cursor['files']['actions.json'] and not cursor['GT_open_attempts']
            money.update(calls=cursor['calls'])
            if d in ('C3','C4'):
                root=OUT/d/v
                h=file_sha(root/'sealed.json')
                assert z['units'][str(root)]==h
                s=read(root/'sealed.json')
                base.append(s['base'])
                adapt.append(next(t for t in s['tasks'] if t['method']=='TWO_GROUP'))
                pay=SPORTS/'FEEDBACK'/d/v/'sealed.json'
                assert s['source']==file_sha(pay)
                measurement=read(pay)
                money.update(qwen_forward=measurement['cost']['forward'],tokens=measurement['cost']['tokens'],
                             old_stream=measurement['wall'],new_cpu=s['postprocess_seconds'])
            else:
                if d in ('C2','C5'):
                    root=KITTI/'outputs'/d/v
                    pin=read(KITTI/'before_GT.json')['units'][str(root)]
                    assert pin==file_sha(root/'sealed.json')
                    fs=next(m for m in read(root/'sealed.json')['tasks'] if m['method']=='TYPE_GENERIC')
                else:
                    root=TRACK/'live'/d/v
                    pin=read(TRACK/'before_GT.json')['units'][str(root)]
                    assert pin==file_sha(root/'sealed.json')
                    fs=next(m for m in read(root/'sealed.json')['tasks'] if m['method']=='LAST')
                base.append(fs)
                adapt.append(fs)
                tokens,peak,forward=visual_cost(paid,with_time=True)
                money.update(tokens=tokens,qwen_forward=forward,old_stream=cursor['wall'])
        nqueries+=sum(len(read(Path(x['folder'])/'predictions_seal.json')['episodes']) for x in adapt)
        a=metrics(adapt)
        b=metrics(base)
        matched=max(refs['results'][d]['matched'].values())
        full_single=refs['results'][d]['full']['SINGLE']
        full=max(refs['results'][d]['full'].values())
        rows.append([d,len(clips),b['HOTA'],a['HOTA'],a['HOTA']-b['HOTA'],matched,a['HOTA']-matched,
                     full_single,a['HOTA']-full_single,full,a['HOTA']-full])
        costs.append([d,*[money[k] for k in ('calls','tokens','qwen_forward','old_stream','new_cpu')]])
        if d in ('C3','C4'):
            x=next(a for a in local['bootstrap'] if a[:2]==[d,'TWO_GROUP'])
            balances.append([d,x[2],x[3]])
        sources[d]=adapt
        receipt[d]=dict(new=a,parent=b,cost=money)
    assert sum(r[1] for r in rows)==148 and sum(x[1] for x in costs)==14038 and nqueries==3506
    macro=np.asarray([row[2:] for row in rows]).mean(0)
    assert abs(macro[0]-next(x[1] for x in refs['mixed'] if x[0]=='FEEDBACK'))<1e-9
    atomic_json(PUBLIC/(NAME+'.json'),dict(data=receipt,macro=macro.tolist(),source=file_sha(p),
                                          six_direction_sources=sources,gt=0,new_calls=0,video_queries=nqueries))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 独立球队名单进入既有六方向 DEV 组合',
        '保留冻结组合同样的真实收费和预测前端。在上轮已封存 FEEDBACK 真实问答流上仅应用新裸球队人数读出，'
        'C1/C6 用旧 LAST，C2/C5 用已封存 TYPE_GENERIC。共 148 方向–剪辑与 3,506 条视频–表达，新增 Qwen 调用为零。'
        '两份全量足步基线和相同逻辑调用配额基线直接用原官方实测。',
        table(['方向','剪辑','原组合','新组合','新减原','最强同调用25%','新减同调用',
               '100%单框','新减单框','最强100%','新减最强100%'],rows+[['六向宏平均',148,*macro.tolist()]]),
        table(['方向','新组合减原组合','95%原录像聚类区间'],balances),
        table(['方向','收费调用','实付视觉 token','教师前向累计秒','历史流累计秒','新增因果解码CPU秒'],costs),
        '原组合和新组合的真实调用与输入完全相同。前向秒汇总原付费批的实测记录，剪辑流耗时可能含历史复用。不同方向的历史流程不能混作本版本同硬件冷启动提速。'
        '六向数据全属于 DEV，绝不以此量化泛化、等真实 token 训练优势或完整三项消融。'
        '方向的完整候选、输出人数、和目标帧标签仅由官方封存后评估计量。',
        '[Sports 迁移报告](face_team_six_direction_20261202_sports.md) · [原始人数对照](face_team_occupancy_20261202.md)',
    ))+'\n')
    print(macro.tolist(),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('generate','official','report'))
    m=p.parse_args().mode
    if m=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    elif m=='report':
        supplement()
        full_report()
    else:
        generate()
