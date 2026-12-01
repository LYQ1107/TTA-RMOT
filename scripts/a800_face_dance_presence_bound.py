"""Post-evaluation label oracle for the remaining Dance scene-presence gap."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_delayed_oracle import oracle_evaluate
from scripts.a800_face_dance_early_presence import DIRECTIONS, NAME as PARENT, OUT as GATED
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, file_sha, read, seal_mask, subset_metadata,
)

NAME='face_dance_presence_bound_20261202'
OUT=GATED.parent/NAME
ARMS=('EMPTY_FILTER_ORACLE','FULL_PRESENCE_ORACLE')


def write_oracles(job):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt

    folder,h=job
    root=Path(folder)
    assert file_sha(root/'sealed.json')==h
    source=read(root/'sealed.json')
    assert not source['gt']
    old=source['base']
    active=next(x for x in source['tasks'] if x['method']=='AFFIRMATIVE')
    d,v=active['pair'],active['video']
    md=subset_metadata('Dance',v)
    p=np.array([bool(load_eval_gt(gt_root('Dance'),v,x['expression_id'])) for x in md['episodes']])
    ungated=mask_from_seal(Path(old['folder']),md)
    causal=mask_from_seal(Path(active['folder']),md)
    out=OUT/d/v
    tasks=[]
    for role,name in zip((causal,ungated),ARMS,strict=True):
        new=role & p[:,None]
        z=out/name
        seal_mask(z,md,new.ravel(),target='Dance',model=PAIRS[d][0],method=name,
                  GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                  extra=dict(offline_oracle_uses_GT=True,source_generation_GT_open_attempts=0))
        tasks.append(dict(pair=d,video=v,folder=str(z),method=name))
    atomic_json(out/'sealed.json',dict(offline_oracle=True,gt_present=int(p.sum()),tasks=tasks,source=h,
                                      baseline=active,
                                      files={a['method']:file_sha(Path(a['folder'])/'predictions_seal.json') for a in tasks}))
    return str(out),file_sha(out/'sealed.json'),tasks


def generate():
    base=GATED/'before_GT.json'
    pin=read(base)
    assert not pin['gt'] and pin['calls']==1766 and len(pin['units'])==50
    assert read(GATED/'official.json')['seal']==file_sha(base)
    assert read(PUBLIC/(PARENT+'.json'))['seal']==file_sha(base)
    with ProcessPoolExecutor(10) as p:
        all_=list(p.map(write_oracles,pin['units'].items()))
    units,tasks={p:h for p,h,_ in all_},[t for _,_,jobs in all_ for t in jobs]
    atomic_json(OUT/'offline_evidence.json',dict(offline_oracle=True,units=units,tasks=tasks,
                        no_teacher_calls=True,source=file_sha(base)))


def report():
    path=OUT/'offline_evidence.json'
    trace=read(path)
    assert trace['offline_oracle'] and read(OUT/'official.json')['seal']==file_sha(path)
    assert trace['source']==file_sha(GATED/'before_GT.json')
    ref={r[0]:r[2] for r in read(PUBLIC/(PARENT+'.json'))['full']}
    rows=[]
    combined={}
    for d in DIRECTIONS:
        arms={}
        units=[Path(p) for p in trace['units'] if Path(p).parent.name==d]
        assert len(units)==25
        valid=0
        for p in sorted(units):
            assert file_sha(p/'sealed.json')==trace['units'][str(p)]
            r=read(p/'sealed.json')
            assert r['offline_oracle']
            valid+=r['gt_present']
            for t in r['tasks']:
                assert r['files'][t['method']]==file_sha(Path(t['folder'])/'predictions_seal.json')
            for t in [dict(r['baseline'],method='AFFIRMATIVE'),*r['tasks']]:
                arms.setdefault(t['method'],[]).append(t)
        assert valid==40
        for arm,tasks in arms.items():
            result=metrics(tasks)
            h=result['HOTA']
            if arm=='AFFIRMATIVE':
                assert abs(h-ref[d])<1e-9
            rows.append([d,arm,h,h-ref[d],*[result[k] for k in ('DetA','AssA','IDF1')]])
            combined[d,arm]=h
    ceilings=[]
    for m in ARMS:
        counter=sum(combined.get((d,m),v) for d,v in ref.items() if d!='六方向等权')/6
        increases=counter-ref['六方向等权']
        ceilings.append([m,counter,increases])
    atomic_json(PUBLIC/(NAME+'.json'),dict(oracle=True,rows=rows,conditional_six=ceilings,source=file_sha(path)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 完美整句存在性在 Dance 上还能增加多少',
        '**离线真值诊断。** 固定当前 14,038 问的正式六方向组合作为参照。'
        '只替换 Dance 两向的整句存在性读出。EMPTY_FILTER_ORACLE 在空表达上清空已门控输出。'
        'FULL_PRESENCE_ORACLE 还为每个有目标表达恢复其原未门控名单。框、轨迹 ID 和名单在每种输入内逐行保持。',
        table(['方向','读出','HOTA','相对实际门控','DetA','AssA','IDF1'],rows),
        table(['仅离线诊断','只替换两向后的六向均值','相对真实 43.660'],ceilings),
        '这次衡量的是固定名单下两项具体改动，并非全局最优上界或可部署成绩。'
        '整句标签只在原预测与评价已经封存之后读入。无新教师和 GPU 调用。',
    ))+'\n')
    print(rows,ceilings,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('generate','evaluate','report'))
    phase=p.parse_args().phase
    if phase=='evaluate':
        src=OUT/'offline_evidence.json'
        z=read(src)
        assert z['offline_oracle'] and all(file_sha(Path(p)/'sealed.json')==sha for p,sha in z['units'].items())
        with ProcessPoolExecutor(16) as pool:
            result=list(pool.map(oracle_evaluate,z['tasks']))
        atomic_json(OUT/'official.json',dict(seal=file_sha(src),completed=result,offline_oracle_uses_GT=True))
    else:
        globals()[phase]()
