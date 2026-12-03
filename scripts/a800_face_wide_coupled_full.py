"""Evaluate all four paid address tapes with a freshly reconstructed closed-form reader."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_wide_coupled_pilot as pilot
from scripts.a800_face_measurement_tables import table

crossed,run=pilot.crossed,pilot.run
NAME='face_wide_coupled_full_20261204'
OUT=crossed.OUT.with_name(NAME)
PROTOCOL=run.PUBLIC/(NAME+'_PROTOCOL.md')
READS=('ROOT','HOLD','HOLD_AT_WIDE','WIDE_AT_HOLD')
read,write,sha,verified,pinned=pilot.read,pilot.write,pilot.sha,pilot.verified,pilot.pinned


def prepare():
    guard=run.gaze.generation_guard()
    p=crossed.OUT/'registration.json'
    r=pilot.OUT/'reproduction.json'
    anchors=read(r)
    assert not anchors['GT_open_attempts'] and set(anchors['anchors'])==set(run.PILOT)
    assert all(not s['flipped'] and s['prefix'] for s in anchors['anchors'].values())
    book={a:pinned(root/'evidence_all.json') for a,root in (('new',crossed.OUT),('prior',crossed.PREVIOUS))}
    for source in book.values():
        data=verified(source)
        assert len(data['units'])==148 and data['passed'] and not data['GT_open_attempts']
    assert len(read(p)['units'])==148 and not guard
    write(OUT/'plan.json',dict(protocol=sha(PROTOCOL),registration=pinned(p),evidence=book,anchors=pinned(r),
                              GT_open_attempts=0))


def old_reference(unit,source,md,obs,base,raw,target):
    old=verified(unit['previous'])
    wide=run.official.fair.source_mask(old['tasks']['WIDE'],old['pins']['WIDE'],md)
    proof=verified(unit['pin']['evidence'])
    reply=Path(unit['pin']['evidence'][0]).with_name('scores.json')
    answers=verified((str(reply),proof['scores']))
    held=np.empty_like(raw)
    regenerated=run.clock.shared.replay(obs,raw,base,source['paid'],answers,ttl=run.archive.FPS[target],
                                        held_probabilities=held)['HOLD']
    np.testing.assert_array_equal(wide,regenerated)
    return old,wide,run.controls.wide_order(wide,raw,held,obs)


def measured(key,arm,slot,case,md,evidence):
    group='new' if arm in crossed.HYBRIDS else 'prior'
    folder=(crossed.OUT if group=='new' else crossed.PREVIOUS)/'evidence'/key
    marker=folder/'sealed.json'
    x=verified((str(marker),evidence[group]['units'][str(marker)]))
    values=folder/'scores.npz'
    assert x['scores']==sha(values) and not x['GT_open_attempts']
    with np.load(values,allow_pickle=False) as data:
        return pilot.make_book(slot,data[arm],data[arm+'_frontier'],case,md)


def one(item):
    import torch

    torch.set_num_threads(1)
    guard=run.gaze.generation_guard()
    key,unit=item
    start=perf_counter()
    folder=OUT/'predictions'/key
    finished=folder/'unit.json'
    frozen=OUT/'plan.json'
    if finished.exists():
        x=read(finished)
        assert x['plan']==sha(frozen) and verified(x['predictions'])['key']==key
        assert not x['GT_open_attempts']
        return pinned(finished)
    plan=read(frozen)
    evidence={a:verified(pin) for a,pin in plan['evidence'].items()}
    d,v=key.split('/')
    c=unit['pin']['case']
    spec,source,slots=crossed.addresses(unit)
    slots.update(run.addresses(unit)[2])
    _,_,_,target,md,obs,base,raw=run.archive.bank(source['unit'])
    old,wide,wide_rank=old_reference(unit,source,md,obs,base,raw,target)
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['BASE'])
    tasks={a:old['tasks'][a] for a in ('BASE','WIDE')}
    rows={}
    mid=spec['mid']
    before=obs[:,0]<=mid
    for arm in crossed.POLICIES:
        t0=perf_counter()
        book,paid,peers=measured(key,arm,slots[arm],c,md,evidence)
        assert len(book)==unit['pin']['calls']
        root,info=pilot.coupled(c,book,md,folder/arm)
        held=np.empty_like(raw)
        decoder=run.clock.shared.replay(obs,raw,root,paid,peers,ttl=run.archive.FPS[target],
                                       held_probabilities=held)
        hold=decoder['HOLD']
        if unit['pin']['audit']:
            short,_=pilot.coupled(c,book,md,folder/arm/'prefix',cutoff=mid)
            np.testing.assert_array_equal(short,root[:,before])
            new=run.clock.shared.replay(obs[before],raw[:,before],short,[r for r in paid if r[0]<=mid],
                                        [r for r in peers if r['t']<=mid],ttl=run.archive.FPS[target])
            np.testing.assert_array_equal(new['HOLD'],hold[:,before])
        rank=run.controls.wide_order(hold,raw,held,obs)
        unlocked=np.zeros_like(hold)
        np.testing.assert_array_equal(run.controls.project(rank,hold,unlocked,obs),hold)
        np.testing.assert_array_equal(run.controls.project(wide_rank,wide,unlocked,obs),wide)
        matched=run.controls.project(rank,wide,unlocked,obs)
        reverse=run.controls.project(wide_rank,hold,unlocked,obs)
        for name,mask in zip(READS,(root,hold,matched,reverse),strict=True):
            label=f'{arm}_{name}'
            tasks[label]=run.official.compact.save_mask(folder/label,md,mask.ravel(),card,label,tasks['BASE'])
        rows[arm]=dict(adapt_seconds=info['adapt_and_emit_sec'],seconds=perf_counter()-t0,
                       root=len(book),nominal_view_mismatches=info['observed_view_changes'],prefix=unit['pin']['audit'])
    assert not guard
    pred=run.official.seal(folder,dict(key=key,tasks=tasks,audit=rows))
    write(finished,dict(predictions=pred,plan=sha(frozen),key=key,seconds=perf_counter()-start,
                        GT_open_attempts=0,details=rows))
    print('CLOSED FORM FULL UNIT',key,flush=True)
    return pinned(finished)


def generate():
    guard=run.gaze.generation_guard()
    start=perf_counter()
    file=OUT/'plan.json'
    doc=read(file)
    assert doc['protocol']==sha(PROTOCOL) and not doc['GT_open_attempts']
    registry=verified(doc['registration'])['units']
    workers=16
    with ProcessPoolExecutor(workers) as pool:
        stage=dict(pool.map(one,registry.items()))
    assert len(stage)==148 and not guard
    sealed={}
    for stamp in stage.items():
        row=verified(stamp)
        p,h=row['predictions']
        assert not row['GT_open_attempts'] and verified(row['predictions'])['key']==row['key']
        sealed[p]=h
    write(OUT/'before_GT.json',dict(units=sealed,replay=stage,sources=dict([pinned(file)]),
          seconds=perf_counter()-start,totals=dict(videos=148,queries=3506,teacher_new_calls=0,workers=workers),GT_open_attempts=0))
    print('CLOSED FORM FULLY SEALED',len(sealed),flush=True)


def evaluate():
    methods=[f'{arm}_{name}' for arm in crossed.POLICIES for name in READS]
    comparisons=[(left,right) for arm in crossed.POLICIES for left,right in (
        (f'{arm}_HOLD','WIDE'),(f'{arm}_HOLD_AT_WIDE','WIDE'),(f'{arm}_HOLD',f'{arm}_WIDE_AT_HOLD'),
        (f'{arm}_HOLD',f'{arm}_ROOT'))]
    comparisons.extend((f'{arm}_{name}',f'ACTIVE_{name}')
                       for arm in crossed.POLICIES if arm!='ACTIVE' for name in ('HOLD','HOLD_AT_WIDE'))
    scores=run.official.evaluate(OUT,methods=methods,expected_units=148,comparisons=comparisons)
    metrics=scores['metrics']['native']
    earlier=read(run.PUBLIC/(crossed.PREVIOUS.name+'.json'))['scores']['metrics']['native']
    assert all(r['WIDE']['HOTA']==earlier[d]['WIDE']['HOTA'] for d,r in metrics.items())
    head=['方向','地址','历史正式','WIDE',*READS,'原生差','固定 WIDE 人数排序差','固定自身人数排序差']
    rows=[]
    gains={}
    for d,r in metrics.items():
        gains[d]={}
        for a in crossed.POLICIES:
            root,hold,out,rev=(r[f'{a}_{name}']['HOTA'] for name in READS)
            first,reference=r['BASE']['HOTA'],r['WIDE']['HOTA']
            gains[d][a]=(hold-reference,out-reference,hold-rev)
            rows.append([d,a,first,reference,root,hold,out,rev,*gains[d][a]])
    macro={a:np.mean([v[a] for v in gains.values()],axis=0).tolist() for a in crossed.POLICIES}
    main={a:{name:float(np.mean([r[f'{a}_{name}']['HOTA'] for r in metrics.values()])) for name in READS}
          for a in crossed.POLICIES}
    master=read(OUT/'before_GT.json')
    audits={}
    for stamp in master['replay'].items():
        receipt=verified(stamp)
        audits[receipt['key']]=receipt['details']
    result=dict(scores=scores,gains=gains,macro_gains=macro,macro_HOTA=main,replays=master['replay'],
                forecast_audits=audits,plan=sha(OUT/'plan.json'),GT_open_attempts=0)
    write(run.PUBLIC/(NAME+'.json'),result)
    doc=['# 原闭环的全量同预算交叉结果',
         '每条地址臂覆盖 148 单元和 3,506 条表达。ROOT 只消费本臂根答复，HOLD 随后使用本臂'
         '已付费的额外问答。双向人数匹配在全部候选上逐帧逐句执行。',
         table(['地址',*READS,'原生差','固定 WIDE 人数排序差','固定自身人数排序差'],
               [[a,*main[a].values(),*macro[a]] for a in crossed.POLICIES]),
         table(head,rows),
         f'预测重放墙钟 {master["seconds"]:.2f} 秒，独立官评 {scores["eval_seconds"]:.2f} 秒。'
         '没有新增教师调用，生成 GT 打开为 0，官评聚合误差为 0.0。'
         '正式候选保持固定，WIDE 参照在六方向逐行重算。该重放计时使用已封存答复。',
         f'[登记]({PROTOCOL.name}) · [完整指标、区间及审计]({NAME}.json)']
    (run.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('CLOSED FORM FULL OFFICIAL',macro,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','generate','evaluate'))
    globals()[cli.parse_args().phase]()
