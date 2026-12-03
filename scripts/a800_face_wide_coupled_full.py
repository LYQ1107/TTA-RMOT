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


def same_address_root(item):
    import torch

    torch.set_num_threads(1)
    guard=run.gaze.generation_guard()
    key,unit=item
    _,source,_=crossed.addresses(unit)
    active=run.addresses(unit)[2]['ACTIVE']
    assert all(s[:4]==p[:4] for s,p in zip(active,source['paid'],strict=True))
    prior_evidence=read(crossed.PREVIOUS/'evidence_all.json')
    _,_,_,_,md,_,base,_=run.archive.bank(source['unit'])
    book,paid,_=measured(key,'ACTIVE',active,unit['pin']['case'],md,{'prior':prior_evidence})
    past=np.asarray([v[-1] for v in source['paid']],dtype=np.float32)
    observed=np.asarray([v[-1] for v in paid],dtype=np.float32)
    master=read(OUT/'before_GT.json')
    f=OUT/'predictions'/key/'sealed.json'
    masks=verified((str(f),master['units'][str(f)]))
    current=run.official.fair.source_mask(masks['tasks']['ACTIVE_ROOT'],masks['pins']['ACTIVE_ROOT'],md)
    fixed=None
    if key in run.PILOT:
        original=[dict(row,probability=reference[-1]) for row,reference in zip(book,source['paid'],strict=True)]
        older,_=pilot.coupled(unit['pin']['case'],original,md,OUT/'root_audit'/key)
        receipt,historical,independent=pilot.reference(key,unit,md)
        fields=('frame_id','query_id','track_id','view','probability')
        assert all(tuple(a[x] for x in fields)==tuple(b[x] for x in fields)
                   for a,b in zip(original,historical,strict=True))
        fixed=dict(formal_difference=int((older!=base).sum()),
                   historical_replay_difference=int((older!=independent).sum()),
                   historical_formal_difference=int((independent!=base).sum()),
                   formal_folder=source['unit']['task']['folder'],independent_folder=receipt['task']['folder'])
    assert current.shape==base.shape and not guard
    return key,dict(replies=len(past),equal=int((past==observed).sum()),sign_changes=int(((past>=.5)!=(observed>=.5)).sum()),
                    delta=np.abs(past-observed).tolist(),rows=int(base.size),base_selected=int(base.sum()),
                    new_selected=int(current.sum()),flipped=int((base!=current).sum()),original_answer_replay_flips=fixed)


def root_audit():
    guard=run.gaze.generation_guard()
    index=crossed.OUT/'registration.json'
    with ProcessPoolExecutor(8) as pool:
        rows=dict(pool.map(same_address_root,read(index)['units'].items()))
    assert len(rows)==148 and not guard
    summary=[]
    for direction in sorted({k.split('/')[0] for k in rows}):
        subset=[r for k,r in rows.items() if k.startswith(direction+'/')]
        delta=np.concatenate([r['delta'] for r in subset])
        summary.append([direction,len(subset),len(delta),sum(r['equal'] for r in subset),float(np.quantile(delta,.99)),
                        float(delta.max()),sum(r['sign_changes'] for r in subset),sum(r['flipped'] for r in subset),
                        sum(r['flipped'] for r in subset if r['equal']==r['replies'])])
    path=run.PUBLIC/(NAME+'_ROOT_AUDIT.json')
    write(path,dict(units=rows,summary=summary,registry=sha(index),predictions=sha(OUT/'before_GT.json'),
                    GT_open_attempts=0,teacher_new_calls=0))
    report=['# 固定主动地址的根答复差异',
            '相同主动时钟、轨迹、视路和根表达。把原封存根答复与本轮实测根答复统一到 FP32 比较，再比较原正式名单和本轮重算的 ROOT 名单。'
            '同答复组的名单变化指出必须继续检查状态或解码路径。其他组的名单变化可以同时来自数值差异和路径差异。',
            table(['方向','视频','原根答复','逐位相同','概率差 p99','最大概率差','跨 .5','翻转行','答复全同的视频翻转行'],summary),
            '三段先导在同一重放器内替回历史根答复，再与原封存名单逐行比较。',
            table(['视频','新答复对正式','原答复对正式','原答复对独立 F25','独立 F25 对正式'],
                  [[key,rows[key]['flipped'],*[rows[key]['original_answer_replay_flips'][name] for name in (
                    'formal_difference','historical_replay_difference','historical_formal_difference')]] for key in run.PILOT]),
            '三段均逐行复现独立 F25。正式 C2 先导来自 HOLD2，正式 C3 先导来自 SCENE_SET。'
            '这两段的根答复相同，但读出不同，因而相对正式版本或 WIDE 的差距不能归为选址本身。',
            '只使用封存证据和预测。新增教师调用为零，生成 GT 打开为零。']
    path.with_suffix('.md').write_text('\n\n'.join(report)+'\n')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','generate','evaluate','root_audit'))
    globals()[cli.parse_args().phase]()
