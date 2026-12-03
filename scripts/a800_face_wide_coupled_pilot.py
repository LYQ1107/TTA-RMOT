"""Replay the full closed-form reader on each policy's own measured root and peer tape."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_causal_f25_independent as f25
from scripts import a800_face_persistence_allocation_pilot as existing
from scripts import a800_face_wide_crossed_live as crossed
from scripts.a800_face_measurement_tables import table

NAME='face_wide_coupled_pilot_20261204'
OUT=crossed.OUT.with_name(NAME)
run=crossed.run
read,write,sha,verified,pinned=crossed.read,crossed.write,crossed.sha,crossed.verified,crossed.pinned
prior,gaze=existing.prior,existing.gaze
PROTOCOL=run.PUBLIC/(NAME+'_PROTOCOL.md')
READS=('ROOT','HOLD','HOLD_AT_ROOT','ROOT_AT_HOLD')


def coupled(c,book,md,dest,cutoff=None):
    dest.mkdir(parents=True,exist_ok=True)
    queries=verified((c['temporal_queries'],c['temporal_queries_sha256']))['queries']
    ids=[x['query_id'] for x in queries]
    views=[x['view'] for x in queries]
    nominal=dict(zip(ids,views,strict=True))
    # The existing frozen reader consumes addresses and probabilities. Keep the actual
    # physical view in each journal row and adapt the nominal request check at this boundary.
    journal=[dict(row,view=nominal[row['query_id']],observed_view=row['view']) for row in book]
    agents=[]
    def factory(*args):
        model=existing.SlotRanker(*args,case=c,original=book,times=(),ids=ids,views=views,
                                  kinds=np.zeros(len(ids),int),classes={},arm='DONOR',root=dest)
        agents.append(model)
        return model
    outputs={}
    _,fresh,stats=gaze.stream(c,None,dest,cutoff=cutoff,journal=journal,ranker_class=factory,
                             extra_readouts=outputs,external_budget=False,feature_root=gaze.INPUT/'student'/c['pair'])
    learner,=agents
    assert not fresh
    used=[r for r in book if cutoff is None or r['frame_id']<=cutoff]
    assert stats['actual_calls']==len(used)
    stats['observed_view_changes']=sum(r['view']!=nominal[r['query_id']] for r in used)
    return prior.masks(c,md,used,outputs,learner,cutoff),stats


def inputs():
    f=crossed.OUT/'registration.json'
    scope=read(f)
    assert not scope['GT_open_attempts'] and len(scope['units'])==148
    return scope['units']


def reference(key,unit,md):
    p=f25.OUT/'units'/key/'sealed.json'
    x=read(p)
    assert not x['GT_open_attempts']
    ref=read(f25.OUT/'before_GT.json')
    assert ref['units'][str(p.parent)]==sha(p)
    plan=verified(unit['pin']['plan'])
    assert plan['book']==[x['book'],x['answers_sha']]
    y=gaze.mask_from_seal(Path(x['task']['folder']),md)
    return x,verified(plan['book']),y


def reproduce(key):
    import torch

    torch.set_num_threads(1)
    guard=run.gaze.generation_guard()
    unit=inputs()[key]
    plan,source,_=crossed.addresses(unit)
    _,_,_,_,md,obs,_,_=run.archive.bank(source['unit'])
    ref,book,expected=reference(key,unit,md)
    root=OUT/'reproduction'/key
    root.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    real,stats=coupled(unit['pin']['case'],book,md,root)
    prefix,_=coupled(unit['pin']['case'],book,md,root/'prefix',plan['mid'])
    np.testing.assert_array_equal(prefix,real[:,obs[:,0]<=plan['mid']])
    diff=int((real!=expected).sum())
    assert not guard
    doc=dict(key=key,flipped=diff,reference_selected=int(expected.sum()),selected=int(real.sum()),
             official_reference=ref['task'],root_answers=len(book),wall=perf_counter()-start,
             adaptation=stats['adapt_and_emit_sec'],GT_open_attempts=0,prefix=True)
    write(root/'sealed.json',doc)
    print('COUPLED HISTORICAL REPLAY',key,diff,flush=True)
    return key,doc


def make_book(slots,reply,frontier,c,md):
    root,peers,packed=[],[],[]
    episodes=md['episodes']
    cursor=0
    v,t=c['evaluated_video'],c['target']
    for (frame,q,track,view,extra),observed in zip(slots,frontier,strict=True):
        assert int(observed)<=frame
        width=len(extra)+1
        values=[float(x) for x in reply[cursor:cursor+width]]
        assert len(values)==width
        cursor+=width
        p,*others=values
        ep=episodes[q]
        root.append(dict(frame_id=frame,query_id=ep['expression_id'],query_text=ep['query_text'],track_id=track,
                         view=view,probability=p,video_id=v,target=t,causal_frames=[int(observed)]))
        packed.append((frame,q,track,view,p))
        if extra:
            peers.append(dict(t=frame,q=q,track=track,probabilities=[(i,'',x) for i,x in zip(extra,others,strict=True)]))
    assert cursor==len(reply)
    return root,packed,peers


def trial(item):
    import torch

    torch.set_num_threads(1)
    start=perf_counter()
    guard=run.gaze.generation_guard()
    key,arm=item
    unit=inputs()[key]
    c=unit['pin']['case']
    plan,source,slots=crossed.addresses(unit)
    slots.update(run.addresses(unit)[2])
    _,_,_,target,md,obs,_,raw=run.archive.bank(source['unit'])
    recorded_root=crossed.OUT if arm in crossed.HYBRIDS else crossed.PREVIOUS
    path=recorded_root/'evidence'/key/'scores.npz'
    receipt=path.with_name('sealed.json')
    evidence=read(recorded_root/('evidence_pilot.json' if arm in crossed.HYBRIDS else 'evidence_all.json'))
    proof=verified((str(receipt),evidence['units'][str(receipt)]))
    assert not proof['GT_open_attempts'] and proof['scores']==sha(path)
    with np.load(path,allow_pickle=False) as p:
        book,paid,extras=make_book(slots[arm],p[arm],p[arm+'_frontier'],c,md)
    assert len(book)==proof['budget'][arm]['calls']
    root=OUT/'predictions'/key/arm
    root.mkdir(parents=True,exist_ok=True)
    own,stats=coupled(c,book,md,root)
    values=run.clock.shared.replay(obs,raw,own,paid,extras,ttl=run.archive.FPS[target])
    mid=plan['mid']
    before=obs[:,0]<=mid
    short,_=coupled(c,book,md,root/'prefix',mid)
    np.testing.assert_array_equal(short,own[:,before])
    local=run.clock.shared.replay(obs[before],raw[:,before],short,[x for x in paid if x[0]<=mid],
                                  [x for x in extras if x['t']<=mid],ttl=run.archive.FPS[target])
    for name in ('HOLD','HOLD_AT_BASE','BASE_AT_HOLD'):
        np.testing.assert_array_equal(local[name],values[name][:,before])
    old=verified(unit['previous'])
    d,v=key.split('/')
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['BASE'])
    native=(own,values['HOLD'],values['HOLD_AT_BASE'],values['BASE_AT_HOLD'])
    masks={}
    for label,bits in zip(READS,native,strict=True):
        name=f'{arm}_{label}'
        masks[name]=run.official.compact.save_mask(root/name,md,bits.ravel(),card,name,old['tasks']['BASE'])
    assert not guard
    info=dict(key=key,arm=arm,root_replies=len(book),teacher_new_calls=0,wall=perf_counter()-start,
              adapt=stats['adapt_and_emit_sec'],observed_view_changes=stats['observed_view_changes'],
              GT_open_attempts=0,prefix=True)
    info['result']=run.official.seal(root,dict(key=key,tasks=masks,audit=info.copy()))
    write(root/'fit.json',info)
    print('COUPLED FOUR POLICY PILOT',key,arm,flush=True)
    return item,info


def pilot():
    guard=run.gaze.generation_guard()
    with ProcessPoolExecutor(6) as pool:
        anchors=dict(pool.map(reproduce,run.PILOT))
    write(OUT/'reproduction.json',dict(anchors=anchors,protocol=sha(PROTOCOL),GT_open_attempts=0))
    assert all(not v['flipped'] for v in anchors.values()),anchors
    with ProcessPoolExecutor(8) as pool:
        arms=dict(pool.map(trial,[(key,arm) for key in run.PILOT for arm in crossed.POLICIES]))
    seals={}
    units=inputs()
    for key in run.PILOT:
        old=verified(units[key]['previous'])
        tasks={a:old['tasks'][a] for a in ('BASE','WIDE')}
        rows={}
        for arm in crossed.POLICIES:
            x=arms[key,arm]
            assert not x['GT_open_attempts']
            tasks.update(verified(x['result'])['tasks'])
            rows[arm]=x
        file,proof=run.official.seal(OUT/'predictions'/key,dict(key=key,tasks=tasks,audit=rows))
        seals[file]=proof
    assert len(seals)==3 and not guard
    write(OUT/'before_GT.json',dict(units=seals,sources=dict(map(pinned,(OUT/'reproduction.json',
          crossed.OUT/'evidence_pilot.json',crossed.PREVIOUS/'evidence_all.json'))),
          seconds=sum(x['wall'] for x in arms.values()),totals=dict(videos=3),GT_open_attempts=0))


def evaluate():
    methods=[f'{arm}_{mode}' for arm in crossed.POLICIES for mode in READS]
    comparisons=[(f'{a}_HOLD',f'{a}_ROOT') for a in crossed.POLICIES]
    scores=run.official.evaluate(OUT,methods=methods,expected_units=3,comparisons=comparisons)
    anchors=read(OUT/'reproduction.json')
    write(run.PUBLIC/(NAME+'.json'),dict(reproduction=anchors,scores=scores))
    rows=[[d,arm,r['BASE']['HOTA'],r['WIDE']['HOTA'],*[r[f'{arm}_{a}']['HOTA'] for a in READS]]
          for d,r in scores['metrics']['native'].items() for arm in crossed.POLICIES]
    doc=['# 原闭环的同预算交叉先导',
         '三域各一段，历史独立 F25 根答复重放逐行一致。四臂使用自己真实付费的根答复和额外答复，'
         '中点前缀逐位通过。没有新增教师调用，生成 GT 打开为 0。',
         table(['方向','地址','正式历史参照','宽查询参照',*READS],rows),
         'HOLD_AT_ROOT 沿用本臂 ROOT 人数，ROOT_AT_HOLD 沿用本臂 HOLD 人数。'
         '本先导对应各方向单段 DEV，精确官评聚合误差为 0.0。',
         f'[登记]({PROTOCOL.name}) · [精确指标]({NAME}.json)']
    (run.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('COUPLED PILOT OFFICIAL',rows,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('pilot','evaluate'))
    globals()[cli.parse_args().phase]()
