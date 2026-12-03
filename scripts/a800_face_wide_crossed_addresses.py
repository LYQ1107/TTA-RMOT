"""Separate candidate selection from query selection on the frozen observation clock."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import a800_face_wide_randomized_live as run
from scripts.a800_face_measurement_tables import table

NAME='face_wide_crossed_addresses_20261204'
OUT=Path('/dev/shm')/NAME
PROTOCOL=run.PUBLIC/(NAME+'_PROTOCOL.md')


def mix(active,random):
    variants={'RANDOM_TRACK':[],'RANDOM_QUERY':[]}
    for a,b in zip(active,random,strict=True):
        t,q,k,view,others=a
        t1,q1,k1,view1,others1=b
        assert t==t1 and view==view1 and len(others)==len(others1)
        variants['RANDOM_TRACK'].append([t,q,k1,view,others])
        variants['RANDOM_QUERY'].append([t,q1,k,view,others1])
    return variants


def entries(item):
    guard=run.gaze.generation_guard()
    key,spec=item
    ref,_,base=run.addresses(spec)
    active,random=(base[x] for x in run.SIDES)
    variants=mix(active,random)
    expected=run.verified(spec['cost'])['stats']
    lengths={a:sum(len(x[-1])+1 for x in rows) for a,rows in variants.items()}
    assert all(n==expected['questions'] for n in lengths.values())
    assert all(len(x)==expected['roots'] for x in variants.values())
    old_root,old_cells=run.random_plan.addresses(active)
    _,new_cells=run.random_plan.addresses(random)
    mid=ref['mid']
    a,b=([row for row in slots if row[0]<=mid] for slots in (active,random))
    prefix=mix(a,b)
    counts={}
    for name,rows in variants.items():
        assert [row for row in rows if row[0]<=mid]==prefix[name]
        roots,cells=run.random_plan.addresses(rows)
        assert len(cells)==len(old_cells)==len(new_cells)
        counts[name]=dict(roots=len(roots),answers=len(cells),old_roots=len(old_root&roots),
                          old_answers=len(old_cells&cells),random_answers=len(new_cells&cells))
    assert not guard
    d,v=key.split('/')
    out=OUT/d/(v+'.json')
    run.write(out,dict(key=key,paired_unit=spec['pin']['evidence'],random_pin=spec['random'],
                      variants=variants,counts=counts,GT_open_attempts=0))
    return run.pinned(out)


def prepare():
    guard=run.gaze.generation_guard()
    registry=run.OUT/'registration.json'
    policy=run.read(registry)
    assert len(policy['units'])==148 and not policy['GT_open_attempts']
    with ProcessPoolExecutor(8) as stage:
        units=dict(stage.map(entries,policy['units'].items()))
    summary=defaultdict(lambda:defaultdict(Counter))
    for pin in units.items():
        row=run.verified(pin)
        for arm,data in row['counts'].items():
            summary[row['key'].split('/')[0]][arm].update(data)
    assert len(units)==148 and not guard
    receipt=dict(units=units,summary=summary,registration=run.sha(registry),protocol=run.sha(PROTOCOL),
                 GT_open_attempts=0,teacher_calls=0)
    run.write(OUT/'sealed.json',receipt)
    run.write(run.PUBLIC/(NAME+'.json'),dict(receipt,seal=run.sha(OUT/'sealed.json')))
    rows=[[d,a,x['roots'],x['answers'],x['old_roots'],x['old_answers'],x['random_answers']]
          for d,u in sorted(summary.items()) for a,x in u.items()]
    report=['# 区分选轨与选句的封存地址',
            '两条交叉臂各覆盖全部 148 单元。原时刻、视路、类别分层和逐槽答复数一致。'
            '生成过程教师调用和 GT 打开均为零。',
            table(['方向','置换变量','原有视觉槽','答复槽','原主动根重合','原主动答复重合','联合随机答复重合'],rows),
            '两条交叉臂仍需复验实际渲染成本，并采集真实答复。',
            f'[登记]({PROTOCOL.name}) · [地址散列]({NAME}.json)']
    (run.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print('CROSSED SELECTION PLANS SEALED',len(units),flush=True)


if __name__=='__main__':
    prepare()
