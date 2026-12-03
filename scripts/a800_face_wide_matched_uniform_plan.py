"""Plan a stratified randomization of the fixed wide-query observation budget."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np

from scripts import a800_face_packed_clock_full as clock
from scripts.a800_face_measurement_tables import table

NAME = 'face_wide_matched_uniform_plan_20261204'
OUT = Path('/dev/shm')/NAME
LIVE = OUT.with_name('face_wide_query_live_20261204_full')
PUBLIC = clock.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
read,write,sha = clock.read,clock.write,clock.sha
gaze = clock.gaze
VIEWS = ('CLIP','CROP','FRAME_BOX')


def permute(obs,types,groups,visits):
    rng = np.random.RandomState(0)
    result = []
    columns = gaze.by_frame(obs)
    for frame,rows in groupby(visits,key=lambda x:x[0]):
        where = columns[frame]
        track_map = {}
        for kind in np.unique(types[where]):
            ids = sorted(obs[where[types[where]==kind],1].tolist())
            track_map.update(zip(ids,rng.permutation(ids).tolist(),strict=True))
        query_map = {}
        for ids in groups:
            query_map.update(zip(ids,rng.permutation(ids).tolist(),strict=True))
        for t,q,k,view,others in rows:
            result.append([t,query_map[q],track_map[k],view,[query_map[i] for i in others]])
    return result


def addresses(rows):
    root = {(t,q,k) for t,q,k,_,_ in rows}
    cells = root | {(t,o,k) for t,_,k,_,others in rows for o in others}
    assert len(root)==len(rows)
    assert len(cells)==len(rows)+sum(len(o) for *_,o in rows)
    return root,cells


def contract():
    obs = np.array([[0,1],[0,2],[0,3],[1,2],[1,3]])
    kinds = np.array([1,1,2,1,2])
    groups = [[0,1],[2,3]]
    rows = [[0,1,1,'CROP',[0]],[0,3,3,'CROP',[2]],[1,1,2,'FRAME_BOX',[0]]]
    x = permute(obs,kinds,groups,rows)
    assert x[:2] == permute(obs[:3],kinds[:3],groups,rows[:2])
    assert len(addresses(x)[1])==6
    assert x[1][2]==3 and x[2][2]==2
    assert all(len(a[-1])==len(b[-1]) and a[3]==b[3] for a,b in zip(rows,x,strict=True))
    print('PASS stratified bijections, unique slots, exact quotas and causal prefix',flush=True)


def plan_unit(item):
    guard = gaze.generation_guard()
    ref,pin = item
    path = Path(ref)
    assert sha(path)==pin
    ans = read(path)
    assert not ans['GT_open_attempts']
    d,v = path.parts[-3:-1]
    p = LIVE/'plans'/d/(v+'.json')
    assert sha(p)==ans['plan']
    plan = read(p)
    src,h = plan['src']
    assert sha(Path(src))==h
    z = read(Path(src))
    _,_,_,target,md,obs,_,_ = clock.archive.bank(z['unit'])
    scope,scope_sha = plan['scope']
    scope_path = Path(scope)
    assert sha(scope_path)==scope_sha
    q_plan = scope_path.with_name('addresses.json')
    assert sha(q_plan)==read(scope_path)['address']
    chosen = dict(read(q_plan))
    old = [[t,q,k,view,chosen.get(i,[])] for i,(t,q,k,view,_) in enumerate(z['paid'])]
    assert {item[3] for item in old}.issubset(VIEWS)
    by_family = defaultdict(list)
    for j,e in enumerate(md['episodes']):
        signature = tuple(clock.shared.query_family(e['query_text'],view) for view in VIEWS)
        by_family[signature].append(j)
    groups = [by_family[k] for k in sorted(by_family,key=repr)]
    ty = clock.KINDS.typed_candidates(md['videos'][v])[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    new = permute(obs,ty,groups,old)
    mid = plan['mid']
    keep = obs[:,0]<=mid
    first = [r for r in old if r[0]<=mid]
    assert new[:len(first)]==permute(obs[keep],ty[keep],groups,first)
    assert [(x[0],x[3],len(x[4])) for x in new]==[(x[0],x[3],len(x[4])) for x in old]
    types = {(t,k):ty[i] for i,(t,k) in enumerate(obs)}
    families = {q:i for i,ids in enumerate(groups) for q in ids}
    for a,b in zip(old,new,strict=True):
        assert types[a[0],a[2]]==types[b[0],b[2]]
        assert [families[q] for q in [a[1],*a[4]]]==[families[q] for q in [b[1],*b[4]]]
    r0,c0 = addresses(old)
    r1,c1 = addresses(new)
    assert len(c1)==len(c0)==ans['cost']['calls']+ans['cost']['new_queries']
    root = OUT/d
    folder = root/(v+'.json')
    stats = dict(roots=len(r0),answers=len(c1),same_roots=len(r0&r1),same_addresses=len(c0&c1),
                 old_tracks=len({k for _,_,k in r0}),random_tracks=len({k for _,_,k in r1}),
                 tokens_reference=ans['cost']['tokens'])
    assert not guard
    write(folder,dict(key=f'{d}/{v}',source=item,slots=new,stats=stats,GT_open_attempts=0))
    return str(folder),sha(folder)


def prepare():
    guard = gaze.generation_guard()
    contract()
    source = LIVE/'evidence_seal.json'
    data = read(source)
    assert data['passed'] and not data['GT_open_attempts'] and len(data['units'])==148
    with ProcessPoolExecutor(6) as pool:
        plans = dict(pool.map(plan_unit,data['units'].items()))
    costs = defaultdict(Counter)
    for f in plans:
        row = read(Path(f))
        costs[row['key'].split('/')[0]].update(row['stats'])
    assert [sum(r[k] for r in costs.values()) for k in ('roots','answers','tokens_reference')]==[14038,146857,2422554]
    assert not guard and len(plans)==148
    receipt = dict(units=plans,source=sha(source),protocol=sha(PROTOCOL),costs=costs,GT_open_attempts=0)
    write(OUT/'plan.json',receipt)
    write(PUBLIC/(NAME+'.json'),dict(receipt,scope=sha(OUT/'plan.json')))
    rows = [[d,*[x[k] for k in ('roots','same_roots','answers','same_addresses','old_tracks','random_tracks')]]
           for d,x in sorted(costs.items())]
    text = ['# 宽查询的同帧分层随机化计划',
            '148 个单元全部核对。每个原付费槽保留帧、视路和整句数，按检测类别置换物理焦点，按视觉路由签名置换表达。'
            '统计是已封存地址的比较。教师调用、训练、GT 打开与实际新视觉 token 测量均为零。',
            table(['方向','视觉槽','重合原位置','答复槽','重合答复位置','原视频内物理 ID 个数之和','置换后个数之和'],rows),
            '[登记]('+PROTOCOL.name+') · [全量地址散列]('+NAME+'.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    print('MATCHED RANDOMIZED PLAN SEALED',dict(costs),flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','prepare'))
    globals()[cli.parse_args().stage]()
