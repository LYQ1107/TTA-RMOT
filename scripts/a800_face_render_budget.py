"""Observe, infer and adapt under an exactly shared physical rendering budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts.a800_face_generic_prior import ScopedGaze, panel
from scripts.a800_face_generic_reassign import (
    OUT as BASE, MeteredTeacher, admit, atomic_json, configure_worker, file_sha,
    generation_guard, official_part, read, run,
)
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official


NAME = 'face_render_budget_20261202'
OUT = BASE.parent / NAME
ARMS = ('BUDGET_KEEP', 'BUDGET_REDIRECT', 'BUDGET_FIXED', 'BUDGET_RECURSIVE')
RENDER_NAMES = ('FOVEAL_CLEAN', 'DORSAL_SPATIAL')
MODES = {'BUDGET_KEEP':'KEEP', 'BUDGET_REDIRECT':'REDIRECT',
         'BUDGET_FIXED':'PRESERVE_FIXED', 'BUDGET_RECURSIVE':'PRESERVE_RECURSIVE'}


def routes_for(queries):
    return np.array([RENDER_NAMES.index(classify_semantic_cortical_route(x['query_text'], x['view'])[0])
                     for x in queries])


def project(q, k, tracks, render, priority, already_paid):
    count = len(q)
    dual = (already_paid + count) // 6 - already_paid // 6
    available = np.bincount(render, minlength=2) * len(tracks)
    dual = int(np.clip(dual, max(0, count-available[0]), min(available[1], count)))
    remaining = np.array([count-dual, dual])
    chosen = list(zip(q,k,strict=True))
    gaps = []
    for slot, (a,b) in enumerate(chosen):
        kind = render[a]
        if remaining[kind]:
            remaining[kind] -= 1
        else:
            gaps.append(slot)
    if not gaps:
        return q, k
    used = set(chosen)
    for kind, demand in enumerate(remaining):
        if not demand:
            continue
        r, c = np.nonzero(np.broadcast_to((render == kind)[:,None], priority.shape))
        order = np.lexsort((tracks[c], r, -priority[r,c]))
        spare = [(r[i],c[i]) for i in order if (r[i],c[i]) not in used]
        for _ in range(demand):
            chosen[gaps.pop(0)] = spare.pop(0)
    i,j = np.asarray(chosen).T
    assert len(set(chosen)) == count and sum(render[i]) == dual
    return i,j


class RenderGaze(ScopedGaze):
    def __init__(self,*args,mode,views,render,**kw):
        super().__init__(*args,mode=MODES[mode],views=views,**kw)
        if mode == 'BUDGET_KEEP':
            self.mode = 'KEEP'
        self.render = render

    def project_addresses(self, frame, q, k, tracks, probs, prediction):
        priority = 4*prediction*(1-prediction) + np.abs(probs[0]-probs[1])
        a,b = project(q,k,tracks,self.render,priority,self.count)
        kept = (a == q) & (b == k)
        if not np.all(kept):
            self.tested = [item for item in self.tested if kept[item[1]] and kept[item[2]]]
            active = set(zip(a,b,strict=True))
            self.selected_pairs = [(i,j,l) for i,j,l in self.selected_pairs if (i,j) in active and (i,l) in active]
            self.pending = []
            for i,j in zip(a,b,strict=True):
                tr = int(tracks[j])
                past = self.parents.prev.get(tr)
                self.pending.append(dict(frame=int(frame), q=int(i), track=tr,
                    proposed=bool(past[i]) if past is not None else False,
                    fresh=(i,tr) not in self.parents.checked, parent_mean=float(self.parents.num[i]/self.parents.den[i])))
        return a,b

    def alternative_addresses(self, source, available):
        return np.nonzero(available & (self.render == self.render[source])[:,None] &
                          (self.views == self.views[source])[:,None])


def contract():
    tracks = np.array([8,4])
    render = np.array([0,1,0])
    prior = np.array([[.3,.5],[.7,.6],[.9,.8]])
    for paid in range(12):
        for n in range(1,5):
            slots = list(np.ndindex(prior.shape))[:n]
            q,k = np.asarray(slots).T
            a,b = project(q,k,tracks,render,prior,paid)
            assert len(set(zip(a,b,strict=True))) == n
            assert sum(render[a]) == ((paid+n)//6-paid//6)
    a,b = project(np.zeros(2,dtype=int),np.arange(2),tracks,np.array([1]),prior[:1],0)
    assert list(zip(a,b,strict=True)) == [(0,0),(0,1)]
    print('render contract: exact feasible budgets, unique addresses and route-absent fallback',flush=True)


def worker(slot):
    import torch

    configure_worker()
    torch.cuda.set_per_process_memory_fraction(.16)
    plan = read(OUT/'plan.json')
    teacher = MeteredTeacher(OUT/f'worker_{slot}.sqlite')
    seals = {}
    for index,x in plan['shards'][slot]:
        f = Path(x['temporal_queries'])
        assert x['temporal_queries_sha256'] == file_sha(f)
        queries = read(f)['queries']
        builder = partial(RenderGaze,views=[t['view'] for t in queries],render=routes_for(queries))
        for j in range(len(ARMS)):
            m = ARMS[(j+index)%len(ARMS)]
            path,h = run(x,m,teacher,work_root=OUT,ranker=builder)
            seals[path] = h
    frozen = teacher.client.backend.seal_frozen() if teacher.client else None
    if teacher.client:
        assert frozen['frozen_parameters_unchanged']
        teacher.client.close()
    atomic_json(OUT/f'worker_{slot}.json',dict(seals=seals,frozen=frozen))


def launch():
    contract()
    guard = generation_guard()
    cases = panel()
    OUT.mkdir(parents=True,exist_ok=True)
    plan = OUT/'plan.json'
    if not plan.exists():
        cards,snapshot = admit()
        assert cards
        shards = [[] for _ in cards]
        load = np.zeros(len(cards))
        for index,c in sorted(enumerate(cases),key=lambda x:-x[1]['logical_budget']):
            i = int(load.argmin())
            load[i] += c['logical_budget']
            shards[i].append((index,c))
        atomic_json(plan,dict(gpus=cards,admission=snapshot,shards=shards))
    p = read(plan)
    active = [i for i, shard in enumerate(p['shards']) if shard]

    def start(i):
        if (OUT/f'worker_{i}.json').exists():
            return
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_render_budget','worker','--slot',str(i)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=p['gpus'][i]),stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(len(active)) as pool:
        list(pool.map(start,active))
    units = {f:h for i in active for f,h in read(OUT/f'worker_{i}.json')['seals'].items()}
    assert len(units) == len(cases)*len(ARMS) and not guard
    grouped = defaultdict(dict)
    tasks = []
    for f,h in units.items():
        path = Path(f)
        assert h == file_sha(path/'sealed.json')
        z = read(path/'sealed.json')
        assert not z['gt'] and file_sha(path/'actions.json') == z['files']['actions.json']
        mode,d,v = path.parts[-3:]
        actions = read(path/'actions.json')
        grouped[d,v][mode] = (Counter((a['frame_id'],classify_semantic_cortical_route(a['query_text'],a['view'])[0])
                                    for a in actions),z['cost']['tokens'])
        assert len(actions) == z['cost']['calls'] and all(not a['cache_hit'] for a in actions)
        assert all(max(a['causal_frames']) <= a['frame_id'] for a in actions)
        assert z['virtual'] == (z['replaced'] if mode in ARMS[2:] else 0)
        for task in z['tasks']:
            assert file_sha(Path(task['folder'])/'predictions_seal.json') == z['pins'][task['method']]
        tasks.extend(z['tasks'])
    for group in grouped.values():
        assert len(group) == len(ARMS) and all(x == group[ARMS[0]] for x in group.values())
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=units,tasks=tasks,panel=len(cases),
        exact_render_budget=True,real_calls=sum(sum(next(iter(v.values()))[0].values()) for v in grouped.values())*len(ARMS)))
    print(len(units),len(tasks),flush=True)


def report():
    src = OUT/'before_GT.json'
    p = read(src)
    assert not p['gt'] and file_sha(src) == read(OUT/'official.json')['seal']
    tasks = defaultdict(lambda: defaultdict(dict))
    costs = defaultdict(Counter)
    for f,h in p['units'].items():
        path = Path(f)
        assert h == file_sha(path/'sealed.json')
        mode,d,v = path.parts[-3:]
        z = read(path/'sealed.json')
        costs[d,mode].update(z['cost'])
        costs[d,mode].update(time=z['wall'],virtual=z['virtual'],redirects=z['replaced'])
        tasks[d][v].update({t['method']:t for t in z['tasks']})
    data, rows, effects, budget, gates = {}, [], [], [], []
    for d,items in sorted(tasks.items()):
        official_rows = {v:{m:official([t]) for m,t in pack.items()} for v,pack in items.items()}
        cards = {}
        for m in ARMS:
            budget.append([d,m,*[costs[d,m][k] for k in ('calls','tokens','forward','time','redirects','virtual')]])
            for readout in ('HOLD','SCOPE'):
                name = m+'_'+readout
                value = metrics([t[name] for t in items.values()])
                cards[name] = value
                rows.append([d,m,readout,len(items),*[value[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        comparisons = {}
        for a,b in [(ARMS[1],ARMS[0]),(ARMS[2],ARMS[0]),(ARMS[3],ARMS[0]),(ARMS[3],ARMS[1]),(ARMS[3],ARMS[2])]:
            z = intervals(official_rows,a+'_SCOPE',b+'_SCOPE',False)
            effects.append([d,a,b,z['delta'],ci(z['ci95'])])
            comparisons[a+'-'+b] = z
        primary = comparisons[ARMS[3]+'-'+ARMS[0]]
        gates.append([d, primary['delta']>=.5, primary['ci95'][0]>0,
            comparisons[ARMS[3]+'-'+ARMS[1]]['delta']>0,comparisons[ARMS[3]+'-'+ARMS[2]]['delta']>0])
        data[d] = dict(metrics=cards,comparisons=comparisons,costs={m:dict(costs[d,m]) for m in ARMS})
    passed = all(all(x[1:]) for x in gates)
    atomic_json(PUBLIC/(NAME+'.json'),dict(data=data,gates=gates,passed=passed,gt=0,seal=file_sha(src),real_calls=p['real_calls']))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 双图与单图真实支出完全相同的 SportsMOT 先导',
        f'{p["panel"]} 个方向–剪辑，全部 {p["real_calls"]:,} 次真实零缓存问题。相同视频的四臂逐帧单图、双图次数和实测 token 均完全一致。机器热态测时按剪辑轮换策略顺序。',
        f'全量扩展门槛{"通过" if passed else "未通过"}。',
        table(['方向','策略','读出','视频','HOTA','DetA','AssA','IDF1','IDSW'],rows),
        table(['方向','策略','参照','HOTA 差','95% 原录像区间'],effects),
        table(['方向','策略','实问','视觉 token','前向秒','完整流秒','改问','范围代理'],budget),
        table(['方向','增益≥0.5','区间下界>0','高于仅改问','高于固定'],gates),
        '生成 GT 打开为 0，因果前缀预测与整段相同。官方 TrackEval 在预测先封存后运行。全部均为开发数据。',
        '[预注册](face_render_and_type_protocol_20261202.md)',
    ))+'\n')
    print(gates,flush=True)


def query_slices():
    from scripts.a800_face_generic_reassign import qualification
    from scripts.a800_face_predicate_ceiling import predicate
    from scripts.a800_face_scene_tracker_null import generic_metric

    source=OUT/'before_GT.json'
    g=read(source)
    assert not g['gt'] and g['exact_render_budget'] and file_sha(source)==read(OUT/'official.json')['seal']
    groups={}
    for c in panel():
        p=Path(c['temporal_queries'])
        assert file_sha(p)==c['temporal_queries_sha256']
        queries=read(p)['queries']
        generic,_=qualification([x['query_text'] for x in queries])
        grouped=defaultdict(set)
        for i,a in enumerate(queries):
            tag='赛场泛称' if i in generic else predicate(a['query_text'])
            grouped[tag].add(a['query_id'])
        groups[c['pair'],c['evaluated_video']]=grouped
    tasks=defaultdict(dict)
    for t in g['tasks']:
        if t['method'].endswith('_SCOPE'):
            tasks[t['pair'],t['method']][t['video']]=t
    rows=[]
    for d in ('C3','C4'):
        vids=sorted(v for pair,v in groups if pair==d)
        tags=sorted(set().union(*(groups[d,v].keys() for v in vids)))
        for k in tags:
            count=sum(len(groups[d,v][k]) for v in vids)
            scores=[generic_metric([(tasks[d,m+'_SCOPE'][v],groups[d,v][k]) for v in vids]) for m in ARMS]
            rows.append([d,k,count,*scores])
    name='face_render_query_slices_20261202'
    atomic_json(PUBLIC/(name+'.json'),dict(seal=file_sha(source),rows=rows,arms=ARMS))
    (PUBLIC/(name+'.md')).write_text(
        '# 同实际渲染费用下按表达结构拆分\n\n'
        '从已封存官方 TrackEval 逐表达加权数据重算。文本类别复用已有规则，赛场泛称优先单列。侧向、颜色和角色可能共同出现，按旧规则只分到一个切面。该表为事后诊断，不用于扩大门槛。\n\n'
        +table(['方向','切面','表达',*ARMS],rows)+'\n')
    print(rows,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('mode',choices=('launch','worker','contract','official','report','query_slices'))
    parser.add_argument('--slot',type=int)
    args = parser.parse_args()
    if args.mode == 'worker':
        worker(args.slot)
    elif args.mode == 'official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[args.mode]()
