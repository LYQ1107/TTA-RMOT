"""Verify whether cross-recording feedback helps solve actual tracking decisions at fixed cost."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
import os
import subprocess
import sys

from flex_uda.active.survival_gaze import Contradiction
from scripts.a800_face_render_budget import (
    OUT as PARENT, RenderGaze, admit, atomic_json, classify_semantic_cortical_route,
    configure_worker, file_sha, generation_guard, official_part, panel, read, routes_for, run,
)
from scripts.a800_face_generic_reassign import MeteredTeacher
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official


NAME='face_pooled_render_20261202'
OUT=PARENT.parent/NAME
ARMS=('REPEAT_FIXED','REPEAT_LOCAL','POOLED_RSI')


def summary(state):
    return dict(seen=state.count.tolist(),mass=state.mass.tolist())


class PooledGaze(RenderGaze):
    def __init__(self,*args,mode,entry,**kw):
        super().__init__(*args,mode='BUDGET_FIXED' if mode==ARMS[0] else 'BUDGET_RECURSIVE',**kw)
        if mode==ARMS[-1]:
            self.calibrator=deepcopy(entry)


def worker(direction):
    import torch

    configure_worker()
    torch.cuda.set_per_process_memory_fraction(.16)
    p=read(OUT/'plan.json')['videos'][direction]
    teacher=MeteredTeacher(OUT/f'{direction}.sqlite')
    store,notes={},{}
    state=Contradiction()
    for index,c in enumerate(p):
        v=c['evaluated_video']
        f=Path(c['temporal_queries'])
        assert file_sha(f)==c['temporal_queries_sha256']
        queries=read(f)['queries']
        entry=summary(state)
        note=OUT/f'history/{direction}/{v}.json'
        if note.exists():
            assert read(note)['entry']==entry
        else:
            atomic_json(note,dict(entry=entry))
        rt=routes_for(queries)
        factory=partial(PooledGaze,entry=state,render=rt,views=[q['view'] for q in queries])
        for j in range(len(ARMS)):
            m=ARMS[(j+index)%len(ARMS)]
            x,h=run(c,m,teacher,ranker=factory,work_root=OUT)
            store[x]=h
        loc=OUT/ARMS[-1]/direction/v
        s=read(loc/'sealed.json')
        f=loc/'routes.json'
        assert file_sha(f)==s['files']['routes.json']
        for record in read(f):
            if record['audit']:
                state.observe(record['base'],record['risk'],record['answer'])
        atomic_json(note,dict(entry=entry,exit=summary(state),actual=file_sha(loc/'sealed.json')))
        notes[v]=file_sha(note)
    weight=teacher.client.backend.seal_frozen() if teacher.client else None
    if teacher.client:
        assert weight['frozen_parameters_unchanged']
        teacher.client.close()
    atomic_json(OUT/(direction+'.json'),dict(seals=store,notes=notes,weight=weight))


def launch():
    guard=generation_guard()
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'plan.json'
    if not p.exists():
        cards,snapshot=admit()
        assert len(cards)>=2
        videos={d:sorted((c for c in panel() if c['pair']==d),key=lambda c:c['evaluated_video']) for d in ('C3','C4')}
        atomic_json(p,dict(videos=videos,card=dict(zip(videos,cards[:2],strict=True)),resources=snapshot))
    z=read(p)

    def run_one(d, gpu):
        if (OUT/(d+'.json')).exists():
            return
        with (OUT/(d+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_pooled_render','worker','--direction',d],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda p:run_one(*p),z['card'].items()))
    units,tasks={},[]
    notes={}
    clocks=defaultdict(dict)
    for d,vids in z['videos'].items():
        rows=read(OUT/(d+'.json'))
        previous=summary(Contradiction())
        for v in vids:
            name=v['evaluated_video']
            f=OUT/f'history/{d}/{name}.json'
            assert rows['notes'][name]==file_sha(f)
            note=read(f)
            assert note['entry']==previous
            previous=note['exit']
            notes[str(f)]=file_sha(f)
        for p,h in rows['seals'].items():
            f=Path(p)
            assert file_sha(f/'sealed.json')==h
            s=read(f/'sealed.json')
            assert not s['gt'] and file_sha(f/'actions.json')==s['files']['actions.json']
            actions=read(f/'actions.json')
            assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in actions)
            m,_,v=f.parts[-3:]
            clocks[d,v][m]=(Counter((a['frame_id'],classify_semantic_cortical_route(a['query_text'],a['view'])[0])
                                   for a in actions),s['cost']['tokens'])
            for task in s['tasks']:
                assert file_sha(Path(task['folder'])/'predictions_seal.json')==s['pins'][task['method']]
            tasks.extend(s['tasks'])
            units[p]=h
    assert len(units)==78 and not guard
    assert all(len(x)==3 and all(y==x[ARMS[0]] for y in x.values()) for x in clocks.values())
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=units,tasks=tasks,notes=notes,
        calls=sum(sum(v[ARMS[0]][0].values()) for v in clocks.values())*len(ARMS)))
    print(len(units),len(tasks),flush=True)


def report():
    p=OUT/'before_GT.json'
    z=read(p)
    assert not z['gt'] and file_sha(p)==read(OUT/'official.json')['seal']
    books=defaultdict(lambda:defaultdict(dict))
    costs=defaultdict(Counter)
    occupancy=defaultdict(dict)
    replay=defaultdict(Counter)
    for d,h in z['units'].items():
        f=Path(d)
        assert file_sha(f/'sealed.json')==h
        m,k,v=f.parts[-3:]
        s=read(f/'sealed.json')
        books[k][v].update({t['method']:t for t in s['tasks']})
        costs[k,m].update(s['cost'])
        costs[k,m].update(stream=s['wall'])
        actions=read(f/'actions.json')
        occupancy[k,v][m]={(a['frame_id'],a['query_id'],a['track_id']) for a in actions}
        previous=dict(REPEAT_FIXED='BUDGET_FIXED',REPEAT_LOCAL='BUDGET_RECURSIVE').get(m)
        if previous:
            a=PARENT/previous/k/v
            for readout in ('HOLD','SCOPE'):
                old=read(a/readout/'predictions_seal.json')
                new=read(f/readout/'predictions_seal.json')
                digests=lambda g:[(e['expression'],e['prediction_sha256']) for e in g['episodes']]
                replay[k,m]['files']+=len(old['episodes'])
                replay[k,m]['unequal']+=sum(a!=b for a,b in zip(digests(old),digests(new),strict=True))
    switches=defaultdict(Counter)
    for (d,v),parts in occupancy.items():
        for base in ARMS[:2]:
            switches[d][base]+=len(parts[ARMS[-1]]-parts[base])
    values,tabs,effects,spend,tags={},[],[],[],[]
    for d,pairs in sorted(books.items()):
        scores={v:{m:official([t]) for m,t in rows.items()} for v,rows in pairs.items()}
        data={}
        for m in ARMS:
            spend.append([d,m,*[costs[d,m][k] for k in ('calls','tokens','forward','stream')]])
            for readout in ('HOLD','SCOPE'):
                n=m+'_'+readout
                s=metrics([r[n] for r in pairs.values()])
                tabs.append([d,m,readout,*[s[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
                data[n]=s
        comp={}
        for m in ARMS[:2]:
            q=intervals(scores,ARMS[2]+'_SCOPE',m+'_SCOPE',False)
            effects.append([d,m,q['delta'],ci(q['ci95'])])
            tags.append(q['delta']>=.5 and q['ci95'][0]>0)
            comp[m]=q
        values[d]=dict(metrics=data,comparisons=comp,costs={m:dict(costs[d,m]) for m in ARMS})
    atomic_json(PUBLIC/(NAME+'.json'),dict(results=values,gt=0,passed=all(tags),seal=file_sha(p),calls=z['calls'],new_addresses=switches,
                                               repeat_files={d:{m:replay[d,m] for m in ARMS[:2]} for d in books}))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 同实际渲染开销下的跨录像递归',
        f'原录像首剪辑两向共 26 个，三臂从空答案缓存实问 {z["calls"]} 次。逐剪辑和逐帧实际渲染份额完全配平。固定录像顺序，跨录像状态只从此前实际审计反馈中更新。',
        f'扩大条件{"通过" if all(tags) else "未通过"}。',
        table(['方向','策略','读出','HOTA','DetA','AssA','IDF1','IDSW'],tabs),
        table(['方向','跨录像所比对照','HOTA 差','95%原录像区间'],effects),
        table(['方向','策略','调用','视觉 token','前向秒','完整流秒'],spend),
        table(['方向','对照','相对对照新增地址','该对照复测文件','与上轮不同文件'],
              [[d,m,switches[d][m],replay[d,m]['files'],replay[d,m]['unequal']] for d in sorted(books) for m in ARMS[:2]]),
        '冻结教师，因果前缀复放，生成 GT 0，官方评分仅于封存后执行。全部为开发数据。',
        '[预注册](face_render_and_type_protocol_20261202.md)',
    ))+'\n')
    print(effects,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('launch','worker','report','official'))
    p.add_argument('--direction')
    a=p.parse_args()
    if a.mode=='worker':
        worker(a.direction)
    elif a.mode=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[a.mode]()
