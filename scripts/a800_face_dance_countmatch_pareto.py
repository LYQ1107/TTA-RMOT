"""Fill the Dance ranking cells against the same controls as the five-budget report."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from scripts import a800_face_common_cue_pareto as common
from scripts import a800_face_visual_budget_dominance_counts as earlier

NAME='face_dance_countmatch_pareto_20261203'
OUT=common.OUT.with_name(NAME)
gaze,read,sha,write,full=common.gaze,common.read,common.sha,common.write,common.full
swap=earlier.swap
OPPONENTS=common.PAIRED
PROJECTIONS=tuple(a for op in OPPONENTS for a in ('P_AT_'+op,op+'_AT_P'))


def pinned_projection(source, pins, unit, labels, prefix):
    p=source/'sealed.json'
    assert sha(p)==pins['units'][str(source)]
    old=read(p)
    assert not old['GT_open_attempts']
    prior={t['method'].removeprefix(prefix):t['folder'] for t in labels(old)}
    if any(prior[k]!=task['folder'] for k,task in unit.items()):
        return []
    tasks={t['method'].removeprefix(prefix):t for t in old['tasks']}
    return [dict(tasks[k],method=k) for k in PROJECTIONS]


def prepare():
    guard=gaze.generation_guard()
    root=common.OUT/'plan.json'
    p=common.OUT/'before_GT.json'
    assert read(p)['plan']==sha(root) and not read(p)['GT_open_attempts']
    rows=read(root)['dance']
    archive=earlier.OUT/'before_GT.json'
    same=swap.OUT/'before_GT.json'
    pins={True:read(archive),False:read(same)}
    assert not any(a['GT_open_attempts'] for a in pins.values())
    units={}
    for key,row in rows.items():
        tag,d,v=key.split('/')
        old=tag=='F25'
        unit={'P':row['main'],**{op:row['opponents'][op]['task'] for op in OPPONENTS}}
        path=archive.parent/'units'/d/v if old else same.parent/'units'/key
        labels=(lambda z:z['reference']) if old else (lambda z:[dict(z['primary'],method='P'),*z['controls']])
        reused=pinned_projection(path,pins[old],unit,labels,'' if old else tag+'_')
        units[key]=dict(case=row,native=list(unit.values()),reuse=reused)
    assert len(units)==250 and not guard
    write(OUT/'plan.json',dict(units=units,sources={str(p):sha(p) for p in (root,p,archive,same)},
                             GT_open_attempts=0))
    print('REGISTERED',sum(bool(z['reuse']) for z in units.values()),'reused Dance units',flush=True)


def process(key,item):
    import torch

    guard=gaze.generation_guard()
    tag,d,v=key.split('/')
    row=item['case']
    root=OUT/key
    source=Path(row['book'])
    assert sha(source)==row['book_sha'] and not item['reuse']
    parent=Path(row['main']['folder'])
    assert sha(parent/'predictions_seal.json')==row['pred_sha']
    start=perf_counter()
    md=gaze.subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    native,score,receipt,changed=common.replay.kernel(row['case'],md,read(source),root/'kernel',
                                                       ranker=common.local.A800Ledger,tag=tag)
    assert not changed and receipt['actual_calls']==row['cost']['calls']
    np.testing.assert_array_equal(native,gaze.mask_from_seal(parent,md))
    order=swap.operational_order(score,native,obs)
    np.testing.assert_array_equal(swap.project_framewise(order,native,obs),native)
    tasks=[]
    for op in OPPONENTS:
        path=Path(row['opponents'][op]['task']['folder'])
        control=gaze.mask_from_seal(path,md)
        opponent=np.load(path/'causal_scores.npy',mmap_mode='r')
        np.testing.assert_array_equal(opponent>0,control)
        masks=(swap.project_framewise(order,control,obs),swap.project_framewise(opponent,native,obs))
        for name,mask in zip(('P_AT_'+op,op+'_AT_P'),masks,strict=True):
            assert not guard
            tasks.append(full.publish_prediction(root/name,md,mask,d,name))
    assert not guard
    write(root/'sealed.json',dict(tasks=tasks,plan=sha(OUT/'plan.json'),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                                  seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated(),
                                  GT_open_attempts=0))
    print(key,len(tasks),flush=True)


def worker(keys):
    import torch
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.set_num_threads(1)
    plan=read(OUT/'plan.json')
    assert not plan['GT_open_attempts'] and all(sha(Path(f))==h for f,h in plan['sources'].items())
    for key in keys:
        torch.cuda.reset_peak_memory_stats()
        process(key,plan['units'][key])


def generate():
    guard=gaze.generation_guard()
    reg=OUT/'plan.json'
    plan=read(reg)
    assert not plan['GT_open_attempts'] and all(sha(Path(f))==h for f,h in plan['sources'].items())
    work=[k for k,u in plan['units'].items() if not u['reuse'] and not (OUT/k/'sealed.json').exists()]
    if work:
        snapshot=full.run.cold.snapshot()
        cards=[k for k,a in snapshot.items() if full.run.cold.admitted(a) and not a['jobs']]
        assert cards
        groups=defaultdict(list)
        loads=dict.fromkeys(cards,0)
        for key in sorted(work,key=lambda k:-plan['units'][k]['case']['cost']['calls']):
            card=min(loads,key=loads.get)
            groups[card].append(key)
            loads[card]+=plan['units'][key]['case']['cost']['calls']**2
        write(OUT/'admission.json',dict(snapshot=snapshot,groups=groups,plan=sha(reg)))

        def run(item):
            card,keys=item
            with (OUT/f'gpu{card}.log').open('a') as log:
                subprocess.run([sys.executable,'-m',__spec__.name,'worker',*keys],check=True,stdout=log,
                               stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=card))

        with ThreadPoolExecutor(len(groups)) as pool:
            list(pool.map(run,groups.items()))
    all_tasks,new,pins,timing={},{},{},{}
    for key,u in plan['units'].items():
        projections=u['reuse']
        if not projections:
            receipt=read(OUT/key/'sealed.json')
            assert not receipt['GT_open_attempts'] and receipt['plan']==sha(reg)
            timing[key]={k:receipt[k] for k in ('gpu','seconds','peak')}
            projections=new[key]=receipt['tasks']
        assert len(projections)==len(PROJECTIONS)
        all_tasks[key]=[*u['native'],*projections]
        for task in all_tasks[key]:
            f=Path(task['folder'])
            assert gaze.verify_predictions(f)['episode_count']==17
            pins[str(f)]=sha(f/'predictions_seal.json')
    assert len(all_tasks)==250 and not guard
    write(OUT/'before_GT.json',dict(tasks=all_tasks,new=new,pins=pins,plan=sha(reg),timing=timing,GT_open_attempts=0))
    print('SEALED',sum(map(len,new.values())),'new Dance projections',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    gate=OUT/'before_GT.json'
    seal=read(gate)
    assert not seal['GT_open_attempts'] and seal['plan']==sha(OUT/'plan.json')
    assert all(sha(Path(p)/'predictions_seal.json')==h for p,h in seal['pins'].items())
    new=[task for tasks in seal['new'].values() for task in tasks]
    official=evaluate_many(new,max_workers=20,use_cache=False)
    assert official['evaluated_tasks']==len(new) and not official['cache_hits']
    raw=read(full.run.PUBLIC/(common.NAME+'.json'))['metrics']
    groups=defaultdict(lambda:defaultdict(list))
    for key,tasks in seal['tasks'].items():
        tag,d,_=key.split('/')
        for task in tasks:
            groups[tag,d][task['method']].append(task)
    results=[]
    draws=np.random.RandomState(0).randint(25,size=(2000,25))
    for (tag,d),arms in groups.items():
        metrics={}
        per_video={}
        for label,tasks in arms.items():
            assert len(tasks)==25
            m,by,err=full.run.cold.result(tasks)
            assert err==0
            metrics[label]=m['HOTA']
            per_video[label]=np.asarray([s for _,s in sorted(by.items())])
        expected=raw[tag]['directions'][d]
        assert metrics['P']==expected['HOTA']
        for op in OPPONENTS:
            assert metrics[op]==expected['controls'][op]
            names=(op,'P_AT_'+op,op+'_AT_P','P')
            stacks=np.stack([per_video[n] for n in names],axis=1)
            point=np.asarray([metrics[n] for n in names])
            np.testing.assert_allclose(earlier.hota(stacks.sum(0)),point,atol=1e-10,rtol=0)
            boot=swap.factorial(earlier.hota(stacks[draws].sum(1)))
            stats=swap.factorial(point)
            results.append(dict(tag=tag,direction=d,opponent=op,metrics=dict(zip(names,point.tolist())),
                                effects={k:swap.paired_effect(stats[k],boot[k],True) for k in stats}))
    assert len(results)==20
    q=full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(source=sha(gate),official=official,results=results,timing=seal['timing'],
                                      reused=1000-len(new),GT_open_attempts=0))
    rows=[]
    for r in results:
        cols=[]
        for k in ('total','rank_at_other','rank_at_primary','count','interaction'):
            a=r['effects'][k]
            cols.append(f"{a['point']:+.3f} [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}]")
        rows.append([r['tag'],r['direction'],r['opponent'],*cols])
    q.with_suffix('.md').write_text('\n\n'.join((
        '# Dance 五档真实预算的双向固定人数',
        f'五档各覆盖两方向 25 视频和 425 条表达。沿用 {1000-len(new)} 份同名单来源官评，新封存后无缓存官评 {len(new)} 份。'
        '保留原 Qwen 调用和候选库，未新增教师调用、训练、预测阶段 GT 访问。聚合复算差为 0.0。',
        earlier.table(['预算','方向','同视野对照','原生差','固定对照人数的排序差','固定主方法人数的排序差','对称数量差','交互'],rows),
        f"视频聚类 2,000 次，seed 0。归档回放与输出 {sum(a['seconds'] for a in seal['timing'].values()):.3f} 卡秒，"
        f"独立官评 {official['total_wall_seconds']:.3f} 秒。全部为 DEV。",
        f'[预先登记]({NAME}_PROTOCOL.md) · [五档全量](face_common_cue_pareto_20261203.md)'
    ))+'\n',encoding='utf-8')
    print('OFFICIAL',len(new),'new projections',flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('prepare','generate','worker','evaluate'))
    cli.add_argument('keys',nargs='*')
    args=cli.parse_args()
    worker(args.keys) if args.phase=='worker' else globals()[args.phase]()
