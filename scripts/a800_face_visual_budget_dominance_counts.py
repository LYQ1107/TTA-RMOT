"""Evaluate both rank swaps against controls paired by actual calls and visual tokens."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_causal_pareto_counts as swap
from scripts import a800_face_visual_budget_dominance as budget
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_rank_graph import hota
from scripts.a800_face_paired_live import recording

NAME='face_visual_budget_dominance_counts_20261202'
OUT=budget.OUT.with_name(NAME)
PUBLIC=budget.PUBLIC
gaze,read,write,sha=budget.gaze,budget.read,budget.write,budget.sha


def unit(args):
    item,plan,independent_pin,projection_pin,kd_pin=args
    guard=gaze.generation_guard()
    d,v=item['direction'],item['video']
    parent=budget.independent.OUT/'units'/d/v/'sealed.json'
    reused_root=budget.independent.OUT.with_name('face_causal_f25_independent_counts_20261202')/'units'/'F25'/d/v
    previous_path=reused_root/'sealed.json'
    assert sha(parent)==independent_pin and sha(previous_path)==projection_pin
    previous=read(previous_path)
    assert previous['pin']==independent_pin and not previous['GT_open_attempts']
    previous_tasks={x['method'].removeprefix('F25_'):x for x in previous['tasks']}
    root=OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    receipt=root/'sealed.json'
    if receipt.exists():
        old=read(receipt)
        assert old['parent']==independent_pin and old['projection']==projection_pin and not old['GT_open_attempts']
        for t in old['tasks']:
            gaze.verify_predictions(Path(t['folder']))
        assert not guard
        return str(root),sha(receipt)
    primary=[item['primary']]
    reference=None
    tasks=[]
    reused=0
    swap.OUT=OUT/'readout'
    for view,entry in item['views'].items():
        tag=entry['tag']
        assert tag
        path=budget.kd.OUT/'units'/tag/d/v/'sealed.json'
        assert sha(path)==kd_pin[str(path.parent)]
        kd=read(path)
        assert not kd['GT_open_attempts']
        primary.extend(entry['tasks'])
        for t in entry['tasks']:
            method=t['method']
            labels=('P_AT_'+method,method+'_AT_P')
            if tag=='F25':
                assert previous['kd_pin']==kd_pin[str(path.parent)]
                tasks.extend(dict(previous_tasks[key],method=key) for key in labels)
                reused+=2
                continue
            if reference is None:
                reference=swap.reference_order(plan,'F25',independent_pin,independent=True)
            meta,obs,ours,bits,_,_=reference
            where=Path(t['folder'])
            order=np.load(where/'causal_scores.npy',mmap_mode='r')
            other=gaze.mask_from_seal(where,meta)
            np.testing.assert_array_equal(order>0,other)
            for label,mask in zip(labels,(swap.project_framewise(ours,other,obs),
                                          swap.project_framewise(order,bits,obs)),strict=True):
                path_out=root/label
                gaze.seal_mask(path_out,meta,mask.ravel(),target=gaze.PAIRS[d][1],model=gaze.PAIRS[d][0],
                               method=label,GT_open_attempts=len(guard))
                tasks.append(dict(pair=d,video=v,method=label,folder=str(path_out)))
    assert len(primary)==5 and len(tasks)==8 and not guard
    write(receipt,dict(reference=primary,tasks=tasks,parent=independent_pin,projection=projection_pin,
                         reused=reused,GT_open_attempts=0))
    return str(root),sha(receipt)


def generate():
    guard=gaze.generation_guard()
    assignment=budget.OUT/'before_score.json'
    p=budget.independent.OUT/'before_GT.json'
    c=budget.kd.OUT/'before_GT.json'
    previous=budget.independent.OUT.with_name('face_causal_f25_independent_counts_20261202')/'before_GT.json'
    plan=read(budget.kd.primary.OUT/'plan.json')['units']
    registered={(r['case']['pair'],r['case']['evaluated_video']):r for r in plan}
    a=read(assignment)
    assert not a['GT_open_attempts'] and a['primary']==sha(p) and a['opponents']==sha(c)
    original=read(p)['units']
    projections=read(previous)
    assert not projections['GT_open_attempts'] and projections['primary']==sha(p) and projections['control']==sha(c)
    known=read(c)['units']
    work=[]
    for item in a['units']:
        d,v=(item[k] for k in ('direction','video'))
        h=original[str(budget.independent.OUT/'units'/d/v)]
        q=projections['units'][str(previous.parent/'units'/'F25'/d/v)]
        selected={str(budget.kd.OUT/'units'/e['tag']/d/v) for e in item['views'].values()}
        work.append((item,registered[d,v],h,q,{x:known[x] for x in selected}))
    with ProcessPoolExecutor(10) as pool:
        units=dict(pool.map(unit,work))
    tasks=[t for x in units for t in read(Path(x)/'sealed.json')['tasks']]
    assert len(units)==148 and len(tasks)==1184 and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,cost_assignment=sha(assignment),GT_open_attempts=0))
    print('SEALED',len(tasks),'paired-cost projections',flush=True)


def evaluate():
    p=OUT/'before_GT.json'
    m=read(p)
    assert not m['GT_open_attempts'] and m['cost_assignment']==sha(budget.OUT/'before_score.json')
    official=gaze.official_part(p,OUT/'official.json')['official']
    sets=defaultdict(lambda:defaultdict(list))
    resources=0
    for root,pin in m['units'].items():
        f=Path(root)/'sealed.json'
        assert sha(f)==pin
        x=read(f)
        resources+=x['reused']
        for task in (*x['reference'],*x['tasks']):
            sets[task['pair']][task['method']].append(task)
    saved=read(PUBLIC/(budget.NAME+'.json'))['directions']
    summaries={}
    draws=defaultdict(list)
    rows=[]
    for d,measurements in sorted(sets.items()):
        methods=sorted(measurements)
        official_values={}
        by=defaultdict(dict)
        for name in methods:
            metric,video_stats,err=result(measurements[name])
            assert err<=1e-9
            if name in saved[d]:
                assert metric==saved[d][name]
            official_values[name]=metric
            for video,s in video_stats.items():
                group=recording(video) if gaze.PAIRS[d][1]=='SportsMOT' else video
                by[group][name]=by[group].get(name,0)+s
        x=np.stack([np.stack([a[t] for t in methods]) for _,a in sorted(by.items())])
        n=len(x)
        point=hota(x.sum(0))
        np.testing.assert_allclose(point,[official_values[t]['HOTA'] for t in methods],atol=1e-9,rtol=0)
        sampled=hota(x[np.random.RandomState(0).randint(n,size=(2000,n))].sum(axis=1)) if n>4 else np.tile(point,(2000,1))
        all_effects={}
        for other in budget.fair.OPPONENTS:
            ids=[methods.index(k) for k in (other,'P_AT_'+other,other+'_AT_P','P')]
            stats=swap.factorial(point[ids])
            estimates=swap.factorial(sampled[:,ids])
            all_effects[other]={k:swap.paired_effect(v,estimates[k],n>4) for k,v in stats.items()}
            for key,values in estimates.items():
                draws[other,key].append(values)
            rows.append([d,other,*(stats[k] for k in ('total','rank_at_other','rank_at_primary','count','interaction'))])
        summaries[d]=dict(metrics=official_values,effects=all_effects)
    macro=defaultdict(dict)
    for (op,key),values in draws.items():
        macro[op][key]=swap.paired_effect(np.mean([x['effects'][op][key]['point'] for x in summaries.values()]),
                                         np.mean(values,axis=0),True)
    write(PUBLIC/(NAME+'.json'),dict(seal=sha(p),official=official,directions=summaries,macro=macro,
                                   reused_projections=resources,GT_open_attempts=0))
    doc='# 实际费用覆盖下的双向固定人数\n\n'
    doc+=f'148 个方向–视频全量汇总，1,184 套投影中有 {resources} 套引用已封存的数值。下面是方向点估计。\n\n'
    doc+=table(['方向','对照','原生差','固定对照人数改排序','固定主人数改排序','对称人数','交互'],
               [[*r[:2],*(f'{v:+.3f}' for v in r[2:])] for r in rows])
    doc+='\n\n'+table(['对照','固定对照人数排序宏差','固定主人数排序宏差','对称人数宏差'],
                         [[a,*[f"{b[k]['point']:+.3f} [{b[k]['ci'][0]:+.3f}, {b[k]['ci'][1]:+.3f}]" for k in
                         ('rank_at_other','rank_at_primary','count')]] for a,b in macro.items()])
    doc+='\n\n宏区间固定 KITTI 点估计。全程无新问答、训练和生产阶段 GT 访问。'
    doc+=' [实际费用对照](face_visual_budget_dominance_20261202.md) · [四格报告](face_causal_f25_attribution_20261202.md)\n'
    (PUBLIC/(NAME+'.md')).write_text(doc,encoding='utf-8')
    print('OFFICIAL',official['total_tasks'],resources,'reused projections',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
