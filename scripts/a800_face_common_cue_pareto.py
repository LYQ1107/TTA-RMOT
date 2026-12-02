"""Evaluate the same structural readout at all five budgets and on matched controls."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_local_reply as local
from scripts import a800_face_sports_uniform_full_pareto as sports
from scripts import a800_face_visual_budget_dominance as prices

NAME='face_common_cue_pareto_20261203'
OUT=local.OUT.with_name(NAME)
MODULE='scripts.a800_face_common_cue_pareto'
replay,full,fair=local.replay,local.full,local.fair
gaze,read,sha,write=local.gaze,local.read,local.sha,local.write
face=replay.primary
kd=prices.kd
TAGS=face.TAGS
OPPONENTS=prices.fair.OPPONENTS
PAIRED=('FACE_SOFT_KD','FACE_POOLED')


def choose_offers(d,v,cost,offers,witnesses,*,full=False):
    selected={view:('FULL' if full else prices.cheapest(levels,cost['calls'],cost['tokens']))
              for view,levels in offers.items()}
    assert all(selected.values())
    result={}
    for view,t in selected.items():
        path=kd.OUT/'units'/t/d/v
        receipt=witnesses[t]
        cfg=receipt['outputs'][view]
        assert cfg['steps']==4800 and cfg['features']==9352
        kept={a['method'].removeprefix(t+'_'):a for a in receipt['tasks']}
        names=[a for a in OPPONENTS if a.startswith(view+'_')]
        cost_here=dict(calls=offers[view][t][0],tokens=offers[view][t][1])
        assert all(cost_here[k]>=cost[k] for k in ('calls','tokens'))
        for name in names:
            result[name]=dict(task=dict(kept[name],method=name),cost=cost_here,
                              book=str(path/view/'answers.json'),book_pin=cfg['answers_sha'],tag=t)
    return result


def prepare():
    guard=gaze.generation_guard()
    replay.compound.contract()
    inputs=dict(plan=face.OUT/'plan.json',base=face.OUT/'before_GT.json',
                independent=full.independent.OUT/'before_GT.json',kd=kd.OUT/'before_GT.json',
                sports=sports.REPORT.with_suffix('.json'))
    x={k:read(v) for k,v in inputs.items()}
    assert not any(x[k]['GT_open_attempts'] for k in ('base','independent','kd'))
    assert x['base']['plan']==sha(inputs['plan']) and len(x['plan']['units'])==148
    jobs={}
    evaluation_refs={}
    budget_info=defaultdict(list)
    for u in x['plan']['units']:
        case=u['case']
        d,v=case['pair'],case['evaluated_video']
        _,target=gaze.PAIRS[d]
        offers=defaultdict(dict)
        configs={}
        if target!='SportsMOT':
            for b in prices.TAGS:
                p=kd.OUT/'units'/b/d/v
                q=p/'sealed.json'
                assert sha(q)==x['kd']['units'][str(p)]
                rec=read(q)
                assert not rec['GT_open_attempts']
                configs[b]=rec
                for view,cfg in rec['outputs'].items():
                    offers[view][b]=(cfg['cost']['samples'],cfg['cost']['visual_tokens'])
        for tag in TAGS:
            independent=tag=='F25'
            base=full.independent.OUT/'units'/d/v if independent else face.OUT/'units'/tag/d/v
            p=base/'sealed.json'
            master=x['independent' if independent else 'base']
            assert sha(p)==master['units'][str(base)]
            rec=read(p)
            assert not rec['GT_open_attempts'] and 'task' in rec
            book=Path(rec['book']) if independent else base/'actions.json'
            digest=rec['answers_sha'] if independent else rec['book']
            assert sha(book)==digest
            src=full.independent_cost(rec,book) if independent else rec['cost']
            cost={k:src[k] for k in ('calls','tokens','forward')}
            assert cost['calls']==rec['calls']
            observations=gaze.verify_predictions(Path(rec['task']['folder']))
            n=observations['episode_count']
            assert n==rec['queries']
            main=dict(rec['task'],method='P')
            row=dict(case=case,tag=tag,main=main,book=str(book),input=sha(p),book_sha=digest,
                     pred_sha=sha(Path(main['folder'])/'predictions_seal.json'),cost=cost,episodes=n)
            budget_info[tag].append(dict(pair=d,video=v,episodes=n,cost=cost,task=main,pin=row['pred_sha']))
            key='/'.join((tag,d,v))
            if target=='SportsMOT':
                continue
            row['opponents']=choose_offers(d,v,cost,offers,configs)
            if target=='KITTI-V2':
                row['full']=choose_offers(d,v,cost,offers,configs,full=True) if tag=='F25' else {}
                jobs[key]=row
            else:
                evaluation_refs[key]=row
    assert len(jobs)==40 and len(evaluation_refs)==250 and not guard
    assert all(len(v)==148 and sum(a['episodes'] for a in v)==3506 for v in budget_info.values())
    for tag in TAGS:
        pin,_,_=sports.official_inputs(tag)
        assert sha(full.run.PUBLIC/pin['path'])==x['sports']['references'][tag]['sha256']
        inputs['sports_'+tag]=full.run.PUBLIC/pin['path']
    write(OUT/'plan.json',dict(jobs=jobs,dance=evaluation_refs,coverage=budget_info,
                             inputs={str(p):sha(p) for p in inputs.values()},GT_open_attempts=0))
    print('SEALED planned budget cohorts',[(tag,len(rows)) for tag,rows in budget_info.items()],flush=True)


def unit(key,row):
    import torch
    guard=gaze.generation_guard()
    stamp=OUT/'plan.json'
    root=OUT/key
    done=root/'sealed.json'
    if done.is_file():
        a=read(done)
        assert a['plan']==sha(stamp) and not a['GT_open_attempts']
        return
    start=perf_counter()
    tag,d,v=key.split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    texts=[e['query_text'] for e in md['episodes']]
    side,kind,motion,geopin=replay.compound.witnesses(v,bank,obs)
    args=(side,kind,motion,replay.half.scope(texts),replay.compound.clauses(texts))
    f=Path(row['main']['folder'])
    assert sha(f/'predictions_seal.json')==row['pred_sha']
    book=Path(row['book'])
    assert sha(book)==row['book_sha']
    journal=read(book)
    raw,order,stats,overrides=replay.kernel(row['case'],md,journal,root/'kernel',ranker=local.A800Ledger,tag=tag)
    assert not overrides and stats['actual_calls']==row['cost']['calls']==len(journal)
    np.testing.assert_array_equal(raw,gaze.mask_from_seal(f,md))
    paid=fair.paid_mask(journal,obs,ids)
    main=replay.rule_output(raw,paid,obs,*args)
    adjusted_order=fair.operational_order(order,main,obs)
    tasks=[]
    costs={'P':row['cost']}
    used={}

    def emit(arm,mask):
        assert not guard
        tasks.append(full.publish_prediction(root/arm/'predictions',md,mask,d,arm))

    emit('P',main)
    for prefix,opponents in (('',row['opponents']),('FULL_',row['full'])):
        for a,ctrl in opponents.items():
            book=Path(ctrl['book'])
            assert sha(book)==ctrl['book_pin']
            answers=read(book)
            cost=ctrl['cost']
            assert len(answers)==cost['calls'] and sum(r['answer']['visual_tokens'] for r in answers)==cost['tokens']
            used[prefix+a]=ctrl['tag']
            costs[prefix+a]=cost
            protect=fair.paid_mask(answers,obs,ids,control=True)
            task=ctrl['task']
            f=Path(task['folder'])
            other=gaze.mask_from_seal(f,md)
            changed=replay.rule_output(other,protect,obs,*args)
            np.testing.assert_array_equal(other[protect],changed[protect])
            emit(prefix+a,changed)
            if not prefix and a in PAIRED:
                score=np.load(f/'causal_scores.npy',mmap_mode='r')
                np.testing.assert_array_equal(score>0,other)
                rival_order=fair.operational_order(score,changed,obs)
                emit('P_AT_'+a,fair.project_framewise(adjusted_order,changed,obs))
                emit(a+'_AT_P',fair.project_framewise(rival_order,main,obs))
    assert len(tasks)==(13 if tag=='F25' else 9)
    np.testing.assert_array_equal(raw[paid],main[paid])
    write(done,dict(plan=sha(stamp),tasks=tasks,costs=costs,levels=used,baseline=row['main'],geometry=geopin,
                   gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=torch.cuda.max_memory_allocated(),
                   adapt=stats['adapt_and_emit_sec'],total=perf_counter()-start,GT_open_attempts=0))
    print(key,len(tasks),round(stats['adapt_and_emit_sec'],3),flush=True)


def worker(keys):
    import torch
    z=read(OUT/'plan.json')
    assert not z['GT_open_attempts'] and all(sha(Path(f))==h for f,h in z['inputs'].items())
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    for key in keys:
        torch.cuda.reset_peak_memory_stats()
        unit(key,z['jobs'][key])


def launch():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    z=read(p)
    assert not z['GT_open_attempts'] and all(sha(Path(f))==h for f,h in z['inputs'].items())
    pending=[k for k in z['jobs'] if not (OUT/k/'sealed.json').is_file()]
    if pending:
        s=full.run.cold.snapshot()
        cards=[g for g,a in s.items() if full.run.cold.admitted(a) and not a['jobs']]
        assert cards
        loads=dict.fromkeys(cards,0)
        allocation=defaultdict(list)
        for key in sorted(pending,key=lambda k:-z['jobs'][k]['cost']['calls']):
            g=min(cards,key=loads.get)
            allocation[g].append(key)
            loads[g]+=z['jobs'][key]['cost']['calls']**2
        write(OUT/'admission.json',dict(cards=allocation,snapshot=s,plan=sha(p)))

        def run(job):
            g,keys=job
            with (OUT/f'worker_gpu{g}.log').open('a') as log:
                subprocess.run([sys.executable,'-u','-m',MODULE,'worker',*keys],stdout=log,stderr=subprocess.STDOUT,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True)
        with ThreadPoolExecutor(len(allocation)) as pool:
            list(pool.map(run,allocation.items()))
    units={}
    tasks=[]
    for key in z['jobs']:
        f=OUT/key/'sealed.json'
        r=read(f)
        assert not r['GT_open_attempts'] and r['plan']==sha(p)
        units[key]=sha(f)
        tasks.extend(r['tasks'])
    pins={}
    for task in tasks:
        f=Path(task['folder'])
        gaze.verify_predictions(f)
        pins[str(f)]=sha(f/'predictions_seal.json')
    assert len(tasks)==len(pins)==392 and not guard
    write(OUT/'before_GT.json',dict(tasks=tasks,pins=pins,units=units,plan=sha(p),GT_open_attempts=0))


def check_prefix(job):
    guard=gaze.generation_guard()
    key,row,expected=job
    _,d,v=key.split('/')
    f=OUT/key/'sealed.json'
    assert sha(f)==expected and not read(f)['GT_open_attempts']
    task={a['method']:a for a in read(f)['tasks']}
    md=gaze.subset_metadata('KITTI-V2',v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    t=int((obs[0,0]+obs[-1,0])//2)
    before=obs[:,0]<=t
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    words=[e['query_text'] for e in md['episodes']]
    signals=replay.compound.witnesses(v,bank,obs)
    scope=(*(a[before] for a in signals[:3]),replay.half.scope(words),replay.compound.clauses(words))
    inputs={'P':dict(task=row['main'],book=row['book'],book_pin=row['book_sha']),**row['opponents'],
            **{'FULL_'+a:p for a,p in row['full'].items()}}
    for name,payload in inputs.items():
        book=Path(payload['book'])
        assert sha(book)==payload['book_pin']
        info=read(book)
        rows=[a for a in info if (a if name=='P' else a['request'])['frame_id']<=t]
        held=fair.paid_mask(rows,obs[before],ids,control=name!='P')
        base=gaze.mask_from_seal(Path(payload['task']['folder']),md)[:,before]
        new=gaze.mask_from_seal(Path(task[name]['folder']),md)[:,before]
        np.testing.assert_array_equal(replay.rule_output(base,held,obs[before],*scope),new)
    assert not guard
    return key,dict(views=len(inputs),through=t,frames=len(np.unique(obs[before,0])),GT_open_attempts=0)


def parity():
    guard=gaze.generation_guard()
    marker=OUT/'before_GT.json'
    source=read(marker)
    plan=read(OUT/'plan.json')
    assert not source['GT_open_attempts'] and source['plan']==sha(OUT/'plan.json')
    work=[(k,plan['jobs'][k],h) for k,h in source['units'].items()]
    with ProcessPoolExecutor(14) as pool:
        units=dict(pool.map(check_prefix,work))
    count=sum(a['views'] for a in units.values())
    assert count==232 and len(units)==40 and not guard
    write(OUT/'prefix_audit.json',dict(source=sha(marker),units=units,count=count,GT_open_attempts=0))
    print('PASS',count,'causal geometry prefixes',flush=True)


def metrics(tasks):
    result,_,err=full.run.cold.result(tasks)
    assert err==0
    return result


def plot_pareto(summaries, path):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'svg.fonttype':'none','svg.hashsalt':NAME})
    import matplotlib.pyplot as plt
    main=[]
    control=[]
    for tag,x in summaries.items():
        units=list(x['directions'].values())
        main.append((sum(a['tokens'] for a in units)/1e6,x['macro']['HOTA'],tag))
        control.append((sum(a['control_cost'][a['best']]['tokens'] for a in units)/1e6,
                        mean(a['controls'][a['best']] for a in units),tag))
    fig,axis=plt.subplots(figsize=(8.5,4.5),layout='constrained')
    for values,colour,label in ((main,'#176b59','Shared structure'),(control,'#a64a2e','Strongest per-direction matched controls')):
        positions=defaultdict(list)
        for x,y,tag in values:
            positions[x,y].append(tag)
        axis.plot([x for x,y in positions],[y for x,y in positions],'-o',color=colour,markeredgecolor='white',label=label)
        for (x,y),tags in positions.items():
            text='/'.join(tags)
            axis.annotate(text,(x,y),xytext=(2,7),textcoords='offset points',fontsize=8,color=colour)
    axis.set_xlabel('Total paid visual tokens across six directions (millions)')
    axis.set_ylabel('Six-direction mean HOTA')
    axis.grid(axis='y',alpha=.25)
    axis.spines[['top','right']].set_visible(False)
    axis.legend(loc='lower right',frameon=False)
    fig.savefig(path,metadata={'Date':None})
    path.write_text('\n'.join(x.rstrip() for x in path.read_text().splitlines())+'\n')
    plt.close(fig)


def aggregate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    z=read(OUT/'before_GT.json')
    p=OUT/'plan.json'
    plan=read(p)
    assert sha(p)==z['plan'] and not z['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in plan['inputs'].items())
    assert all(sha(Path(f)/'predictions_seal.json')==h for f,h in z['pins'].items())
    official=evaluate_many(z['tasks'],max_workers=22,use_cache=False)
    assert official['evaluated_tasks']==392 and not official['cache_hits']
    old=read(full.run.PUBLIC/'face_route1_fair_synthesis_20261202.json')['results']
    current=read(full.run.PUBLIC/'face_route1_compound_composition_20261203.json')
    summaries={}
    table_rows=[]
    order_rows=[]
    full_targets={}
    for d in ('C2','C5'):
        rr=[read(OUT/k/'sealed.json') for k in plan['jobs'] if k.startswith('F25/'+d+'/')]
        full_targets[d]={op:metrics([t for u in rr for t in u['tasks'] if t['method']=='FULL_'+op])
                         for op in OPPONENTS}
    for tag in TAGS:
        _,sm,_=sports.official_inputs(tag)
        sports_order=read(sports.REPORT.with_suffix('.json'))['rankings']
        values={}
        for d,(_,target) in sorted(gaze.PAIRS.items()):
            group=[k for k in plan['jobs'] if k.startswith(tag+'/'+d+'/')]
            if target=='KITTI-V2':
                rows=[]
                for k in group:
                    f=OUT/k/'sealed.json'
                    assert sha(f)==z['units'][k]
                    rows.append(read(f))
                arms=defaultdict(list)
                for u in rows:
                    for task in u['tasks']:
                        arms[task['method']].append(task)
                a={n:metrics(ts) for n,ts in arms.items() if not n.startswith('FULL_')}
                scores={op:a[op]['HOTA'] for op in OPPONENTS}
                controls={op:{k:sum(u['costs'][op][k] for u in rows) for k in ('calls','tokens')} for op in OPPONENTS}
                parent=a['P']['HOTA']
                calls,tokens=(sum(r['costs']['P'][k] for r in rows) for k in ('calls','tokens'))
                for op in PAIRED:
                    order_rows.append([tag,d,op,a['P_AT_'+op]['HOTA']-scores[op],parent-a[op+'_AT_P']['HOTA']])
            elif target=='SportsMOT':
                parent,calls,tokens=sm[d,'P']
                scores={n:sm[d,n][0] for n in OPPONENTS}
                controls={op:dict(zip(('calls','tokens'),sm[d,op][1:],strict=True)) for op in OPPONENTS}
                for part,v,op,first,_,_,second,*_ in sports_order:
                    if (part,v)==(d,tag):
                        order_rows.append([tag,d,op,first,second])
            else:
                units=[u for k,u in plan['dance'].items() if k.startswith(tag+'/'+d+'/')]
                assert len(units)==25
                parent=metrics([u['main'] for u in units])['HOTA']
                scores={op:metrics([u['opponents'][op]['task'] for u in units])['HOTA'] for op in OPPONENTS}
                controls={op:{k:sum(u['opponents'][op]['cost'][k] for u in units) for k in ('calls','tokens')}
                          for op in OPPONENTS}
                calls,tokens=(sum(r['cost'][k] for r in units) for k in ('calls','tokens'))
            assert all(r['calls']>=calls and r['tokens']>=tokens for r in controls.values())
            strongest=max(scores,key=scores.get)
            single_full=old[tag][d]['full']['SINGLE_SOFT_KD']['HOTA']
            fulls=full_targets.get(d,old[tag][d]['full'])
            delta=parent-scores[strongest]
            row=dict(HOTA=parent,calls=calls,tokens=tokens,controls=scores,control_cost=controls,best=strongest,delta_matched=delta,
                     delta_full_single=parent-single_full,delta_full_best=parent-max(a['HOTA'] for a in fulls.values()),
                     delta_published=parent-current['directions'][d]['HOTA'])
            values[d]=row
            table_rows.append([tag,d,calls,tokens,parent,strongest,scores[strongest],controls[strongest]['calls'],
                               controls[strongest]['tokens'],delta,row['delta_full_single'],
                               row['delta_full_best'],row['delta_published']])
        summaries[tag]=dict(directions=values,macro={k:mean(x[k] for x in values.values())
                            for k in ('HOTA','delta_matched','delta_full_single','delta_full_best','delta_published')})
    q=full.run.PUBLIC/NAME
    gpu={k:{name:r[name] for name in ('gpu','peak','adapt','total')}
         for k in plan['jobs'] if (r:=read(OUT/k/'sealed.json'))}
    plot_pareto(summaries,q.with_suffix('.svg'))
    write(q.with_suffix('.json'),dict(seal=sha(OUT/'before_GT.json'),coverage=[148,3506],metrics=summaries,
                                      official=official,rankings=order_rows,matched_kit_full=full_targets,devices=gpu,
                                      curve_sha256=sha(q.with_suffix('.svg'))))
    table=fair.table
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 统一结构的五档六方向实付预算',
        '每个预算覆盖全 148 方向–视频与 3,506 条表达。KITTI 的 392 份派生先封存再无缓存官评，'
        '实际原生逐行复现。SportsMOT 沿用同信息官评，Dance 用原生完整预测。所有聚合误差为 0.0。',
        table(['档位','方向','实付调用','实际视觉 token','HOTA','最强匹配对照','对照 HOTA','对照调用','对照视觉 token','匹配差','原满额单框差',
               '满额最强差','距当前正式组合'],table_rows),
        table(['档位','宏 HOTA','最强同费差','原满额单框差','最强满额差','距当前正式组合'],
              [[tag,*a['macro'].values()] for tag,a in summaries.items()]),
        f'![Five-budget Pareto comparison]({NAME}.svg)',
        '每个动态匹配对照在逐视频的实际调用数和视觉 token 上均覆盖主方案。KITTI 满额最强比较使用相同结构。其它方向保留各自既有满额参照。与当前组合的差值用于保留更强配置的证据。',
        table(['档位','方向','双视野对照','固定对照人数差','固定主人数差'],order_rows),
        '表中每档单独使用当档真实账本，回放只消费封存答复。原图端到端时间采用此前三域单独固定条件，待统一原图方案复核。全部为开发数据。',
        f'[方案登记]({NAME}_PROTOCOL.md) · [已封存三域原图测速](face_pcd_refresh_speed_gate_20261202.md)'
    ))+'\n',encoding='utf-8')
    print({k:v['macro'] for k,v in summaries.items()},flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('prepare','launch','worker','parity','aggregate'))
    p.add_argument('keys',nargs='*')
    a=p.parse_args()
    worker(a.keys) if a.phase=='worker' else globals()[a.phase]()
