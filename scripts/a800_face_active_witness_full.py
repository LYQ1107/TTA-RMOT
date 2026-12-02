"""Generate the fully matched, real seed packets for the six-direction retiming study."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_active_witness_clock as pilot
from scripts.a800_face_measurement_tables import table

NAME='face_active_witness_full_routefield_20261203'
PROTOCOL='face_active_witness_full_20261203_PROTOCOL.md'
SMOKE_CASES=(('C1','dancetrack0004'),('C2','0005'),('C3','v_00HRwkvvjtQ_c001'))
OUT=pilot.OUT.with_name(NAME)
measured=pilot.prior.measured
gaze,read,sha,write=pilot.gaze,pilot.read,pilot.sha,pilot.write
route=pilot.prior.route


class MatchedRouteSeed(measured.SlotRanker):
    def __init__(self,*args,device,**kwargs):
        self.schur_device=device
        super().__init__(*args,**kwargs)
        self.seed_semantic_routes=np.array([route(dict(query_text=q,view=v))
                                            for q,v in zip(args[0],self.views,strict=True)])

    def compatible_queries(self,original):
        return super().compatible_queries(original)&(self.seed_semantic_routes==route(original))


def contract():
    seed=MatchedRouteSeed.__new__(MatchedRouteSeed)
    seed.views=np.array(['CROP','CROP','CLIP'])
    queries=[dict(query_text=q,view=v) for q,v in zip(
        ('woman in black','car on the right','person in a red shirt'),seed.views,strict=True)]
    seed.seed_semantic_routes=np.array([route(q) for q in queries])
    # The parent clears this transient dictionary every time it allocates a slot.
    seed.routes={}
    np.testing.assert_array_equal(seed.compatible_queries(queries[0]),[True,False,False])
    print('PASS semantic route compatibility after the parent clears its pending routes',flush=True)


class FreshSeedPackets(measured.TeacherPackets):
    def ask(self,spec,requests):
        frame=requests[0]['frame_id']
        reference=self.original[frame]
        assert len(reference)==len(requests)
        out=[]
        for i,(original,now) in enumerate(zip(reference,requests,strict=True)):
            if measured.address(original)==measured.address(now):
                out.append(dict(yes_probability=original['probability'],request_id=original['key'],cache_hit=True,
                                 clip={'causal_frames':original['causal_frames']}))
            else:
                assert i==0 and frame in self.times and route(original)==route(now) and original['view']==now['view']
                raw,=self.teacher.ask(spec,[now])
                assert not raw['cache_hit'] and raw['clip']['route']==route(now)
                out.append(raw)
        return out


def prepare():
    guard=gaze.generation_guard()
    inventory=pilot.OUT/'full_inventory.json'
    source=read(inventory)
    verified=read(pilot.PUBLIC/(pilot.NAME+'.json'))
    assert verified['gates'] and verified['full_inventory']['sha256']==sha(inventory)
    assert source['totals']['seed_opportunities']==1150 and not source['GT_open_attempts']
    write(OUT/'plan.json',dict(source=sha(inventory),rows=source['rows'],GT_open_attempts=0))
    assert not guard
    print('148 units, 3506 expressions and 14038 released slots registered',flush=True)


def one(job,teacher):
    guard=gaze.generation_guard()
    case=job['case']
    d,t,v=(case[k] for k in ('pair','target','evaluated_video'))
    dest=OUT/'seeds'/d/v
    pin=dest/'sealed.json'
    if pin.exists():
        old=read(pin)
        assert old['plan']==sha(OUT/'plan.json') and not old['GT_open_attempts']
        assert all(sha(dest/k)==h for k,h in old['files'].items())
        return str(pin),sha(pin)
    dest.mkdir(parents=True,exist_ok=True)
    assert all(sha(Path(p))==h for p,h in job['inputs'].items())
    previous=read(Path(job['book']))
    device='cuda' if job['calls']>=2000 else 'cpu'
    factory=lambda *a,**kw:MatchedRouteSeed(*a,device=device,**kw)
    teacher.start()
    start=perf_counter()
    meta,mask,rows,state,trace=measured.stream(job,'JOINT',teacher,dest,ranker=factory,packet_type=FreshSeedPackets)
    wall=perf_counter()-start
    assert state['actual_calls']==len(rows)==len(previous)==job['calls']
    assert len(meta['episodes'])==job['episodes']
    assert [x['frame'] for x in trace]==job['times']
    changed=0
    for a,b in zip(previous,rows,strict=True):
        assert a['frame_id']==b['frame_id'] and a['view']==b['view'] and route(a)==route(b)
        if b['cache_hit']:
            assert measured.address(a)==measured.address(b) and a['key']==b['key'] and a['probability']==b['probability']
        else:
            assert measured.address(a)!=measured.address(b)
            changed+=1
    costs=dict(teacher.usage)
    assert changed==costs.get('calls',0) and changed<=len(job['times'])
    obs=np.asarray(meta['videos'][v]['observations'])
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    _,prefix,_,_,forecasts=measured.stream(job,'JOINT',None,dest/'prefix',journal=rows,cutoff=cut,ranker=factory)
    np.testing.assert_array_equal(prefix,mask[:,obs[:,0]<=cut])
    assert forecasts==[r for r in trace if r['frame']<=cut]
    assert not guard
    evidence=dict(actions=rows, forecasts=trace, batches=teacher.batches)
    for k,val in evidence.items():
        write(dest/(k+'.json'),val)
    write(pin,dict(pair=d,target=t,video=v,plan=sha(OUT/'plan.json'),files={k+'.json':sha(dest/(k+'.json')) for k in evidence},
                   seed_positions=len(trace),forward_samples=changed,logical=len(rows),episodes=job['episodes'],
                   fresh_cost=costs,origin=job['inputs'],device=device,wall=wall,GT_open_attempts=0,
                   physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    print('SEEDS',d,v,changed,job['calls'],round(wall,2),flush=True)
    return str(pin),sha(pin)


def worker(i,comparison=False):
    from scripts.a800_face_causal_pareto_kd import configure
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

    configure()
    g=gaze.generation_guard()
    name='comparison_' if comparison else ''
    plan=OUT/(name+'plan.json')
    a=read(OUT/(name+'admission.json'))
    assert a['plan']==sha(plan)
    jobs=read(plan)['rows']
    teacher=gaze.MeteredTeacher(OUT/f'{name}worker_{i}.sqlite')
    results={}
    if comparison:
        for n in a['shards'][i]:
            case=jobs[n]
            device='cuda' if case['logical']>=2000 else 'cpu'
            ref=pilot.witness.one(case,'WITNESS1',device,output=OUT/'comparison',
                                  registration=plan,archived_reference=True)
            live=pilot.one(case,teacher,output=OUT/'comparison'/'RETIME',
                           registration=plan,archived_reference=True)
            results.update((ref,live))
    else:
        results=dict(one(jobs[n],teacher) for n in a['shards'][i])
    proof=teacher.client.close() if teacher.client else None
    if proof is not None:
        assert proof['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and proof['backend_unmodified'] and not proof['cache_hits']
    assert not g
    write(OUT/f'{name}worker_{i}.json',dict(units=results,proof=proof,GT_open_attempts=0))


def launch(comparison=False):
    guard=gaze.generation_guard()
    name='comparison_' if comparison else ''
    p=OUT/(name+'plan.json')
    topology=OUT/(name+'admission.json')
    plan=read(p)
    assert plan['source']==sha(OUT/'seed_master.json' if comparison else pilot.OUT/'full_inventory.json')
    smoke={}
    if not comparison:
        for pair,video in SMOKE_CASES:
            mark=OUT/'seeds'/pair/video/'sealed.json'
            node=read(mark)
            assert node['plan']==sha(p) and not node['GT_open_attempts']
            assert node['forward_samples']>0 and node['forward_samples']==node['fresh_cost']['calls']
            assert all(sha(mark.parent/k)==h for k,h in node['files'].items())
            smoke[str(mark)]=sha(mark)
    cards,slate=gaze.admit()
    assert cards
    if not topology.exists():
        tasks=[[] for _ in cards]
        costs=np.zeros(len(cards))
        jobs=plan['rows']
        def work(i):
            return 70+jobs[i]['calls']*.35+jobs[i]['expected_samples']*2
        for i in sorted(range(len(jobs)),key=work,reverse=True):
            k=int(costs.argmin())
            costs[k]+=work(i)
            tasks[k].append(i)
        write(topology,dict(plan=sha(p),physical=cards,shards=tasks,snapshot=slate))
    a=read(topology)
    assert a['plan']==sha(p)
    pending=[(i,gpu) for i,gpu in enumerate(a['physical']) if not (OUT/f'{name}worker_{i}.json').exists()]
    assert all(gpu in cards for _,gpu in pending)
    start=perf_counter()
    def start_one(item):
        i,gpu=item
        with (OUT/f'{name}worker_{i}.log').open('a') as handle:
            subprocess.run([sys.executable,'-m','scripts.a800_face_active_witness_full','worker','--slot',str(i),
                            *(['--comparison'] if comparison else [])],
               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=handle,stderr=subprocess.STDOUT,check=True)
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(start_one,pending))
    combined,proof={},{}
    for i in range(len(a['physical'])):
        x=OUT/f'{name}worker_{i}.json'
        result=read(x)
        assert not result['GT_open_attempts']
        combined.update(result['units'])
        proof[str(x)]=sha(x)
    assert len(combined)==(296 if comparison else 148) and not guard
    write(OUT/('comparison_master.json' if comparison else 'seed_master.json'),
          dict(plan=sha(p),admission=sha(topology),units=combined,proof=proof,
               records=len(combined),smoke=smoke,GT_open_attempts=0,wall=perf_counter()-start))
    print('SEALED',len(combined),'complete predictions' if comparison else 'fully matched seed packets',flush=True)


def report():
    p=OUT/'seed_master.json'
    s=read(p)
    assert s['plan']==sha(OUT/'plan.json') and len(s['units'])==148 and not s['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in s['proof'].items())
    by=defaultdict(Counter)
    for f,h in s['units'].items():
        pth=Path(f)
        r=read(pth)
        assert sha(pth)==h and not r['GT_open_attempts']
        assert all(sha(pth.parent/k)==f for k,f in r['files'].items())
        by[r['pair']].update(videos=1,episodes=r['episodes'],calls=r['logical'],opps=r['seed_positions'],
                             fresh=r['forward_samples'],tokens=r['fresh_cost'].get('tokens',0),
                             forward=r['fresh_cost'].get('forward',0))
    totals=sum(by.values(),Counter())
    assert totals['videos']==148 and totals['episodes']==3506 and totals['calls']==14038
    dst=pilot.PUBLIC/(NAME+'_SEEDS')
    write(dst.with_suffix('.json'),dict(seal=sha(p),totals=totals,directions=by,GT_open_attempts=0,wall=s['wall']))
    dst.with_suffix('.md').write_text('# 全 148 个方向–视频同路由种子账本\n\n'
       f'实际取得 {totals["fresh"]} 个冻结教师新址答复，逻辑时钟保持 {totals["calls"]} 个低预算槽。'
       '所有视频已单独核对前缀，生成 GT 打开次数为 0。该阶段生成用于后续两个臂的公共种子。\n\n'
       +table(['方向','视频','表达','逻辑槽','候选时刻','新答','真测视觉 token','真测前向秒'],
              [[d,*[r[k] for k in ('videos','episodes','calls','opps','fresh','tokens','forward')]] for d,r in sorted(by.items())])+
       f'\n\n[全量登记]({PROTOCOL})\n',encoding='utf-8')
    print(dict(totals),flush=True)


def prepare_comparison():
    guard=gaze.generation_guard()
    p=OUT/'seed_master.json'
    master=read(p)
    assert len(master['units'])==148 and not master['GT_open_attempts']
    assert master['plan']==sha(OUT/'plan.json')
    assert any(read(Path(f))['forward_samples'] for f in master['units'])
    archive=pilot.prior.archive
    original=archive.parent.OUT/'before_GT.json'
    reference=read(original)
    assert not reference['GT_open_attempts'] and len(reference['composition'])==148
    by_video={(u['task']['pair'],u['task']['video']):u for u in reference['composition']}
    rows=[]
    for j in read(OUT/'plan.json')['rows']:
        d,v=(j['case'][k] for k in ('pair','evaluated_video'))
        target=OUT/'seeds'/d/v
        new=target/'sealed.json'
        assert sha(new)==master['units'][str(new)]
        data=read(new)
        assert not data['GT_open_attempts'] and data['files']['actions.json']==sha(target/'actions.json')
        old=Path(j['book'])
        assert sha(old)==j['inputs'][str(old)]
        acceptance=by_video[d,v]
        assert acceptance['calls']==j['calls'] and acceptance['episodes']==j['episodes']
        path=OUT/'original'/d/v
        write(path/'actions.json',read(old))
        ref=path/'sealed.json'
        base=read(Path(j['receipt']))
        write(ref,dict(source_sha256=sha(Path(j['receipt'])),GT_open_attempts=0,cost=dict(tokens=acceptance['tokens']),
            files={'actions.json':sha(path/'actions.json')},task=base['task']))
        rows.append(dict(j,logical=j['calls'],refs={'DONOR':[str(ref),sha(ref)],'JOINT':[str(new),sha(new)]},
                         formal=acceptance['task'],formal_sha=acceptance['seal_sha256']))
    assert not guard and len(rows)==148
    write(OUT/'comparison_plan.json',dict(source=sha(p),formal=sha(original),rows=rows,GT_open_attempts=0))
    print('Prepared both full-cohort comparison arms from the same sealed seed packets',flush=True)


def evaluate_comparison():
    from PIL import Image
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    p=OUT/'comparison_master.json'
    s=read(p)
    plan=read(OUT/'comparison_plan.json')
    assert not s['GT_open_attempts'] and len(s['units'])==296
    assert s['plan']==sha(OUT/'comparison_plan.json') and plan['source']==sha(OUT/'seed_master.json')
    assert all(sha(Path(f))==h for f,h in s['proof'].items())
    rows=defaultdict(dict)
    tasks=[]
    for f,h in s['units'].items():
        q=Path(f)
        z=read(q)
        assert sha(q)==h and not z['GT_open_attempts']
        assert all(sha(q.parent/k)==v for k,v in z['files'].items())
        t=z['task']
        rows[t['pair'],t['video']][t['method']]=z
        tasks.append(t)
    official_path=OUT/'comparison_official.json'
    if not official_path.exists():
        official=evaluate_many(tasks,max_workers=22,use_cache=False)
        assert official['evaluated_tasks']==296 and not official['cache_hits']
        write(official_path,dict(seal=sha(p),results=official))
    official=read(official_path)
    assert official['seal']==sha(p)
    names=('INDEPENDENT','FORMAL','WITNESS1','RETIME')
    metrics={}
    totals={}
    stats={}
    archive=pilot.prior.archive
    for d,(_,target) in gaze.PAIRS.items():
        chosen=[u for u in plan['rows'] if u['case']['pair']==d]
        used=Counter()
        motion=gaze.metadata(target)['videos']
        suffix='.jpg' if target=='SportsMOT' else '.png'
        arms={n:[] for n in names}
        for u in chosen:
            v=u['case']['evaluated_video']
            assert sha(Path(u['formal']['folder'])/'predictions_seal.json')==u['formal_sha']
            f,h=u['refs']['DONOR']
            assert sha(Path(f))==h
            arms['INDEPENDENT'].append(read(Path(f))['task'])
            arms['FORMAL'].append(u['formal'])
            group=rows[d,v]
            arms['WITNESS1'].append(group['WITNESS1']['task'])
            r=group['RETIME']
            arms['RETIME'].append(r['task'])
            assert r['released']==u['calls'] and r['spent']<=u['calls']
            used.update(episodes=u['episodes'],released=r['released'],spent=r['spent'],unspent=r['unspent'],
                        actual_new_calls=r['fresh_cost'].get('calls',0),fresh_tokens=r['fresh_cost'].get('tokens',0),
                        adaptation_wall=r['wall'],fresh_forward=r['fresh_cost'].get('forward',0))
            image_root=Path(motion[v]['image_root'])
            for ticket in read(Path(r['task']['folder']).parent/'tickets.json'):
                if ticket['status']=='issued':
                    x,y=ticket['request'],ticket['issued']
                    assert x['frame_id']<y['frame_id'] and route(x)==route(y)
                    with Image.open(image_root/f'{x["frame_id"]:06d}{suffix}') as base:
                        with Image.open(image_root/f'{y["frame_id"]:06d}{suffix}') as now:
                            assert base.size==now.size
        per_video=defaultdict(dict)
        m={}
        for arm,tasks_for in arms.items():
            m[arm],observations,error=result(tasks_for)
            assert error==0
            for v,value in observations.items():
                name=archive.recording(v) if target=='SportsMOT' else v
                per_video[name][arm]=per_video[name].get(arm,0)+value
        metrics[d]=m
        totals[d]=used
        stats[d]={arm:archive.intervals(per_video,'RETIME',arm,target=='KITTI-V2')
                  for arm in ('WITNESS1','FORMAL','INDEPENDENT')}
    assert sum(x['episodes'] for x in totals.values())==3506
    macro={a:float(np.mean([m[a]['HOTA'] for m in metrics.values()])) for a in names}
    expected=read(pilot.PUBLIC/(archive.parent.NAME+'.json'))['macro']['HOTA']
    assert abs(macro['FORMAL']-expected)<1e-9
    dst=pilot.PUBLIC/(NAME+'_COMPARISON')
    write(dst.with_suffix('.json'),dict(seal=sha(p),official=official,metrics=metrics,macro=macro,
                                        totals=totals,bootstrap=stats,GT_open_attempts=0,wall=s['wall']))
    dst.with_suffix('.md').write_text('# 主动见证时钟的 148 单元对照\n\n'
        '比较共用同一批实测种子的固定时钟与主动重排。全 3,506 表达、候选与语义路由核对。'
        '296 套新名单封存后才官评，HOTA 复算误差为 0.0，生成 GT 打开次数为 0。'
        '固定和重排的源账本相同，增加的前向仅用于新时刻的真实问题。\n\n'+
        table(['方向','方案','HOTA','DetA','AssA','IDF1'],
              [[d,a,*[m[k] for k in ('HOTA','DetA','AssA','IDF1')]] for d,values in metrics.items() for a,m in values.items()])+
        '\n\n'+table(['方案','全量宏 HOTA'],list(macro.items()))+
        '\n\n'+table(['方向','对照','主动减对照','95% 视频聚类区间'],
                       [[d,ref,m['delta'],m['ci95']] for d,a in stats.items() for ref,m in a.items()])+
        '\n\n'+table(['方向','表达','原槽','实用','未用','新询问','新视觉 token','真前向秒','累计流秒'],
            [[d,*[a[k] for k in ('episodes','released','spent','unspent','actual_new_calls','fresh_tokens','fresh_forward','adaptation_wall')]]
              for d,a in totals.items()])+f'\n\n[全量登记]({PROTOCOL})\n',encoding='utf-8')
    print(macro,flush=True)


def diagnose_displaced_questions():
    """Compare the sealed old and new requests under the same candidate GT match."""
    from concurrent.futures import ProcessPoolExecutor

    master_path=OUT/'comparison_master.json'
    master=read(master_path)
    official=read(OUT/'comparison_official.json')
    assert official['seal']==sha(master_path) and not master['GT_open_attempts']
    pairs={}
    for file,digest in master['units'].items():
        path=Path(file)
        data=read(path)
        assert sha(path)==digest and not data['GT_open_attempts']
        task=data['task']
        pairs.setdefault((task['pair'],task['video']),{})[task['method']]=(path,data)
    assert len(pairs)==148
    with ProcessPoolExecutor(6) as pool:
        units=list(pool.map(displaced_unit,pairs.items()))
    directions=defaultdict(Counter)
    for direction,video,audit in units:
        directions[direction].update(audit)
    expected=sum(arms['RETIME'][1]['fresh_cost'].get('calls',0) for arms in pairs.values())
    assert sum(row['issued'] for row in directions.values())==expected
    report=pilot.PUBLIC/(NAME+'_DISPLACED')
    write(report.with_suffix('.json'),dict(source=sha(master_path),GT_diagnostic=True,
                                         directions=directions,units=units))
    report.with_suffix('.md').write_text(
        '# 同预算时钟重排的问答去向审计\n\n'
        '在 296 套预测封存且官评完成之后，才用同一匹配口径核对被撤问题和新问题。'
        '比对的旧概率取固定时钟同地址的真实冻结教师答复。只对实际补问的槽作成对比较，'
        '最终未花的额度单列。真匹配和问答正确数是地址级统计。\n\n'+
        table(['方向','配对槽','旧地址真匹配','新地址真匹配','旧答正确','新答正确',
               '旧真肯定','新真肯定','新答用于见证','未花槽','未花地址真匹配'],
              [[d,*[a[k] for k in ('issued','old_gt','new_gt','old_correct','new_correct',
                                  'old_true_yes','new_true_yes','used_as_witness','unspent','unspent_gt')]]
               for d,a in sorted(directions.items())])+'\n',encoding='utf-8')
    print({d:dict(a) for d,a in sorted(directions.items())},flush=True)


def displaced_unit(item):
    from scripts.a800_face_proxy_risk import truth

    (direction,video),arms=item
    counts=Counter()
    new_path,new=arms['RETIME']
    old_path,old=arms['WITNESS1']
    assert all(sha(new_path.parent/k)==h for k,h in new['files'].items())
    assert all(sha(old_path.parent/k)==h for k,h in old['files'].items())
    tickets=read(new_path.parent/'tickets.json')
    if not tickets:
        return direction,video,counts
    target=gaze.PAIRS[direction][1]
    meta=gaze.subset_metadata(target,video)
    labels=truth(meta,target,video)
    episodes={q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    observations={tuple(o):i for i,o in enumerate(meta['videos'][video]['observations'])}
    old_answers={pilot.prior.key(a):a['probability'] for a in read(old_path.parent/'actions.json')}
    new_answers={pilot.prior.key(a['request']):a['probability'] for a in read(new_path.parent/'fresh.json')}
    votes={(a['frame'],a['query'],a['track']) for w in read(new_path.parent/'witnesses.json') for a in w['votes']}

    def label(request):
        frame,query,track=pilot.prior.key(request)
        q=episodes[query]
        return bool(labels[q,observations[frame,track]]),(frame,q,track)

    for ticket in tickets:
        original=ticket['request']
        old_gt,_=label(original)
        if ticket['status']!='issued':
            counts.update(unspent=1,unspent_gt=int(old_gt))
            continue
        question=ticket['issued']
        new_gt,address=label(question)
        old_yes=old_answers[pilot.prior.key(original)]>=.5
        new_yes=new_answers[pilot.prior.key(question)]>=.5
        counts.update(issued=1,old_gt=int(old_gt),new_gt=int(new_gt),
                      old_correct=int(old_gt==old_yes),new_correct=int(new_gt==new_yes),
                      old_true_yes=int(old_gt and old_yes),new_true_yes=int(new_gt and new_yes),
                      used_as_witness=int(address in votes))
    assert counts['issued']==len(new_answers) and counts['unspent']==new['unspent']
    return direction,video,counts


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','launch','worker','report','prepare_comparison','evaluate_comparison','diagnose_displaced_questions'))
    parser.add_argument('--slot',type=int)
    parser.add_argument('--comparison',action='store_true')
    a=parser.parse_args()
    if a.phase=='worker':
        worker(a.slot,a.comparison)
    elif a.phase=='launch':
        launch(a.comparison)
    else:
        globals()[a.phase]()
