"""Isolate strict teacher replies in the paid identity readout and test the full cohort."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_visible_replay as replay
from scripts.a800_face_generic_reassign import prune

NAME='face_kitti_local_reply_20261203'
OUT=replay.OUT.with_name(NAME)
MODULE='scripts.a800_face_kitti_local_reply'
gaze,read,sha,write=replay.gaze,replay.read,replay.sha,replay.write
fair,full=replay.fair,replay.full
ARMS=('NEW_LOCAL','NEW_FULL','ALL_LOCAL')
CONTROL_ARMS=('MASK_LOCAL','MASK_REMOTE')
COUNTS=('NEW_LOCAL_AT_RANK','RANK_AT_NEW_LOCAL')


def address(row):
    return row['frame_id'],row['query_id'],row['track_id']


class A800Ledger(replay.LedgerGaze):
    schur_device='cuda'

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert all(type(s).__name__=='SchurStream' and s.device.type=='cuda' for s in self.streams)


class LocalLedger(A800Ledger):
    def __init__(self,*args,local,**kwargs):
        super().__init__(*args,**kwargs)
        self.local=local
        self.isolated=0

    def local_evidence(self,frame,tracks,q,k,y):
        selected=[(int(a),int(tracks[b])) for a,b in zip(q,k,strict=True)]
        skip=self.local.get(frame,frozenset())
        retained=np.array([i for i,pair in enumerate(selected) if pair not in skip],dtype=int)
        self.isolated+=len(q)-len(retained)
        if len(retained)==len(q):
            return super().local_evidence(frame,tracks,q,k,y)
        prune(self,retained,q[retained],k[retained])
        self.pending=[self.pending[i] for i in retained]
        pending=self.comparisons.pending
        if pending is not None:
            qi,left,right=pending['key']
            if (qi,left) in skip or (qi,right) in skip:
                self.comparisons.pending=None
                self.comparisons.cancelled+=1
        return super().local_evidence(frame,tracks,q[retained],k[retained],y[retained])


def direct_reply(base,obs,journal,local,ids):
    """Apply only the latest actual direct reply to the currently visible identical pair."""
    by_track=defaultdict(list)
    for i,(_,track) in enumerate(obs):
        by_track[int(track)].append(i)
    by_pair=defaultdict(list)
    for row in journal:
        frame,q,track=address(row)
        by_pair[ids[q],track].append((frame,row['probability'],(frame,q,track) in local))
    result=base.copy()
    touched=np.zeros(base.shape,bool)
    for (q,k),records in by_pair.items():
        if k not in by_track or not any(r[2] for r in records):
            continue
        f,p,source=map(np.asarray,zip(*records,strict=True))
        assert np.all(np.diff(f)>0)
        ix=np.asarray(by_track[k])
        previous=np.searchsorted(f,obs[ix,0],side='right')-1
        active=(previous>=0)&source[previous]&(p[previous]!=.5)
        result[q,ix[active]]=p[previous[active]]>.5
        touched[q,ix[active]]=True
    return result,touched


def contract():
    obs=np.array([[f,k] for f in range(5) for k in (3,4)])
    base=np.zeros((2,len(obs)),bool)
    base[1]=True
    rows=[dict(frame_id=t,probability=p,query_id='a',track_id=3) for t,p in [(1,.9),(3,.5),(4,.8)]]
    out,changed=direct_reply(base,obs,rows,{(1,'a',3),(4,'a',3)},{'a':0})
    assert np.flatnonzero(out[0]).tolist()==[2,4,8] and out[1].all()
    assert np.flatnonzero(changed[0]).tolist()==[2,4,8] and not changed[1].any()
    prefix,log=direct_reply(base[:,:6],obs[:6],rows[:1],{(1,'a',3)},{'a':0})
    np.testing.assert_array_equal(prefix,out[:,:6])
    np.testing.assert_array_equal(log,changed[:,:6])
    print('PASS locality, reply clock, next-answer override, and prefix',flush=True)


def prepare():
    guard=gaze.generation_guard()
    contract()
    parents=(replay.OUT/'before_GT.json',replay.sensor.OUT/'before_GT.json',replay.acq.OUT/'plan.json',
             full.independent.OUT/'before_GT.json')
    tracker,sensor,allocation,independent=map(read,parents)
    assert not any(x['GT_open_attempts'] for x in (tracker,sensor,allocation,independent))
    items={}
    for r in replay.joint.fixed.registration():
        case=r['unit']['case']
        d,v=case['pair'],case['evaluated_video']
        address=f'{d}/{v}'
        pinned=independent['units'][str(full.independent.OUT/'units'/d/v)]
        assert pinned==r['reference_sha256']
        tasks={t['method']:t for t in tracker['tasks'] if (t['pair'],t['video'])==(d,v)}
        items[address]=dict(row=r,guide=allocation['cases'][v]['comparison'][d],sensor=sensor['pins'][v],
                            archive=pinned,old=tasks,pins={x['folder']:tracker['pins'][x['folder']] for x in tasks.values()},
                            calls=r['calls'])
    assert len(items)==8 and not guard
    write(OUT/'plan.json',dict(items=items,parents={str(p):sha(p) for p in parents},GT_open_attempts=0))


def unit(label,item):
    import torch
    guard=gaze.generation_guard()
    stamp=OUT/'plan.json'
    d,v=label.split('/')
    case=item['row']['unit']['case']
    root=OUT/d/v
    receipt=root/'sealed.json'
    if receipt.is_file():
        done=read(receipt)
        assert done['plan']==sha(stamp) and not done['GT_open_attempts']
        return
    start=perf_counter()
    md=gaze.subset_metadata(replay.sensor.TARGET,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    text=[e['query_text'] for e in md['episodes']]
    side,kind,moving,geometry=replay.compound.witnesses(v,bank,obs)
    args=(side,kind,moving,replay.half.scope(text),replay.compound.clauses(text))
    original,book,arc,rank,visible,relocated=replay.load_ledgers(item['row'],item['guide'],item['sensor'],item['archive'])
    scoped={(a['frame'],a['query']['query_id'],k) for a in item['guide'] for k in a['RANK']}
    new={address(a) for a,b in zip(rank,arc,strict=True) if a['track_id']!=b['track_id']}
    assert len(new)==relocated and new<=scoped
    hybrid=[b if address(a) in new else a for a,b in zip(rank,visible,strict=True)]
    midpoint=int((obs[0,0]+obs[-1,0])//2)
    early=obs[:,0]<=midpoint
    old={}
    for n in ('RANK','VISIBLE'):
        folder=Path(item['old'][n]['folder'])
        assert sha(folder/'predictions_seal.json')==item['pins'][str(folder)]
        old[n]=gaze.mask_from_seal(folder,md)

    def simulate(journal,local,folder,cut=None):
        schedule=defaultdict(set)
        for frame,q,k in local:
            schedule[frame].add((ids[q],k))
        ctor=partial(LocalLedger,local=schedule) if local else A800Ledger
        raw,order,stats,override=replay.kernel(case,md,journal,folder,cutoff=cut,ranker=ctor)
        selected=obs if cut is None else obs[early]
        geo=args if cut is None else (*(x[early] for x in args[:3]),*args[3:])
        available=journal if cut is None else [a for a in journal if a['frame_id']<=cut]
        assert stats.get('isolated_answers',0)==sum(address(a) in local for a in available)
        protect=fair.paid_mask(available,selected,ids)
        before=replay.rule_output(raw,protect,selected,*geo)
        if local:
            state,result=direct_reply(before,selected,available,local,ids)
        else:
            state=before
            result=np.zeros(before.shape,bool)
        changed=state!=before
        assert not changed[~result].any()
        return state,order,stats,override,before,result

    # Complete CPU receipt parity is a prerequisite for the new variants.
    baseline,order,_,moved,_,_=simulate(rank,set(),root/'rank_reference')
    np.testing.assert_array_equal(baseline,old['RANK'])
    held_order=fair.operational_order(order,baseline,obs)
    changed_rows=[b for a,b in zip(rank,visible,strict=True) if a['probability']!=b['probability']]
    envelope=fair.paid_mask(changed_rows,obs,ids)
    masks={'MASK_LOCAL':np.where(envelope,old['VISIBLE'],baseline),
           'MASK_REMOTE':np.where(envelope,baseline,old['VISIBLE'])}
    stats={}
    result_orders={}
    for n,journal,scope in zip(ARMS,(hybrid,hybrid,visible),(new,set(),scoped),strict=True):
        result,native,usage,swaps,before,local=simulate(journal,scope,root/n)
        prefix,order_prefix,_,_,_,_=simulate(journal,scope,root/n/'prefix',cut=midpoint)
        np.testing.assert_array_equal(prefix,result[:,early])
        np.testing.assert_array_equal(order_prefix[:,early],native[:,early])
        if n=='NEW_LOCAL' and v=='0005' and d=='C2':
            inverted=[dict(a,probability=1-a['probability']) if address(a) in scope else a for a in journal]
            other,other_order,_,_,without,touch=simulate(inverted,scope,root/n/'invert')
            np.testing.assert_array_equal(before,without)
            np.testing.assert_array_equal(native,other_order)
            assert np.any(result!=other) and not ((result!=other)&~(local|touch)).any()
        stats[n]=dict(usage=usage,address_overrides=swaps,local_answers=len(scope),
                      local_observations=int(local.sum()),changed_from_prior=int((result!=baseline).sum()))
        masks[n]=result
        if n=='NEW_LOCAL':
            result_orders[n]=fair.operational_order(native,result,obs)
    all_arms=(*CONTROL_ARMS,*ARMS,*COUNTS)
    target=masks['NEW_LOCAL']
    masks[COUNTS[0]]=fair.project_framewise(result_orders['NEW_LOCAL'],baseline,obs)
    masks[COUNTS[1]]=fair.project_framewise(held_order,target,obs)
    tasks=[full.publish_prediction(root/n/'predictions',md,masks[n],d,n) for n in all_arms]
    assert not guard and all(stats[n]['usage']['actual_calls']==len(arc) for n in ARMS)
    write(receipt,dict(plan=sha(stamp),tasks=tasks,geometry=geometry,prior=item['old'],stats=stats,units_cost=full.independent_cost(original,book),
                       gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=torch.cuda.max_memory_allocated(),
                       seconds=perf_counter()-start,GT_open_attempts=0))
    print(label,{n:x['local_answers'] for n,x in stats.items()},round(perf_counter()-start,2),flush=True)


def worker(keys):
    import torch
    p=OUT/'plan.json'
    x=read(p)
    assert not x['GT_open_attempts'] and all(sha(Path(f))==h for f,h in x['parents'].items())
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    for key in keys:
        torch.cuda.reset_peak_memory_stats()
        unit(key,x['items'][key])


def launch():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    data=read(p)
    assert not data['GT_open_attempts'] and all(sha(Path(f))==h for f,h in data['parents'].items())
    pending=[key for key in data['items'] if not (OUT/key/'sealed.json').is_file()]
    if pending:
        visible=full.run.cold.snapshot()
        cards=[g for g,job in visible.items() if full.run.cold.admitted(job) and not job['jobs']]
        assert cards
        loads={g:0 for g in cards}
        assignment=defaultdict(list)
        for key in sorted(pending,key=lambda n:-data['items'][n]['calls']):
            g=min(cards,key=loads.get)
            assignment[g].append(key)
            loads[g]+=data['items'][key]['calls']
        write(OUT/'admission.json',dict(assignment=assignment,plan=sha(p),snapshot=visible))

        def run(job):
            g,items=job
            with (OUT/f'worker_gpu{g}.log').open('a') as log:
                subprocess.run([sys.executable,'-u','-m',MODULE,'worker',*items],stdout=log,stderr=subprocess.STDOUT,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True)
        with ThreadPoolExecutor(len(assignment)) as pool:
            list(pool.map(run,assignment.items()))
    jobs={}
    for key in data['items']:
        seal=OUT/key/'sealed.json'
        assert read(seal)['plan']==sha(p) and not read(seal)['GT_open_attempts']
        jobs[str(seal)]=sha(seal)
    tasks=[task for path in jobs for task in read(Path(path))['tasks']]
    pins={}
    for t in tasks:
        f=Path(t['folder'])
        gaze.verify_predictions(f)
        pins[str(f)]=sha(f/'predictions_seal.json')
    assert len(tasks)==len(pins)==56 and not guard
    write(OUT/'before_GT.json',dict(units=jobs,tasks=tasks,pins=pins,plan=sha(p),GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    stamp=OUT/'before_GT.json'
    z=read(stamp)
    assert not z['GT_open_attempts'] and z['plan']==sha(OUT/'plan.json')
    assert all(sha(Path(x)/'predictions_seal.json')==h for x,h in z['pins'].items())
    official=evaluate_many(z['tasks'],max_workers=20,use_cache=False)
    assert not official['cache_hits'] and official['evaluated_tasks']==56
    units=[]
    for p,h in z['units'].items():
        assert sha(Path(p))==h
        units.append(read(Path(p)))
    rows=[]
    results={}
    effects={}
    timing=[]
    current=read(full.run.PUBLIC/'face_route1_compound_composition_20261203.json')
    for d in ('C2','C5'):
        per=[u for u in units if u['tasks'][0]['pair']==d]
        all_tasks=[t for u in per for t in [*u['tasks'],u['prior']['RANK'],u['prior']['VISIBLE'],u['prior']['ARCHIVE']]]
        metrics={}
        for arm in ('ARCHIVE','RANK','VISIBLE',*CONTROL_ARMS,*ARMS,*COUNTS):
            ts=[t for t in all_tasks if t['method']==arm]
            a,_,err=full.run.cold.result(ts)
            assert err==0 and len(ts)==4
            metrics[arm]=a
            rows.append([d,arm,*[a[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50')]])
        for u in per:
            v=u['tasks'][0]['video']
            timing.extend([[d,v,u['gpu'],a,u['units_cost']['calls'],u['units_cost']['tokens'],s['local_answers'],
                            s['usage']['adapt_and_emit_sec'],u['seconds']]
                           for a,s in u['stats'].items()])
        results[d]=metrics
        a={n:m['HOTA'] for n,m in metrics.items()}
        effects[d]=dict(local=a['MASK_LOCAL']-a['RANK'],remote=a['MASK_REMOTE']-a['RANK'],
                        interaction=a['VISIBLE']-a['MASK_LOCAL']-a['MASK_REMOTE']+a['RANK'],
                        new_vs_rank=a['NEW_LOCAL']-a['RANK'],
                        new_vs_full=a['NEW_LOCAL']-a['NEW_FULL'],all_vs_full=a['ALL_LOCAL']-a['VISIBLE'],
                        rank_at_old=a[COUNTS[0]]-a['RANK'],rank_at_new=a['NEW_LOCAL']-a[COUNTS[1]],
                        best_composite=a['NEW_LOCAL']-current['directions'][d]['HOTA'])
    passed=all(v['new_vs_rank']>0 and v['new_vs_full']>0 and v['rank_at_old']>=0 for v in effects.values())
    q=full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(metrics=results,effects=effects,passed=passed,
                                      official=official,seal=sha(stamp),timing=timing))
    table=fair.table
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 单账本局部答复与传播归因',
        'C2/C5 全四视频，56 份新预测封存后独立官评，HOTA 精确聚合误差 0.0。'
        'A800 重建的 RANK 八单元与原 CPU 预测逐行一致。新三臂的截断前缀逐行与顺序相同。'
        '0005 的逐一翻转真实局部答复契约验证隐状态与核排序不受影响。生成 GT 打开量为零。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','TP50','FP50'],rows),
        'MASK 栏为两账本的归因对调。NEW/ALL 为只使用每地址一次的真实答复的单账本读出，当前新增教师为零。',
        table(['方向','归因局部','归因传播','交互','NEW_LOCAL减RANK','NEW_LOCAL减NEW_FULL','ALL_LOCAL减VISIBLE',
               '固定RANK人数','固定NEW_LOCAL人数','减正式组合'],[[d,*a.values()] for d,a in effects.items()]),
        table(['方向','视频','A800','读出','调用','视觉 token','隔离答复','适配与输出秒','整个单元墙钟秒'],timing),
        f'晋级结果 {passed}。回放使用全开发数据。原图冷启动与统一全量消融独立验收。',
        f'[登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(effects,passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','prepare','launch','worker','evaluate'))
    p.add_argument('keys',nargs='*')
    a=p.parse_args()
    worker(a.keys) if a.phase=='worker' else globals()[a.phase]()
