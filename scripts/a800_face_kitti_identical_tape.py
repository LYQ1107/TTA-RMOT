"""Fit the unchanged ordinary causal KD controls on the exact RETAIN teacher tape."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_causal_pareto_kd as kd
from scripts import a800_face_kitti_retained_fair as fair
from scripts.a800_face_kitti_query_refresh import protected_projection

NAME='face_kitti_identical_tape_20261203'
OUT=fair.OUT.with_name(NAME)
read,write,sha,gaze=fair.read,fair.write,fair.sha,fair.gaze
compact,context=fair.compact,fair.context
PREVIOUS=fair.OUT/'before_GT.json'


class FixedTape:
    def __init__(self,frames,events):
        self.sequence=iter((indices,events.get(frame, ())) for frame,indices in frames)

    def step(self,tracks):
        indices,batch=next(self.sequence)
        assert len(tracks)==len(indices)
        cols={int(track):i for i,track in enumerate(tracks)}
        return [(q,cols[tr]) for q,tr in batch]


def contract():
    plan=FixedTape([(3,[0,1]),(4,[2]),(7,[3,4])],{3:[(1,9),(3,8)],7:[(4,6)]})
    assert plan.step([8,9])==[(1,1),(3,0)]
    assert plan.step([9])==[]
    assert plan.step([6,7])==[(4,0)]
    print('PASS exact answer addresses, order, and zero-call frames',flush=True)


def fit(case,obs,texts,book,*,cutoff=None):
    import torch

    cap=len(book)
    index={q['query_id']:i for i,q in enumerate(texts)}
    requests=('frame_id','query_id','query_text','track_id','view','target','video_id')
    saved=[]
    batches=defaultdict(list)
    for row in book:
        f=row['frame_id']
        assert max(row['causal_frames'])<=f
        batches[f].append((index[row['query_id']],row['track_id']))
        saved.append(dict(request={k:row[k] for k in requests},
                          answer={'yes_probability':row['probability']},causal_frames=row['causal_frames']))
    group=kd.batches_of(obs)
    diagnostic={}

    class MeasuredKD(kd.OnlineKD):
        def update(self,x,y,q):
            super().update(x,y,q)
            if self.steps!=4800:
                return
            data=torch.cat(self.x)
            with torch.no_grad():
                self.net.eval()
                p=torch.as_tensor(self.y,device='cuda').double()
                margin=torch.cat([self.net(a) for a in data.split(512)]).double().reshape(-1)
                entropy=-(torch.special.xlogy(p,p)+torch.special.xlogy(1-p,1-p))
                loss=torch.nn.functional.softplus(margin)-p*margin
                weight=torch.as_tensor(1/np.bincount(self.q)[self.q],device='cuda')
                diagnostic['proper_excess_KL']=float(((loss-entropy)*weight).sum()/weight.sum())
                diagnostic['training_pairs']=len(p)

    def capacity(frames,rows,nq,total,tag):
        # The archived tape supplies the validated cap. The online KD path
        # still checks every actual request and the per-frame optimizer quota.
        assert frames==group and np.array_equal(rows,obs) and nq==len(texts) and total==cap
        return sum(len(batch) for batch in batches.values())

    with patch.object(kd,'make_schedule',lambda *args:FixedTape(group,batches)), \
         patch.object(kd,'capacity',capacity), patch.object(kd,'OnlineKD',MeasuredKD):
        direct,pooled,rows,state=kd.scores(case,'F25',cap,None,saved=saved,cutoff=cutoff)
    assert len(rows)==sum(cutoff is None or a['frame_id']<=cutoff for a in book)
    if cutoff is None:
        assert state['steps']==4800 and diagnostic['training_pairs']==cap
    return direct,pooled,state,diagnostic


def worker(key):
    import torch
    guard=gaze.generation_guard()
    kd.configure()
    start=perf_counter()
    d,v=key.split('/')
    root=OUT/d/v
    seal=root/'sealed.json'
    old=read(context.OUT/'before_GT.json')
    mark=context.OUT/d/v/'sealed.json'
    assert not old['GT_open_attempts'] and old['records'][str(mark)]==sha(mark)
    past=read(mark)
    reg=read(context.OUT/'plan.json')['cases'][key]['plan']
    t=Path(reg['retained'])
    pin=t/'sealed.json'
    assert sha(pin)==reg['retained_sha']
    z=read(pin)
    assert not z['GT_open_attempts']
    assert z['teacher']['teacher_weight_sha256']==kd.EXPECTED_WEIGHT_SHA and z['teacher']['backend_unmodified']
    assert not z['teacher']['cache_hits']
    book=read(t/'actions.json')
    assert z['actions']==sha(t/'actions.json') and len(book)==z['calls']==past['calls']
    assert past['tokens']==z['cost']['tokens'] and not any(a['cache_hit'] for a in book)
    meta=gaze.subset_metadata('KITTI-V2',v)
    obs=np.asarray(meta['videos'][v]['observations'])
    side,kinds,moving,motion=context.spatial.witnesses(v,meta['videos'][v],obs)
    assert motion==past['motion']
    qs=meta['episodes']
    qids={e['expression_id']:i for i,e in enumerate(qs)}
    case=reg['input']['unit']['case']
    qfile=Path(case['temporal_queries'])
    assert sha(qfile)==case['temporal_queries_sha256']
    texts=read(qfile)['queries']
    assert list(qids)==[q['query_id'] for q in texts]
    names=[q['query_text'] for q in texts]
    scope=[context.intent(q) for q in names]
    simple=context.spatial.half.scope(names)
    compound=context.spatial.clauses(names)
    paid=fair.fair.paid_mask(book,obs,qids)
    main_task=past['tasks']['RET_GEO']
    main=fair.source_mask(main_task,past['outputs']['RET_GEO'],meta)
    rank_path=t/'order.npy'
    assert sha(rank_path)==z['order']
    rank=context.operational_order(np.load(rank_path,mmap_mode='r'),main,obs)
    direct,pooled,state,diag=fit(case,obs,texts,book)
    used=perf_counter()-start
    peak=torch.cuda.max_memory_allocated()
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    early=obs[:,0]<=mid
    short=fit(case,obs,texts,book,cutoff=mid)
    assert short[2]['appearance_sha']==state['appearance_sha']
    tasks=dict(MAIN=main_task,FORMAL=past['tasks']['FORMAL'])
    card={'unit':{'case':{'pair':d,'evaluated_video':v}},'baseline_sha':sha(pin)}
    for name,score,short_score in zip(('SOFT_KD','POOLED'),(direct,pooled),short[:2],strict=True):
        np.testing.assert_array_equal(score[:,early],short_score[:,early])
        raw=score>0
        typed=context.type_decode(raw,paid,kinds,scope)['TYPE_GENERIC']
        geom=context.common(typed,paid,side,kinds,moving,simple,compound)
        prefix=context.common(typed[:,early],paid[:,early],side[early],kinds[early],moving[early],simple,compound)
        np.testing.assert_array_equal(geom[:,early],prefix)
        other=context.operational_order(score,geom,obs)
        a=protected_projection(rank,geom,paid,obs)
        b=protected_projection(other,main,paid,obs)
        for choice,donor in ((a,geom),(b,main)):
            np.testing.assert_array_equal(choice[paid],donor[paid])
            for cols in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(choice[:,cols].sum(1),donor[:,cols].sum(1))
        for label,x in ((name+'_RAW',raw),(name,geom),('MAIN_AT_'+name,a),(name+'_AT_MAIN',b)):
            tasks[label]=compact.save_mask(root/label,meta,x.ravel(),card,label,main_task)
    files={}
    for label,a in tasks.items():
        path=Path(a['folder'])
        compact.check_mask(path)
        marker=path/('packed.json' if (path/'packed.json').exists() else 'predictions_seal.json')
        files[label]=sha(marker)
    assert not guard
    write(seal,dict(key=key,tasks=tasks,seals=files,teacher_tape=z['actions'],input_order=z['order'],
                    appearance=state['appearance_sha'],GT_open_attempts=0,new_teacher_calls=0,
                    costs=[z['calls'],past['tokens']],registered=sha(OUT/'registration.json'),
                    features=9352,steps=state['steps'],optimizer_seconds=state['cost']['fit_seconds'],
                    peak_allocated_bytes=peak,seconds=used,prefix_steps=short[2]['steps'],**diag))
    print('SEALED',key,diag,round(used,2),flush=True)


def launch():
    guard=gaze.generation_guard()
    contract()
    start=perf_counter()
    parent=read(PREVIOUS)
    assert not parent['GT_open_attempts']
    assert all(sha(Path(a))==h for a,h in parent['records'].items())
    units={'/'.join(Path(a).parts[-3:-1]):read(Path(a))['main_cost'] for a in parent['records']}
    assert len(units)==8
    registration=OUT/'registration.json'
    spec=dict(source=sha(PREVIOUS),protocol=sha(fair.PUBLIC/(NAME+'_PROTOCOL.md')),units=units,GT_open_attempts=0)
    if registration.exists():
        assert read(registration)==spec
    else:
        write(registration,spec)
    todo=[x for x in sorted(units,key=lambda k:-units[k][0]) if not (OUT/x/'sealed.json').exists()]
    if todo:
        snapshot=context.balance.cold.snapshot()
        cards=sorted((g for g,s in snapshot.items() if 'A800' in s['name'] and
                      int(s['memory.free'])>=24*1024),
                     key=lambda g:(len(snapshot[g]['jobs']),int(snapshot[g]['utilization.gpu']),int(g)))
        assert cards
        queues=defaultdict(list)
        for i,k in enumerate(todo):
            queues[cards[i%len(cards)]].append(k)
        write(OUT/'device_admission.json',dict(snapshot=snapshot,queues=queues))
        def finish(assigned):
            gpu,keys=assigned
            for key in keys:
                path=OUT/key
                path.mkdir(parents=True,exist_ok=True)
                assert int(context.balance.cold.snapshot()[gpu]['memory.free'])>=24*1024
                with (path/'worker.log').open('a') as log:
                    cmd=[sys.executable,'-u','-m','scripts.a800_face_kitti_identical_tape','worker',key]
                    subprocess.run(cmd,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(len(queues)) as pool:
            list(pool.map(finish,queues.items()))
    receipts={}
    for key,expected in units.items():
        f=OUT/key/'sealed.json'
        z=read(f)
        assert z['costs']==expected and z['registered']==sha(registration) and not z['GT_open_attempts']
        assert z['steps']==4800 and z['features']==9352 and not z['new_teacher_calls']
        for name,t in z['tasks'].items():
            p=Path(t['folder'])
            mark=p/('packed.json' if (p/'packed.json').exists() else 'predictions_seal.json')
            assert sha(mark)==z['seals'][name]
            compact.check_mask(p)
        receipts[str(f)]=sha(f)
    assert not guard
    write(OUT/'before_GT.json',dict(receipts=receipts,GT_open_attempts=0,wall=perf_counter()-start,
                                    registered=sha(registration)))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    p=OUT/'before_GT.json'
    z=read(p)
    assert not z['GT_open_attempts'] and z['registered']==sha(OUT/'registration.json')
    assert len(z['receipts'])==8 and all(sha(Path(f))==h for f,h in z['receipts'].items())
    units=[read(Path(f)) for f in z['receipts']]
    bundle={}
    metrics={}
    with TemporaryDirectory(prefix='tta-kitti-identical-tape-',dir='/dev/shm') as temp:
        work={}
        slots={}
        for u in units:
            for method,orig in u['tasks'].items():
                root=Path(orig['folder'])
                mark=root/('packed.json' if (root/'packed.json').exists() else 'predictions_seal.json')
                assert sha(mark)==u['seals'][method]
                task=compact.rehydrate(orig,Path(temp)) if mark.name=='packed.json' else orig
                slots[u['key'],method]=task
                if root.is_relative_to(OUT):
                    if context.balance.restore_official(orig,task):
                        rec=root/'official_metrics.json'
                        bundle[str(rec)]=sha(rec)
                    else:
                        work[root]=task
                elif mark.name=='packed.json':
                    assert context.balance.restore_official(orig,task)
        official=evaluate_many(list(work.values()),max_workers=16,use_cache=False) if work else {}
        for folder,task in work.items():
            compact.compact_official(task,dict(folder=str(folder)))
            r=folder/'official_metrics.json'
            bundle[str(r)]=sha(r)
        for d in fair.DIRECTIONS:
            metrics[d]={}
            arms=units[0]['tasks']
            field={v:context.group_queries(gaze.subset_metadata('KITTI-V2',v)) for v in ('0005','0011','0013','0019')}
            category=read(fair.CATEGORY)['mapping']
            for v,queries in field.items():
                for q,tags in queries.items():
                    tags.append(category[v+'+'+q])
            for label in arms:
                trial=[t for (key,m),t in slots.items() if key.startswith(d+'/') and m==label]
                m,_,error=fair.result(trial)
                assert len(trial)==4 and error==0.
                m['slices']=context.slices(trial,field)
                metrics[d][label]=m
    write(OUT/'official_receipts.json',dict(pins=bundle,source=sha(p),recompute_error=0.))
    scores=[]
    for d,m in metrics.items():
        h=lambda key:m[key]['HOTA']
        for a in ('SOFT_KD','POOLED'):
            scores.append([d,a,h('MAIN'),h(a+'_RAW'),h(a),h('MAIN')-h(a),
                           h('MAIN_AT_'+a)-h(a),h('MAIN')-h(a+'_AT_MAIN')])
    gate=all(min(row[-3:])>0 for row in scores)
    card=dict(metrics=metrics,deltas=scores,gate=gate,official=official,source=sha(p),
              units={u['key']:{a:v for a,v in u.items() if a not in ('tasks','seals')} for u in units},
              GT_open_attempts=0,new_teacher_calls=0,prefix=True)
    write(fair.PUBLIC/(NAME+'.json'),card)
    times=[[u['key'],*u['costs'],u['steps'],u['proper_excess_KL'],u['seconds'],u['optimizer_seconds']] for u in units]
    report=['# KITTI 逐条同问答、4,800 步普通 KD 对照',
            f'同账本门槛 {gate}。C2/C5 各四个视频，862 个表达。每向 5,228 个有原始像素凭据的冻结答复。'
            '生成 GT 打开 0 次，新增教师调用 0 次。原付费地址、候选、ID 维持，预测及半视频前缀逐位通过后才执行官评。官方 HOTA 复算误差 0.0。',
            fair.table(['方向','同账本对照','RET_GEO','原生对照','共同几何对照','原生主差',
                        '固定对照人数的主差','固定主人数的主差'],scores),
            fair.table(['单元','付费问答','视觉 token','步数','终点 excess KL','回放墙钟','优化秒数'],times),
            '回放墙钟从已封存特征及答复开始。源图推理与原教师费用独立记录。',
            f'[事前登记]({NAME}_PROTOCOL.md) · [机器指标]({NAME}.json)']
    (fair.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print('FINAL',gate,scores,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','worker','launch','evaluate'))
    cli.add_argument('key',nargs='?')
    x=cli.parse_args()
    if x.phase=='worker':
        worker(x.key)
    else:
        globals()[x.phase]()
