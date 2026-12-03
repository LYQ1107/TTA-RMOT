"""Match the strongest uniform learners to FACE's current teacher observations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, time
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_dance_dual_pareto as curve
from scripts import a800_face_causal_pareto_kd as kd
from scripts.a800_face_measurement_tables import ci, table
from scripts.a800_face_stream25_counts import project_framewise

NAME='face_dance_factored_fair_20261203'
OUT=curve.OUT.with_name(NAME)
BUDGETS=('F25','FULL')
PLAIN=('SOFT_KD','POOLED')
WITH_SIDE=tuple(f'{k}_SIDE' for k in PLAIN)
COUNT=tuple(name for a in WITH_SIDE for name in (f'P_AT_{a}',f'{a}_AT_P'))
dual,gaze,read,sha,write=curve.dual,curve.gaze,curve.read,curve.sha,curve.write


def order_at_own_count(scores,own,obs):
    order=np.zeros_like(scores)
    for ix in gaze.by_frame(obs).values():
        local=scores[:,ix]
        rank=np.argsort(np.argsort(-local,axis=1,kind='stable'),axis=1,kind='stable')
        order[:,ix]=-rank-2*len(ix)*(~own[:,ix])
    np.testing.assert_array_equal(project_framewise(order,own,obs),own)
    return order


class UniformTeacher(dual.DualTeacher):
    def set_cap(self, direct, side):
        self.visual_cap,self.side_cap=direct,side

    def side_indices(self,spec,requests):
        if self.side_cap is None:
            return super().side_indices(spec,requests)
        released=(self.side_cap*(self.usage['calls']+len(requests)))//self.visual_cap
        take=released-self.usage['side_calls']
        assert take>=0
        chosen={}
        for i,r in enumerate(requests):
            chosen.setdefault(r['track_id'],i)
        return list(chosen.values())[:take]


def originals(d,v,prior):
    root=dual.OUT/d/v
    seal=root/'dual_sealed.json'
    proof=read(seal)
    assert not proof['GT_open_attempts'] and sha(seal)==prior['units'][str(seal)]
    assert all(sha(root/p)==h for p,h in proof['files'].items())
    task=next(x for x in proof['tasks'] if x['method']=='RSI_ANY')
    a,b=[read(root/p) for p in ('dual_actions.json','dual_batches.json')]
    return proof, task,a,b


def score_controls(case,tag,cap,side,teacher,md,audit_prefix):
    begin=perf_counter()
    teacher.begin('DUAL',md['episodes'])
    teacher.set_cap(cap,side)
    direct,pool,actual,info=kd.scores(case,tag,cap,teacher)
    wall=perf_counter()-begin
    obs=info['obs']
    assert info['steps']==4800 and len(actual)==teacher.usage['calls']==cap
    assert teacher.usage['tokens']==cap*100
    actions=[dict(x['request'],probability=x['answer']['yes_probability'],key=x['answer']['request_id'],
                  causal_frames=x['causal_frames'],cache_hit=False) for x in actual]
    query_ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    e=dual.evidence(actions,teacher.batches,query_ids)
    if audit_prefix:
        cut=(int(obs[0,0])+int(obs[-1,0]))//2
        short=kd.scores(case,tag,cap,None,saved=actual,cutoff=cut)
        for a,b in zip((direct,pool),short[:2],strict=True):
            keep=obs[:,0]<=cut
            np.testing.assert_array_equal(a[:,keep],b[:,keep])
    margins=dict(zip(PLAIN,(direct,pool),strict=True))
    masks={n:x>0 for n,x in margins.items()}
    for a,b in zip(PLAIN,WITH_SIDE,strict=True):
        x=masks[a]
        start=perf_counter()
        extended,_=dual.readouts(obs,x,x,e)
        masks[b]=extended['RSI_ANY']
        if audit_prefix:
            prefix={f:r for f,r in e.items() if f<=cut}
            chunk,_=dual.readouts(obs[keep],x[:,keep],x[:,keep],prefix)
            np.testing.assert_array_equal(chunk['RSI_ANY'],masks[b][:,keep])
        wall+=perf_counter()-start
    return margins,masks,actual,dict(teacher.usage,wall=wall,base_wall=wall),info


def one(job, tag, teacher, prior):
    guard=gaze.generation_guard()
    c=job['case']
    d,v=c['pair'],c['evaluated_video']
    root=OUT/'units'/tag/d/v
    pin=root/'sealed.json'
    if pin.exists():
        h=read(pin)
        assert not h['GT_open_attempts'] and all(sha(root/p)==z for p,z in h['files'].items())
        return str(pin),sha(pin)
    md=gaze.subset_metadata('Dance',v)
    assert len(md['episodes'])==17
    old,primary,actions,batches=originals(d,v,prior)
    if tag=='FULL':
        cap,reference=kd.reference(job,tag)
        side=None
    else:
        assert tag=='F25'
        cap,side=old['calls'],old['cost'].get('side_calls',0)
        reference=sha(dual.OUT/d/v/'dual_sealed.json')
    root.mkdir(parents=True,exist_ok=True)
    audit=v in ('dancetrack0004','dancetrack0097')
    margins,masks,actual,cost,state=score_controls(c,tag,cap,side,teacher,md,audit)
    obs=state['obs']
    np.testing.assert_array_equal(obs,md['videos'][v]['observations'])
    ranked={}
    check=['answers.json','batches.json']
    if tag=='F25':
        _,bits,_,stats,_=dual.consume(c,root,None,md,journal=actions,batches=batches,tag=tag,record_order=True)
        original=gaze.mask_from_seal(Path(primary['folder']),md)
        np.testing.assert_array_equal(original,bits['RSI_ANY'])
        ranked['P']=order_at_own_count(stats['order'],original,obs)
        for name,base in zip(WITH_SIDE,PLAIN,strict=True):
            ranked[name]=order_at_own_count(margins[base],masks[name],obs)
            masks[f'P_AT_{name}']=project_framewise(ranked['P'],masks[name],obs)
            masks[f'{name}_AT_P']=project_framewise(ranked[name],original,obs)
        if audit:
            cut=(int(obs[0,0])+int(obs[-1,0]))//2
            keep=obs[:,0]<=cut
            _,tmp,_,part,_=dual.consume(c,root,None,md,journal=actions,batches=batches,tag=tag,
                                        cutoff=cut,record_order=True)
            np.testing.assert_array_equal(tmp['RSI_ANY'],original[:,keep])
            np.testing.assert_array_equal(ranked['P'][:,keep],
                order_at_own_count(part['order'][:,keep],original[:,keep],obs[keep]))
        check.append('sorting.npz')
        np.savez_compressed(root/'sorting.npz',**ranked)
    write(root/'answers.json',actual)
    write(root/'batches.json',teacher.batches)
    tasks=[]
    for a,mask in masks.items():
        dest=root/a
        gaze.seal_mask(dest,md,mask.ravel(),target='Dance',model=gaze.PAIRS[d][0],method=a,GT_open_attempts=0)
        tasks.append(dict(pair=d,video=v,method=a,folder=str(dest)))
        check.append(f'{a}/predictions_seal.json')
    assert not guard
    write(pin,dict(tasks=tasks,prior=reference,steps=state['steps'],feature_dim=9352,appearance=state['appearance_sha'],
                   cost=cost,F25_side_budget=side,prefix=audit,files={p:sha(root/p) for p in check},GT_open_attempts=0))
    print(tag,d,v,cap,cost.get('side_calls',0),round(cost['wall'],2),flush=True)
    return str(pin),sha(pin)


def contract():
    scores=np.array([[9.,8.,7.,6.,5.]])
    obs=np.array([[1,2],[1,3],[1,4],[2,3],[2,4]])
    own=np.array([[False,True,True,False,True]])
    p=order_at_own_count(scores,own,obs)
    assert (p[0,:3].argsort()[::-1]==[1,2,0]).all()
    picked=project_framewise(p,np.array([[False,False,True,True,True]]),obs)
    assert picked.tolist()==[[False,True,False,True,True]]
    fake=UniformTeacher.__new__(UniformTeacher)
    fake.set_cap(7,3)
    fake.usage=Counter(calls=2,side_calls=0)
    assert fake.side_indices({},[dict(track_id=5)])==[0]
    fake.usage.update(calls=1,side_calls=1)
    assert fake.side_indices({},[dict(track_id=5)])==[]
    # Real FULL schedule reaches an exact decimal midpoint skipped by F25.
    x,y,w,h=411.4,270.7,320.3,554.8
    center=f'{(x+(x+w))/2/1920:.3f} {(y+(y+h))/2/1080:.3f}'
    row=dict(box=(x,y,(x+w)-x,(y+h)-y),text='white shirt and blue pants',
             parts=('white shirt','blue pants'),permutation=[0,1,2,3])
    whole,factored=dual.parts.prompts(row,1920,1080,'{coord} {sentence}',center=center)
    assert center=='0.298 0.508' and whole.startswith(center) and center in factored
    print('PASS same-count exchange, monotone secondary release and official midpoint',flush=True)


def worker(slot,tag):
    guard=gaze.generation_guard()
    kd.configure()
    cases,source=dual.live.harness()
    p=OUT/'admission.json'
    plan=read(p)
    assert plan['source']==source
    reference=dual.OUT/'before_GT.json'
    assert sha(reference)==plan['reference_sha']
    prior=read(reference)
    t=UniformTeacher(OUT/tag/f'worker_{slot}.sqlite')
    start=perf_counter()
    units=dict(one(cases[i],tag,t,prior) for i in plan['shards'][slot])
    t.hook.remove()
    proof=t.client.backend.seal_frozen()
    assert not guard and proof['frozen_parameters_unchanged'] and not t.client.stats['cache_hits']
    write(OUT/tag/f'worker_{slot}.json',dict(units=units,proof=proof,wall=perf_counter()-start,
                                            GT_open_attempts=0))


def launch(tag):
    guard=gaze.generation_guard()
    contract()
    cases,source=dual.live.harness()
    assert len(cases)==50
    ref=dual.OUT/'before_GT.json'
    ref_master=read(ref)
    assert not ref_master['GT_open_attempts']
    p=OUT/'admission.json'
    snapshot=dual.parts.admit()
    if not p.exists():
        old=read(dual.OUT/'admission.json')
        write(p,dict(old,new_inventory=snapshot[1],reference_sha=sha(ref)))
    plan=read(p)
    assert plan['source']==source and plan['reference_sha']==sha(ref)
    (OUT/tag).mkdir(parents=True,exist_ok=True)
    jobs=[(i,g) for i,g in enumerate(plan['gpus']) if not (OUT/tag/f'worker_{i}.json').exists()]
    assert all(g in snapshot[0] for _,g in jobs)
    begin=perf_counter()

    def run(job):
        i,g=job
        with (OUT/tag/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',__spec__.name,'worker',tag,str(i)],
                            stdout=log,stderr=subprocess.STDOUT,
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True)

    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    records,workers={},{}
    for i in range(len(plan['gpus'])):
        f=OUT/tag/f'worker_{i}.json'
        w=read(f)
        assert not w['GT_open_attempts'] and w['proof']['frozen_parameters_unchanged']
        records.update(w['units'])
        workers[str(f)]=sha(f)
    assert len(records)==50 and not guard
    if tag=='FULL':
        f25_report=dual.parts.PUBLIC/(NAME+'_F25.md')
        elapsed=time()-f25_report.stat().st_mtime
        wall_scope='from_F25_report_through_FULL_receipts_including_recovery'
    else:
        elapsed=perf_counter()-begin
        wall_scope='F25_launcher_through_receipts'
    write(OUT/tag/'before_GT.json',dict(units=records,workers=workers,admission=sha(p),
                                      reference=sha(ref),wall=elapsed,wall_scope=wall_scope,GT_open_attempts=0))
    print('SEALED',tag,len(records),flush=True)


def evaluate(tag):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    p=OUT/tag/'before_GT.json'
    proof=read(p)
    assert not proof['GT_open_attempts'] and proof['admission']==sha(OUT/'admission.json')
    assert all(sha(Path(uid))==h for uid,h in (proof['units']|proof['workers']).items())
    actual={}
    for f in proof['units']:
        path=Path(f)
        u=read(path)
        assert u['feature_dim']==9352 and u['steps']==4800 and not u['GT_open_attempts']
        assert all(sha(path.parent/k)==h for k,h in u['files'].items())
        for q in u['tasks']:
            gaze.verify_predictions(Path(q['folder']))
            actual[q['pair'],q['video'],q['method']]=q,u
    tasks=[t for t,_ in actual.values()]
    assert len(tasks)==50*(8 if tag=='F25' else 4)
    result_done=evaluate_many(tasks,max_workers=16,use_cache=False)
    pins={}
    for t in tasks:
        folder=Path(t['folder'])
        f=folder/'official_completion.json'
        done=read(f)
        assert done['status']=='PASS' and done['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert done['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        pins[str(f)]=sha(f)
    write(OUT/tag/'official_receipts.json',dict(source=sha(p),receipts=pins))
    old=dual.OUT/'before_GT.json'
    s=read(dual.OUT/'official_receipts.json')
    assert proof['reference']==sha(old)==s['source'] and all(sha(Path(k))==v for k,v in s['receipts'].items())
    prior=curve.collect(old)
    for (budget,d,v,a),(t,u) in prior.items():
        if (budget,a)==('F25','RSI_ANY'):
            actual[d,v,'P']=dict(t,method='P'),u
    names=('P',*PLAIN,*WITH_SIDE,*COUNT) if tag=='F25' else ('P',*PLAIN,*WITH_SIDE)
    metrics,comp,cost,budgets={}, {}, {}, {}
    for d in dual.parent.DIRECTIONS:
        videos=sorted(v for dn,v,a in actual if dn==d and a=='P')
        metrics[d],cost[d]={},{}
        by=defaultdict(dict)
        assert len(videos)==25
        buds=[actual[d,v,'P'][1]['cost'].get('side_calls',0) for v in videos]
        used=[actual[d,v,PLAIN[0]][1]['cost'].get('side_calls',0) for v in videos]
        if tag=='F25':
            assert all(a<=b for a,b in zip(used,buds,strict=True))
            assert all(actual[d,v,'P'][1]['cost']['tokens']==actual[d,v,PLAIN[0]][1]['cost']['tokens'] for v in videos)
        budgets[d]=dict(original=buds,actual=used)
        for name in names:
            rows=[actual[d,v,name] for v in videos]
            metrics[d][name],per_video,error=result([q for q,_ in rows])
            assert error==0.
            for v,x in per_video.items():
                by[v][name]=x
            if name in ('P',PLAIN[0]):
                total=Counter()
                for _,z in rows:
                    total.update(z['cost'])
                    if name=='P':
                        total.update(wall=z['wall'])
                cost[d][name]=dict(total)
        comparisons=[('P',a) for a in (*PLAIN,*WITH_SIDE)]
        if tag=='F25':
            comparisons.extend((a,b) for n in WITH_SIDE for a,b in ((f'P_AT_{n}',n),('P',f'{n}_AT_P')))
        comp[d]={f'{a}-{b}':dual.parent.archive.intervals(by,a,b,False) for a,b in comparisons}
    final=dict(tag=tag,metrics=metrics,comparisons=comp,cost=cost,side_quota=budgets,official=result_done,
               wall=proof['wall'],GT_open_attempts=0,source=sha(p),receipt=sha(OUT/tag/'official_receipts.json'))
    report=dual.parts.PUBLIC/(NAME+'_'+tag)
    write(report.with_suffix('.json'),final)
    fields=('HOTA','DetA','AssA','DetRe','IDF1','rows')
    runtime=('calls','tokens','language','side_calls','side_language','forward','side_forward','wall')
    report.with_suffix('.md').write_text('\n\n'.join([
        f'# Dance 同提示强均匀控制 {tag}',
        '两向各 25 个 DEV 视频、425 个表达。普通控制保留 9,352 维原输入、AdamW 固定种子 4,800 步。'
        'P 为已封存 F25 双读出结果。两个带 SIDE 的控制共享同一批真实问答及模型，另用相同当前物理轨迹读出。',
        table(['方向','读出',*fields],[[d,a,*[r[k] for k in fields]] for d,z in metrics.items() for a,r in z.items()]),
        table(['方向','对照','HOTA 差','95% 录像区间'],
              [[d,a,x['delta'],ci(x['ci95'])] for d,z in comp.items() for a,x in z.items()]),
        table(['方向','计时流',*runtime],
              [[d,a,*[x.get(k,0) for k in runtime]] for d,z in cost.items() for a,x in z.items()]),
        table(['方向','F25 方法旁证数','新控制旁证数','逐视频与 F25 相同'],
              [[d,sum(b['original']),sum(b['actual']),sum(l==r for l,r in zip(b['original'],b['actual']))]
               for d,b in budgets.items()]),
        f'{len(tasks)} 套新预测先封存后官方评测，聚合复算差 0.0。'
        '按录像重采样 2,000 次，seed 0，生成 GT 打开为 0。源特征起算累计墙钟含教师和学习，原图端到端另验。',
        (f'从 F25 官评报告落盘至 FULL 封存共 {proof["wall"]:.2f} 秒，含失败恢复和合并。'
         if tag=='FULL' else f'并行队列用时 {proof["wall"]:.2f} 秒。'),
        f'[预登记]({NAME}_PROTOCOL.md)'
    ])+'\n')
    print('RESULT',tag,{d:{a:round(x['HOTA'],4) for a,x in r.items()} for d,r in metrics.items()},flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','worker','launch','evaluate'))
    p.add_argument('tag',choices=BUDGETS,nargs='?')
    p.add_argument('slot',type=int,nargs='?')
    a=p.parse_args()
    if a.phase=='worker':
        worker(a.slot,a.tag)
    elif a.phase=='contract':
        contract()
    else:
        globals()[a.phase](a.tag)
