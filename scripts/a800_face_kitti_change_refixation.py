"""Requery matched KITTI track pairs with an unchanged frozen visual backend."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_kitti_accounted_surround as runtime
from scripts import a800_face_paid_change_detection as change
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_change_refixation_20261203'
MODULE = 'scripts.a800_face_kitti_change_refixation'
OUT = change.OUT.with_name(NAME)
REPORT = change.REPORT.with_name(NAME)
PROBE = runtime.prior.probe
TARGET = 'KITTI-V2'
DIRECTIONS = ('C2','C5')
read,write,sha,gaze = change.read,change.write,change.sha,change.gaze


def pair(options,queries,previous,cutoff):
    rows,seen,counts = [],set(),Counter()
    for f,x in sorted(options.items()):
        if f>cutoff:
            break
        groups = defaultdict(list)
        for r in x:
            if (r[0],r[1]) not in seen:
                groups[r[0],r[3]].append(r)
        for (q,step),candidates in sorted(groups.items()):
            if counts[step]>=10:
                continue
            alarm,ctrl = [r for r in candidates if r[-1]],[r for r in candidates if not r[-1]]
            paired = [(a,b) for a in alarm for b in ctrl]
            if not paired:
                continue
            a,b = min(paired,key=lambda p:(abs(p[0][4]-p[1][4]),p[0][1],p[1][1]))
            refs = [[t,f-age,float(previous[f-age,q,t]),kind]
                    for (_,t,_,_,age,_,_),kind in zip((a,b),('ALARM','CONTROL'),strict=True)]
            rows.append(dict(frame=f,query=queries[q],side=step,tracks=[a[1],b[1]],anchors=refs))
            counts[step] += 1
            seen.update((q,r[1]) for r in (a,b))
    return rows


def contract():
    x = {5:[(0,7,2,1,3,3.,True),(0,9,3,1,2,1.,False),(0,11,4,1,4,1.,False)],
         6:[(0,7,5,1,4,3.,True),(0,12,6,1,1,1.,False)]}
    old = {(2,0,7):.1,(3,0,9):.2,(1,0,11):.1}
    p = pair(x,[dict(query_id='test')],old,6)
    assert len(p)==1 and p[0]['tracks']==[7,9] and p==pair(x,[dict(query_id='test')],old,5)
    assert p[0]['anchors']==[[7,2,.1,'ALARM'],[9,3,.2,'CONTROL']]
    print('PASS exact query, frame, direction matching and prefix-stable address selection',flush=True)


def plan():
    contract()
    guard = gaze.generation_guard()
    parent = change.OUT/'before_GT.json'
    source = read(parent)
    cases = {}
    for name,h in sorted(source['units'].items()):
        p = Path(name)
        if p.parent.parent.name not in DIRECTIONS:
            continue
        assert sha(p)==h and not source['GT_open_attempts']
        receipt = read(p)
        fp,digest = next(iter(receipt['source'].items()))
        ref = Path(fp)
        assert sha(ref)==digest and not receipt['GT_open_attempts']
        old = read(ref)
        d,v,_,target,md,obs,base,score = change.archive.bank(old['unit'])
        assert target==TARGET and not old['GT_open_attempts']
        case = change.archive.full.independent.primary.case_table()[d,v]
        qfile = Path(case['temporal_queries'])
        assert sha(qfile)==case['temporal_queries_sha256']
        queries = read(qfile)['queries']
        assert [q['query_id'] for q in queries]==[q['expression_id'] for q in md['episodes']]
        opts,_,_ = change.anchors(obs,base,score,old['paid'])
        book = {(f,q,t):p for f,q,t,_,p in old['paid']}
        end = int(obs[-1,0])
        rows = pair(opts,queries,book,end)
        short = pair(opts,queries,book,end//2)
        assert short==[r for r in rows if r['frame']<=end//2]
        seen = set()
        for row in rows:
            for t,_,_,_ in row['anchors']:
                assert (row['query']['query_id'],t) not in seen
                seen.add((row['query']['query_id'],t))
        card = dict(lists=rows,refs={name:h,fp:digest,str(qfile):sha(qfile)})
        cases[d,v] = card
    assert len(cases)==8 and not guard and all(c['lists'] for c in cases.values())
    main = OUT/'plan.json'
    write(main,dict(cases={f'{d}/{v}':r for (d,v),r in cases.items()},
         original_sealed_predictions=sha(parent),GT_open_attempts=0))
    for d in DIRECTIONS:
        write(OUT/d/'plan.json',dict(cases={v:r for (direction,v),r in cases.items() if d==direction},
                                    plan=sha(main),GT_open_attempts=0))
    print('SEALED PLAN',{f'{d}/{v}':len(r['lists']) for (d,v),r in cases.items()},flush=True)


def worker(direction,video):
    PROBE.worker(video,output=OUT/direction,arms=('REQUERY',),
                 variant=lambda _,row,images,p:(images,p),native_routes=True)


def launch():
    guard = gaze.generation_guard()
    clock = perf_counter()
    p = OUT/'plan.json'
    master = read(p)
    assert not master['GT_open_attempts']
    jobs = []
    for key,c in master['cases'].items():
        d,v = key.split('/')
        part = read(OUT/d/'plan.json')
        assert part['plan']==sha(p) and part['cases'][v]==c and not part['GT_open_attempts']
        assert all(sha(Path(f))==h for f,h in c['refs'].items())
        jobs.append((d,v,OUT/d/v/'sealed.json'))
    todo = [x for x in jobs if not x[2].exists()]
    if todo:
        snapshot = PROBE.full.run.cold.snapshot
        live = snapshot()
        cards = sorted((k for k,r in live.items() if runtime.admitted(r)),
                       key=lambda k:(len(live[k]['jobs']),-int(live[k]['memory.free']),int(k)))
        assert cards, 'No A800 meets the 30 GiB admission floor'
        mapping = {k:todo[i::len(cards)] for i,k in enumerate(cards) if i<len(todo)}
        write(OUT/'admission.json',dict(plan=sha(p),snapshot=live,
              jobs={k:[[d,v] for d,v,_ in tasks] for k,tasks in mapping.items()}))

        def run(item):
            gpu,batch = item
            for d,v,_ in batch:
                assert runtime.admitted(snapshot()[gpu])
                with (OUT/f'worker_{d}_{v}.log').open('a') as log:
                    subprocess.run([sys.executable,'-u','-m',MODULE,'worker',d,v],check=True,stdout=log,
                                   stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))

        with ThreadPoolExecutor(len(mapping)) as pool:
            list(pool.map(run,mapping.items()))
    pins = {}
    for d,v,stamp in jobs:
        r = read(stamp)
        assert r['plan']==sha(stamp.parents[1]/'plan.json') and r['scores_sha']==sha(stamp.with_name('scores.json'))
        assert not r['GT_open_attempts'] and not r['teacher']['cache_hits'] and r['teacher']['backend_unmodified']
        pins[str(stamp)] = sha(stamp)
    assert not guard
    write(OUT/'before_GT.json',dict(plan=sha(p),pins=pins,seconds=perf_counter()-clock,GT_open_attempts=0))


def quality(rows):
    if not rows:
        return [0]*5+[None]*3
    data = np.array(rows,dtype=float)
    before, now, p, y = data.T
    old_correct = (p>=.5)==y
    new_correct = (now>=.5)==y
    changed = before!=y
    fixed = int((~old_correct&new_correct).sum())
    harmed = int((old_correct&~new_correct).sum())
    return [len(rows),int(changed.sum()),fixed,harmed,int(y.sum()),
            (fixed-harmed)/len(rows),float(np.square(p-y).mean()),float(np.square(now-y).mean())]


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    sealed = OUT/'before_GT.json'
    coverage = read(sealed)
    assert not coverage['GT_open_attempts'] and coverage['plan']==sha(OUT/'plan.json')
    main = read(OUT/'plan.json')
    snapshots,costs = [],[]
    out = defaultdict(list)
    tokens = Counter()
    for fp,h in coverage['pins'].items():
        p = Path(fp)
        assert sha(p)==h
        r = read(p)
        d,v = p.parts[-3:-1]
        data_path = p.with_name('scores.json')
        assert sha(data_path)==r['scores_sha'] and not r['GT_open_attempts']
        data = {(x['frame_id'],x['query_id'],x['track_id']):x for x in read(data_path)}
        md = gaze.subset_metadata(TARGET,v)
        labels = truth(md,TARGET,v)
        qi = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
        ix = {tuple(s):i for i,s in enumerate(md['videos'][v]['observations'])}
        for row in main['cases'][f'{d}/{v}']['lists']:
            f,q = row['frame'],row['query']['query_id']
            for t,past,old,tag in row['anchors']:
                a = data.pop((f,q,t))
                assert max(a['causal_frames'])<=f and past<f
                score = a['arms']['REQUERY']
                tokens[d,tag] += score['tokens']
                bits = [bool(labels[qi[q],ix[past,t]]),score['prob'],old,bool(labels[qi[q],ix[f,t]])]
                for key in ('all',v,'add' if row['side']>0 else 'drop'):
                    out[d,key,tag].append(bits)
                snapshots.append([d,v,f,q,t,past,tag,*bits])
        assert not data
        costs.append([d,v,r['physical_gpu'],r['rows'],r['costs']['REQUERY']['tokens'],
                      r['costs']['REQUERY']['forward'],r['wall_seconds'],
                      r['teacher']['peak_allocated_bytes']/1024**3])
    groups = {d:{scope:{tag:quality(out[d,scope,tag]) for tag in ('ALARM','CONTROL')}
                 for scope in ('all','0005','0011','0013','0019','add','drop')} for d in DIRECTIONS}
    effect = {d:x['all']['ALARM'][5]-x['all']['CONTROL'][5] for d,x in groups.items()}
    gate = all(effect[d]>=.10 and groups[d]['all']['ALARM'][7]<groups[d]['all']['ALARM'][6] for d in DIRECTIONS)
    queries = len(snapshots)
    report = [
        '# KITTI 告警与等次数复问',
        f'{queries} 次冻结教师真实复问，8 个方向–视频。晋级 {gate}。'
        f'告警减对照的净纠正率为 C2 {effect["C2"]:+.3f}、C5 {effect["C5"]:+.3f}。',
        table(['方向','切面','选址','样本','真状态改变','旧错新对','旧对新错','当前真匹配',
               '净纠正率','旧 Brier','新 Brier'],[[d,s,t,*z] for d,r in groups.items()
               for s,x in r.items() for t,z in x.items()]),
        table(['方向','选址','视觉位置'],[[d,t,n] for (d,t),n in sorted(tokens.items())]),
        table(['方向','视频','GPU','调用','视觉位置','前向秒','分片秒','峰值 GiB'],costs),
        f'从启动到封存用时 {coverage["seconds"]:.2f} 秒。额外调用只用于独立传感器探针。'
        '生成 GT 打开、未来帧、缓存命中均为 0。真实匹配在独立进程上计算。'
        '这些是四段 DEV 视频的点估计，未产生新跟踪 HOTA。',
        f'[预登记]({NAME}_PROTOCOL.md) · [全量变点结果]({change.NAME}.md)']
    write(REPORT.with_suffix('.json'),dict(gate=gate,effect=effect,metrics=groups,cost=costs,queries=queries,
          GT_open_attempts=0,seal=sha(sealed),samples=snapshots,seconds=coverage['seconds']))
    REPORT.with_suffix('.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print(gate,effect,{d:x['all'] for d,x in groups.items()},flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('plan','worker','launch','evaluate'))
    parser.add_argument('direction',nargs='?')
    parser.add_argument('video',nargs='?')
    args = parser.parse_args()
    worker(args.direction,args.video) if args.phase=='worker' else globals()[args.phase]()
