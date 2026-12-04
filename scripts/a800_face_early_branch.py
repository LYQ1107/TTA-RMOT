"""Run five language suffixes with one physical visual prefill at each paid scene."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

from PIL import Image
import numpy as np
import torch

import a800_face_crop_ablation_scope as p
import a800_face_crop_intervention as render
import a800_face_early_cache as cache

OUT=Path('/dev/shm/face_early_branch_20261204')
PAST=p.OUT
read,write,pin,verify,sha=p.read,p.write,p.pin,p.verify,p.sha
gaze,archive,official=p.gaze,p.archive,p.official
BASE=p.FORMAL
PHASE='EARLY'
VIEWS=5
CAP=96


def allocate(source,tokens,terminal,end=None):
    results=[]
    for row in source:
        if end is not None and row['frame']>end:
            continue
        menu=[len(tokens)-1]
        upper=row['cap']
        for q in row['eval_queries']:
            if cache.price(tokens,menu+[q],terminal)>upper:
                break
            menu.append(q)
        assert len(menu)>=2 and menu[1]==row['eval_queries'][0]
        expanded=cache.price(tokens,menu,terminal)
        assert expanded<=row['cap']
        results.append(dict(row,eval_queries=menu[1:],language=expanded))
    return results


def plan_unit(item):
    guard=gaze.generation_guard()
    key,src=item
    receipt=verify(src)
    r=verify(receipt['plan'])
    d,v,_,target,md,obs,_,_=p.metadata(r)
    rows=receipt['rows']
    if rows:
        from transformers import AutoProcessor
        model=p.p.clock.shared.parent.probe.full.run.cold.kd.ROOT/'assets/teacher_Qwen3-VL-2B-Instruct'
        proc=AutoProcessor.from_pretrained(model,local_files_only=True)
        words=[x['query_text'] for x in md['episodes']]
        rows2=render.synthetic_tokens(proc,[Image.new('RGB',size) for size in render.SIZES],words+[render.NEUTRAL])
        terminal=proc.tokenizer.convert_tokens_to_ids('<|vision_end|>')
        plan=allocate(rows,rows2,terminal)
        early=allocate(rows,rows2,terminal,r['prefix_cut'])
        assert early==[x for x in plan if x['frame']<=r['prefix_cut']]
    else:
        plan=[]
    assert key==d+'/'+v and not guard
    dest=OUT/'plan'/key/'sealed.json'
    write(dest,dict(key=key,source=src,plan=receipt['plan'],rows=plan,prefix=True,target=target,
                    n=len(md['episodes']), GT_open_attempts=0))
    return key,pin(dest)


def prepare():
    source=PAST/'plan.json'
    data=read(source)
    guard=gaze.generation_guard()
    assert not data['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(plan_unit,data['units'].items()))
    stats=defaultdict(Counter)
    for d,record in units.items():
        r=verify(record)
        z=stats[d.split('/')[0]]
        z.update(videos=1,n=r['n'],slots=len(r['rows']))
        for x in r['rows']:
            z.update(visual=CAP,language=x['language'],ceiling=x['cap'],scenes=len(x['eval_queries']),
                     scores=4*len(x['eval_queries']))
    assert not guard and len(units)==148
    assert sum(v['n'] for v in stats.values())==3506
    assert sum(v['slots'] for v in stats.values())==1634
    write(OUT/'plan.json',dict(units=units,totals=stats,source=pin(source),protocol=pin(OUT/'PROTOCOL.md'),
                              GT_open_attempts=0))
    print('PLANNED',dict(stats),flush=True)


def measure(stamp,teacher):
    guard=gaze.generation_guard()
    plan=verify(stamp)
    key=plan['key']
    target=OUT/'answers'/key/'sealed.json'
    if target.exists():
        prev=read(target)
        assert prev['plan']==stamp and not prev['GT_open_attempts']
        verify(prev['rows'])
        return key,pin(target)
    src=verify(plan['plan'])
    d,v,_,data,md,obs,_,_=p.metadata(src)
    prefs=[q['query_text'] for q in md['episodes']]
    meta=md['videos'][v]
    coords={tuple(o):tuple(map(float,row.split(',')[2:6])) for o,row in zip(obs,meta['lines'],strict=True)}
    ext='.jpg' if data=='SportsMOT' else '.png'
    root=Path(meta['image_root'])
    @lru_cache(maxsize=2)
    def image(t):
        f=root/f'{t:06d}{ext}'
        with Image.open(f) as z:
            return z.convert('RGB'),sha(f)
    start=perf_counter()
    records=[]; audit=[]; cost=Counter()
    for i,row in enumerate(plan['rows']):
        at=perf_counter()
        t,ids=row['frame'],row['tracks']
        im,hash0=image(t)
        assert row['frame_sha']==hash0
        views=p.render(im,t,ids,coords,teacher)
        assert p.m.images_sha(views)==row['pixel']
        texts=[render.NEUTRAL,*[prefs[q] for q in row['eval_queries']]]
        packed,leaves,groups,_=render.batch(teacher,views,texts)
        torch.cuda.synchronize()
        cost['prepare_seconds']+=perf_counter()-at
        value,invoice=cache.score(teacher,packed,leaves,groups)
        assert invoice['visual']==CAP and invoice['language']==row['language']<=row['cap']
        check=cache.audit(teacher,packed,leaves,groups,(i+int(d[-1]))%4,value)
        assert max(check['errors'])<=.15, (key,i,max(check['errors']))
        cost.update(forwards=1,scenes=len(texts)-1,scores=4*(len(texts)-1),**invoice)
        cost.update(audit_forwards=2,audit_seconds=check['time'],audit_visual=check['visual'],
                    audit_language=check['language'])
        audit.append(check['errors'])
        records.append(dict(t=t,tracks=ids,q=row['eval_queries'],logits=value.tolist(),pixel=row['pixel'],
                            invoice=dict(visual=invoice['visual'],language=invoice['language'])))
        teacher.check_versions()
    assert not guard
    out=target.with_name('rows.json')
    write(out,records)
    write(target,dict(plan=stamp,key=key,rows=pin(out),cost=cost,seconds=perf_counter()-start,
                      audit=audit,GT_open_attempts=0))
    return key,pin(target)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure
    launch=read(OUT/'admission.json')
    plan=verify(launch['plan'])
    guard=gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    entry=p.p.clock.shared.parent.probe.full.run
    teacher=entry.raw.IncrementalTeacher(entry.cold.kd.ROOT,[],OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    outputs=dict(measure(plan['units'][k],teacher.backend) for k in launch['jobs'][gpu])
    status=teacher.close()
    assert not status['cache_hits'] and not guard and status['backend_unmodified']
    assert status['teacher_weight_sha256']==p.m.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{gpu}.json',dict(units=outputs,teacher=status,size=torch.cuda.max_memory_allocated(),
                                        GT_open_attempts=0))


def live(pilot):
    begin=perf_counter()
    guard=gaze.generation_guard()
    plan=OUT/'plan.json'
    registry=read(plan)['units']
    keys=read(PAST/'pilot.json')['units'] if pilot else registry
    todo={k:len(verify(registry[k])['rows']) for k in keys}
    status=p.p.clock.shared.parent.probe.full.run.cold.snapshot()
    possible=[g for g,x in sorted(status.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
              if 'A800' in x['name'] and int(x['memory.free'])>=20*1024]
    assert possible
    schedule=defaultdict(list)
    weights=Counter()
    for k,n in sorted(todo.items(),key=lambda item:-item[1]):
        if n and not (OUT/'answers'/k/'sealed.json').exists():
            g=min(possible,key=lambda i:weights[i])
            schedule[g].append(k)
            weights[g]+=n
    write(OUT/'admission.json',dict(jobs=schedule,plan=pin(plan),resources=status, ratio=.22))
    print('ADMITTED',dict(weights),flush=True)
    def run(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],check=True,stdout=log,stderr=subprocess.STDOUT,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(possible)) as pool:
        list(pool.map(run,schedule))
    units={}
    totals=defaultdict(Counter)
    samples=[]
    directions=defaultdict(list)
    for k,n in todo.items():
        if not n:
            continue
        ref=pin(OUT/'answers'/k/'sealed.json')
        z=verify(ref)
        assert not z['GT_open_attempts'] and z['plan']==registry[k]
        units[k]=ref
        part=k.split('/')[0]
        totals[part].update(z['cost'])
        for e in z['audit']:
            samples.extend(e)
            directions[part].extend(e)
    assert not guard and samples
    assert len(units)==(16 if pilot else 148)
    assert sum(c['forwards'] for c in totals.values())==(sum(todo.values()))
    good=float(np.quantile(samples,.99));worst=float(max(samples))
    assert good<=.075 and worst<=.15
    report=dict(plan=pin(plan),units=units,cost=totals,workers=[pin(OUT/f'worker_{g}.json') for g in schedule],
                p99=good,maximum=worst,per_direction={d:dict(p99=float(np.quantile(x,.99)),max=float(max(x)))
                                                      for d,x in directions.items()},
                seconds=perf_counter()-begin,GT_open_attempts=0)
    write(OUT/('pilot.json' if pilot else 'evidence.json'),report)
    print('SEALED',len(units),report['seconds'],good,worst,dict(totals),flush=True)


if __name__=='__main__':
    p0=ArgumentParser(description=__doc__)
    p0.add_argument('stage',choices=('contract','prepare','pilot','live','worker'))
    p0.add_argument('gpu',nargs='?')
    args=p0.parse_args()
    if args.stage=='contract':
        cache.contract()
    elif args.stage=='worker':
        worker(args.gpu)
    elif args.stage in ('pilot','live'):
        live(args.stage=='pilot')
    else:
        prepare()
