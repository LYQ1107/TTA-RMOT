"""Spend the same visual budget on scene evidence addressing four candidates per expression."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
from scipy.special import expit

import a800_face_crop_intervention as view
from scripts import a800_face_multifocal as m
from scripts.a800_face_kitti_tracker_type import intent

OUT=Path('/dev/shm/face_crop_ablation_scope_20261204')
SOURCE=Path('/dev/shm/face_multifocal_20261204_full')
PILOT=Path('/dev/shm/face_multifocal_20261204')
FORMAL=Path('/dev/shm/face_causal_roster_tv_20261204')
p=m.panel
gaze,archive,official=m.gaze,m.archive,m.run.official
read,write,sha,pin,verify=m.read,m.write,m.sha,m.witness.pinned,m.witness.verified
METHODS=('ATTENTION','RAW','CORRECTED','SHAM','CORRECTED_HOLD','CORRECTED_NATIVE','BASE_AT_CORRECTED')
THRESHOLD=float(np.log(2.0))
METHOD_LABELS=(*METHODS[:4], 'CORRECTED_HOLD')


def questions(rows, previous, tokens, raw, types, fps, cut=None):
    schedule=[]
    far=-10**9
    for r,receipt in zip(rows,previous,strict=True):
        assert all(r[k]==receipt[k] for k in ('frame','tracks','queries','cols'))
        t=r['frame']
        if cut is not None and t>cut:
            continue
        assert r['queries'] and len(r['tracks'])==4
        initial=list(dict.fromkeys(q for group in r['queries'] for q in group))
        cap=receipt['arms']['K4']['language']
        assert len(set(group[0] for group in r['queries']))==1
        schedule.append((t,r,receipt,initial,cap))
    recent={}
    chosen=[]
    for t,r,receipt,initial,cap in schedule:
        cols, ids = r['cols'],r['tracks']
        q0=initial[0]
        # Texts share the video's episode bank. Last entry is the neutral prompt.
        eligible=np.flatnonzero(types==types[q0]).tolist()
        if q0 in eligible:
            eligible.remove(q0)
        excluded=set(initial)
        uncert=np.exp(-np.abs(raw[:,cols])).sum(1)
        order=sorted((q for q in eligible if q not in excluded),
              key=lambda q:(-sum(t-recent.get((q,k),far)>=fps for k in ids),-float(uncert[q]),q))
        queries=[len(tokens)-1,*initial]
        assert view.price(tokens,queries)<=cap
        for q in order:
            if view.price(tokens,queries+[q])>cap:
                break
            queries.append(q)
        spent=view.price(tokens,queries)
        recent.update(((q,k),t) for q in queries[1:] for k in ids)
        chosen.append(dict(r,eval_queries=queries[1:],original_queries=initial,
              language=spent,cap=cap,pixel=receipt['arms']['K4']['image_sha256'],
              frame_sha=receipt['frame_sha256']))
    return chosen


def metadata(z):
    return archive.bank(verify(z['clock'])['unit'])


def prepare_single(pair):
    guard=gaze.generation_guard()
    key,pointer=pair
    plan=verify(pointer)
    source=read(SOURCE/'evidence.json')['units'].get(key)
    sealed=verify(source) if source else None
    previous=verify(sealed['rows']) if sealed else []
    if sealed:
        assert sealed['plan']==pointer and not sealed['GT_open_attempts']
    d,v,_,target,md,obs,_,raw=metadata(plan)
    assert key==d+'/'+v
    need=len(plan['rows'])
    assert need==len(previous)
    start=perf_counter()
    if need:
        from transformers import AutoProcessor
        model=p.clock.shared.parent.probe.full.run.cold.kd.ROOT/'assets/teacher_Qwen3-VL-2B-Instruct'
        proc=AutoProcessor.from_pretrained(model,local_files_only=True)
        texts=[x['query_text'] for x in md['episodes']]
        tokens=view.synthetic_tokens(proc,[Image.new('RGB',size) for size in view.SIZES],texts+[view.NEUTRAL])
        types=np.asarray([intent(x)[0] for x in texts]) if target=='KITTI-V2' else np.ones(len(texts),int)
        T=archive.FPS[target]
        rows=questions(plan['rows'],previous,tokens,raw,types,T)
        early=questions(plan['rows'],previous,tokens,raw,types,T,plan['prefix_cut'])
        assert early==[x for x in rows if x['frame']<=plan['prefix_cut']]
    else:
        rows=[]
    assert not guard
    dest=OUT/'plan'/key/'sealed.json'
    write(dest,dict(key=key,rows=rows,plan=pointer,reference=source,target=target,
                    queries=len(md['episodes']),prefix=True,seconds=perf_counter()-start,GT_open_attempts=0))
    return key,pin(dest)


def prepare():
    guard=gaze.generation_guard()
    source=verify(pin(SOURCE/'plan.json'))
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(prepare_single,source['units'].items()))
    assert len(units)==148 and not guard
    summary=defaultdict(Counter)
    for k,z in units.items():
        r=verify(z)
        c=summary[k.split('/')[0]]
        c.update(videos=1,queries=r['queries'],slots=len(r['rows']))
        for x in r['rows']:
            c.update(visual=96,language=x['language'],old_language=x['cap'],questions=len(x['eval_queries']),
                     existing_questions=len(x['original_queries']))
    assert sum(v['queries'] for v in summary.values())==3506
    assert sum(v['slots'] for v in summary.values())==1634
    write(OUT/'plan.json',dict(units=units,source=pin(SOURCE/'plan.json'),protocol=pin(OUT/'PROTOCOL.md'),
                              totals=summary,GT_open_attempts=0))
    print('PLAN',dict(summary),flush=True)


def render(image, t, ids, boxes, teacher):
    trails={}
    for k in ids:
        trail=[]
        for at in range(t,t-5,-1):
            if (at,k) not in boxes:
                break
            trail.append(boxes[at,k])
        trails[k]=trail[::-1]
    with patch.object(p,'COLORS',m.COLORS),patch.object(p,'MARKS',m.MARKS):
        scene=p.scene(image,ids,trails,(256,128))
    crops=[teacher.upstream['crop_with_margin'](image,boxes[t,k],.20,None,8) for k in ids]
    assert all(c is not None for c in crops)
    return [scene,*[p.letterbox(c,(128,128))[0] for c in crops]]


def measure(job, teacher, reader, do_checks):
    stamp=verify(job)
    key=stamp['key']
    dest=OUT/'answers'/key/'sealed.json'
    if dest.exists():
        receipt=read(dest)
        assert receipt['plan']==job and not receipt['GT_open_attempts']
        verify(receipt['rows'])
        return pin(dest)
    started=perf_counter()
    original=verify(stamp['plan'])
    d,v,_,target,md,obs,_,_=metadata(original)
    video=md['videos'][v]
    boxes={tuple(o):tuple(map(float,x.split(',')[2:6])) for o,x in zip(obs,video['lines'],strict=True)}
    extension='.jpg' if target=='SportsMOT' else '.png'
    texts=[q['query_text'] for q in md['episodes']]
    path=Path(video['image_root'])
    prices=Counter()
    supplies=[]
    audits=[]
    @lru_cache(maxsize=2)
    def frame(t):
        file=path/f'{t:06d}{extension}'
        with Image.open(file) as im:
            return im.convert('RGB'),sha(file)
    for i,row in enumerate(stamp['rows']):
        t,ids=row['frame'],row['tracks']
        clock=perf_counter()
        image, h=frame(t)
        assert h==row['frame_sha']
        images=render(image,t,ids,boxes,teacher)
        assert m.images_sha(images)==row['pixel']
        packages=[view.NEUTRAL,*[texts[q] for q in row['eval_queries']]]
        record,leaves,groups,invoice=view.batch(teacher,images,packages)
        torch.cuda.synchronize()
        prices['prepare_seconds']+=perf_counter()-clock
        assert invoice==dict(visual=96,language=row['language'])
        clock=perf_counter()
        native,absent,attn=reader.score(record,leaves,groups)
        torch.cuda.synchronize()
        prices['scoring_seconds']+=perf_counter()-clock
        if do_checks and i<2:
            j=(i+int(d[1:]))%4
            actual=reader.audit(record,leaves,groups[j])
            original_logits=reader.audit(record,leaves)
            largest=float(abs(expit(actual)-expit(absent[:,j])).max())
            error=float(abs(actual-absent[:,j]).max())
            assert np.array_equal(original_logits,native)
            assert largest<=.075, (key,t,j,largest,error)
            audits.append(dict(i=i,region=j,old=original_logits.tolist(),direct=actual.tolist(),
                               approximate=absent[:,j].tolist(),prob_error=largest,logit_error=error))
            prices.update(audit_visual=2*invoice['visual'],audit_language=2*invoice['language'],audit_forwards=2)
        assert np.all(np.isfinite(absent)) and np.all(np.isfinite(native))
        supplies.append(dict(q=row['eval_queries'],t=t,tracks=ids,pixel=row['pixel'],visual=96,invoice=invoice,
                     scene_logit=native.tolist(),removed_logits=absent.tolist(),mass=attn.tolist()))
        prices.update(forwards=1,scenes=len(packages),candidate_scores=4*(len(packages)-1),**invoice)
        teacher.check_versions()
    out=dest.with_name('rows.json')
    write(out,supplies)
    write(dest,dict(key=key,plan=job,results=prices,rows=pin(out),audits=audits,
                    elapsed=perf_counter()-started,GT_open_attempts=0))
    return pin(dest)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    schedule=read(OUT/'admission.json')
    current=verify(schedule['plan'])
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    runner=p.clock.shared.parent.probe.full.run
    teacher=runner.raw.IncrementalTeacher(runner.cold.kd.ROOT,[],OUT/f'teacher_{gpu}.sqlite',pf_mode='FACE_V6')
    readout=view.Reader(teacher.backend)
    completed={k:measure(current['units'][k],teacher.backend,readout,i==0)
               for i,k in enumerate(schedule['jobs'][gpu])}
    readout.close()
    status=teacher.close()
    assert not guard and not status['cache_hits'] and status['backend_unmodified']
    assert status['teacher_weight_sha256']==m.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{gpu}.json',dict(units=completed, teacher=status, peak=torch.cuda.max_memory_allocated(),
                                        GT_open_attempts=0))


def launch(small=False):
    start=perf_counter()
    guard=gaze.generation_guard()
    loc=OUT/'plan.json'
    slots=read(loc)['units']
    scope=read(PILOT/'plan.json')['units'] if small else slots
    needed={k:len(verify(slots[k])['rows']) for k in scope}
    cold=p.clock.shared.parent.probe.full.run.cold
    inv=cold.snapshot()
    free=[g for g,s in sorted(inv.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
          if 'A800' in s['name'] and int(s['memory.free'])>=20*1024]
    assert free
    jobs=defaultdict(list);loads=Counter()
    for k,n in sorted(needed.items(),key=lambda a:-a[1]):
        if n and not (OUT/'answers'/k/'sealed.json').exists():
            g=min(free,key=lambda g:loads[g])
            loads[g]+=n
            jobs[g].append(k)
    write(OUT/'admission.json',dict(jobs=jobs,inventory=inv,ratio=.22,plan=pin(loc)))
    def execute(g):
        log=OUT/f'gpu_{g}.log'
        with log.open('a') as handle:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],check=True,stdout=handle,
              stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(execute,jobs))
    units={}
    total=defaultdict(Counter)
    for k,n in needed.items():
        if not n:
            continue
        unit=pin(OUT/'answers'/k/'sealed.json')
        item=verify(unit)
        assert item['plan']==slots[k] and not item['GT_open_attempts']
        units[k]=unit
        total[k.split('/')[0]].update(item['results'])
    assert not guard
    audits=[a for s in units.values() for a in verify(s)['audits']]
    target=OUT/('pilot.json' if small else 'evidence.json')
    prior_pilot=read(OUT/'pilot.json') if not small else {}
    pcheck=max(x['prob_error'] for x in audits)
    assert pcheck<=.075
    if not small:
        assert sum(s['forwards'] for s in total.values())==1634
    write(target,dict(units=units,workers=[pin(OUT/f'worker_{g}.json') for g in jobs],plan=pin(loc),
                      costs=total,audit_count=len(audits),prob_error=pcheck,seconds=perf_counter()-start,
                      prior_pilot=prior_pilot.get('seconds'),GT_open_attempts=0))
    print('MEASURED',len(units),dict(total),pcheck,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('contract','prepare','pilot','launch','worker'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.stage=='contract':
        view.contract()
    elif args.stage=='pilot':
        launch(small=True)
    elif args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
