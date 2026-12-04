"""Replace a null view with a second actual candidate at the same visual price."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import logit

from scripts import a800_face_revisit_spread as parent

OUT = parent.OUT.with_name('face_double_clean_20261204')
METHODS = ('OLD', 'SPREAD', 'OLD_FIXED', 'SPREAD_FIXED',
           'DOUBLE_NATIVE', 'DOUBLE_FIXED', 'REFERENCE_FIXED', 'DOUBLE_RANK')
gaze, official, ledger = parent.gaze, parent.official, parent.ledger
read, write, pin, verify = parent.read, parent.write, parent.pin, parent.verify
backend_code = parent.backend_code
focus = parent.focus


def change_rank(obs, reference, roots, comparisons):
    result = reference.copy()
    changes = []
    for t, cols in gaze.by_frame(obs).items():
        if t not in comparisons:
            continue
        here = {int(obs[j,1]): j for j in cols}
        occupied = set()
        for neg, q, strong, weak in sorted(comparisons[t]):
            if {(q,strong),(q,weak)} & (occupied | set(roots.get(t,{}))):
                continue
            i,j = here[strong],here[weak]
            if result[q,i] or not result[q,j]:
                continue
            result[q,i],result[q,j] = True,False
            occupied.update(((q,strong),(q,weak)))
            changes.append((t,q,strong,weak,-neg))
        np.testing.assert_array_equal(result[:,cols].sum(1),reference[:,cols].sum(1))
    return result,changes


def contract():
    obs = np.array([[t,k] for t in (1,2) for k in (1,2,3)])
    fixed = (obs[:,1]==1)[None,:]
    c = {1:[(-2.,0,3,1),(-1.,0,2,1)],2:[(-2.,0,3,1),(-1.,0,2,1)]}
    result, swaps = change_rank(obs,fixed,{1:{(0,3):1.}},c)
    assert swaps==[(1,0,2,1,1.),(2,0,3,1,2.)]
    np.testing.assert_array_equal(result[0],[False,True,False,False,False,True])
    head = obs[:,0]==1
    np.testing.assert_array_equal(change_rank(obs[head],fixed[:,head],{1:{(0,3):1.}},c)[0],result[:,head])
    assert focus.PAIR_TOKENS == 2*focus.VISUAL_PER_VIEW
    print('PASS rank protection, same-budget encoding, prefix and fixed counts',flush=True)


def record(key, stamp, teacher):
    import torch

    tick = perf_counter()
    prior = verify(stamp)
    plan = verify(prior['plan'])
    _,md,obs,_,_,_,_,fps,books,_,_ = parent.setup(key,plan['basis'])
    v = key.split('/')[1]
    vid = md['videos'][v]
    xy = np.asarray([row.split(',')[2:6] for row in vid['lines']],float)
    track = focus.lifetime.tracks(obs)
    proven = {(z['t'],z['slot']):z for z in prior['arms']['SPREAD']['answers']}
    records = []
    cost = Counter()
    deviations = []
    for new in plan['schedules']['SPREAD']:
        if not new['moved']:
            continue
        t, slot = new['t'],new['slot']
        a,b = new['source_k'],new['k']
        q = new['queries']
        old = books['focus'][t,a]
        matching = proven[t,slot]
        assert (b,q)==(matching['k'],matching['queries']) and q==old['queries']
        frame = Path(vid['image_root'])/f'{t:06d}.png'
        lo = perf_counter()
        with Image.open(frame) as im0:
            im = im0.convert('RGB')
        va,_,at = parent.views_for(im,xy,track[a],t,obs,fps)
        vb,_,bt = parent.views_for(im,xy,track[b],t,obs,fps)
        assert max(at)==max(bt)==t and min(at+bt)>=t-fps
        hash_a = backend_code.images_sha(va)
        hash_b = backend_code.images_sha(vb)
        assert hash_a==old['images']['CLEAN'] and hash_b==matching['clean_sha']
        cost['render']+=perf_counter()-lo
        prompts = [focus.PROMPT.format(sentence=md['episodes'][j]['query_text']) for j in q]
        lo = perf_counter()
        groups = [backend_code.branch_data(teacher.backend,images,prompts) for images in (va,vb)]
        torch.cuda.synchronize()
        cost['prepare']+=perf_counter()-lo
        lo = perf_counter()
        probs,expense = backend_code.forward(teacher.backend,groups)
        torch.cuda.synchronize()
        cost['forward_seconds']+=perf_counter()-lo
        assert len(probs)==16 and expense==matching['expense']
        if len(records)<2:
            audit = teacher.backend.forward([va]*8+[vb]*8,prompts+prompts)
            deviations.extend(abs(x-y['yes_probability_fp32']) for x,y in zip(probs,audit,strict=True))
            cost.update(audit_steps=1, audit_answers=16, audit_seconds=audit[0]['batch_forward_seconds'])
        records.append(dict(t=t,slot=slot,old=a,new=b,queries=q,p_old=probs[:8],p_new=probs[8:],
                            hash_old=hash_a,hash_new=hash_b,at=at,bt=bt,expense=expense))
        cost.update(forward=1,visual=expense['visual'],language=expense['language'],answers=16)
        teacher.backend.check_versions()
    assert len(records)==len(proven)==plan['cost']['SPREAD']['moved']
    cost['wall']=perf_counter()-tick
    p = OUT/'evidence'/key/'sealed.json'
    write(p,dict(key=key,parent=stamp,records=records,cost=cost,cpu_parity=deviations,GT_open_attempts=0))
    return pin(p)


def worker(g):
    import torch
    from scripts.a800_face_causal_pareto_kd import configure

    src = parent.OUT/'evidence.json'
    m = read(OUT/'admission.json')
    assert m['source']==list(pin(src))
    guard = gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    teacher = backend_code.native.IncrementalTeacher(backend_code.native.cold.kd.ROOT,[],
                 OUT/f'worker_{g}.sqlite',pf_mode='FACE_V6')
    backend_code.packed.FP32_HEAD = True
    assets = read(src)['units']
    out = {k:record(k,assets[k],teacher) for k in m['jobs'][g]}
    sealed = teacher.close()
    assert sealed['teacher_weight_sha256']==backend_code.EXPECTED_WEIGHT_SHA
    assert not sealed['cache_hits'] and sealed['backend_unmodified'] and not guard
    write(OUT/f'worker_{g}.json',dict(units=out,teacher=sealed,peak=torch.cuda.max_memory_allocated(),
          GT_open_attempts=0))


def launch():
    start = perf_counter()
    src = parent.OUT/'evidence.json'
    p = parent.OUT/'plan.json'
    manifest,plan = map(read,(src,p))
    assert not manifest['GT_open_attempts'] and not plan['GT_open_attempts']
    gpu = backend_code.native.cold.snapshot()
    valid = [k for k,r in sorted(gpu.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
                if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert valid
    work = {k:verify(stamp)['cost']['SPREAD']['moved'] for k,stamp in plan['units'].items()}
    jobs = defaultdict(list)
    n = dict.fromkeys(valid,0)
    for k in sorted(work,key=lambda s:(-work[s],s)):
        g = min(valid,key=n.__getitem__)
        jobs[g].append(k)
        n[g]+=work[k]
    write(OUT/'admission.json',dict(jobs=jobs,resources=gpu,source=pin(src),memory_fraction=.22))
    print('ADMITTED',n,flush=True)

    def call(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_double_clean','worker',str(g)],
               env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(call,jobs))
    units,p99,cost = {},[],Counter()
    workers = [pin(OUT/f'worker_{g}.json') for g in jobs]
    for s in workers:
        w = verify(s)
        assert not w['GT_open_attempts']
        units.update(w['units'])
        for f in w['units'].values():
            r = verify(f)
            cost.update(r['cost'])
            p99.extend(r['cpu_parity'])
    assert set(units)==set(work) and cost['forward']==sum(work.values())==642
    assert (cost['visual'],cost['language']) == (manifest['totals']['SPREAD']['visual'],
                                                 manifest['totals']['SPREAD']['language'])
    assert np.quantile(p99,.99)<=.075
    write(OUT/'evidence.json',dict(units=units,cost=cost, p99=float(np.quantile(p99,.99)),
                         workers=workers,wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED TWO REAL VIEWS',dict(cost),flush=True)


def scan(key,r):
    source = verify(r['parent'])
    assert not source['GT_open_attempts']
    p = verify(source['plan'])
    _,md,obs,base,raw,attrs,_,fps,books,roots,mid = parent.setup(key,p['basis'])
    incoming = {(a['t'],a['slot']):a for a in r['records']}
    tape, only_old, edges = [], [], defaultdict(list)
    for event in p['schedules']['SPREAD']:
        t,q = event['t'],event['queries']
        old = event['source_k']
        if event['moved']:
            current = incoming[t,event['slot']]
            k = current['new']
            assert current['queries']==q and k==event['k'] and old==current['old']
            first,second = current['p_old'],current['p_new']
            gap = logit(np.clip(second,1e-6,1-1e-6))-logit(np.clip(first,1e-6,1-1e-6))
            for qid,pa,pb,score in zip(q,first,second,gap,strict=True):
                if abs(score)>=np.log(2.) and max(pa,pb)>=.5:
                    yes,no = (k,old) if score>0 else (old,k)
                    edges[t].append((-abs(float(score)),qid,yes,no))
            tape.extend((t,j,k,float(x)) for j,x in zip(q,second,strict=True))
        else:
            old_answer = books['focus'][t,old]
            first = focus.scores(old_answer)['FOCUS_VCD']
        readout = [(t,j,old,float(z)) for j,z in zip(q,first,strict=True)]
        tape.extend(readout)
        only_old.extend(readout)
    assert len(incoming)==sum(x['moved'] for x in p['schedules']['SPREAD'])
    ix = obs[:,0]<=mid
    def decode(mask,sweep):
        events = {t:x for t,x in edges.items() if sweep(t)}
        chosen = [r for r in tape if sweep(r[0])]
        refs = [r for r in only_old if sweep(r[0])]
        native, fixed = parent.readout(obs[mask],base[:,mask],raw[:,mask],roots,attrs,fps,chosen)
        _, reference = parent.readout(obs[mask],base[:,mask],raw[:,mask],roots,attrs,fps,refs)
        rank, edits = change_rank(obs[mask],reference,roots,events)
        return dict(DOUBLE_NATIVE=native,DOUBLE_FIXED=fixed,REFERENCE_FIXED=reference,DOUBLE_RANK=rank),edits

    masks,events = decode(slice(None),lambda t: True)
    prefix, compared = decode(ix,lambda t: t<=mid)
    assert compared==[x for x in events if x[0]<=mid]
    for arm,x in masks.items():
        np.testing.assert_array_equal(x[:,ix],prefix[arm])
    for cols in gaze.by_frame(obs).values():
        for name in ('DOUBLE_FIXED','REFERENCE_FIXED','DOUBLE_RANK'):
            np.testing.assert_array_equal(masks[name][:,cols].sum(1),base[:,cols].sum(1))
    return md,masks,events,sum(map(len,edges.values()))


def decode_unit(job):
    f,previous = job
    guard = gaze.generation_guard()
    r,prior = verify(f),verify(previous)
    key = r['key']
    assert key==prior['key'] and r['parent']==prior['audit']['source']
    d,v = key.split('/')
    md,masks,swapped,eligible = scan(key,r)
    tasks = {a:prior['tasks'][a] for a in ('BASE','OLD','SPREAD','OLD_FIXED','SPREAD_FIXED')}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=prior['pins']['BASE'])
    base = tasks['BASE']
    out = OUT/'tracking'/'masks'/key
    for a,x in masks.items():
        tasks[a] = official.compact.save_mask(out/a,md,x.ravel(),card,a,base)
    assert not guard
    return official.seal(out,dict(key=key,tasks=tasks,audit=dict(source=f,costs=r['cost'],
                         counts=dict(swaps=len(swapped),qualified=eligible),swap_rows=swapped,prefix=True)))


def generate():
    tick = perf_counter()
    guard = gaze.generation_guard()
    src = OUT/'evidence.json'
    before = parent.OUT/'tracking'/'before_GT.json'
    r = read(src)
    prev = ledger.sources(before)
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(decode_unit,[(f,prev[k]) for k,f in r['units'].items()]))
    assert len(units)==8 and not guard and not r['GT_open_attempts']
    write(OUT/'tracking'/'before_GT.json',dict(units=units, totals=dict(videos=8,queries=1724),
            sources=dict(map(pin,(src,before,OUT/'PROTOCOL.md'))),seconds=perf_counter()-tick,
            GT_open_attempts=0))


def evaluate():
    ledger.canonical_oracle()
    folder = OUT/'tracking'
    r = official.evaluate(folder,methods=METHODS,expected_units=8,
                          comparisons=[('DOUBLE_NATIVE','OLD'),('DOUBLE_RANK','REFERENCE_FIXED')],
                          aggregate_existing=(folder/'official_receipts.json').exists())
    table = r['metrics']['native']
    gate = all(x['DOUBLE_NATIVE']['HOTA']>max(x[a]['HOTA'] for a in ('OLD','SPREAD')) and
               x['DOUBLE_RANK']['HOTA']>max(x[a]['HOTA'] for a in ('OLD_FIXED','SPREAD_FIXED'))
               for x in table.values())
    print('OFFICIAL', {d:{a:x['HOTA'] for a,x in row.items()} for d,row in table.items()},'gate',gate,flush=True)
    write(OUT/'RESULT.json',dict(result=r,gate=gate,predictions=pin(folder/'before_GT.json')))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','launch','generate','evaluate','worker'))
    parser.add_argument('gpu',nargs='?')
    a = parser.parse_args()
    if a.stage=='worker':
        worker(a.gpu)
    else:
        globals()[a.stage]()
