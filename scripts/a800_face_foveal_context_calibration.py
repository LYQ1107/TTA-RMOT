"""Separate prompt wording from pixels and evaluate neutral-query calibration."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import expit, logit
import torch

import a800_face_original_purchase as crop

OUT=Path('/dev/shm/face_foveal_context_calibration_20261204')
SOURCE=Path('/dev/shm/face_causal_fovea_panel_20261204/plan.json')
METHODS=('VERIFY','ADJUST','SHUFFLED','ADJUST_FIXED')
PROMPT="Inspect the target in this crop. Does it satisfy every explicit part of this description: {sentence} Answer Yes or No."
gaze,official,native=crop.gaze,crop.official,crop.native
read,write,verify,pin,sha=crop.read,crop.write,crop.verify,crop.pin,crop.sha


def reference_bias(prob,group):
    root=logit(np.clip(prob,1e-6,1-1e-6))
    effect=np.zeros_like(root)
    random=np.zeros_like(root)
    for kind in sorted(set(group)):
        ids=[j for j,k in enumerate(group) if k==kind]
        v=np.clip(root[ids]-np.median(root[ids]),-2,2)
        effect[ids]=v
        random[ids]=np.roll(v,1)
    return effect,random


def apply_offset(p,bias):
    return expit(logit(np.clip(p,1e-6,1-1e-6))-bias).tolist()


def contract():
    p=[.1,.9,.5,.5]
    groups=[(1,False),(1,False),(2,True),(2,True)]
    bias,random=reference_bias(p,groups)
    np.testing.assert_allclose(bias,[-2,2,0,0])
    np.testing.assert_allclose(bias,-random)
    np.testing.assert_allclose(apply_offset([.5,.5],[0,0]),[.5,.5])
    np.testing.assert_allclose(apply_offset([.5,.5],bias[:2]),1.-np.asarray(apply_offset([.5,.5],random[:2])))
    print('PASS fixed neutral offsets and matched permutation control',flush=True)


def prepare():
    guard=gaze.generation_guard()
    contract()
    old=read(SOURCE)
    assert not old['GT_open_attempts'] and len(old['units'])==8
    assert all(sha(Path(a))==b for a,b in old['inputs'].items())
    assert old['totals']['sites']==1466 and old['totals']['questions']==5856
    assert old['totals']['motion_questions']==2685 and not guard
    write(OUT/'plan.json',dict(units=old['units'],source=pin(SOURCE),protocol=pin(OUT/'PROTOCOL.md'),
        totals=old['totals'],GT_open_attempts=0))
    print('REGISTERED SAME PIXELS',old['totals'],flush=True)


def buy(stamp,teacher,guard):
    p=verify(stamp)
    v=p['key']
    key=OUT/'evidence'/v/'seal.json'
    if key.exists():
        r=read(key)
        assert r['plan']==list(stamp) and not r['GT_open_attempts']
        verify(r['scores'])
        verify(r['neutral'])
        return pin(key)
    old=verify(p['source'])
    src=verify(old['plan'])
    target,meta,obs,_,text,_,_=crop.prior.inputs(src['card'])
    assert target=='KITTI-V2'
    old_scores={f['t']:f for f in verify(old['data'])}
    unit=v.split('/')[1]
    video=meta['videos'][unit]
    geometry=np.asarray([r.split(',')[2:6] for r in video['lines']],float)
    motion=[bool(q['mot']) for q in crop.prior.parse_v4_query_semantics(text)]
    groups=[(crop.prior.road.intent(s)[0],mov) for s,mov in zip(text,motion,strict=True)]
    prompts=[PROMPT.format(sentence=s) for s in text]
    backend=teacher.backend
    timer=perf_counter()
    neutral=Image.new('RGB',(320,320),(128,128,128))
    data=native.branch_data(backend,[neutral],prompts)
    null,fee=native.forward(backend,[data])
    torch.cuda.synchronize()
    none_wall=perf_counter()-timer
    assert fee['visual']==100 and len(null)==len(prompts)
    a,b=reference_bias(null,groups)
    base=key.with_name('neutral.json')
    write(base,dict(prob=null,counts=fee,seconds=none_wall,images_sha=native.images_sha([neutral]),
               actual=a.tolist(),permuted=b.tolist(),questions=len(prompts),groups=groups))
    rows=[]
    count=Counter()
    for r in p['rows']:
        start=perf_counter()
        t,j,k=r['frame'],r['current_index'],r['track']
        assert tuple(obs[j])==(t,k)
        original=old_scores[t]
        qs=r['queries']
        assert original['k']==k and original['queries']==qs
        with Image.open(Path(video['image_root'])/f'{t:06d}.png') as im:
            image=im.convert('RGB')
        crop_image=backend.upstream['crop_with_margin'](image,geometry[j],.20,None,8).resize((320,320))
        image_sha=native.images_sha([crop_image])
        assert image_sha==original['crop_sha'],(v,t,k)
        whole=[prompts[q] for q in qs]
        inp=native.branch_data(backend,[crop_image],whole)
        torch.cuda.synchronize()
        count['render_and_prepare']+=perf_counter()-start
        start=perf_counter()
        raw,fee=native.forward(backend,[inp])
        torch.cuda.synchronize()
        count['forward_seconds']+=perf_counter()-start
        assert fee['visual']==100 and len(raw)==len(qs)
        parity=[]
        if len(rows)<4:
            start=perf_counter()
            standard=backend.forward([[crop_image] for _ in qs],whole)
            torch.cuda.synchronize()
            count['parity_seconds']+=perf_counter()-start
            parity=[float(abs(s-x['yes_probability'])) for s,x in zip(raw,standard,strict=True)]
        count.update(visual=fee['visual'],text=fee['language'],questions=len(raw),forwards=1)
        rows.append(dict(t=t,k=k,q=qs,crop_sha=image_sha,parity=parity,
            OLD=original['prob'],VERIFY=raw,ADJUST=apply_offset(raw,a[qs]),SHUFFLED=apply_offset(raw,b[qs])))
        backend.check_versions()
    assert not guard and count['questions']==p['cost']['questions']
    result=key.with_name('answers.json')
    write(result,rows)
    write(key,dict(key=v,plan=stamp,scores=pin(result),neutral=pin(base),cost=count,
                   wall=perf_counter()-timer,peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(key)


def worker(g):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    plan=read(OUT/'plan.json')
    admit=read(OUT/'admission.json')
    assert admit['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
             OUT/f'worker_{g}.sqlite',pf_mode='FACE_V6')
    native.packed.FP32_HEAD=True
    proof={}
    for key in admit['jobs'][g]:
        proof[key]=buy(plan['units'][key],teacher,guard)
        print('SEALED WORDING',key,flush=True)
    receipt=teacher.close()
    assert not guard and not receipt['cache_hits'] and receipt['backend_unmodified']
    assert receipt['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{g}.json',dict(units=proof,teacher=receipt,GT_open_attempts=0))


def launch():
    start=perf_counter()
    m=OUT/'plan.json'
    p=read(m)
    verify(p['source'])
    assert p['protocol']==list(pin(OUT/'PROTOCOL.md')) and not p['GT_open_attempts']
    loads={k:verify(r)['cost']['sites'] for k,r in p['units'].items()}
    devices=native.native.cold.snapshot()
    available=[k for k,r in sorted(devices.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
               if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert available
    assigned={g:[] for g in available}
    balance=Counter()
    for k,n in sorted(loads.items(),key=lambda z:-z[1]):
        g=min(assigned,key=balance.__getitem__)
        assigned[g].append(k)
        balance[g]+=max(1,n)
    write(OUT/'admission.json',dict(jobs=assigned,resources=devices,plan=sha(m)))
    print('A800 SAME-PIXEL WORDING',dict(balance),flush=True)

    def call(g):
        with (OUT/f'gpu_{g}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],check=True,stdout=fd,stderr=subprocess.STDOUT,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(available)) as pool:
        list(pool.map(call,available))
    traces=[pin(OUT/f'worker_{g}.json') for g in available]
    units={k:s for r in traces for k,s in verify(r)['units'].items()}
    parity=[]
    total=Counter()
    neutral=Counter()
    for k,mark in units.items():
        r=verify(mark)
        assert not r['GT_open_attempts']
        total.update(r['cost'])
        blank=verify(r['neutral'])
        neutral.update(visual=blank['counts']['visual'],text=blank['counts']['language'],seconds=blank['seconds'],
                       questions=blank['questions'],forwards=1)
        parity.extend(err for f in verify(r['scores']) for err in f['parity'])
    assert set(units)==set(loads) and total['visual']==146600 and total['questions']==5856
    p99=float(np.quantile(parity,.99))
    write(OUT/'evidence.json',dict(units=units,workers=traces,visual_match_count=total['forwards'],cost=total,
         neutral=neutral,p99=p99,parity_n=len(parity),parity_passed=p99<=.075,
         wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED WORDING AND NEUTRAL PRIOR',total,neutral,p99,flush=True)


def readout(item):
    source,paid=item
    guard=gaze.generation_guard()
    old=verify(source)
    key=old['key']
    d,v=key.split('/')
    base=old['tasks']['CROP_10']
    old_fixed=old['tasks']['FIXED_COUNT']
    folder=OUT/'tracking'/'masks'/key
    tasks=dict(BASE=base,ORIGINAL_FIXED=old_fixed)
    if paid is None:
        tasks.update(dict.fromkeys(METHODS,base))
        tasks['ADJUST_FIXED']=old_fixed
    else:
        receipt=verify(paid)
        a=verify(receipt['plan'])
        prior=verify(a['source'])
        plan=verify(prior['plan'])
        target,md,obs,common,text,_,funds=crop.prior.inputs(plan['card'])
        _,_,_,protect=crop.prior.addresses(plan['card'],target,md,text,funds)
        raw=crop.prior.recent.review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
        fps=crop.prior.recent.review.archive.FPS[target]
        full={r['t']:r for r in verify(prior['data'])}
        chosen={r['t']:r for r in verify(receipt['scores'])}
        slice1=obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
        ground=official.fair.source_mask(base,old['pins']['CROP_10'],md)
        n=crop.replay(obs,common,raw,full,protect,fps)
        np.testing.assert_array_equal(n['CROP_10'],ground)
        old_k=official.fair.source_mask(old_fixed,old['pins']['FIXED_COUNT'],md)
        np.testing.assert_array_equal(n['FIXED_COUNT'],old_k)
        group=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['CROP_10'])
        for arm in METHODS[:-1]:
            pie={**full,**{t:dict(full[t],prob=r[arm]) for t,r in chosen.items()}}
            out=crop.replay(obs,common,raw,pie,protect,fps)
            prefix=crop.replay(obs[slice1],common[:,slice1],raw[:,slice1],pie,protect,fps)
            for name,r in ((arm,'CROP_10'),('ADJUST_FIXED','FIXED_COUNT')) if arm=='ADJUST' else ((arm,'CROP_10'),):
                mask=out[r]
                np.testing.assert_array_equal(mask[:,slice1],prefix[r])
                if name=='ADJUST_FIXED':
                    for ix in gaze.by_frame(obs).values():
                        np.testing.assert_array_equal(mask[:,ix].sum(axis=1),common[:,ix].sum(axis=1))
                before=old_k if name=='ADJUST_FIXED' else ground
                former=old_fixed if name=='ADJUST_FIXED' else base
                tasks[name]=former if np.array_equal(mask,before) else official.compact.save_mask(
                    folder/name,md,mask.ravel(),group,name,former)
    assert not guard
    return official.seal(folder,dict(key=key,tasks=tasks,audit=dict(prefix=True,costs={},counts={},evidence=paid)))


def generate():
    t=perf_counter()
    b=crop.OUT/'tracking'/'before_GT.json'
    ev=OUT/'evidence.json'
    base,new=map(read,(b,ev))
    assert not base['GT_open_attempts'] and not new['GT_open_attempts']
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(readout,[(s,new['units'].get(verify(s)['key'])) for s in base['units'].items()]))
    assert len(units)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,
          sources=dict(map(pin,(b,ev,OUT/'PROTOCOL.md',OUT/'plan.json'))),
          GT_open_attempts=0,seconds=perf_counter()-t,totals=dict(videos=148,queries=3506)))
    print('SEALED 148 WORDING/CALIBRATION MASKS',flush=True)


def audit(stamp):
    from scripts.a800_face_proxy_risk import truth

    z=verify(stamp)
    d,v=z['key'].split('/')
    plan=verify(z['plan'])
    original=verify(plan['source'])
    source=verify(original['plan'])
    target,md,obs,_,texts,_,_=crop.prior.inputs(source['card'])
    y=truth(md,target,v)
    j={(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
    flags=[bool(q['mot']) for q in crop.prior.parse_v4_query_semantics(texts)]
    events=verify(z['scores'])
    sample=[]
    for r in events:
        for i,q in enumerate(r['q']):
            item=[r['t'],r['k'],q,flags[q],bool(y[q,j[r['t'],r['k']]])]
            sample.append(item+[r[a][i] for a in ('OLD','VERIFY','ADJUST','SHUFFLED')])
    return d,sample


def evaluate():
    start=perf_counter()
    folder=OUT/'tracking'
    m=official.evaluate(folder,methods=METHODS,expected_units=148,
               comparisons=[('VERIFY','BASE'),('ADJUST','VERIFY'),('ADJUST','BASE'),
                            ('ADJUST','SHUFFLED'),('ADJUST_FIXED','ORIGINAL_FIXED')],
               aggregate_existing=(folder/'official_receipts.json').exists())
    e=read(OUT/'evidence.json')
    evidence=defaultdict(list)
    with ProcessPoolExecutor(8) as pool:
        for d,x in pool.map(audit,e['units'].values()):
            evidence[d].extend(x)
    summaries={}
    for d,rows in evidence.items():
        scores=np.asarray(rows,float)
        summaries[d]={}
        for cohort,mask in [('motion',scores[:,3]>0.),('other',scores[:,3]==0.)]:
            y=scores[mask,4].astype(int)
            section=summaries[d][cohort]={}
            for j,a in enumerate(('OLD','VERIFY','ADJUST','SHUFFLED'),start=5):
                p=scores[mask,j]
                auroc,ap=crop.ranking_metrics(y,p)
                section[a]=dict(n=len(p),targets=int(y.sum()),brier=float(np.mean(np.square(p-y))),auroc=auroc,ap=ap,
                    true_yes=int(((p>=.9)&(y>0)).sum()),false_yes=int(((p>=.9)&(y==0)).sum()),
                    true_no=int(((p<=.1)&(y==0)).sum()),false_no=int(((p<=.1)&(y>0)).sum()),
                    miss_positive=float(np.count_nonzero((p<.9)&(y>0))/y.sum()))
    metrics=m['metrics']['native']
    means={a:float(np.mean([f[a]['HOTA'] for f in metrics.values()])) for a in ('BASE','ORIGINAL_FIXED',*METHODS)}
    assert abs(means['BASE']-48.09818987694035)<1e-10
    points={d:r['ADJUST']['HOTA']-r['BASE']['HOTA'] for d,r in metrics.items()}
    gate=(e['parity_passed'] and means['ADJUST']-means['BASE']>=.20 and min(points.values())>=0.
          and means['ADJUST']>means['SHUFFLED'] and means['ADJUST_FIXED']>means['ORIGINAL_FIXED'])
    write(OUT/'RESULT.json',dict(scores=m,means=means,delta=points,gate=gate,
                  evidence=pin(OUT/'evidence.json'),ask_samples=summaries,seconds=perf_counter()-start))
    print('SAME-PIXEL WORDING TRACKING',means,points,gate,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('prepare','launch','worker','generate','evaluate'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.phase=='worker':
        worker(args.gpu)
    else:
        globals()[args.phase]()
