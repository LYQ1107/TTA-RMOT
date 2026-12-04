"""Redeem verified KITTI visual credits for the original complete questions."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

import a800_face_query_exposure as prior

OUT=Path('/dev/shm/face_original_purchase_20261204')
SOURCE=prior.OUT/'plan.json'
METHODS=('CROP_10','FIXED_COUNT')
read,write,verify,pin,sha=prior.read,prior.write,prior.verify,prior.pin,prior.sha
gaze,official,native=prior.gaze,prior.official,prior.recent.native


def acquire(stamp,teacher,guard):
    receipt=verify(stamp)
    card=receipt['card']
    assert not receipt['GT_open_attempts']
    key=card['key']
    dest=OUT/'evidence'/key/'seal.json'
    if dest.exists():
        done=read(dest)
        assert done['plan']==list(stamp) and not done['GT_open_attempts']
        verify(done['data'])
        return pin(dest)
    d,v=key.split('/')
    target,md,obs,_,queries,_,_=prior.inputs(card)
    assert target=='KITTI-V2'
    video=md['videos'][v]
    box=np.asarray([r.split(',')[2:6] for r in video['lines']],float)
    schedule=receipt['schedule']
    stopwatch=perf_counter()
    usage=Counter()
    rows=[]
    for t,cols in gaze.by_frame(obs).items():
        p=schedule.get(str(t))
        if p is None:
            continue
        start=perf_counter()
        j=int(next(i for i in cols if obs[i,1]==p['k']))
        x,y,w,h=box[j]
        file=Path(video['image_root'])/f'{t:06d}.png'
        with Image.open(file) as im:
            frame=im.convert('RGB')
        crop=teacher.backend.upstream['crop_with_margin'](frame,(x,y,w,h),.20,None,8).resize((320,320))
        coord=f'{(x+w/2)/frame.width:.3f} {(y+h/2)/frame.height:.3f}'
        ids=p['ORIGINAL']
        prompts=[teacher.prompts['official_single'].format(coord=coord,sentence=queries[q]) for q in ids]
        group=native.branch_data(teacher.backend,[crop],prompts)
        torch.cuda.synchronize()
        usage['prepare']+=perf_counter()-start
        start=perf_counter()
        values,cost=native.forward(teacher.backend,[group])
        torch.cuda.synchronize()
        usage['forward_seconds']+=perf_counter()-start
        assert cost['visual']==100 and len(values)==len(ids)
        usage.update(visual=cost['visual'],language=cost['language'],questions=len(ids),forwards=1)
        delta=[]
        if len(rows)<4:
            start=perf_counter()
            plain=teacher.backend.forward([[crop] for _ in ids],prompts)
            torch.cuda.synchronize()
            delta=[float(abs(r['yes_probability']-p0)) for r,p0 in zip(plain,values,strict=True)]
            usage.update(parity_wall=perf_counter()-start,parity_questions=len(ids))
        rows.append(dict(t=t,k=p['k'],queries=ids,prob=values,parity=delta,
                  crop_sha=native.images_sha([crop]),image_path=str(file)))
        teacher.backend.check_versions()
    assert len(rows)==len(schedule) and usage['questions']==receipt['questions']
    assert usage['visual']==receipt['visual'] and not guard
    path=dest.with_name('answers.json')
    write(path,rows)
    write(dest,dict(key=key,plan=stamp,data=pin(path),cost=usage,
                   peak=torch.cuda.max_memory_allocated(),wall=perf_counter()-stopwatch,GT_open_attempts=0))
    print('SEALED',key,usage['questions'],flush=True)
    return pin(dest)


def worker(g):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    admission=read(OUT/'admission.json')
    units=verify(admission['plan'])['units']
    instance=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
             OUT/f'worker_{g}.sqlite',pf_mode='FACE_V6')
    native.packed.FP32_HEAD=True
    data={k:acquire(units[k],instance,guard) for k in admission['jobs'][g]}
    proof=instance.close()
    assert not guard and not proof['cache_hits'] and proof['backend_unmodified']
    assert proof['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{g}.json',dict(evidence=data,teacher=proof,GT_open_attempts=0))


def launch():
    tick=perf_counter()
    z=read(SOURCE)
    assert not z['GT_open_attempts'] and len(z['units'])==148
    slots={k:len(verify(s)['schedule']) for k,s in z['units'].items() if k[:2] in ('C2','C5')}
    assert len(slots)==8 and sum(slots.values())==3318
    devices=native.native.cold.snapshot()
    ready=[i for i,r in sorted(devices.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
           if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert ready
    jobs={i:[] for i in ready}
    balance=Counter()
    for k in sorted(slots,key=lambda k:-slots[k]):
        g=min(ready,key=balance.__getitem__)
        balance[g]+=slots[k]
        jobs[g].append(k)
    write(OUT/'admission.json',dict(jobs=jobs,resources=devices,plan=pin(SOURCE),protocol=pin(OUT/'PROTOCOL.md')))
    print('ADMITTED GPU',jobs,flush=True)

    def invoke(g):
        with (OUT/f'gpu_{g}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],check=True,stdout=fd,stderr=subprocess.STDOUT,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(ready)) as pool:
        list(pool.map(invoke,ready))
    stamps=[pin(OUT/f'worker_{g}.json') for g in ready]
    units={k:v for stamp in stamps for k,v in verify(stamp)['evidence'].items()}
    assert set(units)==set(slots)
    cost=Counter()
    errors=[]
    per={}
    for k,r in units.items():
        v=verify(r)
        cost.update(v['cost'])
        per[k]=dict(cost=v['cost'],peak=v['peak'],wall=v['wall'])
        errors.extend(a for f in verify(v['data']) for a in f['parity'])
    p99=float(np.quantile(errors,.99))
    assert cost['visual']==331800 and cost['questions']==13230 and cost['forwards']==3318
    write(OUT/'evidence.json',dict(units=units,workers=stamps,p99=p99,parity_n=len(errors),
               parity_passed=p99<=.075,cost=cost,per_unit=per,wall=perf_counter()-tick,GT_open_attempts=0))
    print('SEALED ALL ORIGINAL KITTI ANSWERS',p99,cost,flush=True)


def replay(obs,base,margin,answers,roots,fps):
    history={}
    out={k:base.copy() for k in METHODS}
    before={}
    prev=None
    for t,cols in gaze.by_frame(obs).items():
        seen={int(obs[j,1]):i for i,j in enumerate(cols)}
        active=(set(seen)&set(before)) if prev==t-1 else set()
        direct=roots.get(t,{})
        for p,(at,_) in list(history.items()):
            if p[1] not in active or t-at>=10*fps or p in direct:
                del history[p]
        if t in answers:
            row=answers[t]
            for q,val in zip(row['queries'],row['prob'],strict=True):
                cell=q,row['k']
                assert cell not in direct
                sign=prior.recent.review.label(val)
                history.pop(cell,None)
                if sign:
                    history[cell]=t,sign
        rank=np.zeros((len(base),len(cols)),np.int8)
        for (q,k),(_,sign) in history.items():
            rank[q,seen[k]]=sign
        q,r=np.nonzero(rank)
        out['CROP_10'][q,cols[r]]=rank[q,r]>0
        for q in np.unique(q):
            locked=np.zeros(len(cols),bool)
            for q0,k in direct:
                if q==q0:
                    locked[seen[k]]=True
            x=base[q,cols]
            out['FIXED_COUNT'][q,cols]=prior.recent.review.atoms.transfer_count(x,locked,rank[q],x,margin[q,cols],obs[cols,1])
        before,prev=seen,t
    return out


def readout(job):
    old,evidence,legacy=job
    guard=gaze.generation_guard()
    p=verify(old)
    card=p['card']
    key=card['key']
    d,v=key.split('/')
    target,md,obs,base,txt,past,z=prior.inputs(card)
    baseline=past['tasks']['LOW']
    directory=OUT/'tracking'/'masks'/key
    tasks=dict(BASE=baseline)
    if evidence is None:
        r=verify(legacy)
        assert r['key']==key and r['pins']['BASE']==past['pins']['LOW'] and not r['GT_open_attempts']
        tasks.update(CROP_10=r['tasks']['RANDOM'],FIXED_COUNT=r['tasks']['RANDOM_FIXED'])
    else:
        r=verify(evidence)
        assert r['plan']==list(old) and not r['GT_open_attempts']
        _,_,_,roots=prior.addresses(card,target,md,txt,z)
        raw=prior.recent.review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
        fps=prior.recent.review.archive.FPS[target]
        a={row['t']:row for row in verify(r['data'])}
        masks=replay(obs,base,raw,a,roots,fps)
        cut=int((obs[0,0]+obs[-1,0])//2)
        h=obs[:,0]<=cut
        partial=replay(obs[h],base[:,h],raw[:,h],a,roots,fps)
        doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=past['pins']['LOW'])
        for name,m in masks.items():
            np.testing.assert_array_equal(m[:,h],partial[name])
            if name=='FIXED_COUNT':
                for ix in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(m[:,ix].sum(axis=1),base[:,ix].sum(axis=1))
            tasks[name]=(official.compact.save_mask(directory/name,md,m.ravel(),doc,name,baseline)
                         if not np.array_equal(m,base) else baseline)
    assert not guard
    return official.seal(directory,dict(key=key,tasks=tasks,audit=dict(prefix=True,counts={},costs={},
                                                     new=evidence,legacy=legacy)))


def generate():
    tick=perf_counter()
    plan=read(SOURCE)
    new=OUT/'evidence.json'
    shared=Path('/dev/shm/face_resolution_ceiling_20261204/real/before_GT.json')
    e,r=map(read,(new,shared))
    assert not e['GT_open_attempts'] and e['parity_passed'] and not r['GT_open_attempts']
    previous={verify(x)['key']:x for x in r['units'].items()}
    job=[(s,e['units'].get(k),previous[k]) for k,s in plan['units'].items()]
    with ProcessPoolExecutor(16) as pool:
        parts=dict(pool.map(readout,job))
    assert len(parts)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=parts,totals=dict(videos=148,queries=3506),
          sources=dict(map(pin,(SOURCE,new,shared,OUT/'PROTOCOL.md'))),
          seconds=perf_counter()-tick,GT_open_attempts=0))
    print('SEALED ALL REAL TRACKING MASKS',len(parts),flush=True)


def actual_error(entry):
    from scripts.a800_face_proxy_risk import truth

    z=verify(entry)
    d,v=z['key'].split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    real=truth(md,target,v)
    obs=md['videos'][v]['observations']
    loc={(int(t),int(k)):j for j,(t,k) in enumerate(obs)}
    stats=defaultdict(Counter)
    n=0
    probabilities=[]
    labels=[]
    for f in verify(z['data']):
        j=loc[f['t'],f['k']]
        for q,p in zip(f['queries'],f['prob'],strict=True):
            y=bool(real[q,j])
            kind={0:'other',1:'car',2:'pedestrian'}[prior.road.intent(md['episodes'][q]['query_text'])[0]]
            stats[kind].update(n=1,positive=y,brier=(p-y)**2,
                high_tp=int(p>=.9 and y),high_fp=int(p>=.9 and not y),
                high_tn=int(p<=.1 and not y),high_fn=int(p<=.1 and y),middle=int(.1<p<.9))
            n+=1
            probabilities.append(p)
            labels.append(int(y))
    return d,stats,dict(n=n,p=probabilities,y=labels)



def ranking_metrics(labels,scores):
    from scipy.stats import rankdata

    n=int(labels.sum())
    nneg=len(labels)-n
    auc=(rankdata(scores)[labels==1].sum()-n*(n+1)/2)/(n*nneg)
    order=np.argsort(-scores,kind='stable')
    positives=labels[order].cumsum()
    last=np.r_[np.flatnonzero(np.diff(scores[order])!=0),len(scores)-1]
    recall=positives[last]/n
    precision=positives[last]/(last+1)
    ap=np.dot(np.diff(np.r_[0.,recall]),precision)
    return float(auc),float(ap)


def evaluate():
    f=OUT/'tracking'
    t=perf_counter()
    result=official.evaluate(f,methods=METHODS,expected_units=148,
          comparisons=[('CROP_10','BASE'),('FIXED_COUNT','BASE'),('CROP_10','FIXED_COUNT')],
          aggregate_existing=(f/'official_receipts.json').exists())
    e=read(OUT/'evidence.json')
    totals=defaultdict(lambda:defaultdict(Counter))
    vectors=defaultdict(lambda:defaultdict(list))
    with ProcessPoolExecutor(8) as pool:
        for d,tab,v in pool.map(actual_error,e['units'].values()):
            for label,ct in tab.items():
                totals[d][label].update(ct)
            for k in ('p','y'):
                vectors[d][k].extend(v[k])
    detail={}
    for d,r in vectors.items():
        pp=np.array(r['p'])
        yy=np.array(r['y'])
        auc,ap=ranking_metrics(yy,pp)
        detail[d]=dict(quantile=np.quantile(pp,[.01,.10,.25,.50,.75,.90,.99]).tolist(),
              p_positive=float(pp[yy==1].mean()),p_negative=float(pp[yy==0].mean()),
              auroc=auc,auprc=ap)
    metric=result['metrics']['native']
    macros={m:float(np.mean([u[m]['HOTA'] for u in metric.values()])) for m in ('BASE',*METHODS)}
    write(OUT/'RESULT.json',dict(official=result,macro=macros,class_stats=totals,teacher_metrics=detail,
         cost=e,evidence=pin(OUT/'evidence.json'),predictions=pin(f/'before_GT.json'),seconds=perf_counter()-t))
    print('REAL TRACKING',macros,detail,flush=True)


if __name__=='__main__':
    from argparse import ArgumentParser

    cmd=ArgumentParser()
    cmd.add_argument('phase',choices=('launch','worker','generate','evaluate'))
    cmd.add_argument('gpu',nargs='?')
    args=cmd.parse_args()
    if args.phase=='worker':
        worker(args.gpu)
    else:
        globals()[args.phase]()
