"""Same-root reconstruction and isolated perfect crop evaluation."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np

from scripts import a800_face_resolution_dividend as trial

OUT=Path('/dev/shm/face_resolution_ceiling_20261204')
METHODS=('ACTIVE','RANDOM','ACTIVE_FIXED','RANDOM_FIXED')
read,write,verify,pin,sha=trial.read,trial.write,trial.verify,trial.pin,trial.sha
gaze,official=trial.gaze,trial.run.official


def unit(job):
    real,evidence,oracle=job
    guard=None if oracle else gaze.generation_guard()
    ancestor=verify(real)
    d,v=ancestor['key'].split('/')
    source,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    reference=ancestor['tasks']['LOW']
    reference_sha=ancestor['pins']['LOW']
    root=OUT/('oracle' if oracle else 'real')/'masks'/d/v
    stats={}
    tasks=dict(BASE=reference)
    if evidence is None:
        tasks.update(dict.fromkeys(METHODS,reference))
    else:
        raw=trial.review.atoms.margin_cube(target,source,md,v)
        data=verify(evidence)
        plan=verify(data['plan'])
        _,_,base=trial.parent_context(plan,md)
        obs=np.asarray(md['videos'][v]['observations'])
        low=official.fair.source_mask(reference,reference_sha,md)
        idx={(int(t),int(k)):j for j,(t,k) in enumerate(obs)}
        y=None
        if oracle:
            from scripts.a800_face_proxy_risk import truth
            y=truth(md,target,v)
        book=[]
        for f in verify(data['data']):
            t=f['t']
            arm={}
            for name in trial.ARMS:
                extra=[]
                if name in trial.EXTRAS:
                    extra=f['arms'][name]['extra']
                    if oracle:
                        extra=[(q,k,float(y[q,idx[t,k]])) for q,k,_ in extra]
                arm[name]=dict(roots=f['arms']['LOW']['roots'],extra=extra)
            book.append(dict(t=t,arms=arm))
        fps=trial.review.archive.FPS[target]
        masks=trial.decode(obs,base,raw,book,fps)
        np.testing.assert_array_equal(masks['ORIGINAL'],low)
        prefix=obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
        peek=trial.decode(obs[prefix],base[:,prefix],raw[:,prefix],
                          [f for f in book if f['t']<=obs[prefix,0].max()],fps)
        card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=reference_sha)
        for a in METHODS:
            mask=masks[a]
            np.testing.assert_array_equal(mask[:,prefix],peek[a])
            if a.endswith('_FIXED'):
                for cols in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(mask[:,cols].sum(1),low[:,cols].sum(1))
            if oracle:
                stats[a]=[int(x.sum()) for x in (mask&~low&y,low&~mask&y,mask&~low&~y,low&~mask&~y)]
            if np.array_equal(mask,low):
                tasks[a]=reference
            elif oracle:
                folder=root/a
                gaze.seal_mask(folder,md,mask.ravel(),target=target,model=source,method=a,
                    GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                    extra=dict(offline_oracle_uses_GT=True,real_evidence=evidence))
                tasks[a]=dict(folder=str(folder),method=a,pair=d,video=v)
            else:
                tasks[a]=official.compact.save_mask(root/a,md,mask.ravel(),card,a,reference)
    receipt=dict(key=ancestor['key'],tasks=tasks,audit=dict(prefix=True,counts={},costs={},source=real))
    if not oracle:
        assert not guard
        return official.seal(root,receipt)
    f=root/'oracle.json'
    write(f,dict(receipt,offline_oracle=True,edits=stats,
                 pins={k:sha(official.stamp_for(t)) for k,t in tasks.items()}))
    return pin(f)


def generate(oracle):
    tick=perf_counter()
    source=trial.OUT/'tracking'/'before_GT.json'
    ev=trial.OUT/'evidence.json'
    protocol=OUT/'PROTOCOL.md'
    p,e=map(read,(source,ev))
    assert not p['GT_open_attempts'] and not e['GT_open_attempts']
    sources=dict(map(pin,(source,ev,protocol)))
    if oracle:
        f=OUT/'real'/'before_GT.json'
        z=read(f)
        assert not z['GT_open_attempts'] and len(z['units'])==148
        assert all(sha(Path(p))==h for p,h in z['units'].items())
        sources.update([pin(f)])
    jobs=[]
    for addr,h in p['units'].items():
        s=(addr,h)
        k=verify(s)['key']
        jobs.append((s,e['units'].get(k),oracle))
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(unit,jobs))
    assert len(units)==148
    out=OUT/('oracle' if oracle else 'real')
    common=dict(units=units,sources=sources,seconds=perf_counter()-tick,totals=p['totals'])
    if oracle:
        write(out/'before_eval.json',dict(common,offline_oracle=True))
    else:
        write(out/'before_GT.json',dict(common,GT_open_attempts=0))
    print('SEALED',out,len(units),flush=True)


def report_oracle():
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    p=OUT/'oracle'/'before_eval.json'
    spec=read(p)
    assert spec['offline_oracle'] and all(sha(Path(f))==h for f,h in spec['sources'].items())
    units=[verify(x) for x in spec['units'].items()]
    local,shared={},{}
    for u in units:
        assert u['offline_oracle']
        for k,a in u['tasks'].items():
            f=official.stamp_for(a)
            assert sha(f)==u['pins'][k]
            space=local if f.is_relative_to(OUT) else shared
            space[Path(a['folder'])]=a
    with ProcessPoolExecutor(24) as pool:
        proofs={f:sha(Path(f)/'official_completion.json') for f in pool.map(uncached_oracle,local.values())}
    details=defaultdict(lambda:defaultdict(Counter))
    with TemporaryDirectory(prefix='face-perfect-readout-',dir='/dev/shm') as temp:
        inputs={}
        for folder,a in shared.items():
            stamp=official.stamp_for(a)
            b=official.compact.rehydrate(a,Path(temp)/sha(stamp)[:16])
            if stamp.name=='packed.json':
                assert official.context.balance.restore_official(a,b)
            inputs[folder]=b
        inputs.update(local)
        scores={}
        for d in gaze.PAIRS:
            cohort=[u for u in units if u['key'].startswith(d+'/')]
            row={}
            for name in ('BASE',*METHODS):
                tasks=[inputs[Path(u['tasks'][name]['folder'])] for u in cohort]
                row[name],_,err=official.fair.result(tasks)
                assert err==0.
                for u in cohort:
                    details[d][name].update(dict(enumerate(u['edits'].get(name,()))))
            scores[d]=row
    return dict(metrics=scores,edits=details,proofs=proofs,source=pin(p),exact_recompute_error=0.)


def evaluate():
    a=OUT/'real'
    real=official.evaluate(a,methods=METHODS,expected_units=148,
        comparisons=[(k,'BASE') for k in METHODS]+[('ACTIVE','RANDOM'),('ACTIVE_FIXED','RANDOM_FIXED')],
        aggregate_existing=(a/'official_receipts.json').exists())
    oracle=report_oracle()
    prev=read(trial.OUT/'PUBLIC.json')
    means={}
    for k,metrics in (('real',real['metrics']['native']),('oracle',oracle['metrics'])):
        means[k]={a:float(np.mean([u[a]['HOTA'] for u in metrics.values()])) for a in ('BASE',*METHODS)}
        assert abs(means[k]['BASE']-prev['macro']['LOW'])<1e-10
    write(OUT/'RESULT.json',dict(real=real,oracle=oracle,means=means,
                               anchor=pin(trial.OUT/'PUBLIC.json'),zero_gpu=True))
    print('CROP PERFECT-READOUT',means,flush=True)


if __name__=='__main__':
    op=sys.argv[1]
    if op=='evaluate':
        evaluate()
    elif op in ('real','oracle'):
        generate(op=='oracle')
    else:
        raise ValueError(op)
