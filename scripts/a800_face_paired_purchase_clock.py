"""Buy two same-query single crops only when two causal purchase credits are available."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import argparse

import numpy as np
from scipy.special import expit

import a800_face_causal_comparison_transport as earlier

OUT=Path('/dev/shm/face_paired_purchase_clock_20261204')
REAL,KIT,OTHER=earlier.REAL,earlier.KIT,earlier.OTHER
gaze,official=earlier.gaze,earlier.official
read,write,verify,pin,sha=earlier.read,earlier.write,earlier.verify,earlier.pin,earlier.sha
MODES=('AT_ASK','POINTWISE')


def group_choice(cols,obs,kind,tag,base,raw,protected,cap):
    members=defaultdict(list)
    for j in cols:
        members[int(kind[j])].append(int(j))
    best=None
    cap=int(cap)
    for label,indices in sorted(members.items()):
        q=np.flatnonzero(tag==label)
        for k0,a in enumerate(indices):
            for b in indices[k0+1:]:
                ai,bi=int(obs[a,1]),int(obs[b,1])
                ka,kb=sorted((ai,bi))
                both=(base[q,a]!=base[q,b])
                margin=np.where(base[q,a],raw[q,b]-raw[q,a],raw[q,a]-raw[q,b])
                ids=np.flatnonzero(both&(margin>0.))
                ids=[j for j in ids if (int(q[j]),ai) not in protected and (int(q[j]),bi) not in protected]
                if not ids:
                    continue
                order=sorted(ids,key=lambda j:(-float(margin[j]),int(q[j])))[:cap]
                u=tuple(int(q[j]) for j in order)
                strength=float(np.sum(expit(margin[order])))
                candidate=(-strength,ka,kb,u)
                if best is None or candidate<best:
                    best=candidate
    return best


def schedule(obs,base,raw,kind,tag,root,source,fps):
    output={}
    stats=Counter()
    escrow=None
    input_questions=real_questions=0
    input_crops=real_crops=0
    for t,cols in gaze.by_frame(obs).items():
        event=source.get(t,())
        if not event:
            continue
        n=len(event)
        assert len({x[1] for x in event})==1
        input_questions+=n
        input_crops+=1
        stats['orig_crops']+=1
        stats['orig_questions']+=n
        if escrow is None:
            best=group_choice(cols,obs,kind,tag,base,raw,root.get(t,{}),n)
            if best is not None:
                escrow=(t,n)
                stats['held']+=1
            else:
                output[t]=dict(mode='original')
                stats['preserve']+=1
                real_crops+=1
                real_questions+=n
        else:
            earlier_t,count=escrow
            escrow=None
            best=(group_choice(cols,obs,kind,tag,base,raw,root.get(t,{}),min(n,count))
                  if t-earlier_t<=2*fps else None)
            if best is not None:
                _,ta,tb,qs=best
                output[t]=dict(mode='pair',tracks=[ta,tb],queries=list(qs),credit_from=earlier_t)
                stats['pairs']+=1
                stats['pair_questions']+=2*len(qs)
                real_crops+=2
                real_questions+=2*len(qs)
            else:
                output[t]=dict(mode='original')
                stats['preserve']+=1
                stats['unused_failed']+=1
                real_crops+=1
                real_questions+=n
        assert real_crops<=input_crops and real_questions<=input_questions
    stats['unused_last']=int(escrow is not None)
    stats['used_crops']=real_crops
    stats['used_questions']=real_questions
    assert stats['used_crops']==2*stats['pairs']+stats['preserve']
    return output,stats


def original_context(task,source):
    orig=verify(task)
    key=orig['key']
    d,v=key.split('/')
    md,obs,current,raw,kind,roots,actual,fps=earlier.inputs(task,source)
    target=gaze.PAIRS[d][1]
    base=official.fair.source_mask(orig['tasks']['BASE'],orig['pins']['BASE'],md)
    text=[r['query_text'] for r in md['episodes']]
    if target=='KITTI-V2':
        tag=np.asarray([earlier.crop.prior.road.intent(s)[0] for s in text])
        price=100
    else:
        a=earlier.crop.prior.parse_v4_query_semantics(text)
        dynamic=earlier.crop.prior.recent.dynamic
        tag=np.asarray([not dynamic(s,f) for s,f in zip(text,a,strict=True)],int)
        price=64
    return md,obs,base,raw,kind,tag,roots,actual,fps,current,price


def labels_to_masks(obs,base,actual,roots,pace,fps,label=None):
    results={a:base.copy() for a in MODES}
    scopes=0
    certainty=None
    if label is not None:
        certainty=Counter()
    live={}
    old={}
    prev=None
    for t,cols in gaze.by_frame(obs).items():
        seen={int(obs[j,1]):int(j) for j in cols}
        continuing=seen.keys()&old.keys() if prev==t-1 else set()
        root=roots.get(t,{})
        for cell,(at,*_) in list(live.items()):
            if cell[1] not in continuing or t-at>=10*fps or cell in root:
                del live[cell]
        phase=pace.get(t,{})
        if phase.get('mode')=='original':
            for q,k,p in actual[t]:
                assert (q,k) not in root
                sign=earlier.review.label(p)
                if sign:
                    live[q,k]=(t,sign>0,False)
                else:
                    live.pop((q,k),None)
        elif phase.get('mode')=='pair':
            assert label is not None
            for k in phase['tracks']:
                for q in phase['queries']:
                    assert (q,k) not in root
                    live[q,k]=(t,bool(label[q,seen[k]]),True)
        for (q,k),(_,p,new) in live.items():
            slot=seen[k]
            results['AT_ASK'][q,slot]=p
            results['POINTWISE'][q,slot]=bool(label[q,slot]) if new else p
            if new:
                scopes+=1
                certainty['changed_match_since_purchase']+=bool(label[q,slot])!=p
        old,prev=seen,t
    return results,scopes,certainty


def contract():
    obs=np.array([[0,1],[0,2],[1,1],[1,2],[7,1],[7,2]])
    base=np.array([[0,1,0,1,0,1]],bool)
    raw=~base
    kind=np.ones(len(obs),int)
    tag=np.ones(1,int)
    credits={0:[(0,1)],1:[(0,2)],7:[(0,1)]}
    a,b=schedule(obs,base,raw.astype(float),kind,tag,{},credits,2)
    assert a=={1:dict(mode='pair',tracks=[1,2],queries=[0],credit_from=0)}
    assert b['unused_last']==1 and b['used_crops']==2
    p,_=schedule(obs[:2],base[:,:2],raw[:,:2].astype(float),kind[:2],tag,{},credits,2)
    assert p=={}
    print('PASS prefix credit reservation and no retrospectively spent view',flush=True)


def plan_one(item):
    guard=gaze.generation_guard()
    key,task,e=item
    md,obs,base,raw,kind,tag,root,real,fps,current,price=original_context(task,e)
    original={t:dict(mode='original') for t,rows in real.items() if rows}
    check,_,_=labels_to_masks(obs,base,real,root,original,fps)
    np.testing.assert_array_equal(check['AT_ASK'],current)
    draft={t:[(q,k) for q,k,_ in rows] for t,rows in real.items()}
    result,cost=schedule(obs,base,raw,kind,tag,root,draft,fps)
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    small=obs[:,0]<=mid
    subset,_=schedule(obs[small],base[:,small],raw[:,small],kind[small],tag,root,draft,fps)
    assert subset=={t:x for t,x in result.items() if t<=mid} and not guard
    cost.update(orig_visual=price*cost['orig_crops'],used_visual=price*cost['used_crops'])
    f=OUT/'plan'/key/'seal.json'
    write(f,dict(key=key,reference=task,evidence=e,queries=len(md['episodes']),schedule=result,
                 cost=cost,GT_open_attempts=0))
    return key,pin(f)


def plan():
    t=perf_counter()
    contract()
    root,a,b=map(read,(REAL,KIT,OTHER))
    assert not any(x['GT_open_attempts'] for x in (root,a,b))
    jobs=[]
    for rec in root['units'].items():
        k=verify(rec)['key']
        source=a if k[:2] in ('C2','C5') else b
        jobs.append((k,rec,source['units'][k]))
    with ProcessPoolExecutor(16) as pool:
        out=dict(pool.map(plan_one,jobs))
    count=defaultdict(Counter)
    n=0
    for k,p in out.items():
        d=verify(p)
        n+=d['queries']
        count[k[:2]].update(d['cost'])
    assert len(out)==148 and n==3506
    write(OUT/'plan.json',dict(units=out,counts=count,questions=n,GT_open_attempts=0,
          seconds=perf_counter()-t,sources=dict(map(pin,(REAL,KIT,OTHER,OUT/'PROTOCOL.md')))))
    print('PAIR CLOCK SEALED',dict(count),flush=True)


def oracle_one(entry):
    from scripts.a800_face_proxy_risk import truth

    stored=verify(entry)
    key=stored['key']
    ref=verify(stored['reference'])
    assert not stored['GT_open_attempts'] and not ref['GT_open_attempts']
    d,v=key.split('/')
    model,target=gaze.PAIRS[d]
    md,obs,base,raw,kind,tag,roots,actual,fps,current,_=original_context(stored['reference'],stored['evidence'])
    gold=truth(md,target,v)
    schedule={int(t):r for t,r in stored['schedule'].items()}
    y,active,stats=labels_to_masks(obs,base,actual,roots,schedule,fps,gold)
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    short=obs[:,0]<=mid
    y0,_,_=labels_to_masks(obs[short],base[:,short],actual,roots,schedule,fps,gold[:,short])
    folder=OUT/'oracle'/'masks'/key
    old=ref['tasks']['CROP_10']
    tasks=dict(BASE=old)
    hashes=dict(BASE=ref['pins']['CROP_10'])
    changes={}
    for name,m in y.items():
        np.testing.assert_array_equal(m[:,short],y0[name])
        changes[name]=[int(z.sum()) for z in (m&~current&gold,~m&current&gold,m&~current&~gold,~m&current&~gold)]
        if np.array_equal(m,current):
            tasks[name],hashes[name]=old,hashes['BASE']
        else:
            out=folder/name
            gaze.seal_mask(out,md,m.ravel(),target=target,model=model,method=name,
            GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                extra=dict(offline_oracle_uses_GT=True,source=entry))
            tasks[name]=dict(folder=str(out),method=name,pair=d,video=v)
            hashes[name]=sha(out/'predictions_seal.json')
    f=folder/'oracle.json'
    write(f,dict(key=key,tasks=tasks,pins=hashes,source=entry,offline_oracle=True,edits=changes,
                coverage=active,transport=stats))
    return key,pin(f)


def oracle():
    p=OUT/'plan.json'
    a=read(p)
    assert not a['GT_open_attempts'] and len(a['units'])==148
    assert all(sha(Path(p))==h for p,h in a['sources'].items())
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(oracle_one,a['units'].values()))
    write(OUT/'oracle'/'before_eval.json',dict(units=units,source=pin(p),offline_oracle=True))
    print('SEALED ALL ORACLE PAIRED CLOCK PREDICTIONS',len(units),flush=True)


def evaluate():
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    now=perf_counter()
    stamp=OUT/'oracle'/'before_eval.json'
    p=read(stamp)
    assert p['offline_oracle'] and len(p['units'])==148
    source=verify(p['source'])
    all_records={k:verify(a) for k,a in p['units'].items()}
    local={}
    references={}
    for k,r in all_records.items():
        assert r['offline_oracle']
        for field,t in r['tasks'].items():
            path=Path(t['folder'])
            seal=official.stamp_for(t)
            assert sha(seal)==r['pins'][field]
            (local if path.is_relative_to(OUT) else references)[path]=t
    with ProcessPoolExecutor(24) as pool:
        files={x:sha(Path(x)/'official_completion.json') for x in pool.map(uncached_oracle,local.values())}
    scores={}
    edits=defaultdict(lambda:defaultdict(Counter))
    scope=defaultdict(Counter)
    with TemporaryDirectory(prefix='face-escrow-eval-',dir='/dev/shm') as scratch:
        uses=dict(local)
        for f,t in references.items():
            h=official.stamp_for(t)
            u=official.compact.rehydrate(t,Path(scratch)/sha(h)[:16])
            if h.name=='packed.json':
                assert official.context.balance.restore_official(t,u)
            uses[f]=u
        for d in gaze.PAIRS:
            records=[r for k,r in all_records.items() if k.startswith(d+'/')]
            metrics={}
            for arm in ('BASE',*MODES):
                task=[uses[Path(r['tasks'][arm]['folder'])] for r in records]
                metrics[arm],_,error=official.fair.result(task)
                assert error==0.
            scores[d]=metrics
            for r in records:
                scope[d].update(held_rows=r['coverage'],**r['transport'])
                for arm,changes in r['edits'].items():
                    edits[d][arm].update(dict(zip(('tp_add','tp_remove','fp_add','fp_remove'),changes,strict=True)))
    means={a:float(np.mean([m[a]['HOTA'] for m in scores.values()])) for a in ('BASE',*MODES)}
    assert abs(means['BASE']-48.09818987694035)<1e-10
    gate=means['POINTWISE']>=48.819819
    write(OUT/'RESULT.json',dict(scores=scores,means=means,scope=scope,edits=edits,counts=source['counts'],
         advance=gate,source=pin(stamp),official=files,exact_error=0.,seconds=perf_counter()-now,
         synthetic_oracle_only=True))
    print('PAIRED CLOCK ORACLES',means,gate,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('plan','oracle','evaluate'))
    globals()[cli.parse_args().phase]()
