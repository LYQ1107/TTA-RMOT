"""Separate semantic capacity of the paid locations from joint teacher accuracy."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import argparse

import numpy as np

import a800_face_preserved_root_attributes as compiled

OUT=Path('/dev/shm/face_preserved_attribute_capacity_20261204')
NAME=('WHOLE','NECESSARY','COMPLETE')
MODES=('WHOLE_ORACLE','ATOM_ORACLE')
gaze,official=compiled.gaze,compiled.official
read,write,pin,verify,sha=compiled.read,compiled.write,compiled.pin,compiled.verify,compiled.sha


def scope(obs,shape,kind,qt,req,roots,prior,plan,fps):
    result={a:np.zeros(shape,bool) for a in NAME}
    direct={}
    full={}
    slots=defaultdict(dict)
    previous=None
    anchor=set()
    related=defaultdict(set)
    for q,r in enumerate(req):
        for atom in r:
            if compiled.static(atom):
                related[int(qt[q]),atom].add(q)
    for t,cols in gaze.by_frame(obs).items():
        seen={int(obs[j,1]):int(j) for j in cols}
        live=set(seen)&anchor if previous==t-1 else set()
        for memo in (direct,full):
            for cell,s in list(memo.items()):
                if cell[1] not in live or t-s>=10*fps:
                    del memo[cell]
        for k,history in list(slots.items()):
            if k not in live:
                del slots[k]
            else:
                slots[k]={a:s for a,s in history.items() if t-s<10*fps}
        for cell in roots.get(t,{}):
            direct[cell]=t
            full.pop(cell,None)
        for q,k,_ in prior.get(t,()):
            direct[q,k]=t
            full.pop((q,k),None)
        a=plan.get(t)
        if a is not None:
            k=a['k']
            slots[k].update(dict.fromkeys(a['atom'],t))
            full.update({(q,k):t for q in a['whole']})
        for q,k in full:
            if (q,k) not in direct:
                result['WHOLE'][q,seen[k]]=True
        for k,own in slots.items():
            j=seen[k]
            typ=int(kind[j])
            family=set()
            for atom in own:
                family.update(related[typ,atom])
            for q in family:
                if (q,k) not in direct:
                    result['NECESSARY'][q,j]=True
                    result['COMPLETE'][q,j]=all(a in own for a in req[q])
        previous=t
        anchor=set(seen)
    assert not (result['COMPLETE']&~result['NECESSARY']).any()
    return result


def test():
    o=np.array([[0,1],[1,1],[2,1],[6,1]])
    eligible=np.ones(4,int)
    needs=[('car','moving'),('car',)]
    x=scope(o,(2,len(o)),eligible,np.ones(2,int),needs,{1:{(1,1):.1}},{},
            {0:dict(k=1,atom=['car'],whole=[0])},1)
    assert x['NECESSARY'].tolist()==[[True,True,True,False],[True,False,False,False]]
    assert x['COMPLETE'].tolist()==[[False,False,False,False],[True,False,False,False]]
    assert x['WHOLE'].tolist()==[[True,True,True,False],[False,False,False,False]]
    print('PASS independent necessary/complete gates and direct-evidence locks',flush=True)


def plan_unit(entry):
    guard=gaze.generation_guard()
    p=verify(entry)
    key=p['key']
    d,v=key.split('/')
    _,target=gaze.PAIRS[d]
    md,obs,base,_,kind,roots,source,fps=compiled.old.inputs(p['before'],p['evidence'])
    text,q,_,qt=compiled.text_bank(md,target)
    schedule={int(t):a for t,a in p['schedule'].items()}
    x=scope(obs,base.shape,kind,qt,q,roots,source,schedule,fps)
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    cut=obs[:,0]<=mid
    prior=scope(obs[cut],base[:,cut].shape,kind[cut],qt,q,roots,source,schedule,fps)
    for a,mask in x.items():
        np.testing.assert_array_equal(mask[:,cut],prior[a])
    f=OUT/'scopes'/key/'scopes.npz'
    f.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f,shape=np.array(base.shape),**{a:np.packbits(y.ravel()) for a,y in x.items()})
    output=f.with_name('scope.json')
    assert not guard
    write(output,dict(key=key,base=p['before'],purchase=entry,scope=pin(f),GT_open_attempts=0,
                            counts={a:int(y.sum()) for a,y in x.items()}))
    return key,pin(output)


def prepare():
    begin=perf_counter()
    test()
    plan=compiled.OUT/'plan.json'
    src=read(plan)
    assert not src['GT_open_attempts'] and len(src['units'])==148
    assert all(sha(Path(f))==h for f,h in src['sources'].items())
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(plan_unit,src['units'].values()))
    write(OUT/'before_GT.json',dict(units=units,GT_open_attempts=0,seconds=perf_counter()-begin,
                    sources=dict(map(pin,(plan,OUT/'PROTOCOL.md')))))
    print('SEALED ALL LEXICAL SUPPORT',len(units),flush=True)


def oracle_one(entry):
    from scripts.a800_face_proxy_risk import truth

    r=verify(entry)
    assert not r['GT_open_attempts']
    d,v=r['key'].split('/')
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    parent=verify(r['base'])
    base_task=parent['tasks']['CROP_10']
    base=official.fair.source_mask(base_task,parent['pins']['CROP_10'],md)
    p,h=r['scope']
    assert sha(Path(p))==h
    with np.load(p) as zipfile:
        shape=tuple(zipfile['shape'])
        assert shape==base.shape
        mask={a:np.unpackbits(zipfile[a],count=base.size).reshape(shape).astype(bool) for a in NAME}
    label=truth(md,target,v)
    full=np.where(mask['WHOLE'],label,base)
    atom=(base|(mask['COMPLETE']&label))&~(mask['NECESSARY']&~label)
    folder=OUT/'oracle'/r['key']
    tasks=dict(BASE=base_task)
    seals=dict(BASE=parent['pins']['CROP_10'])
    effects={}
    for key,y in zip(MODES,(full,atom),strict=True):
        effects[key]=[int(z.sum()) for z in (y&~base&label,base&~y&~label)]
        if np.array_equal(y,base):
            tasks[key],seals[key]=base_task,seals['BASE']
        else:
            dst=folder/key
            gaze.seal_mask(dst,md,y.ravel(),target=target,model=model,method=key,
              GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
              extra=dict(offline_oracle_uses_GT=True,source=entry))
            tasks[key]=dict(folder=str(dst),method=key,pair=d,video=v)
            seals[key]=sha(dst/'predictions_seal.json')
    f=folder/'oracle.json'
    write(f,dict(key=r['key'],tasks=tasks,pins=seals,edits=effects,source=entry,offline_oracle=True,
          coverage=r['counts']))
    return r['key'],pin(f)


def oracle():
    f=OUT/'before_GT.json'
    b=read(f)
    assert not b['GT_open_attempts'] and len(b['units'])==148
    assert all(sha(Path(p))==h for p,h in b['sources'].items())
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(oracle_one,b['units'].values()))
    write(OUT/'oracle'/'for_eval.json',dict(units=units,source=pin(f),offline_oracle=True))
    print('SEALED OPTIMISTIC ATOMIC AND WHOLE PREDICTIONS',len(units),flush=True)


def evaluate(p=None,modes=MODES,output=None):
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    t=perf_counter()
    p=p or OUT/'oracle'/'for_eval.json'
    output=output or OUT/'RESULT.json'
    receipt=read(p)
    verify(receipt['source'])
    assert receipt['offline_oracle'] and len(receipt['units'])==148
    records={k:verify(x) for k,x in receipt['units'].items()}
    new,old={},{}
    for r in records.values():
        assert r['offline_oracle']
        for a,s in r['tasks'].items():
            f=official.stamp_for(s)
            assert r['pins'][a]==sha(f)
            (new if f.is_relative_to(OUT) else old)[f.parent]=s
    with ProcessPoolExecutor(24) as pool:
        proofs={f:sha(Path(f)/'official_completion.json') for f in pool.map(uncached_oracle,new.values())}
    scores,edits={},{}
    with TemporaryDirectory(prefix='face-static-coverage-',dir='/dev/shm') as tmp:
        resolved=dict(new)
        for k,s in old.items():
            f=official.stamp_for(s)
            trial=official.compact.rehydrate(s,Path(tmp)/sha(f)[:16])
            if f.name=='packed.json':
                assert official.context.balance.restore_official(s,trial)
            resolved[k]=trial
        for d in gaze.PAIRS:
            sample=[r for k,r in records.items() if k.startswith(d+'/')]
            scores[d]={}
            edits[d]=defaultdict(Counter)
            for label in ('BASE',*modes):
                brief=[resolved[Path(r['tasks'][label]['folder'])] for r in sample]
                data,_,err=official.fair.result(brief)
                assert err==0.
                scores[d][label]=data
            for r in sample:
                edits[d]['scope'].update(r['coverage'])
                for a,h in r['edits'].items():
                    edits[d][a].update(dict(zip(('restore_true','delete_false'),h,strict=True)))
    mean={a:float(np.mean([m[a]['HOTA'] for m in scores.values()])) for a in ('BASE',*modes)}
    assert abs(mean['BASE']-48.09818987694035)<1e-10
    write(output,dict(scores=scores,means=mean,edits=edits,proofs=proofs,seconds=perf_counter()-t,
          exact_error=0.,offline_oracle=True,predictions=pin(p)))
    print('OPTIMISTIC SAME-CROP ATTRIBUTE COVERAGE',mean,flush=True)


def split_unit(job):
    from scripts.a800_face_proxy_risk import truth

    stamp,old=job
    r=verify(stamp)
    prior=verify(old)
    assert prior['source']==list(stamp) and prior['offline_oracle']
    d,v=r['key'].split('/')
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    ref=prior['tasks']['BASE']
    base=official.fair.source_mask(ref,prior['pins']['BASE'],md)
    gold=truth(md,target,v)
    f,h=r['scope']
    assert sha(Path(f))==h
    with np.load(f) as mask:
        complete=np.unpackbits(mask['COMPLETE'],count=base.size).reshape(base.shape).astype(bool)
        necessary=np.unpackbits(mask['NECESSARY'],count=base.size).reshape(base.shape).astype(bool)
    leftovers=necessary&~complete
    whole=np.where(complete,gold,base)
    sparse=base&~(leftovers&~gold)
    combined=whole&~(leftovers&~gold)
    previous=prior['tasks']['ATOM_ORACLE']
    if previous==ref:
        np.testing.assert_array_equal(combined,base)
    else:
        z=official.stamp_for(previous)
        assert prior['pins']['ATOM_ORACLE']==sha(z)
        episodes=read(z)['episodes']
        actual=[dict(video=e['video'],expression=e['expression'],rows=e['selected_rows'],sha=e['prediction_sha256'])
                for e in episodes]
        expected=list(official.compact.canonical_rows(md,combined.ravel()))
        assert actual==expected
    result=OUT/'split'/'masks'/r['key']
    tasks=dict(BASE=ref)
    seals=dict(BASE=prior['pins']['BASE'])
    edits={}
    for name,y in (('COMPLETE_ONLY',whole),('PARTIAL_NEG_ONLY',sparse)):
        edits[name]=[int(z.sum()) for z in (y&~base&gold,base&~y&~gold)]
        if np.array_equal(base,y):
            tasks[name],seals[name]=ref,seals['BASE']
        else:
            folder=result/name
            gaze.seal_mask(folder,md,y.ravel(),target=target,model=model,method=name,
                GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                extra=dict(offline_oracle_uses_GT=True,prior=stamp))
            tasks[name]=dict(folder=str(folder),method=name,pair=d,video=v)
            seals[name]=sha(folder/'predictions_seal.json')
    f=result/'oracle.json'
    write(f,dict(key=r['key'],tasks=tasks,pins=seals,offline_oracle=True,source=stamp,
                 coverage=r['counts'],edits=edits))
    return r['key'],pin(f)


def split():
    source=OUT/'before_GT.json'
    s=read(source)
    old=read(OUT/'oracle'/'for_eval.json')
    assert old['source']==list(pin(source)) and old['offline_oracle'] and not s['GT_open_attempts']
    rows=[(r,old['units'][k]) for k,r in s['units'].items()]
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(split_unit,rows))
    assert len(units)==148
    p=OUT/'split'/'for_eval.json'
    write(p,dict(units=units,source=pin(source),offline_oracle=True))
    print('EXACTLY SEPARATED COMPLETE AND PARTIAL ORACLES',flush=True)
    evaluate(p,('COMPLETE_ONLY','PARTIAL_NEG_ONLY'),OUT/'SPLIT.json')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('prepare','oracle','evaluate','split'))
    globals()[cli.parse_args().phase]()
