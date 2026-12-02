"""Pair real, opposite hold actions rather than projecting a new rank over all candidates."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_membership_stability as original

live,bank = original.live,original.bank
OUT = original.OUT.parent/'face_bidirectional_hold_20261202'
CHOICES = ('TIME','VISUAL','SHAM','ONLINE')
PAIRED = tuple('PAIRED_'+m for m in CHOICES)
NEW = (*PAIRED,'RETAIN_ONLY','REJECT_ONLY')
REUSED = ('PARENT','ONLINE','PROJECTION')
MODES = (*REUSED,*NEW)


def paired(base, propose, obs, frames):
    """Hold the same number of existing members and existing nonmembers."""
    out = base.copy()
    stats = Counter()
    for _,cols in frames.items():
        cols = cols[np.argsort(obs[cols,1],kind='stable')]
        old, now = base[:,cols],propose[:,cols]
        restore, suppress = now&~old,old&~now
        n_restore,n_suppress = restore.sum(1),suppress.sum(1)
        k = np.minimum(n_restore,n_suppress)
        a = restore & (np.cumsum(restore,axis=1)<=k[:,None])
        b = suppress & (np.cumsum(suppress,axis=1)<=k[:,None])
        out[:,cols] = (old|a)&~b
        stats.update(pairs=int(k.sum()),lists=int((k>0).sum()),restore=int(n_restore.sum()),
                     suppress=int(n_suppress.sum()))
    return out,stats


def contract():
    obs = np.array([[1,10],[1,3],[1,5],[2,2],[2,7],[2,3],[2,8]])
    base = np.array([[True,False,True,False,True,False,False],
                     [False,True,False,True,False,True,False]])
    propose = np.array([[False,True,True,True,False,True,False],
                        [True,True,True,True,False,True,True]])
    frames = original.reference.frame_index(obs)
    out,stat = paired(base,propose,obs,frames)
    np.testing.assert_array_equal(out[0],[False,True,True,True,False,False,False])
    np.testing.assert_array_equal(out[1],base[1])
    for order in frames.values():
        np.testing.assert_array_equal(out[:,order].sum(1),base[:,order].sum(1))
    assert stat['pairs']==2 and stat['lists']==2
    assert not np.any((out!=base)&(propose==base))
    print('PASS fixed cardinality, unpaired abstention, physical tie and exact subset of actions',flush=True)


def new_unit(args):
    root, item = args
    guard = bank.generation_guard()
    d,v = root.parts[-2:]
    target = bank.PAIRS[d][1]
    dest = OUT/'units'/d/v
    dest.mkdir(exist_ok=True,parents=True)
    source = Path(item['parent']['folder'])
    assert live.sha(source/'predictions_seal.json')==item['parent_sha']
    parent = dict(item['parent'],method='PARENT')
    previous = {t['method']:t for t in item['tasks']}
    reuse = [parent,previous['ONLINE'],dict(previous['ONLINE_AT_PARENT'],method='PROJECTION')]
    md = live.subset_metadata(target,v)
    obs = np.array(md['videos'][v]['observations'])
    frames = original.reference.frame_index(obs)
    base = original.reference.mask_from_seal(source,md)
    cut = obs[:,0]<=(max(frames)+min(frames))//2
    truncated = original.reference.frame_index(obs[cut])
    stats,tasks,deltas,hashes = {},[],{},{}
    for m in (*CHOICES,'ONLINE_AT_PARENT'):
        p = Path(previous[m]['folder'])
        assert not live.verify_predictions(p)['GT_open_attempts']
        hashes[m] = live.sha(p/'predictions_seal.json')
        z = original.reference.mask_from_seal(p,md)
        if m=='ONLINE_AT_PARENT':
            stats['external_projection'] = dict(changed=int((z!=base).sum()),
                               outside_natural=int(((z!=base)&(deltas['ONLINE']==base)).sum()))
            continue
        y,stats['PAIRED_'+m] = paired(base,z,obs,frames)
        prefix,_ = paired(base[:,cut],z[:,cut],obs[cut],truncated)
        np.testing.assert_array_equal(y[:,cut],prefix)
        assert not np.any((y!=base)&(z==base))
        deltas['PAIRED_'+m] = y
        if m=='ONLINE':
            deltas['ONLINE'] = z
            deltas['RETAIN_ONLY'] = z|base
            deltas['REJECT_ONLY'] = z&base
    for m in NEW:
        p = dest/m
        live.seal_mask(p,md,deltas[m].ravel(),target=target,model=bank.PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        tasks.append(dict(pair=d,video=v,method=m,folder=str(p)))
    assert not guard
    bank.atomic_json(dest/'sealed.json',dict(gt=0,tasks=tasks,reuse=reuse,inputs=hashes,
                     stats=stats,paid=item['paid'],queries=item['queries'],source_sha=live.sha(root/'sealed.json')))
    return str(dest),live.sha(dest/'sealed.json')


def generate():
    started = perf_counter()
    guard = bank.generation_guard()
    src = original.OUT/'before_GT.json'
    original_seal = bank.read(src)
    assert not original_seal['gt']
    cases=[]
    for name,h in original_seal['units'].items():
        root = Path(name)
        f = root/'sealed.json'
        assert live.sha(f)==h
        cases.append((root,bank.read(f)))
    with ProcessPoolExecutor(12) as pool:
        valid = dict(pool.map(new_unit,cases))
    rows = [bank.read(Path(p)/'sealed.json') for p in valid]
    assert len(rows)==148 and not guard
    assert sum(a['paid'] for a in rows)==14038 and sum(a['queries'] for a in rows)==3506
    all_tasks = [t for r in rows for t in r['tasks']]
    assert len(all_tasks)==888
    bank.atomic_json(OUT/'before_GT.json',dict(units=valid,tasks=all_tasks,original=live.sha(src),
                         gt=0,paid=14038,seconds=perf_counter()-started))
    print('888 opposite-action predictions sealed',flush=True)


def evaluate_unit(entry):
    from scripts.a800_face_proxy_risk import truth
    d,t,v,item = entry
    md = live.subset_metadata(t,v)
    y = truth(md,t,v)
    tasks = {q['method']:q for q in item['tasks']+item['reuse']}
    base = original.reference.mask_from_seal(Path(tasks['PARENT']['folder']),md)
    counts = defaultdict(Counter)
    for m in MODES[1:]:
        root = Path(tasks[m]['folder'])
        if m in ('ONLINE','PROJECTION'):
            mode = 'ONLINE' if m=='ONLINE' else 'ONLINE_AT_PARENT'
            assert live.sha(root/'predictions_seal.json')==item['inputs'][mode]
        z = original.reference.mask_from_seal(root,md)
        a,b = z&~base,base&~z
        n = counts[m]
        n.update(recovered=int((a&y).sum()),incorrect_added=int((a&~y).sum()),
                 correct_withheld=int((b&y).sum()),incorrect_withheld=int((b&~y).sum()))
    for m,stats in item['stats'].items():
        counts[m].update(stats)
    key = live.recording(v) if t=='SportsMOT' else v
    return d,key,tasks,np.stack([live.official([tasks[m]]) for m in MODES]),counts


def evaluate():
    started = perf_counter()
    src=OUT/'before_GT.json'
    seal=bank.read(src)
    assert seal['gt']==0
    info = live.official_part(src,OUT/'official.json')['official']
    tasks = []
    for folder,h in seal['units'].items():
        p = Path(folder)
        d,v = p.parts[-2:]
        f = p/'sealed.json'
        assert live.sha(f)==h
        tasks.append((d,bank.PAIRS[d][1],v,bank.read(f)))
    by=defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for d,*a in pool.map(evaluate_unit,tasks):
            by[d].append(a)
    contrasts=[(m,'PARENT') for m in MODES[1:]]+[
        ('PAIRED_ONLINE','PAIRED_TIME'),('PAIRED_ONLINE','PAIRED_VISUAL'),
        ('PAIRED_ONLINE','PAIRED_SHAM'),('PAIRED_ONLINE','PROJECTION')]
    result,draws={},defaultdict(list)
    for d,data in sorted(by.items()):
        group,method=defaultdict(list),defaultdict(list)
        stats=defaultdict(Counter)
        for video,tasks,rows,a in data:
            group[video].append(rows)
            for m,t in tasks.items():
                method[m].append(t)
            for label,z in a.items():
                stats[label].update(z)
        values=np.stack([sum(z) for z in group.values()])
        point=live.hota(values.sum(0))
        official={m:live.metrics(method[m]) for m in MODES}
        error=float(np.max(np.abs(point-np.array([official[m]['HOTA'] for m in MODES]))))
        assert error<=1e-10
        assert all(official[m]['rows']==official['PARENT']['rows'] for m in PAIRED)
        k=len(values)
        rng=np.random.RandomState(0)
        boot=live.hota(values[rng.randint(k,size=(2000,k))].sum(1))
        effects={}
        for a,b in contrasts:
            i,j=map(MODES.index,(a,b))
            delta=boot[:,i]-boot[:,j]
            key=a+'-'+b
            effects[key]=dict(point=float(point[i]-point[j]),
                  interval=np.quantile(delta,[.025,.975]).tolist() if k>4 else None)
            draws[key].append(delta)
        result[d]=dict(metrics=official,effects=effects,counts=stats,error=error,clusters=k)
    macro={m:float(np.mean([x['metrics'][m]['HOTA'] for x in result.values()])) for m in MODES}
    pairs={k:dict(point=float(np.mean([e['effects'][k]['point'] for e in result.values()])),
         interval=np.quantile(np.mean(z,axis=0),[.025,.975]).tolist()) for k,z in draws.items()}
    z=pairs['PAIRED_ONLINE-PARENT']
    signs=sum(x['effects']['PAIRED_ONLINE-PARENT']['point']>0 for x in result.values())
    promote=z['point']>=.3 and z['interval'][0]>0 and signs>=4 and macro['PAIRED_ONLINE']>max(macro[m] for m in PAIRED[:-1])
    bank.atomic_json(bank.PUBLIC/(OUT.name+'.json'),dict(macro=macro,effects=pairs,directions=result,
        positive=signs,promote=bool(promote),generation=seal['seconds'],evaluation=perf_counter()-started,
        gt=0,teacher_new=0,paid=14038,seal=live.sha(src),official=info))
    print(macro,z,signs,promote,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['contract','generate','evaluate'])
    globals()[parser.parse_args().step]()
