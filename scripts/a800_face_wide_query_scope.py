"""Seal wider same-fixation query plans before offline coverage checks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_packed_clock_full as clock
from scripts import a800_face_packed_clock_reach as reach

NAME = 'face_shared_query_tree_20261204'
OUT = Path('/dev/shm')/NAME
PROTOCOL = clock.PUBLIC/(NAME+'_PROTOCOL.md')
LIMITS = (16,64)
PILOT = {('C1','dancetrack0004'), ('C3','v_00HRwkvvjtQ_c001')}
read, write, sha = clock.read, clock.write, clock.sha


def probe_slots(n):
    return sorted({(2*i+1)*n//16 for i in range(8)}) if n else []


def plan_unit(item):
    guard = clock.gaze.generation_guard()
    (_, _, prior, z) = reach.inputs(*item)
    d,v,_,target,md,obs,base,raw = clock.archive.bank(z['unit'])
    texts = [q['query_text'] for q in md['episodes']]
    names = [q['expression_id'] for q in md['episodes']]
    typed = clock.KINDS.typed_candidates(md['videos'][v])[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    book = z['paid']
    earlier = obs[:,0]<=prior['mid']
    archived_prefix = [entry for entry in book if entry[0]<=prior['mid']]
    active = d in ('C2','C5') or (d,v) in PILOT
    output = {}
    for n in LIMITS:
        options = clock.shortlist(obs,raw,base,book,texts,names,target,typed,max_queries=n)
        prefix = clock.shortlist(obs[earlier],raw[:,earlier],base[:,earlier],archived_prefix,
                                 texts,names,target,typed[earlier],max_queries=n)
        assert prefix == options[:len(archived_prefix)]
        visits = [
            dict(t=t,q=q,track=k,probabilities=[[other,None,None] for other,*_ in extra])
            for (t,q,k,*_),extra in zip(book,options,strict=True) if extra
        ]
        mask = reach.support(obs,base.shape,book,visits,clock.archive.FPS[target])
        folder = OUT/f'W{n}'/'support'/d/v
        folder.mkdir(parents=True,exist_ok=True)
        bits = folder/'mask.npz'
        np.savez_compressed(bits,shape=base.shape,bits=np.packbits(mask.ravel()))
        address = folder/'addresses.json'
        slots = [i for i,opts in enumerate(options) if opts]
        write(address,[[i,[o[0] for o in options[i]]] for i in slots])
        sample = {str(i):[o[0] for o in options[i]] for i in probe_slots(len(book))} if active else {}
        output[n] = folder/'unit.json'
        assert not guard
        write(output[n],dict(source=item, data=sha(bits),address=sha(address),count=int(mask.sum()),
                            key=f'{d}/{v}',sample=sample,planned=sum(map(len,options)),calls=prior['calls'],
                            tokens=prior['tokens'],queries=prior['queries'],GT_open_attempts=0))
    return {n:(str(p),sha(p)) for n,p in output.items()}


def prepare():
    guard = clock.gaze.generation_guard()
    clock.contract()
    assert probe_slots(0)==[] and probe_slots(4)==[0,1,2,3] and probe_slots(16)==list(range(1,16,2))
    start = perf_counter()
    pred = clock.OUT/'before_GT.json'
    evidence = clock.OUT/'evidence_seal.json'
    seal = read(evidence)
    assert read(pred)['sources'][str(evidence)]==sha(evidence) and not seal['GT_open_attempts'] and seal['passed']
    with ProcessPoolExecutor(12) as pool:
        all_units = list(pool.map(plan_unit,seal['units'].items()))
    assert len(all_units)==148 and not guard
    for n in LIMITS:
        units = dict(row[n] for row in all_units)
        stats = defaultdict(Counter)
        pilot = {}
        for f,h in units.items():
            row = read(Path(f))
            d,_ = row['key'].split('/')
            stats[d].update({k:row[k] for k in ('planned','tokens','calls','queries','count')})
            if row['sample']:
                pilot[f] = h
        totals = [sum(c[k] for c in stats.values()) for k in ('calls','tokens','queries')]
        assert totals==[14038,2422554,3506] and len(pilot)==10
        write(OUT/f'W{n}'/'scope.json',dict(units=units,protocol=sha(PROTOCOL),generation=sha(pred),
                  totals=stats,pilot=pilot,seconds=perf_counter()-start,GT_open_attempts=0))
        print('WIDE CAUSAL SCOPE SEALED',n,dict(stats),flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('prepare','oracle','evaluate'))
    cli.add_argument('--cap',type=int,choices=LIMITS)
    args = cli.parse_args()
    if args.stage=='prepare':
        prepare()
    else:
        assert args.cap is not None
        reach.NAME = f'{NAME}_W{args.cap}_REACH'
        reach.ROOT,reach.PROTOCOL = OUT/f'W{args.cap}',PROTOCOL
        if args.stage=='oracle':
            reach.oracle()
        else:
            reach.evaluate(title=f'同一中央凹观察每次至多增加 {args.cap} 句的理想容量',
                           observation='新增查询计划的地址')
