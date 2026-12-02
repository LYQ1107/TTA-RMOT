"""Fixed-count swaps using directly contrasted native appearance ranking."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from flex_uda.active.sibling_contrast import residual, rivals
from scripts import a800_face_sibling_contrast as parent_trial

live, bank = parent_trial.live, parent_trial.bank
OUT = parent_trial.OUT.parent/'face_sibling_boundary_20261202'
ARMS = ('RAW','CONTRAST','SHAM','REVERSAL')
MODES = ('PARENT',*ARMS)


def pick(score, eligible):
    rows, n, _ = score.shape
    option = np.where(eligible, score,-np.inf).reshape(rows,n*n)
    best = option.argmax(axis=1)
    happy = option[np.arange(rows),best] > 0
    return np.flatnonzero(happy),best[happy]//n,best[happy]%n


def replay(obs, source, parent, queries, peers, journal, frames):
    masks = {m:parent.copy() for m in ARMS}
    if not len(queries):
        return masks, {}
    records = defaultdict(list)
    asked = set()
    for frame,cols in frames.items():
        asked.update((q,track) for q,track,_ in journal.get(frame,()))
        signed = parent[np.ix_(queries,cols)]
        unasked = np.array([[(q,i) not in asked for i in obs[cols,1]] for q in queries],bool)
        allowed = (unasked & ~signed)[:,:,None] & (unasked & signed)[:,None,:]
        if not allowed.any():
            continue
        native = source[:,cols]
        remove = residual(native,peers)
        order = np.argsort(obs[cols,1],kind='stable')
        offsets = np.empty(len(cols),int)
        offsets[order] = np.roll(order,1)
        base = native[queries]
        cor = base-remove
        sham = base-remove[:,offsets]
        raw_gap = base[:,:,None]-base[:,None,:]
        cor_gap = cor[:,:,None]-cor[:,None,:]
        sham_gap = sham[:,:,None]-sham[:,None,:]
        for m,score,legal in zip(ARMS,(raw_gap,cor_gap,sham_gap,cor_gap),
                 (allowed,allowed,allowed,allowed&(raw_gap<=0)),strict=True):
            q,ad,dr = pick(score,legal)
            row,add,drop = queries[q],cols[ad],cols[dr]
            masks[m][row,add]=True
            masks[m][row,drop]=False
            records[m].extend(zip(row.tolist(),add.tolist(),drop.tolist(),strict=True))
    return masks,dict(records)


def contract():
    obs = np.array([[1,2],[1,4],[2,2],[2,4]])
    parent = np.array([[True,False,True,False],[False,True,False,True]])
    native = np.array([[.7,.6,.7,.6],[.7,-.8,.7,-.8]])
    q = np.array([0])
    journal={2:[(0,2,.94)]}
    masks,edits = replay(obs,native,parent,q,[[[1]]],journal,parent_trial.frame_index(obs))
    assert edits.get('RAW',[])==[] and edits['REVERSAL']==[(0,1,0)]
    for y in masks.values():
        for cols in ([0,1],[2,3]):
            np.testing.assert_array_equal(y[:,cols].sum(1),parent[:,cols].sum(1))
        assert y[0,2]
    np.testing.assert_array_equal(masks['SHAM'],parent)
    empty,_ = replay(obs,native,parent,np.array([],int),[],journal,parent_trial.frame_index(obs))
    np.testing.assert_array_equal(empty['REVERSAL'],parent)
    print('PASS reversal, wrong-ID, fixed count and protected direct paid choice',flush=True)


def generate_unit(job):
    start = perf_counter()
    guard = bank.generation_guard()
    c, past = job
    d,t,v = (c[k] for k in ('pair','target','evaluated_video'))
    root = OUT/'units'/d/v
    root.mkdir(exist_ok=True,parents=True)
    md = live.subset_metadata(t,v)
    text = Path(c['temporal_queries'])
    jf = Path(past['journal_path'])
    assert live.sha(text)==past['text'] and live.sha(jf)==past['journal']
    rows = bank.read(text)['queries']
    assert [q['query_id'] for q in rows]==[q['expression_id'] for q in md['episodes']]
    q, peers, families = rivals([r['query_text'] for r in rows])
    q = q[families==0]
    peers = [a for a,g in zip(peers,families,strict=True) if g==0]
    parent_path = Path(past['parent']['folder'])
    assert live.sha(parent_path/'predictions_seal.json')==past['parent_sha']
    parent = parent_trial.mask_from_seal(parent_path,md)
    scores = parent_trial.native_scores(d,v,md)
    obs = np.array(md['videos'][v]['observations'])
    frames = parent_trial.frame_index(obs)
    code = {r['query_id']:i for i,r in enumerate(rows)}
    journal = defaultdict(list)
    for row in bank.read(jf):
        frame = row['frame_id']
        assert max(row['causal_frames'])<=frame
        journal[frame].append((code[row['query_id']],row['track_id'],row['probability']))
    outputs,edits = replay(obs,scores,parent,q,peers,journal,frames)
    cutoff = (max(frames)+min(frames))//2
    take = obs[:,0]<=cutoff
    short, short_swaps = replay(obs[take],scores[:,take],parent[:,take],q,peers,
          {f:item for f,item in journal.items() if f<=cutoff},parent_trial.frame_index(obs[take]))
    index = np.flatnonzero(take)
    for m in ARMS:
        np.testing.assert_array_equal(outputs[m][:,take],short[m])
        assert [(k,int(index[i]),int(index[j])) for k,i,j in short_swaps.get(m,())]==[
            (k,i,j) for k,i,j in edits.get(m,()) if take[i]]
    swaps = root/'swaps.json'
    bank.atomic_json(swaps,edits)
    tasks = []
    for m,z in outputs.items():
        assert np.count_nonzero(z!=parent)==2*len(edits.get(m,()))
        folder = root/m
        live.seal_mask(folder,md,z.ravel(),target=t,model=bank.PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        tasks.append(dict(pair=d,video=v,method=m,folder=str(folder)))
    assert not guard
    bank.atomic_json(root/'sealed.json',dict(gt=0,tasks=tasks,parent=past['parent'],parent_sha=past['parent_sha'],
       swaps=live.sha(swaps),support=int(len(q)),paid=sum(map(len,journal.values())),queries=len(rows),
       elapsed=perf_counter()-start))
    return str(root),live.sha(root/'sealed.json')


def generate():
    began = perf_counter()
    guard = bank.generation_guard()
    source = parent_trial.OUT/'before_GT.json'
    prior = bank.read(source)
    assert not prior['gt'] and prior['paid']==14038
    assert all(live.sha(r['path'])==r['sha'] for r in prior['sources'].values())
    clock,sha = parent_trial.pins()
    assert sha==prior['clock']
    saved = {}
    for path,expected in prior['units'].items():
        root = Path(path)
        assert live.sha(root/'sealed.json')==expected
        d,v=root.parts[-2:]
        r = bank.read(root/'sealed.json')
        j = clock[d,v]
        assert r['journal']==j['journal_sha'] and r['parent_sha']==j['parent_sha']
        saved[d,v] = dict(r,journal_path=j['journal'])
    cases = live.cohort('full')
    with ProcessPoolExecutor(12) as pool:
        hashes = dict(pool.map(generate_unit,[(c,saved[c['pair'],c['evaluated_video']]) for c in cases]))
    units = [bank.read(Path(f)/'sealed.json') for f in hashes]
    tasks = [t for p in units for t in p['tasks']]
    assert len(tasks)==592 and len(hashes)==148 and not guard
    assert sum(x['paid'] for x in units)==14038 and sum(x['queries'] for x in units)==3506
    bank.atomic_json(OUT/'before_GT.json',dict(gt=0,tasks=tasks,units=hashes,seconds=perf_counter()-began,
                     original=live.sha(source),paid=14038))
    print('592 complete prediction sets sealed',flush=True)


def per_unit(job):
    from scripts.a800_face_proxy_risk import truth
    d,v,root,r = job
    assert live.sha(root/'swaps.json')==r['swaps']
    swaps = bank.read(root/'swaps.json')
    target = bank.PAIRS[d][1]
    md = live.subset_metadata(target,v)
    y = truth(md,target,v)
    stats = defaultdict(Counter)
    ref = Path(r['parent']['folder'])
    assert live.sha(ref/'predictions_seal.json')==r['parent_sha']
    tasks = {z['method']:z for z in r['tasks']} | {'PARENT':dict(r['parent'],method='PARENT')}
    for m in ARMS:
        if not swaps.get(m):
            continue
        q,a,b = np.asarray(swaps[m],int).T
        up,down = y[q,a],y[q,b]
        stats[m].update(swaps=len(q),recovered=int((up&~down).sum()),lost=int((down&~up).sum()),
                        both_positive=int((up&down).sum()),both_negative=int((~up&~down).sum()))
    key = live.recording(v) if target=='SportsMOT' else v
    return d,key,tasks,np.stack([live.official([tasks[m]]) for m in MODES]),stats,r['support']


def evaluate():
    start = perf_counter()
    path = OUT/'before_GT.json'
    proved = bank.read(path)
    assert not proved['gt']
    live.official_part(path,OUT/'official.json')
    jobs = []
    for name,h in proved['units'].items():
        root = Path(name)
        assert live.sha(root/'sealed.json')==h
        d,v = root.parts[-2:]
        jobs.append((d,v,root,bank.read(root/'sealed.json')))
    rows=defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for d,*e in pool.map(per_unit,jobs):
            rows[d].append(e)
    results,draws = {},defaultdict(list)
    contrasts = [(m,'PARENT') for m in ARMS]+[('CONTRAST','RAW'),('REVERSAL','RAW'),('REVERSAL','SHAM')]
    for d,res in sorted(rows.items()):
        groups,tasks = defaultdict(list),defaultdict(list)
        stats = defaultdict(Counter)
        for k,arms,stat,edits,_ in res:
            groups[k].append(stat)
            for m in MODES:
                tasks[m].append(arms[m])
            for m,z in edits.items():
                stats[m].update(z)
        by_group = np.stack([sum(a) for a in groups.values()])
        point = live.hota(by_group.sum(0))
        n = len(by_group)
        rng = np.random.RandomState(0)
        boot = live.hota(by_group[rng.randint(n,size=(2000,n))].sum(1))
        metric = {m:live.metrics(tasks[m]) for m in MODES}
        error = float(np.max(np.abs(point-np.array([metric[m]['HOTA'] for m in MODES]))))
        assert error<=1e-10 and len({m['rows'] for m in metric.values()})==1
        effects = {}
        for a,b in contrasts:
            i,j = map(MODES.index,(a,b))
            delta = boot[:,i]-boot[:,j]
            tag = a+'-'+b
            draws[tag].append(delta)
            effects[tag] = dict(point=float(point[i]-point[j]),
                ci95=np.quantile(delta,[.025,.975]).tolist() if n>4 else None)
        results[d]=dict(metrics=metric,effects=effects,swaps=stats,clusters=n,
                        scope=sum(z[-1] for z in res),reproduction=error)
    points = {m:float(np.mean([r['metrics'][m]['HOTA'] for r in results.values()])) for m in MODES}
    effects = {k:dict(point=float(np.mean([r['effects'][k]['point'] for r in results.values()])),
        ci95=np.quantile(np.mean(z,axis=0),[.025,.975]).tolist()) for k,z in draws.items()}
    main = effects['REVERSAL-PARENT']
    signs = sum(x['effects']['REVERSAL-PARENT']['point']>0 for x in results.values())
    promote = main['point']>=.3 and main['ci95'][0]>0 and signs>=4 and points['REVERSAL']>max(points['RAW'],points['SHAM'])
    bank.atomic_json(bank.PUBLIC/(OUT.name+'.json'),dict(mean=points,contrasts=effects,directions=results,
        positive=signs,promote=bool(promote),new_teacher_calls=0,original_paid=proved['paid'],
        generation_GT_opens=0,generation=proved['seconds'],evaluation=perf_counter()-start,seal=live.sha(path)))
    print(points,main,signs,promote,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['contract','generate','evaluate'])
    globals()[parser.parse_args().step]()
