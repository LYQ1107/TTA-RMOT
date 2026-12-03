"""Freeze a complete inventory of route-equivalent counterfactual teacher slots."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_active_witness_clock as clock
from scripts import a800_face_residual_retrieval as retrieval
from scripts.a800_face_measurement_tables import table

NAME = 'face_residual_paid_support_20261203'
OUT = retrieval.OUT.with_name(NAME)
gaze, read, sha, write = retrieval.gaze, retrieval.read, retrieval.sha, retrieval.write


def route(row):
    view = row['view']
    return view,classify_semantic_cortical_route(row['query_text'],view)[0]


def nominate(obs, shortlist, queries, book, cutoff):
    addresses = {q['query_id']: i for i,q in enumerate(queries)}
    kinds = [route(q) for q in queries]
    slots = defaultdict(list)
    for i,row in enumerate(book):
        f = row['frame_id']
        if f <= cutoff:
            slots[f].append((i,addresses[row['query_id']],row['track_id'],route(row)))
    choices = defaultdict(list)
    for q,i,_,_,j in shortlist:
        a,t = map(int,obs[i])
        b,k = map(int,obs[j])
        assert a==b
        if i!=j and a<=cutoff:
            choices[a].append((int(q),t,k))
    count = Counter()
    previously_paid = set()
    taken = set()
    times = Counter()
    chosen = []
    for f,donors in sorted(slots.items()):
        count['clock_frames'] += 1
        batch = {(q,tr) for _,q,tr,_ in donors}
        compatible = []
        for q,a,b in choices[f]:
            if (q,a) in previously_paid or (q,b) in previously_paid or (q,a) in batch or (q,b) in batch:
                continue
            routes = [(i,j) for i,j,_,key in donors if key==kinds[q]]
            if not routes:
                continue
            strict = [i for i,j in routes if j==q]
            count['compatible_pairs'] += 1
            count['same_query_pairs'] += bool(strict)
            key = q,*sorted((a,b))
            if key in taken:
                continue
            donor = strict[0] if strict else routes[0][0]
            stable = sha256(f"{f}/{queries[q]['query_id']}/{a}/{b}".encode()).digest()
            compatible.append((not strict,times[q],stable,q,a,b,donor,key))
        previously_paid.update(batch)
        if not compatible:
            continue
        count['operable_frames'] += 1
        if len(chosen)==8:
            continue
        cross,_,_,q,a,b,slot,key = min(compatible)
        taken.add(key)
        times[q] += 1
        view,family = kinds[q]
        chosen.append(dict(frame=f,query=queries[q],candidate_ids=[a,b],cost_donor=slot,
                           same_query=not cross,view=view,route=family))
        count[f'route_{family}'] += 1
        count['selected_same_query'] += not cross
    return chosen,dict(count,selected=len(chosen))


def contract():
    q = [dict(query_id=k,query_text=k,view='CROP') for k in ('red shirt','blue shirt')]
    obs = np.array([(f,i) for f in (0,1,2) for i in (1,2,3)])
    shortlist = np.array([[0,0,0,0,1],[1,3,3,3,4],[0,6,6,6,7]])
    book = [dict(q[j],frame_id=t,track_id=i) for t,j,i in [(0,0,3),(1,0,3),(2,1,3)]]
    result,count = nominate(obs,shortlist,q,book,2)
    assert count['selected_same_query']==1 and len(result)==2
    assert result[0]['same_query'] and not result[1]['same_query']
    assert nominate(obs,shortlist,q,book,1)[0]==result
    print('PASS causal address priority, fixed-route cross-query comparison and pair deduplication',flush=True)


def worker(item):
    origin,pin,clock_ref = item
    guard = gaze.generation_guard()
    p = Path(origin)
    reference = read(p)
    assert sha(p)==pin and not reference['GT_open_attempts']
    task = reference['prior']['task']
    d,v = task['pair'],task['video']
    spec = clock_ref['case']
    for path,h in clock_ref['inputs'].items():
        assert sha(Path(path))==h
    q = read(Path(spec['temporal_queries']))['queries']
    book = read(Path(clock_ref['book']))
    paid = Path(reference['paid_path'])
    assert sha(paid)==reference['paid_sha']
    baseline = read(paid)['paid']
    assert len(baseline)==len(book)==reference['prior']['calls']
    ids = {row['query_id']:i for i,row in enumerate(q)}
    assert all(list(prior[:3])==[r['frame_id'],ids[r['query_id']],r['track_id']]
               and max(r['causal_frames'])<=r['frame_id'] for prior,r in zip(baseline,book,strict=True))
    md = gaze.subset_metadata(spec['target'],v)
    assert list(ids)==[e['expression_id'] for e in md['episodes']]
    obs = np.asarray(md['videos'][v]['observations'])
    short = p.with_name('shortlist.npz')
    assert sha(short)==reference['files']['shortlist.npz']
    with np.load(short) as blob:
        shortlist = blob['rows']
    nominees,stats = nominate(obs,shortlist,q,book,int(obs[-1,0]))
    cut = int(reference['cut'])
    prefix,_ = nominate(obs,shortlist,q,book,cut)
    assert prefix==[row for row in nominees if row['frame']<=cut] and not guard
    path = OUT/d/(v+'.json')
    write(path,dict(direction=d,video=v,target=spec['target'],clock=clock_ref['book'],
                    sealed_plan={origin:pin,clock_ref['book']:sha(Path(clock_ref['book']))},
                    calls=len(book),tokens=reference['prior']['tokens'],queries=len(q),
                    nominees=nominees,stats=stats,GT_open_attempts=0))
    return str(path),sha(path)


def generate():
    start = perf_counter()
    contract()
    guard = gaze.generation_guard()
    r = retrieval.OUT/'before_GT.json'
    source = clock.OUT/'full_inventory.json'
    manifest,inventory = read(r),read(source)
    assert not manifest['GT_open_attempts'] and not inventory['GT_open_attempts']
    lookup = {(x['case']['pair'],x['case']['evaluated_video']):x for x in inventory['rows']}
    jobs = [(f,p,lookup[tuple(Path(f).parts[-3:-1])]) for f,p in manifest['units'].items()]
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(worker,jobs))
    totals = defaultdict(Counter)
    for f,h in units.items():
        p = Path(f)
        assert sha(p)==h
        z = read(p)
        assert not z['GT_open_attempts']
        totals[z['direction']].update(z['stats'])
        totals[z['direction']].update(queries=z['queries'],videos=1,original_calls=z['calls'],
                                      original_tokens=z['tokens'],videos_with_proposals=bool(z['nominees']))
    assert len(units)==148 and sum(z['queries'] for z in totals.values())==3506 and not guard
    assert sum(z['original_calls'] for z in totals.values())==14038
    elapsed = perf_counter()-start
    before = OUT/'before_GT.json'
    write(before,dict(units=units,parents={str(p):sha(p) for p in (r,source)},totals=dict(totals),
                      seconds=elapsed,GT_open_attempts=0))
    result = dict(totals=dict(totals),seal=sha(before),GT_open_attempts=0,new_calls=0,seconds=elapsed)
    write(retrieval.PUBLIC/(NAME+'.json'),result)
    fields = ('videos','queries','original_calls','clock_frames','compatible_pairs','same_query_pairs',
              'operable_frames','selected','selected_same_query','videos_with_proposals')
    columns = ['方向','视频','查询','原付费槽','付费帧','同路由候选对','同原句候选对',
               '可提名帧','去重后提名','其中同原句','有提名的视频']
    doc = ['# 冻结 PCD 榜外提名的真实预算支持',
           '148 个方向–视频，3,506 条表达，固定已付费帧、原视路与相同原始看法。全体名单按时间前缀逐位复核。',
           table(columns,[[d,*[q[k] for k in fields]] for d,q in sorted(totals.items())]),
           f'CPU {elapsed:.2f} 秒，GT 打开 0 次，未新增任何 Qwen 调用。表中候选对尚待逐对真实视觉费用校验。',
           f'[事前规程]({NAME}_PROTOCOL.md) · [完整分路统计与清单 SHA]({NAME}.json)']
    (retrieval.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('SEALED',dict(totals),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate'))
    globals()[parser.parse_args().phase]()
