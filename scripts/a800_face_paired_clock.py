"""Measure actual causal two-answer opportunity on the full adopted RMOT clock."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_presence_review as review
from scripts.a800_face_track_allocation import cohort

bank = review.bank
NAME = 'face_paired_clock_20261202'
OUT = review.OUT.parent/NAME


def schedule(actions,by_frame,expressions,bits,probe_frames):
    """Original batch times and view labels, with no reassignment of future slots."""
    released = defaultdict(list)
    queried = defaultdict(set)
    rows = []
    for r in actions:
        t = int(r['frame_id'])
        assert max(r['causal_frames'])<=t
        released[t].append(r)
    for t,batch in sorted(released.items()):
        views = Counter(x['view'] for x in batch)
        for x in batch:
            queried[x['query_id']].add(int(x['track_id']))
        indexes,ids = by_frame[t]
        opportunities = []
        for q,i in expressions.items():
            newest = [j for j,tr in zip(indexes,ids,strict=True) if tr not in queried[q]]
            if newest:
                flags = bits[i,newest]
                opportunities.append((len(newest),int(flags.sum())))
        n = sum(c for c,_ in opportunities)
        # All opportunities have a distinct (query,track) key. Cross-query is allowed.
        feasible = min(len(batch)//2,n//2)
        same_query = min(len(batch)//2,sum(a//2 for a,_ in opportunities))
        swaps = min(len(batch)//2,sum(min(a-b,b) for a,b in opportunities))
        equal_view = min(sum(c//2 for c in views.values()),n//2)
        crop = min(views['CROP']//2,n//2)
        rows.append(dict(frame=t,slots=len(batch),pairs=feasible,same_query_pairs=same_query,
            swap_pairs=swaps,equal_view_pairs=equal_view,crop_view_pairs=crop,eligible=n,
            views=dict(views),in_probe=t in probe_frames))
    return rows


def contract():
    b = np.array([[True, False, True],[False,True,False]])
    a1 = dict(frame_id=1,causal_frames=[1],query_id='red',track_id=3,view='CROP')
    a2 = dict(frame_id=1,causal_frames=[1],query_id='plain',track_id=3,view='CLIP')
    a3 = dict(frame_id=2,causal_frames=[2],query_id='red',track_id=1,view='CROP')
    args = ({1:([0,1,2],[1,2,3]),2:([0,1,2],[1,2,3])},{'red':0,'plain':1},b,{1})
    r = schedule([a1,a2,a3],*args)
    assert r[0]['pairs']==r[0]['swap_pairs']==1 and r[0]['equal_view_pairs']==0
    assert r[1]['eligible']==3 and r[1]['pairs']==0
    assert schedule([a1,a2],*args)==r[:1]
    print('verified distinct candidate addresses, strict prefix and view-labelled slot capacity')


def unit(job):
    guard = bank.generation_guard()
    case,pin,probe = job
    d,v,t = case['pair'],case['evaluated_video'],case['target']
    assert (d,v)==(pin['direction'],pin['video']) and not pin['GT_open_attempts']
    text = Path(case['temporal_queries'])
    assert bank.file_sha(text)==case['temporal_queries_sha256']
    journal = Path(pin['journal'])
    assert bank.file_sha(journal)==pin['journal_sha']
    parent = pin['parent']
    assert bank.file_sha(Path(parent['folder'])/'predictions_seal.json')==pin['parent_sha']
    _,_,_,qids,obs,bits,cols,_ = review.clock.load_unit(d,v,parent)
    queries = {r['query_id']:r['query_text'] for r in bank.read(text)['queries']}
    assert set(qids)==set(queries)
    regions = {q:i for q,i in qids.items() if bank.atoms(queries[q])}
    by_frame = {f:(inds,obs[inds,1].tolist()) for f,inds in cols.items()}
    actions = bank.read(journal)
    assert len(actions)==pin['calls']
    assert all(a['query_id'] in qids for a in actions)
    full = schedule(actions,by_frame,regions,bits,probe)
    cut = len(full)//2
    if cut:
        mid = full[cut-1]['frame']
        prefix = [a for a in actions if int(a['frame_id'])<=mid]
        assert schedule(prefix,by_frame,regions,bits,probe)==full[:cut]
    assert not guard and sum(r['slots'] for r in full)==len(actions)
    return dict(direction=d,target=t,video=v,slots=len(actions),queries=len(qids),supported=len(regions),
                parent=pin['parent_sha'],journal=pin['journal_sha'],prefix_checks=int(bool(cut)),
                GT_open_attempts=0,frames=full)


def generate():
    guard = bank.generation_guard()
    start = perf_counter()
    parent,clock_sha = review.pins()
    src = bank.OUT/'plan.json'
    prior = bank.read(bank.OUT/'before_GT.json')
    assert bank.file_sha(src)==prior['files'][str(src)]
    times = defaultdict(set)
    for row in bank.read(src)['frames']:
        times[row['target'],row['video']].add(row['t'])
    units = cohort('full')
    jobs = [(c,parent[c['pair'],c['evaluated_video']],times[c['target'],c['evaluated_video']]) for c in units]
    with ProcessPoolExecutor(8) as pool:
        scored = list(pool.map(unit,jobs))
    assert len(scored)==148 and sum(u['queries'] for u in scored)==3506 and sum(u['slots'] for u in scored)==14038
    assert not guard
    dirs = defaultdict(Counter)
    for u in scored:
        a = dirs[u['direction']]
        a.update(videos=1,slots=u['slots'],episodes=u['queries'],supported=u['supported'],
                 released_frames=len(u['frames']))
        for f in u['frames']:
            for k in ('pairs','swap_pairs','same_query_pairs','equal_view_pairs','crop_view_pairs'):
                a[k] += f[k]
                if not f['in_probe']:
                    a[k+'_unseen_frame'] += f[k]
                if not times[u['target'],u['video']]:
                    a[k+'_unseen_video'] += f[k]
            a['original_CROP'] += f['views'].get('CROP',0)
            if f['slots']>=2 and f['eligible']<2:
                a['multi_slot_no_eligible_pair']+=1
    OUT.mkdir(exist_ok=True,parents=True)
    dest = OUT/'full.json'
    bank.atomic_json(dest,scored)
    result = dict(directions=dirs,prefix_checks=sum(u['prefix_checks'] for u in scored),
                units=148,slots=14038,clock_sha=clock_sha,probes_sha=bank.file_sha(src),
                full=str(dest),sha=bank.file_sha(dest),GT_open_attempts=len(guard),
                new_teacher=0,new_GPU=0,wall=perf_counter()-start)
    bank.atomic_json(bank.PUBLIC/(NAME+'.json'),result)
    print(dict(dirs),flush=True)


if __name__=='__main__':
    ap = ArgumentParser()
    ap.add_argument('command',choices=['contract','generate'])
    globals()[ap.parse_args().command]()
