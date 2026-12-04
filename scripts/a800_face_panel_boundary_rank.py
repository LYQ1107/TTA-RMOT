"""Apply sealed within-panel relative evidence without changing referring counts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from scripts import a800_face_branched_region_replay as original
from scripts import a800_face_same_object_conflict as common

NAME = 'face_panel_boundary_rank_20261204'
OUT = Path('/dev/shm') / NAME
PUBLIC, run = common.PUBLIC, common.run
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
read, write, sha, pinned, verified = common.read, common.write, common.sha, common.pinned, common.verified
FILTERS = ('RELATIVE', 'ABSOLUTE', 'REVERSE', 'FEEDBACK')
METHODS = (*FILTERS, 'RELATIVE_AT_ORIGINAL', 'ORIGINAL_AT_RELATIVE')
LIMIT = float(np.log(2.))


@dataclass(frozen=True)
class Edge:
    frame: int
    query: int
    tracks: tuple
    probability: tuple
    gap: float


def checked_edge(row):
    p = row['arms']['SMALL']
    assert p['visual'] == 96
    order = np.argsort(row['tracks'], kind='stable')
    q = np.asarray(p['p'])[order]
    diff = float(np.diff(logit(q.clip(1e-6,1-1e-6)))[0])
    return Edge(row['frame'], row['query'], tuple(row['tracks'][i] for i in order), tuple(q), diff)


def trusted(feedback, x, y):
    held = [values for k,values in feedback.items() if k not in (x,y)]
    if len(held)<4:
        return False, False
    gradient, energy = np.sum(held,axis=0)
    return True,bool(np.clip(gradient/(1.+energy),0.,1.)>.5)


def schedules(book, rows, ids):
    by_frame, observations = defaultdict(dict), defaultdict(list)
    panel = {(r['frame'],r['query'],r['focal']) for r in rows}
    for r in book:
        t,q,k = r['frame_id'],ids[r['query_id']],r['track_id']
        assert max(r['causal_frames'])<=t
        # The probability in a replaced visual slot is never read by the new policy.
        by_frame[t][q,k] = None if (t,q,k) in panel else r['probability']
    for r in rows:
        edge=checked_edge(r)
        observations[edge.frame].append(edge)
        assert (edge.query,r['focal']) in by_frame[edge.frame]
        assert by_frame[edge.frame][edge.query,r['focal']] is None
    return by_frame, observations


def moves(parent, frame, columns, locks, active, history, feedback, count, legal):
    candidates = {a: [] for a in FILTERS}
    for edge in active.values():
        q = edge.query
        a,b = edge.tracks
        if edge.frame >= frame or (q,a) in locks or (q,b) in locks:
            continue
        ia,ib = (columns[k] for k in (a,b))
        ma,mb = parent[q,ia],parent[q,ib]
        if ma == mb:
            continue
        count['boundary_frames'] += 1
        selected,new = (ia,ib) if ma else (ib,ia)
        if legal is not None:
            legal.append((int(frame),q,selected,new))
        direction = 1 if ma else -1
        delta = direction*edge.gap
        step = (-abs(delta),q,a,b,selected,new)
        if delta >= LIMIT:
            candidates['RELATIVE'].append(step)
            supported,allow = trusted(feedback,a,b)
            count['supported_edges'] += supported
            if allow:
                candidates['FEEDBACK'].append(step)
        if delta <= -LIMIT:
            candidates['REVERSE'].append(step)
        k = int(ma)
        if edge.probability[k] >= .9 and edge.probability[1-k] <= .1:
            candidates['ABSOLUTE'].append(step)
    for arm, available in candidates.items():
        touched=set()
        for _,q,a,b,selected,new in sorted(available):
            if (q,a) in touched or (q,b) in touched:
                continue
            touched.update(((q,a),(q,b)))
            history[arm][q,selected] = False
            history[arm][q,new] = True
            count[arm+'_swaps'] += 1


def stream(obs, margin, parent, paid, scheduled, ttl, legal=None):
    output = {arm: parent.copy() for arm in FILTERS}
    active, earlier_predictions, calibration = {}, {}, {}
    count=Counter()
    former = None
    for frame,ix in run.gaze.by_frame(obs).items():
        columns = {int(obs[i,1]):int(i) for i in ix}
        direct = paid.get(frame,{})
        if active:
            active = {key:e for key,e in active.items() if frame == former + 1
                      and frame-e.frame < ttl and all(k in columns for k in e.tracks)}
        previous_fits = {}
        for (q,k),value in direct.items():
            old=earlier_predictions.get((q,k))
            if old is not None and value is not None and k not in calibration:
                f,p,s,edge=old
                if frame==former+1 and f==former and edge in active:
                    fdelta = p-s
                    previous_fits[k]=(fdelta*(value-s),fdelta**2)
                    count['real_followup'] += 1
                    count['pair_brier_sum'] += (value-p)**2
                    count['source_brier_sum'] += (value-s)**2
        if direct:
            active={key:e for key,e in active.items() if not any((e.query,k) in direct for k in e.tracks)}
        for e in scheduled.get(frame,()):
            assert all(k in columns for k in e.tracks)
            active[(e.query,*e.tracks)] = e
            count['observations'] += 1
        if active:
            moves(parent,frame,columns,direct,active,output,calibration,count,legal)
        # Log the relative and source probabilities made at this frame. Targets
        # are only attached if a separately paid root arrives at a later frame.
        earlier_predictions = {}
        for key,e in sorted(active.items(),key=lambda row:(row[1].frame,row[0])):
            probabilities = (float(expit(-e.gap)),float(expit(e.gap)))
            for k,p in zip(e.tracks,probabilities,strict=True):
                if (e.query,k) not in direct:
                    earlier_predictions[e.query,k]=(frame,p,float(expit(margin[e.query,columns[k]])),key)
        calibration.update(previous_fits)
        former = frame
    return output,dict(count)


def root_lock(obs, shape, paid):
    result = np.zeros(shape,bool)
    columns = {tuple(k):i for i,k in enumerate(obs)}
    for t,rows in paid.items():
        for q,k in rows:
            result[q,columns[t,k]]=True
    return result


def with_projection(obs, margin, parent, historical, paid, scheduled, ttl):
    results, stats = stream(obs,margin,parent,paid,scheduled,ttl)
    lock=root_lock(obs,parent.shape,paid)
    shape = np.full(parent.shape,.5,dtype=np.float32)
    if np.array_equal(results['RELATIVE'],parent) and np.array_equal(historical,parent):
        results['RELATIVE_AT_ORIGINAL']=results['ORIGINAL_AT_RELATIVE']=parent
    else:
        relative_score=run.controls.wide_order(results['RELATIVE'],margin,shape,obs)
        original_score=run.controls.wide_order(historical,margin,shape,obs)
        results['RELATIVE_AT_ORIGINAL']=run.controls.project(relative_score,historical,lock,obs)
        results['ORIGINAL_AT_RELATIVE']=run.controls.project(original_score,parent,lock,obs)
    donors={a:historical if a=='RELATIVE_AT_ORIGINAL' else parent for a in results}
    for arm,answer in results.items():
        d=donors[arm]
        np.testing.assert_array_equal(answer[lock],d[lock])
        for ix in run.gaze.by_frame(obs).values():
            np.testing.assert_array_equal(answer[:,ix].sum(1),d[:,ix].sum(1))
    return results,stats


def contract():
    obs=np.array([[0,1],[0,2],[1,1],[1,2],[2,1],[2,2],[3,1],[4,1],[4,2]])
    parent=np.array([[True,False,True,False,True,False,True,True,False]])
    margin=np.zeros_like(parent,float)
    edge=Edge(0,0,(1,2),(.2,.8),3.)
    scheduled={0:[edge]}
    paid={0:{(0,1):None},2:{(0,2):.95}}
    results,stats=with_projection(obs,margin,parent,parent,paid,scheduled,10)
    assert stats['RELATIVE_swaps']==1 and stats['real_followup']==1
    assert not stats.get('ABSOLUTE_swaps') and not stats.get('FEEDBACK_swaps')
    assert results['RELATIVE'][0].tolist()==[True,False,False,True,True,False,True,True,False]
    assert trusted({i:(.5,.2) for i in range(5)},0,1)==(False,False)
    assert trusted({i:(.5,.2) for i in range(6)},0,1)==(True,True)
    print('PASS relative odds, protected fixed counts, continuity and leave-pair-out feedback',flush=True)


def load_unit(key,parent,panel_seals):
    d,v=key.split('/')
    source=original.probe.OUT/'answers'/key/'sealed.json'
    measured=verified((str(source),panel_seals[str(source)]))
    assert panel_seals[str(source)]==parent['panel']
    pp=original.probe.OUT/'plan'/d/(v+'.json')
    plan=verified((str(pp),measured['plan']))
    evidence=verified((str(source.with_name('rows.json')),measured['rows_sha']))
    assert not measured['GT_open_attempts'] and len(evidence)==measured['n']
    cfg=verified(plan['source'])
    _,_,_,target,md,obs,_,margin=run.archive.bank(cfg['unit'])
    f25=read(original.shared.parent.independent.OUT/'units'/key/'sealed.json')
    source_book=Path(f25['book'])
    assert f25['answers_sha']==parent['source_book'] and not f25['GT_open_attempts']
    book=verified((str(source_book),parent['source_book']))
    if evidence:
        addresses={tuple(map(int,o)):i for i,o in enumerate(obs)}
        for row in evidence:
            assert row['columns']==[addresses[row['frame'],k] for k in row['tracks']]
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    paid, observations=schedules(book,evidence,ids)
    parent_mask=run.official.fair.source_mask(parent['tasks']['TARGET_ONLY'],parent['pins']['TARGET_ONLY'],md)
    raw=run.official.fair.source_mask(parent['tasks']['BASE'],parent['pins']['BASE'],md)
    assert len(book)==len(cfg['paid'])
    return cfg,evidence,target,md,obs,margin,parent_mask,raw,paid,observations


def one(item):
    guard=run.gaze.generation_guard()
    start=perf_counter()
    pin, panel_seals = item
    parent=verified(pin)
    d,v=parent['key'].split('/')
    key=parent['key']
    dest=OUT/'predictions'/key
    status=dest/'sealed.json'
    if status.exists():
        stamp=read(status)
        assert stamp['inputs']==pin[1] and not stamp['GT_open_attempts']
        assert all(sha(run.official.stamp_for(t))==stamp['pins'][a] for a,t in stamp['tasks'].items())
        assert not guard
        return pinned(status)
    cfg,evidence,target,md,obs,margin,parent_mask,raw,paid,observations=load_unit(key,parent,panel_seals)
    ttl=run.archive.FPS[target]
    result,stats=with_projection(obs,margin,parent_mask,raw,paid,observations,ttl)
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    mask=obs[:,0]<=mid
    prefix,_=with_projection(obs[mask],margin[:,mask],parent_mask[:,mask],raw[:,mask],
                             {t:r for t,r in paid.items() if t<=mid},{t:r for t,r in observations.items() if t<=mid},ttl)
    tasks={'BASE':parent['tasks']['TARGET_ONLY'],'ORIGINAL':parent['tasks']['BASE'],'FORMAL':parent['tasks']['FORMAL'],
           'PRIOR_PAIR':parent['tasks']['PAIR']}
    evaluated=[]
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=parent['pins']['TARGET_ONLY'])
    for arm,z in result.items():
        np.testing.assert_array_equal(prefix[arm],z[:,mask])
        same=next((k for k in evaluated if np.array_equal(result[k],z)),None)
        if np.array_equal(z,parent_mask):
            tasks[arm]=tasks['BASE']
        elif np.array_equal(z,raw):
            tasks[arm]=tasks['ORIGINAL']
        elif same:
            tasks[arm]=tasks[same]
        else:
            tasks[arm]=run.official.compact.save_mask(dest/arm,md,z.ravel(),card,arm,tasks['BASE'])
        evaluated.append(arm)
    assert not guard
    audit=dict(counts=stats,rows={key:int((out!=parent_mask).sum()) for key,out in result.items()},
               panels=len(evidence),cost=parent['tokens_replay_upper'],calls=len(cfg['paid']),queries=len(parent_mask),
               seconds=perf_counter()-start,prefix=True)
    return run.official.seal(dest,dict(key=key,tasks=tasks,inputs=pin[1],audit=audit))


def generate():
    guard=run.gaze.generation_guard()
    contract()
    start=perf_counter()
    src=original.OUT/'before_GT.json'
    proof=original.probe.OUT/'before_GT.json'
    a,b=(read(f) for f in (src,proof))
    assert len(a['units'])==len(b['units'])==148 and not a['GT_open_attempts'] and not b['GT_open_attempts']
    jobs=[(pin,b['units']) for pin in a['units'].items()]
    with ProcessPoolExecutor(12) as pool:
        result=dict(pool.map(one,jobs))
    assert len(result)==148 and not guard
    count=Counter()
    for pin in result.items():
        num=verified(pin)['audit']
        count.update({k:num[k] for k in ('panels','cost','calls','queries')})
    assert count==dict(panels=1199,cost=2417758,calls=14038,queries=3506)
    write(OUT/'before_GT.json',dict(units=result,sources=dict(map(pinned,(src,proof,PROTOCOL))),
                                    totals=dict(count,teacher_new_calls=0,future_frames=0,GPU_calls=0),
                                    seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED PANEL RANK',len(result),count,flush=True)


def evaluate():
    p=OUT/'before_GT.json'
    master=read(p)
    assert not master['GT_open_attempts']
    # The runner and historical table share direction-level TrackEval aggregation.
    order=[verified(pin)['key'] for pin in read(original.OUT/'before_GT.json')['units'].items()]
    pairs=[(a,'BASE') for a in FILTERS]+[('RELATIVE','ABSOLUTE'),('RELATIVE','REVERSE'),
            ('FEEDBACK','ABSOLUTE'),('FEEDBACK','REVERSE'),('RELATIVE_AT_ORIGINAL','ORIGINAL'),
            ('RELATIVE','ORIGINAL_AT_RELATIVE')]
    metrics=run.official.evaluate(OUT,methods=METHODS,expected_units=148,unit_order=order,comparisons=pairs,
                                  aggregate_existing=(OUT/'official_receipts.json').exists())
    native=metrics['metrics']['native']
    macro={a:float(np.mean([r[a]['HOTA'] for r in native.values()])) for a in next(iter(native.values()))}
    gate={}
    for a in ('RELATIVE','FEEDBACK'):
        gate[a]=dict(macro=macro[a]-macro['BASE']>=.3,
                     directions=sum(r[a]['HOTA']>r['BASE']['HOTA'] for r in native.values())>=4,
                     controls=macro[a]>max(macro[k] for k in ('ABSOLUTE','REVERSE')),
                     both_kitti=all(native[d]['RELATIVE_AT_ORIGINAL']['HOTA']>native[d]['ORIGINAL']['HOTA']
                                    and native[d]['RELATIVE']['HOTA']>native[d]['ORIGINAL_AT_RELATIVE']['HOTA']
                                    for d in ('C2','C5')))
    write(OUT/'result.json',dict(scores=metrics,macro=macro,gate=gate,seal=pinned(p)))
    print('BOUNDARY RANK',macro,gate,flush=True)


def scope_one(task):
    guard=run.gaze.generation_guard()
    unit_pin,panel_seals=task
    unit=verified(unit_pin)
    key=unit['key']
    cfg,_,target,md,obs,margin,parent,_,paid,observations=load_unit(
        key,verified((str(original.OUT/'units'/key/'sealed.json'),unit['inputs'])),panel_seals)
    records=[]
    _,stats=stream(obs,margin,parent,paid,observations,run.archive.FPS[target],legal=records)
    assert stats==unit['audit']['counts'] and len(records)==stats.get('boundary_frames',0) and not guard
    p=OUT/'reachable'/key/'scope.json'
    write(p,dict(key=key,edges=records,receipt=unit_pin[1],GT_open_attempts=0))
    return pinned(p)


def scope():
    guard=run.gaze.generation_guard()
    pre=OUT/'before_GT.json'
    protocol=PUBLIC/(NAME+'_REACH_PROTOCOL.md')
    master=read(pre)
    source=read(original.probe.OUT/'before_GT.json')
    assert len(master['units'])==148 and not master['GT_open_attempts'] and not source['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        scopes=dict(pool.map(scope_one,[(r,source['units']) for r in master['units'].items()]))
    assert len(scopes)==148 and not guard
    write(OUT/'reach_seal.json',dict(units=scopes,scope_base=pinned(pre),protocol=pinned(protocol),GT_open_attempts=0))


def oracle_unit(task):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    from scripts.a800_face_proxy_risk import truth

    pin,sealed=task
    scope=verified(pin)
    key=scope['key']
    d,v=key.split('/')
    target=run.gaze.PAIRS[d][1]
    unit_path=OUT/'predictions'/key/'sealed.json'
    assert sealed[str(unit_path)]==scope['receipt']
    unit=verified((str(unit_path),scope['receipt']))
    md=run.gaze.subset_metadata(target,v)
    baseline=run.official.fair.source_mask(unit['tasks']['BASE'],unit['pins']['BASE'],md)
    match=truth(md,target,v)
    groups=defaultdict(list)
    missed=set()
    for t,q,i,j in scope['edges']:
        assert baseline[q,i] and not baseline[q,j]
        if match[q,j]:
            missed.add((q,j))
        if not match[q,i] and match[q,j]:
            groups[t,q].append((i,j))
    independent=0
    for edges in groups.values():
        removed={i:k for k,i in enumerate(sorted({i for i,j in edges}))}
        added={j:k for k,j in enumerate(sorted({j for i,j in edges}))}
        rr,cc=zip(*[(removed[i],added[j]) for i,j in edges])
        graph=csr_matrix((np.ones(len(edges),dtype=np.int8),(rr,cc)),shape=(len(removed),len(added)))
        independent+=int((maximum_bipartite_matching(graph,perm_type='column')>=0).sum())
    stats=dict(available_edges=len(scope['edges']),ideal_swaps=independent,missed_supported=len(missed),
               missed_all=int((~baseline & match).sum()))
    return key,stats


def oracle():
    p=OUT/'reach_seal.json'
    m=read(p)
    assert len(m['units'])==148 and not m['GT_open_attempts']
    origin=verified(m['scope_base'])
    with ProcessPoolExecutor(8) as pool:
        result=dict(pool.map(oracle_unit,[(r,origin['units']) for r in m['units'].items()]))
    totals=defaultdict(Counter)
    for key,row in result.items():
        totals[key.split('/')[0]].update(row)
    write(OUT/'oracle_reach.json',dict(coverage=dict(totals),units=result,scope=pinned(p)))
    print('REACH',dict(totals),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('contract','generate','evaluate','scope','oracle'))
    globals()[parser.parse_args().step]()
