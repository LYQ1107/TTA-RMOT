"""Replay causal ID handoffs on the complete adopted clock; evaluate independently."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from flex_uda.active.track_handoff import MODES, assign, run
from scripts import a800_face_paired_live as live
from scripts.a800_face_causal_count_transport import native_scores
from scripts.a800_face_chromatic import FPS, Reader
from scripts.a800_face_colour_constancy import frame_index
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_presence_review import pins
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_track_handoff_20261202'
OUT = live.OUT.parent / NAME
bank = live.bank
ARM_NAMES = ('PARENT', *MODES, 'ONLINE_AT_PARENT', 'PARENT_AT_ONLINE')
VOLATILE = re.compile(r'\b(?:liberos?|goalkeepers?|defenders?|attackers?|passing|shooting|'
                      r'holding|carrying|chasing|overtaking|near|behind|ahead|across|between|'
                      r'left|right|front|back|closest|farthest|slow|fast|running|walking|'
                      r'stopped|stopping|standing|moving|parked|parking|stationary)\b', re.I)


def assert_prefix(obs, boxes, hist, types, parent, stable, journal, fps, full, cut):
    keep = obs[:, 0] <= cut
    inputs = (obs[keep], boxes[keep], hist[keep], types[keep], parent[:, keep], stable)
    saved = {f: val for f, val in journal.items() if f <= cut}
    short, choices, edges, checks = run(*inputs, saved, frame_index(inputs[0]), fps)
    mask, originals, all_edges, all_checks = full
    for m in MODES:
        np.testing.assert_array_equal(mask[m][:, keep], short[m])
        assert choices[m] == [x for x in originals[m] if keep[x[1]]]
    assert edges == [x for x in all_edges if x['frame'] <= cut]
    assert checks == [x for x in all_checks if x['frame'] <= cut]


def contract():
    assert len(assign(np.array([[.1,.15], [.14,.8]]))) == 0
    assert assign(np.array([[np.inf, .4]])) == [(0, 1, .4)]
    obs = np.array([[1,1], [1,8], [2,1], [2,8], [3,8], [4,2], [4,8],
                    [5,2], [5,8], [6,1], [6,2], [6,8], [7,2], [7,8]])
    boxes = np.array([[100 if tr==8 else t,5,10,12] for t,tr in obs],float)
    hist = np.zeros((len(obs),4,11))
    hist[:, :, 0] = 81
    hist[:, :, 10] = 81
    labels = np.zeros((3, len(obs)),bool)
    labels[0,2] = True
    labels[2] = True
    labels[2,2] = False
    stable = np.array([True, False, True])
    journal = {2:[(0,1,.9), (1,1,.9), (2,1,.1)], 5:[(0,2,.1)]}
    types = np.ones(len(obs),int)
    args = obs,boxes,hist,types,labels,stable,journal
    result = run(*args, frame_index(obs), 10)
    for m, rows in result[0].items():
        assert rows[0,5] and not rows[0,7] and not rows[1,5]
        assert not rows[2,5] and rows[2,10], m
        assert (0,5,.9) in result[1][m] and not any(q==1 for q,_,_ in result[1][m])
    assert len(result[2]) == 3 and all(e['old']==2 and e['new']==5 for e in result[2])
    assert_prefix(*args,10,result,4)
    print('PASS null/ambiguity, strict transfer, direct replacement, old reappearance and prefix',flush=True)


def unit(bundle):
    guard = bank.generation_guard()
    start = perf_counter()
    case, pin = bundle
    d,t,v = [case[k] for k in ('pair','target','evaluated_video')]
    root = OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    journal_file = Path(pin['journal'])
    parent_file = Path(pin['parent']['folder'])
    assert live.sha(journal_file)==pin['journal_sha']
    assert live.sha(parent_file/'predictions_seal.json')==pin['parent_sha']
    md = live.subset_metadata(t,v)
    bank_video = md['videos'][v]
    obs = np.array(bank_video['observations'])
    boxes = np.array([line.split(',')[2:6] for line in bank_video['lines']],float)
    types = typed_candidates(bank_video)[0] if t=='KITTI-V2' else np.zeros(len(obs),int)
    text_file = Path(case['temporal_queries'])
    assert live.sha(text_file)==case['temporal_queries_sha256']
    queries = bank.read(text_file)['queries']
    identifiers = [x['expression_id'] for x in md['episodes']]
    assert identifiers == [q['query_id'] for q in queries]
    texts = [x['query_text'] for x in queries]
    parsed = parse_v4_query_semantics(texts)
    stable = np.array([not(a['mot'] or a['side'] or a['hdir'] or VOLATILE.search(q))
                       for a,q in zip(parsed,texts,strict=True)])
    qidx = {q:i for i,q in enumerate(identifiers)}
    frames = frame_index(obs)
    journal = defaultdict(list)
    actions = bank.read(journal_file)
    for row in actions:
        f = row['frame_id']
        assert max(row['causal_frames'])<=f
        journal[f].append((qidx[row['query_id']],int(row['track_id']),row['probability']))
    assert len(actions)==pin['calls']
    reader = Reader(case)
    np.testing.assert_array_equal(reader.obs,obs)
    assert np.all(reader.times[reader.index]<=obs[:,0])
    hist = reader.hist[reader.index]
    parent = mask_from_seal(parent_file,md)
    args = (obs,boxes,hist,types,parent,stable,journal)
    output = run(*args,frames,FPS[t])
    assert_prefix(*args,FPS[t],output,(min(frames)+max(frames))//2)
    masks, overrides, events, checks = output
    source = expit(native_scores(d,v,md))
    rank = source.copy()
    for q,j,p in overrides['ONLINE']:
        rank[q,j] = p
    online = masks['ONLINE']
    masks['ONLINE_AT_PARENT'] = project_framewise(2.*online + rank,parent,obs)
    masks['PARENT_AT_ONLINE'] = project_framewise(2.*parent + source,online,obs)
    event_path = root/'events.json'
    bank.atomic_json(event_path,dict(edges=events,checks=checks,overrides={m:len(x) for m,x in overrides.items()}))
    tasks = []
    for m,mask in masks.items():
        folder = root/m
        live.seal_mask(folder,md,mask.ravel(),target=t,model=bank.PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        tasks.append(dict(pair=d,video=v,method=m,folder=str(folder)))
    assert not guard
    summary = dict(gt=0,parent=pin['parent'],parent_sha=pin['parent_sha'],journal_sha=pin['journal_sha'],
                   appearance_sha=reader.sha,events_sha=live.sha(event_path),seconds=perf_counter()-start,
                   tasks=tasks,calls=len(actions),queries=len(queries),stable=int(stable.sum()))
    bank.atomic_json(root/'sealed.json',summary)
    print(d,v,len(events),len(checks),len(overrides['ONLINE']),flush=True)
    return str(root),live.sha(root/'sealed.json')


def generate():
    start = perf_counter()
    guard = bank.generation_guard()
    pinned,clock_sha = pins()
    cases = list(live.cohort('full'))
    jobs = [(c,pinned[c['pair'],c['evaluated_video']]) for c in cases]
    assert len(jobs)==len(pinned)==148
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(unit,jobs))
    summaries = [bank.read(Path(root)/'sealed.json') for root in units]
    tasks = [t for r in summaries for t in r['tasks']]
    assert len(tasks)==740 and sum(r['queries'] for r in summaries)==3506
    assert sum(r['calls'] for r in summaries)==14038 and not guard
    bank.atomic_json(OUT/'before_GT.json',dict(gt=0,units=units,tasks=tasks,calls=14038,
                                            clock=clock_sha,elapsed=perf_counter()-start))
    print('740 full outputs sealed',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    start = perf_counter()
    pin_file = OUT/'before_GT.json'
    master = bank.read(pin_file)
    assert not master['gt']
    live.official_part(pin_file, OUT/'official.json')
    cases = defaultdict(list)
    for name, h in master['units'].items():
        root = Path(name)
        assert live.sha(root/'sealed.json')==h
        row = bank.read(root/'sealed.json')
        d,v = root.parts[-2:]
        cases[d].append((v,root,row))
    results, draws = {}, defaultdict(list)
    contrasts = [(m,'PARENT') for m in ARM_NAMES[1:]] + [('ONLINE','FIXED')]
    for d, rows in sorted(cases.items()):
        target = bank.PAIRS[d][1]
        modes = defaultdict(list)
        stats, edits = defaultdict(Counter), defaultdict(Counter)
        cluster = defaultdict(list)
        for v,root,r in rows:
            pp = Path(r['parent']['folder'])/'predictions_seal.json'
            assert live.sha(pp)==r['parent_sha'] and live.sha(root/'events.json')==r['events_sha']
            row_tasks = {t['method']:t for t in r['tasks']}
            row_tasks['PARENT'] = dict(r['parent'],method='PARENT')
            for m, task in row_tasks.items():
                modes[m].append(task)
            group = live.recording(v) if target=='SportsMOT' else v
            cluster[group].append(np.stack([live.official([row_tasks[m]]) for m in ARM_NAMES]))
            audit = bank.read(root/'events.json')
            for event in audit['edges']:
                m = event['mode']
                stats[m].update(edges=1,with_evidence=int(event['offered']>0),offered=event['offered'])
            for check in audit['checks']:
                stats['feedback'].update(checks=1,motion=-np.log(check['motion']),
                                         appearance=-np.log(check['appearance']))
            for m,n in audit['overrides'].items():
                stats[m].update(eligible=n)
            md = live.subset_metadata(target,v)
            gt = truth(md,target,v)
            parent = mask_from_seal(pp.parent,md)
            for m in ARM_NAMES[1:]:
                a = mask_from_seal(Path(row_tasks[m]['folder']),md)
                forward,back = a & ~parent,parent & ~a
                edits[m].update(add_true=int((forward & gt).sum()),add_false=int((forward & ~gt).sum()),
                                lost_true=int((back & gt).sum()),removed_false=int((back & ~gt).sum()))
        matrix = np.stack([sum(rows) for rows in cluster.values()])
        point = live.hota(matrix.sum(0))
        metrics = {m:live.metrics(modes[m]) for m in ARM_NAMES}
        error = np.abs(point-np.array([metrics[m]['HOTA'] for m in ARM_NAMES]))
        assert max(error) <= 1e-10
        rng = np.random.RandomState(0)
        n = len(matrix)
        sample = live.hota(matrix[rng.randint(n,size=(2000,n))].sum(1))
        effects = {}
        for a,b in contrasts:
            x,y = map(ARM_NAMES.index,(a,b))
            diff = sample[:,x]-sample[:,y]
            key = a+'-'+b
            effects[key] = dict(point=float(point[x]-point[y]),
                                ci95=np.quantile(diff,[.025,.975]).tolist() if n>4 else None)
            draws[key].append(diff)
        results[d] = dict(metrics=metrics,effects=effects,stats=stats,edits=edits,clusters=n,
                          replay_worker_seconds=sum(r['seconds'] for _,_,r in rows),reproduction=float(max(error)))
    means = {m:float(np.mean([r['metrics'][m]['HOTA'] for r in results.values()])) for m in ARM_NAMES}
    effects = {key:dict(point=float(np.mean([r['effects'][key]['point'] for r in results.values()])),
                  ci95=np.quantile(np.mean(x,axis=0),[.025,.975]).tolist()) for key,x in draws.items()}
    effect = effects['ONLINE-PARENT']
    positive = sum(r['effects']['ONLINE-PARENT']['point']>0 for r in results.values())
    promoted = (effect['point'] >= .3 and effect['ci95'][0]>0 and positive>=4 and
                means['ONLINE']>means['FIXED'] and means['ONLINE_AT_PARENT']>means['PARENT'])
    bank.atomic_json(bank.PUBLIC/f'{NAME}.json',dict(means=means,directions=results,effects=effects,
        promote=bool(promoted),positive=int(positive),GT_open_attempts=0,same_paid=master['calls'],new_calls=0,
        generation_wall=master['elapsed'],evaluation_wall=perf_counter()-start,source=live.sha(pin_file)))
    print(means,effect,'PASS' if promoted else 'FAIL',flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['contract','generate','evaluate'])
    globals()[parser.parse_args().step]()
