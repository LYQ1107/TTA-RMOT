"""Replay and independently score causal visual confirmation of roster changes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from flex_uda.active.membership_stability import METHODS, run
from scripts.a100_dense_rgb_collect import OUT as RGB
from scripts import a800_face_sibling_contrast as reference
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_track_handoff import VOLATILE

live, bank = reference.live, reference.bank
OUT = reference.OUT.parent/'face_membership_stability_20261202'
COUNTS = ('ONLINE_AT_PARENT','PARENT_AT_ONLINE')
MODES = ('PARENT',*METHODS,*COUNTS)


def prefix(inputs, journal, fps, frames, full):
    obs,boxes,hist,valid,parent,native,stable = inputs
    cut = (min(frames)+max(frames))//2
    k = obs[:,0]<=cut
    old = np.flatnonzero(k)
    truncated = (obs[k],boxes[k],hist[k],valid[k],parent[:,k],native[:,k],stable)
    masks,rank,checks,_ = run(*truncated,{f:j for f,j in journal.items() if f<=cut},
                            fps,reference.frame_index(truncated[0]))
    for m in METHODS:
        np.testing.assert_array_equal(full[0][m][:,k],masks[m])
    np.testing.assert_array_equal(full[1][:,k],rank)
    assert [dict(e,column=int(old[e['column']]),old=int(old[e['old']])) for e in checks]==[
        e for e in full[2] if e['frame']<=cut]


def contract():
    obs = np.array([(f,i) for f in range(1,10) for i in [1,2]])
    boxes = np.tile([0.,0.,10.,20.],(len(obs),1))
    parent = np.zeros((1,len(obs)),bool)
    parent[0,[0,2,4]]=True
    native = np.full_like(parent,1.,dtype=float)
    histogram = np.zeros((len(obs),3,2))
    histogram[:,:,0]=1.
    histogram[7:8,:,0]=0.
    histogram[7:8,:,1]=1.
    valid = np.ones((len(obs),3),bool)
    journal={5:[(0,1,.8)]}
    x=(obs,boxes,histogram,valid,parent,native,np.array([True]))
    frame = reference.frame_index(obs)
    v = run(*x,journal,10,frame)
    for m in ('TIME','VISUAL','ONLINE'):
        assert v[0][m][0,6] and not v[0][m][0,8]
    assert not v[0]['SHAM'][0,6]
    prefix(x,journal,10,frame,v)
    # Track 1 is novel again after a real gap, even if it has the same tracker ID.
    keep = obs[:,0]!=3
    cropped = (obs[keep],boxes[keep],histogram[keep],valid[keep],parent[:,keep],native[:,keep],x[-1])
    altered = run(*cropped,journal,10,reference.frame_index(cropped[0]))
    assert not altered[0]['TIME'][0,4]
    print('PASS stable-patch hold, wrong identity, paid override, physical gap and prefix',flush=True)


def generate_unit(job):
    start = perf_counter()
    opened = bank.generation_guard()
    case,pin = job
    d,t,v = (case[k] for k in ('pair','target','evaluated_video'))
    root = OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    jf, pf, tf = Path(pin['journal']),Path(pin['parent']['folder']),Path(case['temporal_queries'])
    assert live.sha(jf)==pin['journal_sha'] and live.sha(pf/'predictions_seal.json')==pin['parent_sha']
    assert live.sha(tf)==case['temporal_queries_sha256']
    final = root/'sealed.json'
    if final.exists():
        old = bank.read(final)
        assert not old['gt'] and old['journal_sha']==pin['journal_sha'] and old['parent_sha']==pin['parent_sha']
        assert live.sha(root/'audit.json')==old['audit']
        for task in old['tasks']:
            live.verify_predictions(Path(task['folder']))
        return str(root),live.sha(final)
    md = live.subset_metadata(t,v)
    data = md['videos'][v]
    obs = np.asarray(data['observations'])
    frames = reference.frame_index(obs)
    boxes = np.array([z.split(',')[2:6] for z in data['lines']],float)
    folders = RGB/t/v
    hist = np.load(folders/'histograms.npy',mmap_mode='r')
    valid = np.load(folders/'valid_parts.npy')
    np.testing.assert_array_equal(np.load(folders/'observations.npy'),obs)
    assert hist.shape==(len(obs),3,104) and valid.shape==(len(obs),3)
    rgb = {f:live.sha(folders/f) for f in ('histograms.npy','valid_parts.npy','observations.npy','receipt.json')}
    queries = bank.read(tf)['queries']
    text = [q['query_text'] for q in queries]
    assert [q['query_id'] for q in queries]==[q['expression_id'] for q in md['episodes']]
    attrs = parse_v4_query_semantics(text)
    stable = np.array([not(a['mot'] or a['side'] or a['hdir'] or VOLATILE.search(q))
                       for a,q in zip(attrs,text,strict=True)])
    by_id = {q['query_id']:i for i,q in enumerate(queries)}
    journal = defaultdict(list)
    paid = bank.read(jf)
    for z in paid:
        f = z['frame_id']
        assert max(z['causal_frames'])<=f
        journal[f].append((by_id[z['query_id']],z['track_id'],z['probability']))
    assert len(paid)==pin['calls']
    parent = reference.mask_from_seal(pf,md)
    native = reference.native_scores(d,v,md)
    inputs = (obs,boxes,hist,valid,parent,native,stable)
    output = run(*inputs,journal,FPS[t],frames)
    prefix(inputs,journal,FPS[t],frames,output)
    masks,rank,checks,counts = output
    online = masks['ONLINE']
    masks[COUNTS[0]] = reference.project_framewise(2.*online+rank,parent,obs)
    masks[COUNTS[1]] = reference.project_framewise(2.*parent+expit(native),online,obs)
    tasks = []
    for m in (*METHODS,*COUNTS):
        folder = root/m
        live.seal_mask(folder,md,masks[m].ravel(),target=t,model=bank.PAIRS[d][0],method=m,GT_open_attempts=len(opened))
        tasks.append(dict(pair=d,video=v,method=m,folder=str(folder)))
    assert not opened
    audit = root/'audit.json'
    bank.atomic_json(audit,checks)
    bank.atomic_json(final,dict(gt=0,tasks=tasks,parent=pin['parent'],parent_sha=pin['parent_sha'],
       journal_sha=pin['journal_sha'],rgb=rgb,text=case['temporal_queries_sha256'],
       audit=live.sha(audit),paid=len(paid),queries=len(text),stable=int(stable.sum()),
       counts=counts,wall=perf_counter()-start))
    print(d,v,counts['eligible'],counts.get('visual_stable',0),len(checks),int((online!=parent).sum()),flush=True)
    return str(root),live.sha(final)


def generate():
    start = perf_counter()
    opened = bank.generation_guard()
    source = reference.OUT/'before_GT.json'
    past = bank.read(source)
    assert not past['gt'] and past['paid']==14038
    assert all(live.sha(x['path'])==x['sha'] for x in past['sources'].values())
    clock,sha = reference.pins()
    assert past['clock']==sha
    args = [(c,clock[c['pair'],c['evaluated_video']]) for c in live.cohort('full')]
    assert len(args)==len(clock)==148
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_unit,args))
    rec = [bank.read(Path(f)/'sealed.json') for f in units]
    methods = [task for x in rec for task in x['tasks']]
    assert len(methods)==888 and sum(x['queries'] for x in rec)==3506
    assert sum(x['paid'] for x in rec)==14038 and not opened
    bank.atomic_json(OUT/'before_GT.json',dict(gt=0,units=units,tasks=methods,source=live.sha(source),
                            paid=14038,clock=sha,seconds=perf_counter()-start))
    print('888 predictions sealed with no target GT',flush=True)


def eval_unit(job):
    from scripts.a800_face_proxy_risk import truth
    d,v,root,r = job
    audit = root/'audit.json'
    assert live.sha(audit)==r['audit']
    target = bank.PAIRS[d][1]
    md = live.subset_metadata(target,v)
    labels = truth(md,target,v)
    parents = Path(r['parent']['folder'])
    assert live.sha(parents/'predictions_seal.json')==r['parent_sha']
    base = reference.mask_from_seal(parents,md)
    tasks = {t['method']:t for t in r['tasks']} | {'PARENT':dict(r['parent'],method='PARENT')}
    counts = defaultdict(Counter)
    for m,t in tasks.items():
        pred = base if m=='PARENT' else reference.mask_from_seal(Path(t['folder']),md)
        add,drop = pred&~base,base&~pred
        counts[m].update(add_true=int((add&labels).sum()),add_false=int((add&~labels).sum()),
                         lost_true=int((drop&labels).sum()),removed_false=int((drop&~labels).sum()))
    for rec in bank.read(audit):
        j,q = rec['column'],rec['query']
        scope = 'past_selected' if rec['positive'] else 'past_unselected'
        counts[scope].update(events=1,weight=rec['weight'])
        for tag in ('source','past','mixture'):
            counts[scope][tag+'_teacher'] += (rec[tag]-rec['teacher'])**2
            counts[scope][tag+'_GT'] += (rec[tag]-labels[q,j])**2
    counts['scope'].update(r['counts'])
    counts['scope'].update(stable=r['stable'],queries=r['queries'],worker_seconds=r['wall'])
    key = live.recording(v) if target=='SportsMOT' else v
    return d,key,tasks,np.stack([live.official([tasks[m]]) for m in MODES]),counts


def evaluate():
    start = perf_counter()
    source = OUT/'before_GT.json'
    master = bank.read(source)
    assert not master['gt']
    original = live.official_part(source,OUT/'official.json')
    jobs = []
    for path,h in master['units'].items():
        root = Path(path)
        assert live.sha(root/'sealed.json')==h
        d,v = root.parts[-2:]
        jobs.append((d,v,root,bank.read(root/'sealed.json')))
    directions = defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for d,*rows in pool.map(eval_unit,jobs):
            directions[d].append(rows)
    outputs,draws = {},defaultdict(list)
    contrasts = [(m,'PARENT') for m in MODES[1:]]+[('ONLINE',m) for m in ('TIME','VISUAL','SHAM')]
    for d,rs in sorted(directions.items()):
        clusters = defaultdict(list)
        counters = defaultdict(Counter)
        tasks = defaultdict(list)
        for label,jobs,stat,info in rs:
            clusters[label].append(stat)
            for m,z in jobs.items():
                tasks[m].append(z)
            for m,a in info.items():
                counters[m].update(a)
        g = np.stack([sum(x) for x in clusters.values()])
        point = live.hota(g.sum(0))
        stats = {m:live.metrics(tasks[m]) for m in MODES}
        error = float(np.max(np.abs(point-np.array([stats[m]['HOTA'] for m in MODES]))))
        assert error<=1e-10
        n = len(g)
        rng = np.random.RandomState(0)
        boot = live.hota(g[rng.randint(n,size=(2000,n))].sum(1))
        effects = {}
        for a,b in contrasts:
            i,j = map(MODES.index,(a,b))
            tag = a+'-'+b
            delta = boot[:,i]-boot[:,j]
            effects[tag] = dict(point=float(point[i]-point[j]),
                interval=np.quantile(delta,[.025,.975]).tolist() if n>4 else None)
            draws[tag].append(delta)
        outputs[d] = dict(metrics=stats,counts=counters,contrasts=effects,clusters=n,reproduction=error)
    macro = {m:float(np.mean([x['metrics'][m]['HOTA'] for x in outputs.values()])) for m in MODES}
    effects = {k:dict(point=float(np.mean([e['contrasts'][k]['point'] for e in outputs.values()])),
        interval=np.quantile(np.mean(z,axis=0),[.025,.975]).tolist()) for k,z in draws.items()}
    x = effects['ONLINE-PARENT']
    positive = sum(z['contrasts']['ONLINE-PARENT']['point']>0 for z in outputs.values())
    promote = (x['point']>=.3 and x['interval'][0]>0 and positive>=4 and macro[COUNTS[0]]>macro['PARENT']
               and macro['ONLINE']>max(macro[m] for m in ('TIME','VISUAL','SHAM')))
    bank.atomic_json(bank.PUBLIC/(OUT.name+'.json'),dict(macro=macro,contrasts=effects,directions=outputs,
         positive=positive,promote=bool(promote),generation=master['seconds'],official=original['official'],
         evaluation=perf_counter()-start,paid=master['paid'],gt=0,new_teacher_calls=0,seal=live.sha(source)))
    print(macro,x,positive,promote,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['contract','generate','evaluate'])
    globals()[parser.parse_args().step]()
