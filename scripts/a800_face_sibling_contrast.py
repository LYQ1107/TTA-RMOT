"""Generate and independently evaluate matched real-query counterfactuals."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.active.sibling_contrast import ARMS, FAMILIES, residual, rivals, run
from scripts import a800_face_paired_live as live
from scripts.a800_face_causal_count_transport import native_scores
from scripts.a800_face_colour_constancy import frame_index
from scripts.a800_face_presence_review import pins
from scripts.a800_face_roster_choice import OUT as ROSTER, mask_from_seal
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_sibling_contrast_20261202'
OUT = live.OUT.parent / NAME
bank = live.bank
COUNTS = ('ONLINE_AT_PARENT','PARENT_AT_ONLINE')
METHODS = ('PARENT',*ARMS,*COUNTS)


def prefix(obs, native, parent, texts, journal, frames, output):
    mid = (min(frames)+max(frames))//2
    keep = obs[:,0]<=mid
    previous = {f:b for f,b in journal.items() if f<=mid}
    only_past = run(obs[keep],native[:,keep],parent[:,keep],texts,previous,frame_index(obs[keep]))
    full,rank,audits,family = output
    short,before,checks,groups = only_past
    for m in ARMS:
        np.testing.assert_array_equal(full[m][:,keep],short[m])
    np.testing.assert_array_equal(rank[:,keep],before)
    np.testing.assert_array_equal(family,groups)
    original = np.flatnonzero(keep)
    assert [dict(a,column=int(original[a['column']])) for a in checks]==[a for a in audits if a['frame']<=mid]


def contract():
    texts = ['white cars', 'black cars', 'white trucks', 'black cars',
             'the person in a blue shirt and black trousers', 'the person in a red shirt and black trousers',
             'the person in a red shirt and blue trousers','cars going to the left side of the road']
    q, options, group = rivals(texts)
    assert q.tolist()==[0,1,3,4,5]
    assert options[0] == [[1,3]] and group[0]==0
    assert options[-1]==[[4]]
    raw = np.array([[.15,.15],[-1.,1.],[1.,-1.],[-2.,2.],[-1.,1.],[1.,-1.],[0.,0.],[0.,0.]])
    r = residual(raw,options)
    np.testing.assert_array_equal(r[0], [-1.5,1.5])
    obs = np.array([(f,i) for f in range(1,5) for i in (1,2)])
    parent = np.ones((len(texts),len(obs)),bool)
    native = np.tile(raw,(1,4))
    journal = {2:[(0,2,.2)],3:[(1,1,.1)]}
    frames = frame_index(obs)
    output = run(obs,native,parent,texts,journal,frames)
    before = output[0]
    assert not before['FIXED'][0,1] and before['SHAM'][0,1]
    assert before['FIXED'][0,3] and before['ONLINE'][0,5]
    assert output[2][0]['weight']==.5
    prefix(obs,native,parent,texts,journal,frames,output)
    print('PASS strict context, deduplication, wrong-ID control, paid protection, prequential prefix',flush=True)


def unit(args):
    guard = bank.generation_guard()
    start = perf_counter()
    c, pin = args
    d,t,v = (c[k] for k in ('pair','target','evaluated_video'))
    root = OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    final = root/'sealed.json'
    jf = Path(pin['journal'])
    pf = Path(pin['parent']['folder'])
    tf = Path(c['temporal_queries'])
    assert live.sha(jf)==pin['journal_sha'] and live.sha(pf/'predictions_seal.json')==pin['parent_sha']
    assert live.sha(tf)==c['temporal_queries_sha256']
    if final.exists():
        old = bank.read(final)
        if (old['journal'],old['parent_sha'],old['text'])!=(pin['journal_sha'],pin['parent_sha'],c['temporal_queries_sha256']):
            raise ValueError('sealed input changed')
        assert not old['gt'] and live.sha(root/'audit.json')==old['audit']
        for task in old['tasks']:
            live.verify_predictions(Path(task['folder']))
        return str(root),live.sha(final)
    md = live.subset_metadata(t,v)
    inp = bank.read(tf)['queries']
    ids = {row['query_id']:i for i,row in enumerate(inp)}
    assert list(ids)==[e['expression_id'] for e in md['episodes']]
    texts = [x['query_text'] for x in inp]
    obs = np.asarray(md['videos'][v]['observations'])
    frames = frame_index(obs)
    journal = defaultdict(list)
    actions = bank.read(jf)
    for action in actions:
        f = action['frame_id']
        assert max(action['causal_frames'])<=f
        journal[f].append((ids[action['query_id']],action['track_id'],action['probability']))
    assert len(actions)==pin['calls']
    native = native_scores(d,v,md)
    parent = mask_from_seal(pf,md)
    output = run(obs,native,parent,texts,journal,frames)
    prefix(obs,native,parent,texts,journal,frames,output)
    masks,rank,checks,families = output
    proposed = masks['ONLINE']
    masks[COUNTS[0]] = project_framewise(2.*proposed+rank,parent,obs)
    masks[COUNTS[1]] = project_framewise(2.*parent+expit(native),proposed,obs)
    tasks = []
    for m in (*ARMS,*COUNTS):
        folder = root/m
        live.seal_mask(folder,md,masks[m].ravel(),target=t,model=bank.PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        tasks.append(dict(pair=d,video=v,method=m,folder=str(folder)))
    assert not guard
    q,_,groups = rivals(texts)
    np.testing.assert_array_equal(groups,families)
    af = root/'audit.json'
    bank.atomic_json(af,dict(checks=checks,query_indices=q.tolist(),families=families.tolist()))
    bank.atomic_json(final,dict(gt=0,parent=pin['parent'],parent_sha=pin['parent_sha'],journal=pin['journal_sha'],
       text=c['temporal_queries_sha256'],tasks=tasks,paid=len(actions),queries=len(texts),candidate_rows=int(parent.size),
       audit=live.sha(af),elapsed=perf_counter()-start))
    print(d,v,len(q),len(checks),int((proposed!=parent).sum()),flush=True)
    return str(root),live.sha(final)


def generate():
    opened = bank.generation_guard()
    start = perf_counter()
    sources = bank.read(ROSTER/'sealed.json')['sources']
    assert all(live.sha(x['path'])==x['sha'] for x in sources.values())
    clock,clock_sha = pins()
    instances = [(c,clock[c['pair'],c['evaluated_video']]) for c in live.cohort('full')]
    assert len(instances)==148
    with ProcessPoolExecutor(12) as pool:
        entries = dict(pool.map(unit,instances))
    items = [bank.read(Path(p)/'sealed.json') for p in entries]
    tasks = [r for x in items for r in x['tasks']]
    assert len(entries)==148 and len(tasks)==740 and sum(x['queries'] for x in items)==3506
    assert sum(x['paid'] for x in items)==14038 and not opened
    bank.atomic_json(OUT/'before_GT.json',dict(gt=0,units=entries,tasks=tasks,teacher_calls_new=0,
        paid=14038,clock=clock_sha,sources=sources,seconds=perf_counter()-start))
    print('740 outputs sealed before GT',flush=True)


def one_eval(x):
    from scripts.a800_face_proxy_risk import truth
    d,v,path,r = x
    t = bank.PAIRS[d][1]
    af = path/'audit.json'
    assert live.sha(af)==r['audit']
    audit = bank.read(af)
    md = live.subset_metadata(t,v)
    matched = truth(md,t,v)
    stats = defaultdict(Counter)
    stats['coverage'].update(episodes=r['queries'],observations=r['candidate_rows'],covered=len(audit['query_indices']))
    by_prop = np.full(len(md['episodes']),-1,int)
    by_prop[audit['query_indices']] = audit['families']
    for i,f in enumerate(FAMILIES):
        stats[f].update(eligible_queries=int((by_prop==i).sum()),candidate_rows=int((by_prop==i).sum()*matched.shape[-1]))
    for e in audit['checks']:
        q,j = e['query'],e['column']
        y = matched[q,j]
        for scope in ('all',FAMILIES[e['family']]):
            stats[scope].update(checks=1,weight=e['weight'])
            for pred in ('source','corrected','online'):
                p = e[pred]
                stats[scope][pred+'_GT_Brier'] += (p-y)**2
                stats[scope][pred+'_teacher_Brier'] += (p-e['target'])**2
    tasks = {p['method']:p for p in r['tasks']}
    tasks['PARENT'] = dict(r['parent'],method='PARENT')
    old = Path(r['parent']['folder'])
    assert live.sha(old/'predictions_seal.json')==r['parent_sha']
    parent = mask_from_seal(old,md)
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt
    # A query with targets missed entirely by tracker boxes is still a present query.
    gt_base = gt_root(t)
    empty = np.asarray([not load_eval_gt(gt_base,v,e['expression_id']) for e in md['episodes']],bool)
    edits = defaultdict(dict)
    for m,task in tasks.items():
        new = parent if m=='PARENT' else mask_from_seal(Path(task['folder']),md)
        for label,keep in [('all',np.ones(len(empty),bool)),*((f,by_prop==i) for i,f in enumerate(FAMILIES))]:
            a,b,y = new[keep],parent[keep],matched[keep]
            added,removed = a&~b,b&~a
            edits[m][label] = dict(add_true=int((added&y).sum()),add_false=int((added&~y).sum()),
                lost_true=int((removed&y).sum()),removed_false=int((removed&~y).sum()),empty_rows=int(new[keep&empty].sum()))
    cluster = live.recording(v) if t=='SportsMOT' else v
    vector = np.stack([live.official([tasks[m]]) for m in METHODS])
    return d,cluster,tasks,vector,stats,edits,r['elapsed']


def evaluate():
    start = perf_counter()
    src = OUT/'before_GT.json'
    master = bank.read(src)
    assert not master['gt']
    live.official_part(src,OUT/'official.json')
    needs = []
    for name,h in master['units'].items():
        root = Path(name)
        assert live.sha(root/'sealed.json')==h
        d,v = root.parts[-2:]
        needs.append((d,v,root,bank.read(root/'sealed.json')))
    bydir = defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for d,*rest in pool.map(one_eval,needs):
            bydir[d].append(rest)
    draws = defaultdict(list)
    directions = {}
    contrasts = [(m,'PARENT') for m in METHODS[1:]]+[('ONLINE','FIXED'),('ONLINE','SHAM')]
    for d,rows in sorted(bydir.items()):
        merged,groups,stats = defaultdict(list),defaultdict(list),defaultdict(Counter)
        edits = defaultdict(lambda:defaultdict(Counter))
        for cluster,tasks,vector,counts,changes,_ in rows:
            groups[cluster].append(vector)
            for m,t in tasks.items():
                merged[m].append(t)
            for group,s in counts.items():
                stats[group].update(s)
            for m,table in changes.items():
                for label,z in table.items():
                    edits[m][label].update(z)
        g = np.stack([sum(x) for x in groups.values()])
        n = len(g)
        rng = np.random.RandomState(0)
        point = live.hota(g.sum(0))
        samples = live.hota(g[rng.randint(n,size=(2000,n))].sum(1))
        metrics = {m:live.metrics(merged[m]) for m in METHODS}
        err = float(np.max(np.abs(point-np.array([metrics[m]['HOTA'] for m in METHODS]))))
        assert err<=1e-10
        effects = {}
        for a,b in contrasts:
            i,j = map(METHODS.index,(a,b))
            effect = samples[:,i]-samples[:,j]
            key = a+'-'+b
            effects[key] = dict(point=float(point[i]-point[j]),
                 ci95=np.quantile(effect,[.025,.975]).tolist() if n>4 else None)
            draws[key].append(effect)
        directions[d] = dict(metrics=metrics,effects=effects,counts=stats,edits=edits,clusters=n,
                             compute_worker_seconds=sum(e[-1] for e in rows),reproduction_max_error=err)
    macro = {m:float(np.mean([x['metrics'][m]['HOTA'] for x in directions.values()])) for m in METHODS}
    effects = {k:dict(point=float(np.mean([a['effects'][k]['point'] for a in directions.values()])),
                    ci95=np.quantile(np.mean(v,axis=0),[.025,.975]).tolist()) for k,v in draws.items()}
    e = effects['ONLINE-PARENT']
    signs = sum(x['effects']['ONLINE-PARENT']['point']>0 for x in directions.values())
    promote = (e['point']>=.5 and e['ci95'][0]>0 and signs>=4 and
               macro['ONLINE']>max(macro['FIXED'],macro['SHAM']) and macro[COUNTS[0]]>macro['PARENT'])
    bank.atomic_json(bank.PUBLIC/(NAME+'.json'),dict(macro=macro,effects=effects,directions=directions,
       positive=signs,promote=bool(promote),generation=master['seconds'],evaluation=perf_counter()-start,
       source=live.sha(src),new_teacher=0,original_paid=master['paid'],generation_GT_opens=master['gt']))
    print(macro,e,'positive',signs,'promote',bool(promote),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['contract','generate','evaluate'])
    globals()[parser.parse_args().step]()
