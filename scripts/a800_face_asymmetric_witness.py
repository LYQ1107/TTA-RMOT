"""Use different admission and deletion thresholds on real, causal visual witnesses."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_visibility_return as vis

NAME = 'face_asymmetric_witness_20261204'
OUT = Path('/dev/shm')/NAME
PUBLIC,formal,run = vis.PUBLIC,vis.formal,vis.run
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
REACH_PROTOCOL = PUBLIC/(NAME+'_REACH.md')
read,write,sha,pinned,verified = vis.read,vis.write,vis.sha,vis.pinned,vis.verified
ARMS = ('CLOCK','CROSS','CROSS_ADD','RSI')
METHODS = ('VIS_ADD','VIS_DROP',*ARMS,'CROSS_AT_ACTIVE','ACTIVE_AT_CROSS')
MODE = ('CLOCK','CROSS')
LOG_AREA = np.log(1.3)


def strong(p):
    return 1 if p >= .9 else -1 if p <= .05 else 0


def pairs(events,raw,q,t,j,sign,features,separation,require_source):
    """Return the newest qualifying earlier witness for each readout."""
    div = {}
    if require_source and sign < 0 and raw[q,j] > .10:
        return div
    for at,i in reversed(events):
        if t-at < separation:
            continue
        if require_source and sign < 0 and raw[q,i] > .10:
            continue
        if require_source and sign > 0 and max(raw[q,i],raw[q,j]) < .65:
            continue
        if 'CLOCK' not in div:
            div['CLOCK'] = at
        dx,area,clear = np.abs(features[i]-features[j])
        if dx >= .04 or area >= LOG_AREA or clear >= .20:
            div['CROSS'] = at
            break
    return div


def update(t,j,p,cell,raw,features,horizon,separation,history,known,require_source):
    direction = strong(p)
    if not direction:
        return
    state,stack = history.get(cell,(direction,[]))
    if state != direction:
        stack = []
        for arm in MODE:
            known[arm].pop(cell,None)
    stack = [(stamp,index) for stamp,index in stack if t-stamp < horizon]
    for arm,stamp in pairs(stack,raw,cell[0],t,j,direction,features,separation,require_source).items():
        known[arm][cell] = (stamp,t,direction)
    history[cell] = (direction,[*stack,(t,j)])


def live_state(state,where):
    return {cell:value for cell,value in state.items() if cell[1] in where}


def filtration(prob,base,obs,lock,features,stable,roots,peers,fps,*,require_source=True):
    results = {arm:base.copy() for arm in ARMS}
    events,direct = defaultdict(dict),defaultdict(dict)
    for t,q,k,_,p in roots:
        events[t].setdefault((q,k),[]).append(p)
        direct[t][q,k] = p
    for row in peers:
        for q,_,p in row['probabilities']:
            events[row['t']].setdefault((q,row['track']),[]).append(p)
    horizon = np.where(stable,3*fps,1.5*fps)
    spacing = fps/4
    history,pending = {},{}
    known = {arm:{} for arm in MODE}
    audit = defaultdict(dict)
    total,trace = Counter(),[]
    previous = None
    for t,ix in run.gaze.by_frame(obs).items():
        where = {int(obs[i,1]):int(i) for i in ix}
        if previous != t-1:
            history.clear()
            pending.clear()
            known = {arm:{} for arm in MODE}
        history = live_state(history,where)
        pending = {cell:stamp for cell,stamp in live_state(pending,where).items()
                   if t-stamp[0] < horizon[cell[0]]}
        known = {a:{cell:st for cell,st in live_state(vals,where).items()
                    if t-st[0] < horizon[cell[0]]} for a,vals in known.items()}
        feedback = []
        for cell,vote in direct.get(t,{}).items():
            old = pending.get(cell)
            if old is None or t-old[0] < spacing:
                continue
            issued,sign = pending.pop(cell)
            q,k = cell
            j = where[k]
            independent = float(prob[q,j])
            agree = .5*(vote+independent) if sign > 0 else 1.-.5*(vote+independent)
            feedback.append((sign,k,agree))
            trace.append((issued,int(t),q,k,sign,agree,vote))
        for cell,votes in events.get(t,{}).items():
            signs = {strong(p) for p in votes}-{0}
            if len(signs) == 2:
                history.pop(cell,None)
                for arm in MODE:
                    known[arm].pop(cell,None)
                total['opposing_same_frame'] += 1
                continue
            if signs:
                v = max(votes) if 1 in signs else min(votes)
                q,k = cell
                update(t,where[k],v,cell,prob,features,horizon[q],spacing,history,known,require_source)
        for arm,witnesses in known.items():
            for (q,k),(_,_,sign) in witnesses.items():
                j = where[k]
                selected = sign > 0
                if base[q,j] == selected or lock[q,j]:
                    continue
                total[f'{arm}_before_source'] += 1
                if require_source and ((selected and prob[q,j] < .50) or (not selected and prob[q,j] > .10)):
                    continue
                results[arm][q,j] = selected
                total[f'{arm}_{sign}'] += 1
                if arm == 'CROSS':
                    if selected:
                        results['CROSS_ADD'][q,j] = True
                    pending.setdefault((q,k),(int(t),sign))
                    ledger = audit[sign]
                    n,s = ledger.get(None,(0,0.))
                    nk,sk = ledger.get(k,(0,0.))
                    enough = len(ledger)-int(None in ledger)-int(k in ledger) >= 8
                    good = (2+s-sk)/(4+n-nk) >= .75
                    if not enough or good:
                        results['RSI'][q,j] = selected
                    else:
                        total[f'RSI_withheld_{sign}'] += 1
        # The corroborating root is observed only after the earlier action.
        for sign,k,score in feedback:
            proof = audit[sign]
            for key in (None,k):
                n,s = proof.get(key,(0,0.))
                proof[key] = n+1,s+score
            total[f'followup_{sign}'] += 1
            total[f'agreement_mass_{sign}'] += score
        previous = t
    return results,dict(total),trace


def contract():
    obs = np.array([[t,2] for t in (0,1,2,3,4,6)])
    p = np.array([[.8]*len(obs)])
    base = np.zeros_like(p,bool)
    lock = np.array([[True,True,True,False,False,False]])
    x = np.column_stack((np.arange(len(obs))*.02,np.zeros((len(obs),2))))
    book = [(0,0,2,'CROP',.98),(2,0,2,'CROP',.98)]
    got,stats,_ = filtration(p,base,obs,lock,x,np.array([True]),book,[],8)
    np.testing.assert_array_equal(got['CROSS_ADD'],[[0,0,0,1,1,0]])
    for name,r in got.items():
        np.testing.assert_array_equal(r,got['CROSS_ADD'])
    assert stats['CROSS_1']==2 and not stats.get('CROSS_-1')
    block = [*book,(3,0,2,'CROP',.01)]
    stopped,_,_ = filtration(p,base,obs,lock,x,np.array([True]),block,[],8)
    assert not stopped['CROSS'].any()
    placebo = x*0
    control,_,_ = filtration(p,base,obs,lock,placebo,np.array([True]),book,[],8)
    assert control['CLOCK'].any() and not control['CROSS'].any()
    print('PASS distinct causal witnesses, no cross-gap extension, add-only and source gates',flush=True)


def unit(job,*,scope=False):
    item,proof,visibility,evidence = job
    guard = run.gaze.generation_guard()
    start = perf_counter()
    key,spec,plan,source,_,target,md,obs,_,raw,case = formal.inputs(item)
    u = verified(proof)
    assert not u['GT_open_attempts'] and u['key'] == key
    shape = run.official.fair.source_mask(u['tasks']['BASE'],u['pins']['BASE'],md)
    old = run.official.fair.source_mask(u['tasks']['ADAPT'],u['pins']['ADAPT'],md)
    canonical = formal.OUT/'predictions'/key/'sealed.json'
    assert u['parent'][0] == str(canonical)
    old_parent = verified(u['parent'])
    assert u['pins']['BASE'] == old_parent['pins']['ACTIVE_HOLD']
    d,v = key.split('/')
    picture = verified(visibility[f'{target}/{v}'])
    file = Path(picture['matrix'][0])
    assert sha(file) == picture['matrix'][1] and not picture['GT_open_attempts']
    with np.load(file) as a:
        np.testing.assert_array_equal(a['obs'],obs)
        q = a['quality']
    width = picture['canvas'][0]
    boxes = np.array([line.split(',')[2:6] for line in md['videos'][v]['lines']],float)
    features = np.c_[(boxes[:,0] + .5*boxes[:,2])/width,np.log(np.maximum(1.,boxes[:,2]*boxes[:,3])),q]
    slots = run.addresses(spec)[2]['ACTIVE']
    book,paid,peers = formal.previous.measured(key,'ACTIVE',slots,case,md,evidence)
    assert all(max(x['causal_frames']) <= x['frame_id'] for x in book)
    assert len(paid) == len(slots)
    fps = run.archive.FPS[target]
    paid_slots = [(t,q0,k) for t,q0,k,_,_ in paid] + [
        (r['t'],i,r['track']) for r in peers for i,_,_ in r['probabilities']]
    lock = vis.root_lock(obs,shape.shape,paid_slots,fps)
    stable = np.array([vis.stable(e['query_text']) for e in md['episodes']])
    p = expit(raw)
    result,stats,trace = filtration(p,shape,obs,lock,features,stable,paid,peers,fps,
                                   require_source=not scope)
    stop = plan['mid']
    visible = obs[:,0] <= stop
    short,_,prior = filtration(p[:,visible],shape[:,visible],obs[visible],lock[:,visible],features[visible],
                              stable,[r for r in paid if r[0] <= stop],[r for r in peers if r['t'] <= stop],fps,
                              require_source=not scope)
    assert prior == [r for r in trace if r[1] <= stop]
    for arm,out in short.items():
        np.testing.assert_array_equal(out,result[arm][:,visible])
    if scope:
        dest = OUT/'scope'/key
        archive = dest/'addresses.npz'
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(archive,shape=shape.shape,
            **{a:np.packbits((shape!=result[a]).ravel()) for a in MODE})
        assert not guard
        receipt = dest/'sealed.json'
        write(receipt,dict(key=key,addresses=pinned(archive),source=proof,GT_open_attempts=0))
        return key,pinned(receipt)
    out = result['CROSS']
    result.update(VIS_ADD=shape|old,VIS_DROP=shape&old,
                  CROSS_AT_ACTIVE=vis.project(vis.operational_order(raw,out,obs),shape,lock,obs),
                  ACTIVE_AT_CROSS=vis.project(vis.operational_order(raw,shape,obs),out,lock,obs))
    dest = OUT/'outputs'/key
    tasks = {a:u['tasks'][a] for a in ('BASE','FORMAL','ADAPT')}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=u['pins']['BASE'])
    seen = dict(BASE=shape,ADAPT=old)
    for arm,z in result.items():
        np.testing.assert_array_equal(z[lock],shape[lock])
        same = next((k for k,seen_mask in seen.items() if np.array_equal(seen_mask,z)),None)
        tasks[arm] = tasks[same] if same else run.official.compact.save_mask(dest/arm,md,z.ravel(),card,arm,tasks['BASE'])
        seen[arm] = z
    audit = dest/'feedback.json'
    write(audit,dict(records=trace,target=target,video=v,GT_open_attempts=0))
    assert not guard
    return run.official.seal(dest,dict(key=key,tasks=tasks,feedback=pinned(audit),inputs=proof,
        audit=dict(stats=stats,changes={k:int((z!=shape).sum()) for k,z in result.items()},prefix=True,
                   queries=len(shape),calls=len(paid),additional=sum(len(r['probabilities']) for r in peers),
                   tokens=plan['tokens'],seconds=perf_counter()-start)))


def inputs():
    vis_seal_path = vis.OUT/'before_GT.json'
    sealed = read(vis_seal_path)
    vis_plan = verified((str(vis.OUT/'plan.json'),sealed['sources'][str(vis.OUT/'plan.json')]))
    index = verified(vis_plan['slot_index'])
    old = verified(read(formal.OUT/'plan.json')['previous_plan'])
    evidence = {kind:verified(pin) for kind,pin in old['evidence'].items()}
    assert len(sealed['units']) == 148 and not sealed['GT_open_attempts']
    slots = {verified((p,h))['key']:(p,h) for p,h in sealed['units'].items()}
    jobs = [((key,desc),slots[key],vis_plan['image_records'],evidence) for key,desc in index['units'].items()]
    return jobs,vis_seal_path,old


def generate():
    guard = run.gaze.generation_guard()
    contract()
    start = perf_counter()
    jobs,vis_seal_path,old = inputs()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(unit,jobs))
    totals = Counter()
    for pin in units.items():
        a = verified(pin)['audit']
        totals.update({k:a[k] for k in ('queries','calls','additional','tokens')})
    assert totals == dict(queries=3506,calls=14038,additional=132819,tokens=2422554)
    assert not guard and len(units) == 148
    write(OUT/'before_GT.json',dict(units=units,totals=totals,sources=dict(map(pinned,(
          vis_seal_path,PROTOCOL,*(Path(p[0]) for p in old['evidence'].values())))),
          seconds=perf_counter()-start,GT_open_attempts=0))
    print('ASYMMETRIC ROSTERS SEALED',dict(totals),flush=True)


def scope():
    from functools import partial

    guard = run.gaze.generation_guard()
    start = perf_counter()
    p = OUT/'before_GT.json'
    z = read(p)
    assert len(z['units']) == 148 and not z['GT_open_attempts']
    jobs,_,_ = inputs()
    with ProcessPoolExecutor(12) as pool:
        records = dict(pool.map(partial(unit,scope=True),jobs))
    assert len(records) == 148 and not guard
    write(OUT/'scope.json',dict(units=records,master=pinned(p),protocol=pinned(REACH_PROTOCOL),
                                seconds=perf_counter()-start,GT_open_attempts=0))
    print('PAID-WITNESS CAPACITY SEALED',len(records),flush=True)


def scope_check(job):
    from scripts.a800_face_proxy_risk import truth

    item,primary = job
    u = verified(item)
    assert not u['GT_open_attempts']
    d,v = u['key'].split('/')
    target = run.gaze.PAIRS[d][1]
    path = OUT/'outputs'/u['key']/'sealed.json'
    z = verified((str(path),primary[str(path)]))
    assert z['inputs'] == u['source']
    md = run.gaze.subset_metadata(target,v)
    base = run.official.fair.source_mask(z['tasks']['BASE'],z['pins']['BASE'],md)
    new = run.official.fair.source_mask(z['tasks']['CROSS'],z['pins']['CROSS'],md)
    archive = Path(u['addresses'][0])
    assert sha(archive) == u['addresses'][1]
    masks = {'ACTUAL':base!=new}
    with np.load(archive) as f:
        assert tuple(f['shape']) == base.shape
        for arm in MODE:
            masks[arm] = np.unpackbits(f[arm],count=base.size).reshape(base.shape).astype(bool)
    y = truth(md,target,v)
    miss,extra = y&~base,~y&base
    result = {a:dict(actions=int(m.sum()),missed=int((m&miss).sum()),surplus=int((m&extra).sum()))
              for a,m in masks.items()}
    return d,result,dict(missed=int(miss.sum()),surplus=int(extra.sum()))


def reach():
    p = OUT/'scope.json'
    r = read(p)
    assert not r['GT_open_attempts'] and len(r['units']) == 148
    assert tuple(r['protocol']) == pinned(REACH_PROTOCOL)
    z = verified(r['master'])
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(scope_check,[(item,z['units']) for item in r['units'].values()]))
    targets = defaultdict(lambda:defaultdict(Counter))
    for d,attrs,base in rows:
        for arm,v in attrs.items():
            targets[d][arm].update(v)
        targets[d]['BASE'].update(base)
    write(OUT/'reach.json',dict(input=pinned(p),coverage=targets))
    print('PAID-WITNESS CAPACITY',dict(targets),flush=True)


def audit_oracle(item):
    from scripts.a800_face_proxy_risk import truth

    p = verified(item)
    proof = verified(p['feedback'])
    assert not p['GT_open_attempts'] and not proof['GT_open_attempts']
    d,v = p['key'].split('/')
    target = proof['target']
    assert proof['video'] == v
    if not proof['records']:
        return d,{}
    md = run.gaze.subset_metadata(target,v)
    labels = truth(md,target,v)
    lookup = {tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    groups = defaultdict(Counter)
    for earlier,t,q,k,sign,agreement,teacher in proof['records']:
        want = sign > 0
        actual_now = bool(labels[q,lookup[t,k]]) == want
        earlier_ok = bool(labels[q,lookup[earlier,k]]) == want
        groups[sign].update(n=1,gt_match=actual_now,gt_match_at_action=earlier_ok,
                            teacher_match=(teacher>=.5)==want,shared_feedback=agreement)
    return d,groups


def evaluate():
    pre = OUT/'before_GT.json'
    z = read(pre)
    assert len(z['units']) == 148 and not z['GT_open_attempts']
    phase = read(formal.previous.OUT/'before_GT.json')
    order = [verified(pin)['key'] for pin in phase['units'].items()]
    outcome = run.official.evaluate(OUT,methods=METHODS,expected_units=148,unit_order=order,
           comparisons=[(a,'BASE') for a in ('FORMAL','ADAPT',*METHODS)]
                       +[('CROSS','ACTIVE_AT_CROSS'),('CROSS','CLOCK'),('RSI','CROSS')])
    by = outcome['metrics']['native']
    previous = read(PUBLIC/(vis.NAME+'.json'))['native']
    for d,row in by.items():
        for a in ('BASE','FORMAL','ADAPT'):
            assert row[a]['HOTA'] == previous[d][a]['HOTA']
    macro = {a:mean(row[a]['HOTA'] for row in by.values()) for a in next(iter(by.values()))}
    n = sum(row['CROSS']['HOTA'] > row['BASE']['HOTA'] for row in by.values())
    gate = (macro['CROSS']-macro['BASE'] >= .2 and n >= 4 and macro['CROSS_AT_ACTIVE'] > macro['BASE']
            and macro['CROSS'] > macro['ACTIVE_AT_CROSS'])
    with ProcessPoolExecutor(12) as pool:
        audits = list(pool.map(audit_oracle,z['units'].items()))
    verification = defaultdict(lambda:defaultdict(Counter))
    for d,book in audits:
        for s,row in book.items():
            verification[d][s].update(row)
    write(OUT/'result.json',dict(macro=macro,wins=n,gate=gate,metrics=outcome,
                                feedback=verification,seal=pinned(pre)))
    print('ASYMMETRIC OFFICIAL',macro,n,gate,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate','scope','reach'))
    globals()[parser.parse_args().stage]()
