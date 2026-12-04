"""Decode preference and cardinality separately from already-paid two-object views."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
from scipy.special import expit, logit

import a800_face_peripheral_sampling as visual

OUT = Path('/dev/shm/face_joint_count_filter_20261204')
pair = visual.pair
gaze, official, ledger = visual.gaze, visual.official, visual.ledger
read, write, pin, verify = visual.read, visual.write, visual.pin, visual.verify
Method = ('RANK', 'IND', 'BOUND', 'RSI')
Vision = ('UNIFORM', 'XY')
METHODS = ('DEBIT', 'XY_DIRECT', *(v+'_'+m for v in Vision for m in Method))
STRENGTH = 8.0
FIXED = .75


def count_evidence(p, independent):
    a,b = p
    if independent:
        return np.array([(1-a)*(1-b), a*(1-b)+(1-a)*b, a*b])
    return np.array([max(0.,1.-a-b), abs(a-b), max(0.,a+b-1.)])


def choose(k, p, mode, w):
    if mode=='RANK':
        return k, 0.
    x = count_evidence(p, mode=='IND')
    allowed = np.abs(np.arange(3)-k)<=1
    alternatives = np.where(allowed,x,-1.)
    alternative = int(np.argmax(alternatives))
    if alternative!=k and w*x[alternative]>.5:
        return alternative, float(w*x[alternative])
    return k, 0.


def weight(data):
    return float(np.clip((STRENGTH*FIXED+data[0])/(STRENGTH+data[1]),0,1))


def max_matching(rows):
    endpoints = {tr for ids,_,_,_ in rows for tr in ids}
    if len(endpoints)==2*len(rows):
        return rows
    g = nx.Graph()
    payload = {}
    for ids,z,output,gain in sorted(rows,key=lambda x:x[0]):
        x,y = sorted(ids)
        assert (x,y) not in payload
        g.add_edge(x,y,weight=gain)
        payload[x,y] = (ids,z,output,gain)
    return [payload[tuple(sorted(a))] for a in sorted(nx.max_weight_matching(g,maxcardinality=False))]


def event_rows(records):
    event = defaultdict(list)
    for row in records:
        ids = int(row['old']),int(row['new'])
        for q,a,b in zip(row['queries'],row['p_old'],row['p_new'],strict=True):
            event[int(row['t'])].append((q,ids,(a,b)))
    return {f:sorted(r) for f,r in event.items()}


def apply(obs, base, raw, roots, events, fps, support_seconds=2):
    live = {}
    pending = {}
    already = set()
    evidence = defaultdict(dict)
    global_stats = np.zeros(2)
    per_id = defaultdict(lambda:np.zeros(2))
    decisions = {m:base.copy() for m in Method}
    counts = {m:Counter() for m in Method}
    history = []
    horizon = support_seconds*fps
    feedback_horizon = 2*fps
    for t, col in gaze.by_frame(obs).items():
        t = int(t)
        i = {int(obs[j,1]): j for j in col}
        continuing = {k for k in i if live.get(k)==t-1}
        roots_t = roots.get(t,{})
        arrivals = events.get(t,())
        updated = set(roots_t)
        for q,ks,_ in arrivals:
            for k in ks:
                assert (q,k) not in roots_t and k in i
                updated.add((q,k))
        proposals = {m:defaultdict(list) for m in Method}
        for q,edges in list(evidence.items()):
            for ks,(at,p,gap) in list(edges.items()):
                if t-at>=horizon or any(k not in continuing or (q,k) in updated for k in ks):
                    del edges[ks]
            if not edges:
                del evidence[q]
        for q,ks,p in arrivals:
            assert len(set(ks))==2 and ks not in evidence[q]
            gap = float(logit(np.clip(p[0],1e-6,1-1e-6))-logit(np.clip(p[1],1e-6,1-1e-6)))
            evidence[q][ks] = (t,p,gap)
            w = weight(global_stats-per_id[ks[0]]-per_id[ks[1]])
            for k,prob in zip(ks,p,strict=True):
                cell = q,k
                assert cell not in roots_t
                source = float(expit(raw[q,i[k]]))
                pending[cell] = (t,float(prob),source,float(source+w*(prob-source)))
        for q, edges in evidence.items():
            for ks,(at,p,gap) in edges.items():
                cols = [i[k] for k in ks]
                bits = base[q,cols]
                k = int(bits.sum())
                strong = abs(gap)>=np.log(2.) and max(p)>=.5
                ranking = (0,1) if gap>=0 else (1,0)
                if not strong:
                    ranking = tuple(sorted(range(2),key=lambda j:(not bits[j],-raw[q,cols[j]],ks[j])))
                w_rsi = weight(global_stats-per_id[ks[0]]-per_id[ks[1]])
                for m in Method:
                    count, confidence = choose(k,p,m,w_rsi if m=='RSI' else FIXED)
                    counts[m]['eligible']+=1
                    if not strong and count==k:
                        continue
                    result = np.zeros(2,dtype=bool)
                    result[list(ranking[:count])] = True
                    if np.array_equal(result,bits):
                        continue
                    age = 1.-(t-at)/horizon
                    gain = age * max(confidence, min(1.,abs(gap)/4.))
                    proposals[m][q].append((ks,cols,result,gain))
        for m, sheet in proposals.items():
            for q, rows in sheet.items():
                for ks,cols,output,_ in max_matching(rows):
                    for tr in ks:
                        assert (q,tr) not in roots_t
                    decisions[m][q,cols] = output
                    delta = int(output.sum())-int(base[q,cols].sum())
                    counts[m]['edited_pairs']+=1
                    counts[m]['plus']+=delta==1
                    counts[m]['minus']+=delta==-1
                    counts[m]['swaps']+=delta==0
                    if m=='RANK':
                        assert delta==0
        # Only a new, separately paid root can validate previously emitted evidence.
        for cell,old in list(pending.items()):
            at,p,source,mixture = old
            q,k = cell
            if at==t:
                continue
            if k not in continuing or t-at>feedback_horizon:
                del pending[cell]
                continue
            if cell in roots_t:
                del pending[cell]
                if cell in already:
                    continue
                already.add(cell)
                target = float(roots_t[cell])
                delta = p-source
                inc = np.array([delta*(target-source),delta*delta])
                global_stats += inc
                per_id[k] += inc
                history.append([t,at,q,k,target,p,source,mixture])
        live.update({k:t for k in i})
    return decisions,counts,history


def contract():
    for a in np.linspace(0.,1.,11):
        for b in np.linspace(0.,1.,11):
            lo = max(0.,a+b-1.)
            hi = min(a,b)
            for cross in (lo, .5*(lo+hi), hi):
                truth = np.array([1-a-b+cross,a+b-2*cross,cross])
                assert (count_evidence((a,b),False)<=truth+1e-12).all()
            np.testing.assert_allclose(count_evidence((a,b),True).sum(),1.)
    assert choose(1,(.99,.98),'BOUND',.75)[0]==2
    assert choose(2,(.02,.12),'BOUND',.75)[0]==2
    graph = [((1,2),(),(),.5),((2,3),(),(),.9),((3,4),(),(),.6)]
    assert sum(z[3] for z in max_matching(graph))==1.1
    obs = np.array([[i,k] for i in (1,2,3,4,6,7) for k in (1,2,3) if (i,k)!=(4,2)])
    base = np.broadcast_to((obs[:,1]==2)[None,:],(1,len(obs)))
    roots = {3:{(0,2):.95}}
    effects = {1:[(0,(1,2),(.94,.04))],6:[(0,(2,3),(.99,.96))]}
    raw = np.zeros(base.shape)
    out,count,history=apply(obs,base,raw,roots,effects,2)
    assert len(history)==1 and history[0][:4]==[3,1,0,2]
    assert out['RANK'][0,0] and not out['RANK'][0,1] and out['RANK'][0,7]
    assert not out['RANK'][0,8] and out['BOUND'][0,-1]
    keep = obs[:,0]<=3
    partial,_,feedback = apply(obs[keep],base[:,keep],raw[:,keep],roots,effects,2)
    assert history==feedback
    for m in Method:
        np.testing.assert_array_equal(out[m][:,keep],partial[m])
    assert count['RANK']['plus']==count['RANK']['minus']==0
    assert weight(np.zeros(2))==.75
    print('PASS exact marginals and bounds, no duplicate identities, causal feedback and prefix',flush=True)


def prepare(ref):
    guard = gaze.generation_guard()
    new_obs, prior = map(verify,ref)
    old = verify(new_obs['source'])
    source = verify(old['parent'])
    plan = verify(source['plan'])
    key = old['key']
    assert prior['key']==key and not new_obs['GT_open_attempts']
    root,md,obs,base,raw,attrs,_,fps,books,roots,mid = pair.parent.setup(key,plan['basis'])
    d,v = key.split('/')
    neutral = []
    for event in plan['schedules']['SPREAD']:
        if not event['moved']:
            t,k = event['t'],event['source_k']
            probs = pair.focus.scores(books['focus'][t,k])['FOCUS_VCD']
            neutral.extend((t,q,k,float(p)) for q,p in zip(event['queries'],probs,strict=True))
    anchor,_ = pair.parent.readout(obs,base,raw,roots,attrs,fps,neutral)
    prefix = obs[:,0]<=mid
    shorter = (obs[prefix],base[:,prefix],raw[:,prefix],{t:r for t,r in roots.items() if t<=mid},attrs,fps)
    half,_ = pair.parent.readout(*shorter,[z for z in neutral if z[0]<=mid])
    np.testing.assert_array_equal(half,anchor[:,prefix])
    labels = {'BASE':'BASE', 'XY_DIRECT':'FOVEAL_XY'}
    tasks = {a:prior['tasks'][b] for a,b in labels.items()}
    folder = OUT/'tracking'/'masks'/key
    transform = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=prior['pins']['BASE'])
    masks = {}
    for a,x in tasks.items():
        z=official.fair.source_mask(x,prior['pins'][labels[a]],md)
        masks[np.packbits(z).tobytes()]=x

    def seal(label,result):
        sig = np.packbits(result).tobytes()
        if sig not in masks:
            masks[sig] = official.compact.save_mask(
                folder/label,md,result.ravel(),transform,label,tasks['BASE'])
        tasks[label] = masks[sig]

    seal('DEBIT',anchor)
    summary = {}
    for label,records in zip(Vision,(old['records'],new_obs['variants']['FOVEAL_XY']),strict=True):
        events = event_rows(records)
        data,counts,history = apply(obs,anchor,raw,roots,events,fps)
        cropped,counters,feedback = apply(obs[prefix],half,raw[:,prefix],shorter[3],
                                          {t:r for t,r in events.items() if t<=mid},fps)
        assert [z for z in history if z[0]<=mid]==feedback
        for m,output in data.items():
            np.testing.assert_array_equal(output[:,prefix],cropped[m])
            seal(label+'_'+m,output)
        summary[label]=dict(events=sum(map(len,events.values())),feedback=history,changes=counts)
    assert not guard
    return official.seal(folder,dict(key=key,tasks=tasks,audit=dict(inputs=ref,video_queries=len(md['episodes']),
                         summary=summary,verified_prefix=True)))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    src = visual.OUT/'evidence.json'
    base = visual.OUT/'tracking'/'before_GT.json'
    evidence = read(src)
    assert not evidence['GT_open_attempts'] and all(v<=.075 for v in evidence['p99'].values())
    previous = ledger.sources(base)
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(prepare,[(s,previous[k]) for k,s in evidence['units'].items()]))
    assert len(units)==8 and not guard
    x = [verify(z) for z in units.items()]
    assert sum(y['audit']['video_queries'] for y in x)==1724
    assert all(sum(y['audit']['summary'][a]['events'] for y in x)==642*8 for a in Vision)
    write(OUT/'tracking'/'before_GT.json',dict(units=units,totals=dict(videos=8,queries=1724),
          sources=dict(map(pin,(src,base,OUT/'PROTOCOL.md'))),seconds=perf_counter()-start,GT_open_attempts=0))


def query_diagnostics(stamp):
    from scripts.a800_face_proxy_risk import truth

    r=verify(stamp)
    d,v=r['key'].split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    frames=obs[:,0]
    order=np.argsort(frames,kind='stable')
    ends=np.unique(frames[order],return_index=True)[1]
    y=truth(md,target,v)
    expected=np.add.reduceat(y[:,order],ends,axis=1)
    rows={a:official.fair.source_mask(t,r['pins'][a],md) for a,t in r['tasks'].items()}
    columns={tuple(o):i for i,o in enumerate(obs)}
    result={}
    parent=rows['DEBIT']
    nsums=np.add.reduceat(parent[:,order],ends,axis=1)
    for a,m in rows.items():
        predicted=np.add.reduceat(m[:,order],ends,axis=1)
        if a.endswith('_RANK'):
            np.testing.assert_array_equal(predicted,nsums)
        parent_key=(a.split('_')[0]+'_RANK') if a.startswith(('UNIFORM_','XY_')) and a not in ('XY_DIRECT',) else 'BASE'
        parent_mask=rows[parent_key]
        on=m&~parent_mask
        off=parent_mask&~m
        result[a]=dict(count_error=int(abs(expected-predicted).sum()),
           over_count=int(np.maximum(predicted-expected,0).sum()),
           under_count=int(np.maximum(expected-predicted,0).sum()),
           correct_counts=int((predicted==expected).sum()),frame_queries=int(expected.size),
           changed_counts=int((predicted!=nsums).sum()),
           recovered=int((on&y).sum()),lost=int((off&y).sum()),
           new_false_positive=int((on&~y).sum()),removed_false_positive=int((off&~y).sum()),
           comparison=parent_key)
    quality={}
    for a,x in r['audit']['summary'].items():
        losses=Counter()
        for t,at,q,k,goal,p,source,mixture in x['feedback']:
            match=float(y[q,columns[t,k]])
            losses['roots']+=1
            for name,p_x in zip(('teacher','source','mix'),(p,source,mixture),strict=True):
                losses[name+'_vs_root']+=(p_x-goal)**2
                losses[name+'_vs_match']+=(p_x-match)**2
        quality[a]=dict(losses)
    return d,result,quality


def evaluate():
    ledger.canonical_oracle()
    root=OUT/'tracking'
    r=official.evaluate(root,methods=METHODS,expected_units=8,
        aggregate_existing=(root/'official_receipts.json').exists())
    prior=read(visual.OUT/'RESULT.json')['result']['metrics']['native']
    native=r['metrics']['native']
    for d,s in native.items():
        for a,b in (('BASE','BASE'),('XY_DIRECT','FOVEAL_XY')):
            assert abs(s[a]['HOTA']-prior[d][b]['HOTA'])<1e-9
    detail,feedback = defaultdict(lambda:defaultdict(Counter)),defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(8) as pool:
        for d,units,f in pool.map(query_diagnostics,read(root/'before_GT.json')['units'].items()):
            for a, x in units.items():
                detail[d][a].update({k:v for k,v in x.items() if k!='comparison'})
            for a,x in f.items():
                feedback[d][a].update(x)
    gates={a:{d:dict(
            over_direct=x['XY_'+a]['HOTA']>x['XY_DIRECT']['HOTA'],
            over_uniform=x['XY_'+a]['HOTA']>x['UNIFORM_'+a]['HOTA'],
            recall_preserved=x['XY_'+a]['DetRe']>=x['XY_RANK']['DetRe']-.1)
            for d,x in native.items()} for a in ('BOUND','RSI')}
    write(OUT/'RESULT.json',dict(result=r,metrics=detail,feedback=feedback,gates=gates,
             passes={a:all(all(x.values()) for x in d.values()) for a,d in gates.items()},
             predictions=pin(root/'before_GT.json')))
    print('OFFICIAL', {d:{a:x['HOTA'] for a,x in m.items()} for d,m in native.items()},gates,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
