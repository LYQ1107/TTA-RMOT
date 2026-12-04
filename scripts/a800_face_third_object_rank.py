"""Compare paid low- and high-resolution evidence while preserving anchor counts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logit

import a800_face_third_object as previous

OUT = Path('/dev/shm/face_third_object_rank_20261204')
gaze, official, ledger = previous.gaze, previous.official, previous.ledger
read, write, pin, verify = previous.read, previous.write, previous.pin, previous.verify
RULES = ('SOURCE','RAW','CAL','RSI')
DONORS = ('NATIVE','COMMON')
METHODS = ('COMMON', 'ORIGINAL_FIXED', *(f'{r}_{h}' for h in DONORS for r in RULES))
PRIOR = 4.


def odds(p):
    return float(logit(np.clip(p,expit(-5.),expit(5.))))


def scale_parameters(stats):
    n,x,y,x2,xy = stats
    aa = n + PRIOR
    bb = x2 + PRIOR
    det = aa * bb - x*x
    assert det > 0.
    offset = (y*bb - x*(xy+PRIOR))/det
    slope = (aa*(xy+PRIOR) - x*y)/det
    return float(np.clip(offset,-2.,2.)),float(np.clip(slope,.5,2.))


def combine_weight(stats):
    xy,xx=stats
    return float(np.clip((6.+xy)/(8.+xx),0.,1.))


def candidate_matching(matrix):
    if not matrix.size or not (matrix>0.).any():
        return []
    n,m=matrix.shape
    augmented=np.zeros((n+m,n+m))
    augmented[:n,:m]=matrix
    a,b=linear_sum_assignment(augmented,maximize=True)
    return [(int(i),int(j),float(augmented[i,j])) for i,j in zip(a,b,strict=True)
            if i<n and j<m and augmented[i,j]>0.]


def offers(record):
    plan=verify(record['source'])
    old,_,_=previous.inputs(plan['key'],plan['input'])
    rows={(x['t'],x['slot']):x for x in old['variants']['FOVEAL_XY']}
    result=defaultdict(list)
    for stage in plan['actions']:
        t,k,l=stage['t'],stage['old'],stage['new']
        if stage['reason']!='NEW':
            archive=rows[t,stage['slot']]
            for key, probs in ((k,archive['p_old']),(l,archive['p_new'])):
                for q,p in zip(archive['queries'],probs,strict=True):
                    result[t].append((q,key,'HIGH',float(p)))
            continue
        acquired=record['results'][f'{t}/{stage["slot"]}']['SPLIT_NEW']
        for key, qs, label, group in ((k,stage['primary'],'HIGH','primary'),
                (l,stage['secondary'],'LOW','secondary'),(stage['third'],stage['addition'],'THIRD','addition')):
            result[t].extend((q,key,label,float(p)) for q,p in zip(qs,acquired[group],strict=True))
        result[t].extend((q,l,'CANCEL',0.) for q in stage['addition'])
    for t,choices in result.items():
        assert len({(q,k) for q,k,_,_ in choices})==len(choices)
        choices.sort()
    return result


def run_frames(obs, raw, types, anchors, roots, evidence, fps):
    cut=10*fps
    check=2*fps
    observations=defaultdict(dict)
    scale_total=np.zeros(5)
    scale_individual=defaultdict(lambda:np.zeros(5))
    fit_total=np.zeros(2)
    fit_individual=defaultdict(lambda:np.zeros(2))
    last_by_view={}
    take_original=set()
    previous_tracks={}
    history=[]
    eligible=[]
    edits=defaultdict(list)
    counts=Counter()
    retained={(d,r):anchors[d].copy() for d in DONORS for r in RULES}

    for t,c in gaze.by_frame(obs).items():
        t=int(t)
        here={int(obs[j,1]):int(j) for j in c}
        continuous={k for k in here if previous_tracks.get(k)==t-1}
        native=roots.get(t,{})
        for label,nodes in list(observations.items()):
            for k,data in list(nodes.items()):
                if k not in continuous or t-data[0]>=cut:
                    del nodes[k]
            if not nodes:
                del observations[label]
        forecast_deltas=[]
        for (q,k),outcome in sorted(native.items()):
            former=observations.get(q,{}).pop(k,None)
            last_by_view.pop((q,k),None)
            if former is None or t-former[0]>check or (q,k) in take_original:
                continue
            take_original.add((q,k))
            at,mode,_,first,model,prior=former
            e=first-model
            forecast_deltas.append((k,np.array([e*(outcome-model),e*e])))
            history.append([t,at,q,k,'ROOT',mode,float(outcome),first,model,prior])
        calibrate=[]
        for q,k,mode,p in evidence.get(t,()):
            if mode=='CANCEL':
                observations.get(q,{}).pop(k,None)
                last_by_view.pop((q,k),None)
                continue
            assert (q,k) not in native and k in here
            if k not in continuous:
                last_by_view.pop((q,k),None)
            joint=last_by_view.setdefault((q,k),{})
            view='HIGH' if mode=='HIGH' else 'LOW'
            other='LOW' if view=='HIGH' else 'HIGH'
            old=joint.get(other)
            if old is not None and 0<t-old[0]<=check:
                a,b=(old[1],p) if view=='HIGH' else (p,old[1])
                x,y=odds(a),odds(b)
                calibrate.append((k,np.array([1.,x,y,x*x,x*y])))
                history.append([t,old[0],q,k,'CROSS_VIEW',view,a,b])
            joint[view]=(t,p)
            a,b=scale_parameters(scale_total-scale_individual[k])
            first=p if view=='HIGH' else float(expit(a+b*odds(p)))
            model=float(expit(raw[q,here[k]]))
            mix=combine_weight(fit_total-fit_individual[k])
            observations[q][k]=(t,mode,p,first,model,model+mix*(first-model))

        for q,nodes in observations.items():
            if len(nodes)<2 or not any(x[1]=='THIRD' for x in nodes.values()):
                continue
            track=sorted(nodes)
            eligible.append([t,q,[[k,int(types[here[k]]),nodes[k][1]=='THIRD',
                      *[bool(anchors[d][q,here[k]]) for d in DONORS]] for k in track]])
            for donor in DONORS:
                base=anchors[donor]
                selected=[k for k in track if base[q,here[k]]]
                alternate=[k for k in track if not base[q,here[k]]]
                if not selected or not alternate:
                    continue
                matrices={r:np.zeros((len(selected),len(alternate))) for r in RULES}
                for i,a in enumerate(selected):
                    old_a,mode_a,p_a,*_=nodes[a]
                    for j,b in enumerate(alternate):
                        old_b,mode_b,p_b,*_=nodes[b]
                        if (mode_a!='THIRD' and mode_b!='THIRD') or types[here[a]]!=types[here[b]]:
                            continue
                        counts[donor+'_reachable_pairs']+=1
                        src_a,src_b=(float(expit(raw[q,here[k]])) for k in (a,b))
                        x=scale_total-scale_individual[a]-scale_individual[b]
                        bias,slope=scale_parameters(x)
                        pa=p_a if mode_a=='HIGH' else float(expit(bias+slope*odds(p_a)))
                        pb=p_b if mode_b=='HIGH' else float(expit(bias+slope*odds(p_b)))
                        w=combine_weight(fit_total-fit_individual[a]-fit_individual[b])
                        pair=((src_a,src_b),(p_a,p_b),(pa,pb),
                              (src_a+w*(pa-src_a),src_b+w*(pb-src_b)))
                        for rule,(u,v) in zip(RULES,pair,strict=True):
                            if v>=.5 and v-u>=.20:
                                matrices[rule][i,j]=v-u
                for r in RULES:
                    result=retained[donor,r]
                    for i,j,gain in candidate_matching(matrices[r]):
                        a,b=selected[i],alternate[j]
                        assert (q,a) not in native and (q,b) not in native
                        result[q,here[a]]=False
                        result[q,here[b]]=True
                        edits[donor,r].append([t,q,a,b,gain])

        for k,x in calibrate:
            scale_total+=x
            scale_individual[k]+=x
        for k,x in forecast_deltas:
            fit_total+=x
            fit_individual[k]+=x
        previous_tracks.update({k:t for k in here})
    return retained,edits,history,eligible,counts


def check_matching():
    m=np.array([[.9,.7],[.75,0.]])
    assert {(i,j) for i,j,_ in candidate_matching(m)}=={(0,1),(1,0)}
    np.testing.assert_allclose(scale_parameters(np.zeros(5)),[0.,1.])
    assert combine_weight(np.zeros(2))==.75
    obs=np.asarray([(t,k) for t in range(1,8) for k in (1,2) if (t,k)!=(4,2)])
    anchor=(obs[:,1]==1)[None,:]
    raw=np.zeros(anchor.shape)
    t0=np.ones(len(obs),dtype=int)
    events={1:[(0,1,'HIGH',.10),(0,2,'THIRD',.91)],2:[(0,2,'HIGH',.95)],
            3:[(0,1,'THIRD',.88)],5:[(0,2,'THIRD',.92)]}
    roots={6:{(0,2):.95}}
    anchors={a:anchor for a in DONORS}
    full=run_frames(obs,raw,t0,anchors,roots,events,2)
    assert full[0]['NATIVE','RAW'][0,1] and not full[0]['NATIVE','RAW'][0,0]
    assert [e[4] for e in full[2]].count('CROSS_VIEW')==2
    assert [e[4] for e in full[2]].count('ROOT')==1
    prefix=obs[:,0]<=3
    first=run_frames(obs[prefix],raw[:,prefix],t0[prefix],{a:anchor[:,prefix] for a in DONORS},
                     roots,{t:r for t,r in events.items() if t<=3},2)
    assert first[2]==[x for x in full[2] if x[0]<=3]
    for a,p in first[0].items():
        np.testing.assert_array_equal(p,full[0][a][:,prefix])
    print('PASS exact assignment, cross-resolution prequential evidence, root protection and prefix',flush=True)


def generate_one(ref):
    guard=gaze.generation_guard()
    parent=verify(ref)
    key=parent['key']
    d,v=key.split('/')
    teacher=verify(parent['audit']['source'])
    pre=verify(teacher['source'])
    anchor_xy,_plan,(_,md,obs,_,raw,_,_,fps,_,roots,mid)=previous.inputs(key,pre['input'])
    types=_types(md,v)
    clock=offers(teacher)
    tasks={a:parent['tasks'][b] for a,b in (('BASE','SPLIT_NEW'),('COMMON','SPLIT_NEW_FIXED'),
                                          ('ORIGINAL_FIXED','ORIGINAL_FIXED'))}
    pins={a:parent['pins'][b] for a,b in (('BASE','SPLIT_NEW'),('COMMON','SPLIT_NEW_FIXED'),
                                          ('ORIGINAL_FIXED','ORIGINAL_FIXED'))}
    anchors={a:official.fair.source_mask(tasks[b],pins[b],md)
             for a,b in (('NATIVE','BASE'),('COMMON','COMMON'))}
    full,edits,history,support,counts=run_frames(obs,raw,types,anchors,roots,clock,fps)
    ix=obs[:,0]<=mid
    short=run_frames(obs[ix],raw[:,ix],types[ix],{a:z[:,ix] for a,z in anchors.items()},
                     {t:r for t,r in roots.items() if t<=mid},{t:r for t,r in clock.items() if t<=mid},fps)
    assert short[2]==[r for r in history if r[0]<=mid] and short[3]==[r for r in support if r[0]<=mid]
    out=OUT/'tracking'/'masks'/key
    out.mkdir(parents=True,exist_ok=True)
    per_unit=out/'paid_support.json'
    write(per_unit,dict(rows=support,updates=history,book=parent['audit']['source']))
    panel=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pins['BASE'])
    aliases={np.packbits(z).tobytes():tasks[b] for a,b in (('NATIVE','BASE'),('COMMON','COMMON'))
             for z in (anchors[a],)}
    for (d0,a),mask in full.items():
        np.testing.assert_array_equal(mask[:,ix],short[0][d0,a])
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(mask[:,cols].sum(1),anchors[d0][:,cols].sum(1))
        label=f'{a}_{d0}'
        sig=np.packbits(mask).tobytes()
        if sig not in aliases:
            aliases[sig]=official.compact.save_mask(out/label,md,mask.ravel(),panel,label,tasks['BASE'])
        tasks[label]=aliases[sig]
    assert not guard and not anchor_xy['GT_open_attempts']
    detail={f'{a}_{d0}':rows for (d0,a),rows in edits.items()}
    return official.seal(out,dict(key=key,tasks=tasks,audit=dict(parent=ref,
                         prefix=True,support=pin(per_unit),edges=counts,edits=detail,queries=len(md['episodes']))))


def _types(md,v):
    from scripts.a800_face_kitti_tracker_type import typed_candidates
    typ,_=typed_candidates(md['videos'][v])
    return typ


def generate():
    guard=gaze.generation_guard()
    tick=perf_counter()
    src=previous.OUT/'tracking'/'before_GT.json'
    seal=read(src)
    assert not seal['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(generate_one,seal['units'].items()))
    assert not guard and len(units)==8
    assert sum(verify(x)['audit']['queries'] for x in units.items())==1724
    folder=OUT/'tracking'
    write(folder/'before_GT.json',dict(totals=seal['totals'],units=units,sources=dict(map(pin,(src,OUT/'PROTOCOL.md'))),
                                     seconds=perf_counter()-tick,GT_open_attempts=0))


def audit(item):
    from scripts.a800_face_proxy_risk import truth

    u=verify(item)
    book=verify(u['audit']['support'])
    d,v=u['key'].split('/')
    md=gaze.subset_metadata(gaze.PAIRS[d][1],v)
    obs=np.asarray(md['videos'][v]['observations'])
    loc={tuple(x):i for i,x in enumerate(obs)}
    y=truth(md,gaze.PAIRS[d][1],v)
    out=defaultdict(Counter)
    for ref,poss in ((tq[:2],tq[2]) for tq in book['rows']):
        t,q=ref
        for i,dnr in enumerate(DONORS):
            for label in {r[1] for r in poss}:
                f=[r for r in poss if r[1]==label]
                good=[r for r in f if not r[3+i] and y[q,loc[t,r[0]]]]
                bad=[r for r in f if r[3+i] and not y[q,loc[t,r[0]]]]
                if good and bad:
                    m=np.asarray([[float(a[2] or b[2]) for b in bad] for a in good])
                    out['ORACLE_'+dnr]['addresses']+=len(candidate_matching(m))
    for name,rows in u['audit']['edits'].items():
        for t,q,a,b,_ in rows:
            gain=bool(y[q,loc[t,b]])
            lost=bool(y[q,loc[t,a]])
            out[name].update(swaps=1,helpful=gain and not lost,harmful=lost and not gain)
    for t,at,q,k,kind,view,*wire in book['updates']:
        if kind=='CROSS_VIEW':
            a,b=wire
            out['FEEDBACK'].update(cross=1,gap_sum=abs(a-b))
        else:
            root,first,model,prior=wire
            match=int(y[q,loc[t,k]])
            out['FEEDBACK'].update(roots=1,cal_root=(first-root)**2,
                 src_root=(model-root)**2,mix_root=(prior-root)**2,cal_gt=(first-match)**2,
                 src_gt=(model-match)**2,mix_gt=(prior-match)**2)
    return u['key'],out


def evaluate():
    ledger.canonical_oracle()
    folder=OUT/'tracking'
    official_result=official.evaluate(folder,methods=METHODS,expected_units=8,
                               aggregate_existing=(folder/'official_receipts.json').exists())
    native=official_result['metrics']['native']
    earlier=read(previous.OUT/'RESULT.json')['result']['metrics']['native']
    for d,r in native.items():
        for a,b in (('BASE','SPLIT_NEW'),('COMMON','SPLIT_NEW_FIXED'),('ORIGINAL_FIXED','ORIGINAL_FIXED')):
            assert abs(r[a]['HOTA']-earlier[d][b]['HOTA'])<1e-9
    with ProcessPoolExecutor(8) as pool:
        evidence=dict(pool.map(audit,read(folder/'before_GT.json')['units'].items()))
    checks={}
    for a in ('CAL','RSI'):
        checks[a]={}
        for d,r in native.items():
            h=lambda m:r[m]['HOTA']
            checks[a][d]=dict(native=h(a+'_NATIVE')-h('BASE'),fixed=h(a+'_COMMON')-h('COMMON'),
                 beats_raw=h(a+'_NATIVE')>h('RAW_NATIVE'),
                 beats_source=h(a+'_NATIVE')>h('SOURCE_NATIVE'))
    passed={a:all(x['native']>=.05 and x['fixed']>=0 and x['beats_raw'] and x['beats_source']
                 for x in s.values()) for a,s in checks.items()}
    write(OUT/'RESULT.json',dict(result=official_result,audit=evidence,checks=checks,passed=passed,
                                 predictions=pin(folder/'before_GT.json')))
    print('OFFICIAL',{d:{a:float(m['HOTA']) for a,m in x.items()} for d,x in native.items()},
          passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('check_matching','generate','evaluate'))
    globals()[parser.parse_args().stage]()
