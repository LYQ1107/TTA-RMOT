"""Test same-frame contrasts on two measured tapes, with separate post-seal GT."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from flex_uda.active.query_entailment import describe
from scripts import a800_face_wide_coupled_full as coupled
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_paired_live import recording

NAME = 'face_paid_semantic_contrast_20261204'
OUT = coupled.OUT.with_name(NAME)
run, crossed = coupled.run, coupled.crossed
read, write, sha, pinned, verified = coupled.read, coupled.write, coupled.sha, coupled.pinned, coupled.verified
PROTOCOL = run.PUBLIC / (NAME + '_PROTOCOL.md')
AXES = (('position:left','position:right'), ('stationary','moving'),
        ('team:left','team:right'), ('team:light','team:dark'))
METHODS = ('source','direct','siblings','opposite','reverse')


def antagonists(episodes):
    groups = defaultdict(list)
    tags = [describe(e['query_text']) for e in episodes]
    for q,tag in enumerate(tags):
        if tag:
            groups[tag].append(q)
    opposite = defaultdict(set)
    for q,tag in enumerate(tags):
        if not tag:
            continue
        for a,b in AXES:
            if a in tag and b not in tag:
                opposite[q].update(groups[(tag-{a}) | {b}])
            if b in tag and a not in tag:
                opposite[q].update(groups[(tag-{b}) | {a}])
    return opposite


def tape(key, root, arm, pin):
    folder=root/'evidence'/key
    marker=folder/'sealed.json'
    receipt=verified((str(marker),pin['units'][str(marker)]))
    assert not receipt['GT_open_attempts'] and sha(folder/'scores.npz')==receipt['scores']
    with np.load(folder/'scores.npz',allow_pickle=False) as values:
        probabilities=values[arm]
        assert np.isfinite(probabilities).all() and probabilities.min()>=0 and probabilities.max()<=1
        return logit(probabilities.astype(np.float64).clip(expit(-6),expit(6))),values[arm+'_frontier']


def generate_one(job):
    guard=run.gaze.generation_guard()
    (key,unit),pins=job
    _,source,slots=crossed.addresses(unit)
    active=run.addresses(unit)[2]['ACTIVE']
    changed=slots['RANDOM_TRACK']
    a,seen_a=tape(key,crossed.PREVIOUS,'ACTIVE',pins['prior'])
    b,seen_b=tape(key,crossed.OUT,'RANDOM_TRACK',pins['new'])
    _,_,_,_,meta,obs,roster,source_score=run.archive.bank(source['unit'])
    candidates={tuple(o):i for i,o in enumerate(obs.tolist())}
    known=antagonists(meta['episodes'])
    cursor=0
    pairs={}
    for i,(x,y) in enumerate(zip(active,changed,strict=True)):
        t,q,track,view,more=x
        assert [t,q,view,more]==[y[0],y[1],y[3],y[4]] and max(int(seen_a[i]),int(seen_b[i]))<=t
        queries=[q,*more]
        end=cursor+len(queries)
        alternate=y[2]
        if track!=alternate:
            first,second=sorted((track,alternate))
            direction=1 if track==first else -1
            probe=dict(zip(queries,direction*(a[cursor:end]-b[cursor:end]),strict=True))
            rows=candidates[t,first],candidates[t,second]
            for query,delta in probe.items():
                address=t,query,first,second
                if address in pairs:
                    continue
                others=[v for k,v in probe.items() if k!=query]
                enemies=[v for k,v in probe.items() if k in known.get(query,())]
                u,v=(bool(roster[query,c]) for c in rows)
                source_delta=float(source_score[query,rows[0]]-source_score[query,rows[1]])
                centered=float(delta-np.mean(others)) if others else float(delta)
                minus=float(delta-np.mean(enemies)) if enemies else None
                plus=float(delta+np.mean(enemies)) if enemies else None
                pairs[address]=[u,v,source_delta,float(delta),centered,minus,plus,len(enemies)]
        cursor=end
    assert cursor==len(a)==len(b) and not guard
    path=OUT/'units'/key/'predicted.json'
    fields=('frame','query','track_a','track_b','selected_a','selected_b',*METHODS,'opposite_answers')
    write(path,dict(key=key,fields=fields,pairs=[[*k,*x] for k,x in pairs.items()],GT_open_attempts=0))
    return pinned(path)


def generate():
    guard=run.gaze.generation_guard()
    start=perf_counter()
    registry=crossed.OUT/'registration.json'
    units=read(registry)
    assert not units['GT_open_attempts'] and len(units['units'])==148
    paths={k:pinned(r/'evidence_all.json') for k,r in (('prior',crossed.PREVIOUS),('new',crossed.OUT))}
    pins={k:verified(v) for k,v in paths.items()}
    assert all(len(x['units'])==148 and not x['GT_open_attempts'] for x in pins.values())
    with ProcessPoolExecutor(8) as workers:
        rows=dict(workers.map(generate_one,((i,pins) for i in units['units'].items())))
    assert len(rows)==148 and not guard
    write(OUT/'before_GT.json',dict(units=rows,registry=pinned(registry),tapes=paths,protocol=pinned(PROTOCOL),
                                   seconds=perf_counter()-start,GT_open_attempts=0))


def check_one(job):
    from scripts.a800_face_proxy_risk import truth
    pin, registry = job
    result=verified(pin)
    assert not result['GT_open_attempts']
    k=result['key']; v=k.split('/')[1]
    _,source,_=crossed.addresses(registry[k])
    _,_,_,target,meta,obs,_,_=run.archive.bank(source['unit'])
    labels=truth(meta,target,v)
    candidates={tuple(o):i for i,o in enumerate(obs.tolist())}
    values={'all':Counter(),'opposite':Counter()}
    for f,q,a,b,sel_a,sel_b,source_score,direct,siblings,opposite,reverse,n in result['pairs']:
        ya,yb=(bool(labels[q,candidates[f,track]]) for track in (a,b))
        sign=int(ya)-int(yb)
        by_method=dict(zip(METHODS,(source_score,direct,siblings,direct if opposite is None else opposite,
                                    direct if reverse is None else reverse),strict=True))
        chosen=[values['all'],values['opposite']] if n else [values['all']]
        for group in chosen:
            group.update(pairs=1,one_true=int(sign!=0),one_selected=int(sel_a!=sel_b),
                         true_disagreement=int(sign!=0 and sel_a!=sel_b),both_true=int(ya and yb))
            for method,delta in by_method.items():
                score=delta*sign
                group[method]+=int(sign!=0)*(float(score>0)+.5*int(score==0))
                if sel_a!=sel_b and delta!=0:
                    before=ya if sel_a else yb
                    after=ya if delta>0 else yb
                    group[method+'_boundary_gain']+=int(after)-int(before)
    return k,values


def interval(rows, scope, method):
    groups=defaultdict(Counter)
    for k,r in rows.items():
        groups[recording(k.split('/')[1])].update(r[scope])
    weights=np.asarray([[r[method]-r['direct'],r['one_true']] for r in groups.values()])
    if np.count_nonzero(weights[:,1])<2:
        return None
    draws=np.random.RandomState(0).randint(len(weights),size=(2000,len(weights)))
    sampled=weights[draws].sum(axis=1)
    usable=sampled[:,1]>0
    return np.quantile(sampled[usable,0]/sampled[usable,1],[.025,.975]).tolist()


def evaluate():
    path=OUT/'before_GT.json'
    manifest=read(path)
    assert len(manifest['units'])==148 and not manifest['GT_open_attempts']
    registry=verified(manifest['registry'])['units']
    assert sha(PROTOCOL)==manifest['protocol'][1]
    with ProcessPoolExecutor(8) as workers:
        rows=dict(workers.map(check_one,((p,registry) for p in manifest['units'].items())))
    totals,paired={},{}
    lines=[]
    for d in sorted({key[:2] for key in rows}):
        group={k:r for k,r in rows.items() if k.startswith(d+'/')}
        totals[d],paired[d]={},{}
        for scope in ('all','opposite'):
            aggregate=Counter()
            for r in group.values():
                aggregate.update(r[scope])
            totals[d][scope]=aggregate
            arms=METHODS
            paired[d][scope]={m:interval(group,scope,m) for m in arms[2:]} if d not in ('C2','C5') else {}
            for arm in arms:
                accuracy=aggregate[arm]/aggregate['one_true'] if aggregate['one_true'] else None
                lines.append([d,scope,arm,aggregate['pairs'],aggregate['one_true'],accuracy,
                              aggregate['one_selected'],aggregate[arm+'_boundary_gain'],paired[d][scope].get(arm)])
    def passes(r):
        return (r['one_true']>=100 and r['opposite']-r['direct']>=.02*r['one_true']
                and r['opposite_boundary_gain']>0)
    gate=all(passes(totals[d]['opposite']) for d in ('C2','C5'))
    file=run.PUBLIC/(NAME+'.json')
    write(file,dict(seal=sha(path),rows=rows,totals=totals,bootstrap=paired,gate=gate,
                    generation_seconds=manifest['seconds'],GT_open_attempts=0,teacher_new_calls=0))
    doc=['# 两次实际注视的语义对照诊断',
         '同帧、同槽、同表达组的 ACTIVE 与 RANDOM_TRACK 实测答复。候选对整套先封存，随后独立使用 GT。'
         '只计算一对一候选真值上的排序和净真选入，重复候选对没有合并为跟踪输出。'
         '聚类区间指当前方法减直接赔率差，覆盖两臂付费问答，新增教师调用为零。',
         table(['方向','支持范围','方法','候选对','恰一真','排序准确率','名单恰一选入','净真选入','视频聚类区间'],lines),
         f'晋级门槛通过 {gate}。 [预登记]({PROTOCOL.name}) · [逐视频机器表]({file.name})']
    file.with_suffix('.md').write_text('\n\n'.join(doc)+'\n')
    print('PAID SEMANTIC CONTRAST',gate,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('generate','evaluate'))
    globals()[cli.parse_args().phase]()
