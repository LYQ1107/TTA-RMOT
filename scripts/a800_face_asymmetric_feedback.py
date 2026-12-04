"""Use only later real observations to calibrate earlier uncertain answers."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from scipy.special import betaincinv

import a800_face_original_purchase as crop

OUT=Path('/dev/shm/face_asymmetric_feedback_20261204')
TECHNIQUES=('CROP_NO','CROP_YES','FUSE','RSI','RSI_FIXED')
ARMS=('OBSERVED',*TECHNIQUES[:-1])
read,write,verify,pin,sha=crop.read,crop.write,crop.verify,crop.pin,crop.sha
gaze,official=crop.gaze,crop.official
earlier=crop.prior.recent.earlier
review=crop.prior.recent.review


class Feedback:
    def __init__(self):
        self.by_group=defaultdict(lambda:defaultdict(lambda:np.zeros(2,int)))
        self.closed=set()

    def add(self,group,owner,q,signed):
        cell=owner,q
        if cell in self.closed:
            return False
        self.closed.add(cell)
        self.by_group[group][owner][0 if signed>0 else 1]+=1
        return True

    def strength(self,group,owner):
        available=[x for k,x in self.by_group.get(group,{}).items() if k!=owner]
        if not available:
            return 0,0,0.
        n,p=np.asarray(available).sum(axis=0)[::-1]
        return int(n+p),len(available),float(betaincinv(1+p,1+n,.10))


def scoped_events(raw):
    rows=defaultdict(list)
    for r in verify(raw['data']):
        scores=earlier.scores(r)['FOCUS_GROUNDED']
        for q,p in zip(r['queries'],scores,strict=True):
            sign=review.label(p)
            if sign:
                rows[r['t']].append((q,r['k'],sign))
    return rows


def witness(t,original,focus):
    choices=defaultdict(set)
    for (q,k),p in original.get(t,{}).items():
        sign=review.label(p)
        if sign:
            choices[q,k].add(sign)
    for q,k,sign in focus.get(t,()):
        choices[q,k].add(sign)
    return {pair:next(iter(v)) for pair,v in choices.items() if len(v)==1}


def state_group(value,kind,dynamic,supplier):
    return int(kind),bool(dynamic),bool(supplier),int(np.searchsorted([.90,.97],value,side='right'))


def decisions(value,short_support,source_ok,learned):
    base=review.label(value)
    n,owners,lower=learned
    independent=value>=.75 and short_support
    fuse=(base==1 and source_ok) or independent
    substantial=n>=8 and owners>=4
    promoted=value>=.75 and lower>.60 and source_ok
    rsi=(independent or promoted) if substantial else fuse
    return dict(OBSERVED=base,CROP_NO=min(0,base),CROP_YES=max(0,base),
                FUSE=-1 if base<0 else int(fuse),RSI=-1 if base<0 else int(rsi))


def replay(key,obs,base,raw,answers,roots,focus,kinds,qt,dynamic,fps,calibration):
    v=key.split('/')[1]
    out={k:base.copy() for k in (*ARMS,'RSI_FIXED')}
    rolling={a:{} for a in ARMS}
    pending={}
    prior={}
    before=set()
    old_t=None
    logs=[]
    tally=Counter()
    for t,cols in gaze.by_frame(obs).items():
        local={int(obs[j,1]):i for i,j in enumerate(cols)}
        active=set(local)&before if old_t==t-1 else set()
        root=roots.get(t,{})
        for table in (*rolling.values(),prior,pending):
            for cell,(at,*_) in list(table.items()):
                if cell[1] not in active or t-at>=10*fps:
                    del table[cell]
        for table in rolling.values():
            for cell in root:
                table.pop(cell,None)
        new=[]
        events=[]
        if t in answers:
            row=answers[t]
            k=row['k']
            owner=v,k
            col=int(cols[local[k]])
            eligible=cols[kinds[cols]==kinds[col]]
            for q,p in zip(row['queries'],row['prob'],strict=True):
                cell=q,k
                assert cell not in root
                own=raw[q,col]
                source=bool(own>0 and own>=np.median(raw[q,eligible]))
                age,check=prior.get(cell,(-1,0))
                corroborated=bool(check>0 and t-age<=2*fps)
                group=state_group(p,qt[q],dynamic[q],source)
                learned=calibration.strength(group,owner) if p>=.75 else (0,0,0.)
                acts=decisions(p,corroborated,source,learned)
                for a,state in rolling.items():
                    if acts[a]:
                        state[cell]=(t,acts[a])
                    else:
                        state.pop(cell,None)
                if p>=.75:
                    new.append((cell,(t,group)))
                    tally['past_positive']+=corroborated
                    tally['learned_eligible']+=learned[0]>=8 and learned[1]>=4
                    tally['rsi_over_fuse_add']+=acts['RSI']>acts['FUSE']
                    tally['rsi_over_fuse_remove']+=acts['RSI']<acts['FUSE']
                counts=dict(acts)
                events.append(dict(t=t,q=q,k=k,p=p,specialist=source,previous_positive=corroborated,
                                   calibration=learned,actions=counts))
        for arm,state in rolling.items():
            for (q,k),(_,sign) in state.items():
                out[arm][q,cols[local[k]]]=sign>0
        patched=defaultdict(dict)
        for (q,k),(_,sign) in rolling['RSI'].items():
            patched[q][local[k]]=sign
        protect=defaultdict(list)
        for q,k in root:
            protect[q].append(local[k])
        for q,updates in patched.items():
            x=base[q,cols]
            lock=np.zeros(len(cols),bool)
            lock[protect[q]]=True
            rank=np.zeros(len(cols),np.int8)
            for i,sign in updates.items():
                rank[i]=sign
            out['RSI_FIXED'][q,cols]=review.atoms.transfer_count(x,lock,rank,x,raw[q,cols],obs[cols,1])
        completed=[]
        for (q,k),signed in witness(t,roots,focus).items():
            cell=q,k
            assert k in local
            prior[cell]=(t,signed)
            previous=pending.pop(cell,None)
            if previous is not None:
                at,group=previous
                assert at<t
                added=calibration.add(group,(v,k),q,signed)
                if added:
                    completed.append([q,k,at,signed])
                    tally['feedback']+=1
                    tally['feedback_pos']+=signed>0
        for cell,record in new:
            pending[cell]=record
        before=set(local)
        old_t=t
        if events or completed:
            logs.append(dict(t=t,decisions=events,feedback=completed))
    return out,logs,tally


def validate_contract():
    study=Feedback()
    group=(1,False,True,2)
    assert study.strength(group,('a',1))==(0,0,0.)
    for i in range(1,11):
        assert study.add(group,('a',i),0,1)
    n,k,lower=study.strength(group,('a',1))
    assert n==k==9 and lower>.60
    assert not study.add(group,('a',1),0,-1)
    a=decisions(.8,False,True,(n,k,lower))
    assert a['FUSE']==0 and a['RSI']==1
    assert decisions(.95,False,True,(9,9,0.1))['RSI']==0
    assert decisions(.05,True,False,(9,9,.9))['RSI']==-1
    assert witness(1,{1:{(1,2):.98}},{1:[(1,2,-1)]})=={}
    print('PASS asymmetric thresholds, owner holdout and conflicting witness veto',flush=True)


def unit(record,radio):
    guard=gaze.generation_guard()
    k,control,answers,independent=record
    prev=verify(control)
    assert not prev['GT_open_attempts']
    evidence=verify(answers)
    plan=verify(evidence['plan'])
    card=plan['card']
    d,v=k.split('/')
    target,md,obs,base,txt,_,z=crop.prior.inputs(card)
    _,kinds,qt,roots=crop.prior.addresses(card,target,md,txt,z)
    raw=review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
    dyn=np.asarray([crop.prior.recent.dynamic(x,a) for x,a in zip(txt,crop.prior.parse_v4_query_semantics(txt),strict=True)])
    focus=scoped_events(verify(independent))
    response={r['t']:r for r in verify(evidence['data'])}
    fps=review.archive.FPS[target]
    half=obs[:,0]<=(obs[0,0]+obs[-1,0])//2
    shorter=deepcopy(radio)
    options,log,counts=replay(k,obs,base,raw,response,roots,focus,kinds,qt,dyn,fps,radio)
    prefix,notes,_=replay(k,obs[half],base[:,half],raw[:,half],response,roots,focus,kinds[half],qt,dyn,fps,shorter)
    assert notes==[r for r in log if r['t']<=obs[half,0].max()] and not guard
    observed=official.fair.source_mask(prev['tasks']['CROP_10'],prev['pins']['CROP_10'],md)
    np.testing.assert_array_equal(options['OBSERVED'],observed)
    folder=OUT/'tracking'/'masks'/k
    tasks=dict(BASE=prev['tasks']['CROP_10'],LOW=prev['tasks']['BASE'],ORIGINAL_FIXED=prev['tasks']['FIXED_COUNT'])
    doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=prev['pins']['CROP_10'])
    for a in TECHNIQUES:
        change=options[a]
        np.testing.assert_array_equal(change[:,half],prefix[a])
        if a=='RSI_FIXED':
            for ix in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(change[:,ix].sum(axis=1),base[:,ix].sum(axis=1))
        tasks[a]=(official.compact.save_mask(folder/a,md,change.ravel(),doc,a,tasks['BASE'])
                  if not np.array_equal(change,observed) else tasks['BASE'])
    f=folder/'decisions.json'
    write(f,log)
    return official.seal(folder,dict(key=k,tasks=tasks,audit=dict(prefix=True,costs={},
                           counts=counts,answers=answers,focus=independent,events=pin(f))))


def flow(records):
    learner=Feedback()
    return [unit(item,learner) for item in sorted(records,key=lambda z:z[0])]


def unchanged(entry):
    guard=gaze.generation_guard()
    r=verify(entry)
    key=r['key']
    assert not r['GT_open_attempts']
    raw=r['tasks']
    tasks=dict(BASE=raw['CROP_10'],LOW=raw['BASE'],ORIGINAL_FIXED=raw['FIXED_COUNT'])
    tasks.update(dict.fromkeys(TECHNIQUES,raw['CROP_10']))
    tasks['RSI_FIXED']=raw['FIXED_COUNT']
    assert not guard
    return official.seal(OUT/'tracking'/'masks'/key,dict(key=key,tasks=tasks,
                                  audit=dict(prefix=True,costs={},counts={},answers=None)))


def prepare():
    s=perf_counter()
    validate_contract()
    before=crop.OUT/'tracking'/'before_GT.json'
    real=crop.OUT/'evidence.json'
    witness_path=earlier.OUT/'confirm'/'evidence.json'
    normal,a,b=map(read,(before,real,witness_path))
    assert not any(d['GT_open_attempts'] for d in (normal,a,b))
    flows=defaultdict(list)
    stable=[]
    for ref in normal['units'].items():
        row=verify(ref)
        k=row['key']
        if k in a['units']:
            flows[k[:2]].append((k,ref,a['units'][k],b['units'][k]))
        else:
            stable.append(ref)
    assert len(stable)==140 and set(flows)=={'C2','C5'}
    with ProcessPoolExecutor(10) as pool:
        future=[pool.submit(flow,r) for r in flows.values()]
        units=dict(pool.map(unchanged,stable))
        for j in future:
            units.update(j.result())
    assert len(units)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,GT_open_attempts=0,seconds=perf_counter()-s,
        sources=dict(map(pin,(before,real,witness_path,OUT/'PROTOCOL.md'))),totals=dict(videos=148,queries=3506)))
    print('SEALED ALL LIVE-ANSWER COUNTERFACTUALS',len(units),flush=True)


def audit(entry):
    from scripts.a800_face_proxy_risk import truth

    r=verify(entry)
    k=r['key']
    d,v=k.split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    labels=truth(md,target,v)
    slot={(int(t),int(i)):j for j,(t,i) in enumerate(md['videos'][v]['observations'])}
    events=verify(r['audit']['events'])
    out=defaultdict(Counter)
    for item in events:
        t=item['t']
        for a in item['decisions']:
            y=bool(labels[a['q'],slot[t,a['k']]])
            for method,sign in a['actions'].items():
                dothis=out[method]
                if sign>0:
                    dothis['true_yes' if y else 'false_yes']+=1
                elif sign<0:
                    dothis['false_no' if y else 'true_no']+=1
                else:
                    dothis['abstain']+=1
        for q,k,at,confirmation in item['feedback']:
            out['FEEDBACK']['n']+=1
            intended=bool(labels[q,slot[at,k]])
            late=bool(labels[q,slot[t,k]])
            out['FEEDBACK']['same_label']+=intended==late
            out['FEEDBACK']['valid_at_purchase']+=intended==(confirmation>0)
            out['FEEDBACK']['valid_at_reference']+=late==(confirmation>0)
    return d,out


def evaluate():
    start=perf_counter()
    folder=OUT/'tracking'
    z=read(folder/'before_GT.json')
    stats=official.evaluate(folder,methods=TECHNIQUES,expected_units=148,
                          comparisons=[(a,'BASE') for a in TECHNIQUES]+[('RSI','FUSE')],
                          aggregate_existing=(folder/'official_receipts.json').exists())
    known=[v for v in z['units'].items() if verify(v)['audit'].get('answers') is not None]
    recorded=defaultdict(Counter)
    evidence=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(8) as pool:
        for d,x in pool.map(audit,known):
            for label,count in x.items():
                evidence[d][label].update(count)
    for card in known:
        item=verify(card)
        recorded[item['key'][:2]].update(item['audit']['counts'])
    output=stats['metrics']['native']
    means={a:float(np.mean([x[a]['HOTA'] for x in output.values()])) for a in ('BASE','LOW','ORIGINAL_FIXED',*TECHNIQUES)}
    assert abs(means['BASE']-48.09818987694035)<1e-10
    diff=means['RSI']-means['BASE']
    gain={d:row['RSI']['HOTA']-row['BASE']['HOTA'] for d,row in output.items()}
    write(OUT/'RESULT.json',dict(scores=stats,means=means,gate=diff>=.20 and min(gain.values())>=0.,
        gain=gain,crop_decisions=evidence,mechanism=recorded,source=pin(folder/'before_GT.json'),
        new_teacher_calls=0,seconds=perf_counter()-start))
    print('ASYMMETRIC REAL RESULTS',means,dict(recorded),flush=True)


if __name__=='__main__':
    phase=sys.argv[1]
    if phase not in ('prepare','evaluate'):
        raise ValueError(phase)
    globals()[phase]()
