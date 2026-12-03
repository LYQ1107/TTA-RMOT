"""Replay randomized verification as delayed, track-excluded evidence for roster edits."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_formal_reader_crossed as formal
from scripts.a800_face_measurement_tables import table

NAME='face_random_audit_risk_20261204'
OUT=Path('/dev/shm')/NAME
run, previous, crossed=formal.run, formal.previous, formal.crossed
PUBLIC=run.PUBLIC
PROTOCOL=PUBLIC/f'{NAME}_PROTOCOL.md'
read, write, sha=formal.read, formal.write, formal.sha
verified, pinned=formal.verified, formal.pinned
ARMS=('ROOT','HOLD','ADD_ONLY','DROP_ONLY','RAW','DR','DR_AT_HOLD','HOLD_AT_DR')


def slot_counts(rows, qgroups, types):
    counts=defaultdict(Counter)
    seen=set()
    for t,q,k,_,extra in rows:
        for j in (q,*extra):
            address=t,j,k
            assert address not in seen
            seen.add(address)
            counts[t][qgroups[j],types[t,k]]+=1
    return counts


class History:
    """Sum delayed first-action outcomes, with exclusion and ID-level ESS."""
    def __init__(self):
        self.all={}
        self.tracks={}

    def record(self,key,track,s,p,pi):
        # n eligible, sum AIPW, number of answers, raw answer sum, weights
        x=np.array([1.,s,0.,0.,0.])
        if p is not None:
            x+=np.array([0.,(p-s)/pi,1.,p,1./pi])
        total=self.all.setdefault(key,np.zeros(7))
        own=self.tracks.setdefault((key,track),np.zeros(5))
        total[5]+=(own[4]+x[4])**2-own[4]**2
        if x[2]>0 and own[2]==0:
            total[6]+=1
        own+=x
        total[:5]+=x

    def read(self,key,track):
        if key not in self.all:
            return None
        total=self.all[key]
        a,y,got,raw,w,ss,n=total
        own=self.tracks.get((key,track))
        if own is not None:
            a,y,got,raw,w=np.array([a,y,got,raw,w])-own
            ss-=own[4]**2
            n-=own[2]>0
        if n<8 or ss<=0:
            return None
        ess=w*w/ss
        if ess<8-1e-10:
            return None
        weight=min(ess,n)
        smooth=lambda m:(.5+weight*np.clip(m,0,1))/(1+weight)
        return smooth(y/a),smooth(raw/got),float(ess)


def replay(obs,margin,root,hold,frames,types,groups,family_size,design,answers, *, capacity=False):
    archive=History()
    decisions={a:hold.copy() for a in ('RAW','DR')}
    census=Counter()
    rows=[]
    seen=set()
    prev_frame=None
    for t,ix in frames.items():
        local={int(obs[i,1]):int(i) for i in ix}
        changed=np.argwhere(root[:,ix]!=hold[:,ix])
        for q,j in changed:
            i=ix[j]
            track=int(obs[i,1])
            op=int(hold[q,i])
            estimate=archive.read(('q',q,op),track)
            level='query'
            if estimate is None:
                estimate=archive.read(('g',groups[q],op),track)
                level='family'
            if estimate is None:
                census[f'unsupported_{op}']+=1
                continue
            dr,raw,ess=estimate
            census[f'{level}_{op}']+=1
            census[f'ess_{op}']+=ess
            census[f'supported_{op}']+=1
            for policy,p in (('RAW',raw),('DR',dr)):
                if p<.45:
                    decisions[policy][q,i]=root[q,i]
                    census[f'{policy}_undo_{op}']+=1
        strata=design.get(t)
        if strata and prev_frame is not None and t==prev_frame+1:
            counts=Counter(types[t,k] for k in local)
            sample=answers[t]
            demand=Counter() if capacity else None
            look=defaultdict(list)
            for (group,category),n in strata.items():
                probability=n/(counts[category]*family_size[group])
                assert 0<probability<=1
                look[category].append((group,probability))
            for q,j in last_changed:
                k=int(obs[last_ix[j],1])
                if k not in local:
                    continue
                op=int(hold[q,last_ix[j]])
                key=q,k,op
                if key in seen:
                    continue
                group=groups[q]
                pi=next((p for g,p in look[types[t,k]] if g==group),None)
                if pi is None:
                    continue
                seen.add(key)
                if demand is not None:
                    demand[group,types[t,k]]+=1
                s=float(expit(margin[q,last_ix[j]]))
                measured=sample.get((q,k))
                p=None if measured is None else measured if op else 1.-measured
                s=s if op else 1.-s
                census[f'eligible_{op}']+=1
                census[f'pi_sum_{op}']+=pi
                census[f'sum_DR_{op}']+=s if p is None else s+(p-s)/pi
                census[f'answer_{op}']+=int(p is not None)
                if p is not None:
                    census[f'raw_sum_{op}']+=p
                    rows.append([t,int(q),k,op,pi,p,s])
                archive.record(('q',q,op),k,s,p,pi)
                archive.record(('g',group,op),k,s,p,pi)
            if demand is not None:
                for stratum,n in demand.items():
                    census['stratum_reallocation_upper']+=min(n,strata[stratum])
                census['frames_with_demand']+=bool(demand)
        prev_frame=t
        last_changed,last_ix=changed,ix
    result=dict(ROOT=root,HOLD=hold,ADD_ONLY=root|hold,DROP_ONLY=root&hold,**decisions)
    for a in result.values():
        assert not ((a!=hold)&(root==hold)).any()
    return result,dict(census),rows


def contract():
    # Independently permute three queries and two tracks. One address has pi=1/6.
    qt,kt=(0,1,2),(10,20)
    prob=[]
    for qq in permutations(qt):
        for kk in permutations(kt):
            prob.append(int((qq[1],kk[1])==(2,20)))
    assert np.mean(prob)==1/6
    np.testing.assert_allclose(np.mean([.2+x*(.73-.2)*6 for x in prob]),.73)
    state=History()
    for track in range(12):
        state.record(1,track,.6,.05 if track!=0 else 1.,.4)
    no_own=state.read(1,0)
    assert no_own is not None and no_own[0]<.45 and no_own[1]<.45 and no_own[2]>=11-1e-9
    obs=np.array([[t,k] for t in range(4) for k in qt])
    x=np.zeros((3,len(obs)),bool)
    y=~x
    mapping={t:np.flatnonzero(obs[:,0]==t) for t in range(4)}
    types={(int(t),int(k)):1 for t,k in obs}
    groups=[0]*3
    layout={t:{(0,1):9} for t in mapping}
    replies={t:{(q,k):.1 for q in qt for k in qt} for t in mapping}
    full,_,e=replay(obs,x.astype(float),x,y,mapping,types,groups,{0:3},layout,replies)
    before,_,_=replay(obs[:9],x[:,:9].astype(float),x[:,:9],y[:,:9],
                      {t:ix for t,ix in mapping.items() if t<3},types,groups,{0:3},layout,replies)
    for a in full:
        np.testing.assert_array_equal(before[a],full[a][:,:9])
    assert len(e)==9 and all(i[0]==1 for i in e) and np.array_equal(full['ADD_ONLY'],y)
    ids=np.arange(12)
    toy=np.array([[t,k] for t in range(3) for k in ids])
    blank=np.zeros((1,len(toy)),bool)
    tree={t:np.flatnonzero(toy[:,0]==t) for t in range(3)}
    kind={(int(t),int(k)):1 for t,k in toy}
    events={t:{(0,int(k)):.02 for k in ids} for t in tree}
    plans={t:{(0,1):12} for t in tree}
    out,_,_=replay(toy,blank.astype(float),blank,~blank,tree,kind,[0],{0:1},plans,events)
    assert out['DR'][0,:24].all() and not out['DR'][0,24:].any()
    print('PASS joint randomization, expected augmented score, strict prefix and exact ID exclusion',flush=True)


def design():
    guard=run.gaze.generation_guard()
    contract()
    old=read(formal.OUT/'before_GT.json')
    assert not old['GT_open_attempts'] and len(old['units'])==148
    registry=crossed.OUT/'registration.json'
    random=crossed.PREVIOUS/'evidence_all.json'
    set_up=read(registry)
    evidence=read(random)
    assert len(set_up['units'])==len(evidence['units'])==148 and not evidence['GT_open_attempts']
    units={}
    for path,h in old['units'].items():
        saved=verified((path,h))
        d=saved['key']
        x=set_up['units'][d]
        _,_,slots=run.addresses(x)
        assert len(slots['ACTIVE'])==len(slots['RANDOM'])==x['pin']['calls']
        evidence_folder=crossed.PREVIOUS/'evidence'/d
        proof=evidence_folder/'sealed.json'
        assert evidence['units'][str(proof)]==sha(proof)
        units[d]=dict(old=(path,h),random_key=pinned(proof))
    assert not guard and len(units)==148
    write(OUT/'plan.json',dict(protocol=sha(PROTOCOL),registry=pinned(registry),evidence=pinned(random),
                               units=units,GT_open_attempts=0))
    print('REGISTERED',len(units),flush=True)


def generate_unit(item, *, coverage_only=False):
    import torch
    from scripts.a800_face_kitti_tracker_type import typed_candidates

    torch.set_num_threads(1)
    guard=run.gaze.generation_guard()
    start=perf_counter()
    key,unit,ref=item
    old=verified(ref['old'])
    assert old['key']==key and not old['GT_open_attempts']
    output=OUT/'predictions'/key
    if (output/'sealed.json').exists() and not coverage_only:
        receipt=read(output/'sealed.json')
        assert receipt['source']==ref['old'][1] and not guard
        return pinned(output/'sealed.json')
    _,source,slot=run.addresses(unit)
    _,_,_,target,md,obs,_,margin=run.archive.bank(source['unit'])
    c=unit['pin']['case']
    qnames=[r['query_text'] for r in md['episodes']]
    families=[tuple(run.clock.shared.query_family(q,view) for view in ('CLIP','CROP','FRAME_BOX')) for q in qnames]
    group={v:j for j,v in enumerate(sorted(set(families),key=repr))}
    families=[group[x] for x in families]
    size=Counter(families)
    bank=md['videos'][c['evaluated_video']]
    ty=typed_candidates(bank)[0] if target=='KITTI-V2' else np.ones(len(obs),dtype=int)
    types={(int(t),int(k)):int(g) for (t,k),g in zip(obs,ty,strict=True)}
    layout=slot_counts(slot['ACTIVE'],families,types)
    assert layout==slot_counts(slot['RANDOM'],families,types)
    root,hold=[run.official.fair.source_mask(old['tasks'][f'RANDOM_{r}'],old['pins'][f'RANDOM_{r}'],md)
               for r in ('ROOT','HOLD')]
    seal=verified(ref['random_key'])
    path=Path(ref['random_key'][0]).with_name('scores.npz')
    assert seal['scores']==sha(path) and not seal['GT_open_attempts']
    with np.load(path,allow_pickle=False) as b:
        book,paid,peers=formal.pilot.make_book(slot['RANDOM'],b['RANDOM'],b['RANDOM_frontier'],c,md)
    responses=defaultdict(dict)
    for t,q,k,_,p in paid:
        assert (q,k) not in responses[t]
        responses[t][q,k]=p
    for r in peers:
        for q,_,p in r['probabilities']:
            assert (q,r['track']) not in responses[r['t']]
            responses[r['t']][q,r['track']]=p
    assert sum(map(len,responses.values()))==len(paid)+sum(len(x['probabilities']) for x in peers)
    repeat,prob=formal.held(obs,margin,root,paid,peers,target)
    np.testing.assert_array_equal(repeat,hold)
    frames=run.gaze.by_frame(obs)
    masks,audit,audit_rows=replay(obs,margin,root,hold,frames,types,families,size,layout,responses,
                                  capacity=coverage_only)
    if coverage_only:
        existing=read(output/'sealed.json')
        assert existing['source']==ref['old'][1] and not existing['GT_open_attempts']
        assert all(existing['audit'][k]==v for k,v in audit.items() if k not in
                   ('stratum_reallocation_upper','frames_with_demand'))
        assert verified(existing['audit']['samples'])==audit_rows and not guard
        return key,audit
    cut=unit['pin']['case'].get('causal_cutoff',(int(obs[0,0])+int(obs[-1,0]))//2)
    before=obs[:,0]<=cut
    prefix,*_=replay(obs[before],margin[:,before],root[:,before],hold[:,before],
                     {t:ix for t,ix in frames.items() if t<=cut},types,families,size,layout,responses)
    for a in masks:
        np.testing.assert_array_equal(prefix[a],masks[a][:,before])
    hold_rank=run.controls.wide_order(hold,margin,prob,obs)
    score=hold_rank+(1+max(map(len,frames.values())))*masks['DR']
    unlocked=np.zeros_like(hold)
    masks['DR_AT_HOLD']=run.controls.project(score,hold,unlocked,obs)
    masks['HOLD_AT_DR']=run.controls.project(hold_rank,masks['DR'],unlocked,obs)
    np.testing.assert_array_equal(run.controls.project(score,masks['DR'],unlocked,obs),masks['DR'])
    tasks={name:old['tasks'][name] for name in ('BASE','WIDE','ACTIVE_HOLD')}
    card=dict(unit=dict(case=c),baseline_sha=old['pins']['BASE'])
    for a in ARMS:
        y=masks[a]
        if np.array_equal(y,hold):
            tasks[a]=old['tasks']['RANDOM_HOLD']
        elif np.array_equal(y,root):
            tasks[a]=old['tasks']['RANDOM_ROOT']
        else:
            tasks[a]=run.official.compact.save_mask(output/a,md,y.ravel(),card,a,tasks['BASE'])
    samples=output/'audit_samples.json'
    write(samples,audit_rows)
    assert not guard
    print(key,len(audit_rows),'sampled actions',audit.get('DR_undo_0',0)+audit.get('DR_undo_1',0),'reversions',flush=True)
    return run.official.seal(output,dict(key=key,tasks=tasks,source=ref['old'][1],
                                        observations=ref['random_key'][1],audit=dict(audit,answers=sum(map(len,responses.values())),
                                        slots=len(book),queries=len(qnames),samples=pinned(samples)),
                                        prefix=True,seconds=perf_counter()-start))


def generate(pilot=False):
    guard=run.gaze.generation_guard()
    start=perf_counter()
    plan=OUT/'plan.json'
    cfg=read(plan)
    assert cfg['protocol']==sha(PROTOCOL) and not cfg['GT_open_attempts']
    registry=verified(cfg['registry'])['units']
    units=cfg['units']
    if pilot:
        keep=['C1/dancetrack0004','C2/0005','C3/v_00HRwkvvjtQ_c001']
        units={k:units[k] for k in keep}
    jobs=[(k,registry[k],v) for k,v in units.items()]
    with ProcessPoolExecutor(14) as pool:
        done=dict(pool.map(generate_unit,jobs))
    assert not guard
    if pilot:
        write(OUT/'pilot.json',dict(units=done,plan=sha(plan),seconds=perf_counter()-start,GT_open_attempts=0))
        return
    values=[verified((f,h))['audit'] for f,h in done.items()]
    assert (len(values),sum(r['slots'] for r in values),sum(r['answers'] for r in values),
            sum(r['queries'] for r in values))==(148,14038,146857,3506)
    sources=dict(pinned(f) for f in (plan,PROTOCOL))
    totals=dict(n_queries=3506,calls=14038,tokens=2422554,soft_answers=146857)
    write(OUT/'before_GT.json',dict(units=done,plan=sha(plan),sources=sources,totals=totals,
                                    seconds=perf_counter()-start,GT_open_attempts=0))


def coverage():
    """GT-free upper bound from redistributing quota across the frozen frame strata."""
    from functools import partial

    path=OUT/'plan.json'
    cfg=read(path)
    registry=verified(cfg['registry'])['units']
    jobs=[(k,registry[k],v) for k,v in cfg['units'].items()]
    guard=run.gaze.generation_guard()
    with ProcessPoolExecutor(14) as pool:
        reports=dict(pool.map(partial(generate_unit,coverage_only=True),jobs))
    direction=defaultdict(Counter)
    for key,row in reports.items():
        d=key.split('/')[0]
        direction[d].update({k:v for k,v in row.items() if k in
                             ('stratum_reallocation_upper','frames_with_demand','eligible_0','eligible_1',
                              'answer_0','answer_1','supported_0','supported_1','unsupported_0','unsupported_1',
                              'DR_undo_0','DR_undo_1') or k.startswith('pi_sum_')})
    assert not guard and len(reports)==148
    write(OUT/'coverage.json',dict(videos=reports,directions=direction,plan=sha(path),GT_open_attempts=0))
    print('DESIGN UPPER',dict(direction),flush=True)


def changes(item):
    from scripts.a800_face_proxy_risk import truth
    unit=verified(item)
    d,v=unit['key'].split('/')
    target=run.gaze.PAIRS[d][1]
    md=run.gaze.subset_metadata(target,v)
    y=truth(md,target,v)
    get=lambda a:run.official.fair.source_mask(unit['tasks'][a],unit['pins'][a],md)
    base=get('HOLD')
    result={}
    for a in ('DR','DR_AT_HOLD','HOLD_AT_DR','RAW'):
        yhat=get(a)
        result[a]={'restored':int((yhat&~base&y).sum()),'lost':int((~yhat&base&y).sum()),
                   'added_false':int((yhat&~base&~y).sum()),'removed_false':int((~yhat&base&~y).sum())}
    by_addr={tuple(r):i for i,r in enumerate(md['videos'][v]['observations'])}
    score=defaultdict(Counter)
    for t,q,k,op,pi,p,s in verified(unit['audit']['samples']):
        label=int(y[q,by_addr[t,k]]) if op else 1-int(y[q,by_addr[t,k]])
        score[op].update(n=1,GT_success=label,proxy=p,weighted_GT_success=label/pi,weighted_proxy=p/pi,
                         weight=1/pi,Brier_p=(p-label)**2,Brier_s=(s-label)**2)
    return d,dict(actions=result,proxy=score)


def evaluate():
    sealed=OUT/'before_GT.json'
    initial=read(sealed)
    assert not initial['GT_open_attempts'] and initial['plan']==sha(OUT/'plan.json')
    all_units=[verified(u) for u in initial['units'].items()]
    assert len(all_units)==148
    comparisons=(('DR','HOLD'),('DR','RAW'),('DR','ADD_ONLY'),('DR','DROP_ONLY'),
                 ('DR_AT_HOLD','HOLD'),('DR','HOLD_AT_DR'),('DR','ACTIVE_HOLD'))
    report=run.official.evaluate(OUT,methods=(*ARMS,'ACTIVE_HOLD'),expected_units=148,comparisons=comparisons,
                                 unit_order=[u['key'] for u in all_units])
    native=report['metrics']['native']
    macro={a:float(np.mean([r[a]['HOTA'] for r in native.values()])) for a in ('BASE','ACTIVE_HOLD',*ARMS)}
    choice=dict(gain=macro['DR']-macro['HOLD']>=.20,
                directions=sum(x['DR']['HOTA']>=x['HOLD']['HOTA'] for x in native.values())>=4,
                fixed_count=macro['DR_AT_HOLD']>macro['HOLD'] and macro['DR']>macro['HOLD_AT_DR'],
                controls=macro['DR']>max(macro[a] for a in ('RAW','ADD_ONLY','DROP_ONLY')))
    with ProcessPoolExecutor(10) as pool:
        rows=list(pool.map(changes,initial['units'].items()))
    edit=defaultdict(lambda:defaultdict(Counter));proxy=defaultdict(lambda:defaultdict(Counter))
    for d,r in rows:
        for k,z in r['actions'].items():
            edit[d][k].update(z)
        for k,z in r['proxy'].items():
            proxy[d][k].update(z)
    doc=dict(macro=macro,gate=choice,scores=report,edits=edit,proxy=proxy,seal_sha=sha(sealed))
    dest=OUT/'assessment.json'
    write(dest,doc)
    figures=['# 同视觉预算的随机注视延迟反馈',
             f'全 148 个单元、3,506 条表达，晋级 {all(choice.values())}。'
             '各新读出复用同一随机账本 14,038 个主视觉槽、146,857 份答复、2,422,554 个视觉 token。'
             '生成零 GT，新增教师与 GPU 调用均为零。',
             table(['方向','正式','联合主动','ROOT','HOLD','ADD_ONLY','DROP_ONLY','RAW','DR','DR_AT_HOLD','HOLD_AT_DR'],
                   [[d,*[z[a]['HOTA'] for a in ('BASE','ACTIVE_HOLD',*ARMS)]] for d,z in native.items()]
                   +[['六向宏',*[macro[a] for a in ('BASE','ACTIVE_HOLD',*ARMS)]]]),
             table(['方向','读出','恢复真匹配','丢失真匹配','新增误选','删除误选'],
                   [[d,a,*[z[k] for k in ('restored','lost','added_false','removed_false')]]
                    for d,m in sorted(edit.items()) for a,z in m.items()]),
             table(['方向','动作','抽中','原始教师成功率','真实成功率','加权教师成功率','加权真实成功率'],
                   [[d,'ADD' if op else 'DROP',r['n'],r['proxy']/r['n'],r['GT_success']/r['n'],
                     r['weighted_proxy']/r['weight'],r['weighted_GT_success']/r['weight']]
                    for d,v in sorted(proxy.items()) for op,r in sorted(v.items()) if r['n']]),
             f'[预登记]({PROTOCOL.name}) · [完整测试与聚类区间]({NAME}.json)']
    (OUT/'REPORT.md').write_text('\n\n'.join(figures)+'\n')
    print('RESULT',macro,choice,flush=True)


if __name__=='__main__':
    arg=ArgumentParser(description=__doc__)
    arg.add_argument('phase',choices=('contract','design','pilot','generate','coverage','evaluate'))
    phase=arg.parse_args().phase
    if phase=='pilot':
        generate(pilot=True)
    else:
        globals()[phase]()
