"""Separate timing and query choice without borrowing future visual budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_colour_constancy import frame_index
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_physical_nomination import OUT as PHYSICAL
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, file_sha, generation_guard, read, seal_mask,
)

NAME='face_budget_retime_20261202'
OUT=CLOCK.parent/NAME
FACTOR=('LOCKED','FREE_QUERY','FREE_TIME','FREE_BOTH')
METHODS=('DONOR',*FACTOR)


@dataclass(frozen=True)
class Ticket:
    serial: int
    release: int
    query: int
    track: int
    view: str


def issue(ticket,frame,q,track,add):
    return [ticket.serial,ticket.release,frame,ticket.query,q,track,bool(add),ticket.view]


def find_best(ticket, ntrack, score, previous, legal, new, free_query):
    """Alternating preferred sign, freshest legal identity, then exact utility."""
    wanted=ticket.serial%2==0
    qs=slice(None) if free_query else slice(ticket.query,ticket.query+1)
    permit=legal[qs]
    accept=previous[qs]
    for add in (wanted,not wanted):
        eligible=permit & (accept!=add)
        if not np.any(eligible):
            continue
        fresh=eligible & new[qs]
        if np.any(fresh):
            eligible=fresh
        values=score[qs]
        i=int(np.argmax(np.where(eligible,values,-np.inf)))
        q,j=divmod(i,ntrack)
        return q if free_query else ticket.query,j,add,float(values[q,j])
    return None


def plan(obs, base, margins, source, fps, nominal_end, arm):
    """One forward scan. The clock is revealed at the frame stamped on each ticket."""
    frames=frame_index(obs)
    arrivals=defaultdict(list)
    for serial,(frame,q,k,view,answer) in enumerate(source):
        arrivals[frame].append((Ticket(serial,frame,q,k,view),answer))
    free_query=arm in ('FREE_QUERY','FREE_BOTH')
    can_wait=arm in ('FREE_TIME','FREE_BOTH')
    hold=round(2.4*fps)
    wait=round(.6*fps)
    usage=np.zeros(len(base),int)
    history={}
    queried={}
    prior={}
    physical_age={}
    last=-2
    queued=[]
    output=[]
    trace=[]
    receipts=0
    for frame,cols in frames.items():
        cols=cols[np.argsort(obs[cols,1])]
        tracks=obs[cols,1].tolist()
        addresses={k:j for j,k in enumerate(tracks)}
        previous=np.zeros((len(base),len(cols)),bool)
        age=np.ones(len(cols),int)
        if frame==last+1:
            for j,k in enumerate(tracks):
                if k in prior:
                    previous[:,j]=base[:,prior[k]]
                    age[j]+=physical_age[k]
        source_prob=expit(margins[:,cols].astype(float))
        score=np.where(previous,1-source_prob,source_prob)
        score*=np.sqrt(1+np.minimum(age,hold))[None,:]
        pending_here=arrivals.get(frame,())
        receipts+=len(pending_here)
        if arm=='DONOR':
            for item,_ in pending_here:
                j=addresses[item.track]
                q=item.query
                output.append(issue(item,frame,q,item.track,not previous[q,j]))
            trace.append([frame,receipts,len(output),0])
        else:
            legal=np.ones_like(previous)
            unseen=np.ones_like(previous)
            for (q,k),(before,a) in history.items():
                if k not in addresses or frame-before>=hold:
                    continue
                j=addresses[k]
                if (previous[q,j] and a>=.9) or (not previous[q,j] and a<=.1):
                    legal[q,j]=False
            for (q,k),before in queried.items():
                if k in addresses and frame-before<hold:
                    unseen[q,addresses[k]]=False
            for item,_ in pending_here:
                legal[item.query,addresses[item.track]]=False
            ranking=score/np.sqrt(1+usage[:,None])
            cache={}

            def best(item):
                key=(-1 if free_query else item.query,item.serial%2)
                if key not in cache:
                    cache[key]=find_best(item,len(cols),ranking,previous,legal,unseen,free_query)
                return cache[key]

            for item,_ in pending_here:
                initial=best(item)
                queued.append((item,initial[-1] if initial else 0.))
            remaining=[]
            spent=0
            for item,reference in queued:
                if spent==4:
                    remaining.append((item,reference))
                    continue
                choice=best(item)
                elapsed=frame-item.release
                tentative=choice is not None and elapsed>=wait and choice[-1]>=1.10*reference
                due=elapsed>=hold or frame>=nominal_end
                if can_wait and not (tentative or due):
                    remaining.append((item,reference))
                    continue
                if choice is None:
                    if frame!=item.release:
                        remaining.append((item,reference))
                        continue
                    q,j=item.query,addresses[item.track]
                    add=not previous[q,j]
                else:
                    q,j,add,_=choice
                k=tracks[j]
                output.append(issue(item,frame,q,k,add))
                usage[q]+=1
                ranking[q]=score[q]/np.sqrt(1+usage[q])
                legal[q,j]=False
                queried[q,k]=frame
                cache.clear()
                spent+=1
            queued=remaining
            # State expiration kicks in only after the decisions at this frame.
            history={k:a for k,a in history.items() if frame-a[0]<hold}
            queried={k:a for k,a in queried.items() if frame-a<hold}
            assert len(output)+len(queued)==receipts
            trace.append([frame,receipts,len(output),len(queued)])
        for item,answer in pending_here:
            history[item.query,item.track]=frame,answer
        prior=dict(zip(tracks,cols.tolist(),strict=True))
        physical_age=dict(zip(tracks,age.tolist(),strict=True))
        last=frame
    return output,trace


def hold_edits(obs,base,moves,truth,old,ttl):
    """Execute only an answer that agrees with the proposed operation."""
    accepted=defaultdict(list)
    for entry,answer in zip(moves,truth,strict=True):
        _,_,frame,_,q,k,add,_=entry
        if add==bool(answer):
            accepted[frame].append((q,k,add))
    out=base.copy()
    held={}
    last=-2
    for frame,cols in frame_index(obs).items():
        current={int(obs[i,1]):i for i in cols}
        held={addr:val for addr,val in held.items() if frame==last+1 and frame<val[0] and addr[1] in current}
        for q,k,add in accepted.get(frame,()):
            held[q,k]=frame+ttl,add
        for q,k,a in old.get(frame,()):
            state=held.get((q,k))
            if state and ((state[1] and a<=.1) or (not state[1] and a>=.9)):
                del held[q,k]
        for (q,k),(_,add) in held.items():
            out[q,current[k]]=add
        last=frame
    return out


def contract():
    frames=np.arange(1,31)
    obs=np.array([(f,k) for f in frames for k in (10,20,30)])
    margins=np.tile(np.array([[.1,.2,.1],[.3,.4,.5]]),(1,len(frames)))
    base=np.tile([[True,False,True],[False,False,True]],(1,len(frames)))
    paid=[(f,q,k,'CROP',.5) for f in (1,10,16) for q,k in ((0,10),(1,20))]
    for m in METHODS:
        full,journal=plan(obs,base,margins,paid,10,30,m)
        short,logs=plan(obs[:45],base[:,:45],margins[:,:45],paid[:4],10,30,m)
        assert short==[r for r in full if r[2]<=15] and logs==journal[:15]
        assert all(r[2]>=r[1] for r in full) and len(full)<=len(paid)
        assert len({(r[2],r[4],r[5]) for r in full})==len(full)
        if m in ('LOCKED','FREE_QUERY','DONOR'):
            assert len(full)==len(paid) and all(r[2]==r[1] for r in full)
        if m in ('LOCKED','FREE_TIME','DONOR'):
            assert all(r[3]==r[4] for r in full)
    edited=hold_edits(obs,base,[[0,1,1,0,0,10,False,'CROP']],[False],{3:[(0,10,.99)]},24)
    np.testing.assert_array_equal(np.flatnonzero(base[0]&~edited[0]),[0,3])
    edited=hold_edits(obs,base,[[0,1,1,0,1,10,True,'CROP']],[True],{2:[(1,10,.01)]},24)
    np.testing.assert_array_equal(np.flatnonzero(~base[1]&edited[1]),[0])
    print('arrival and cap, matching strata, exact prefix, same-frame and subsequent veto contracts pass',flush=True)


def prepare_unit(item):
    filename,sha=item
    guard=generation_guard()
    f=Path(filename)
    assert file_sha(f)==sha
    source=read(f)
    d,v=source['direction'],source['video']
    assert not source['GT_open_attempts']
    _,target,md,ids,obs,base,_,_=load_unit(d,v,source['parent'])
    assert file_sha(Path(source['parent']['folder'])/'predictions_seal.json')==source['parent_sha']
    path=Path(source['journal'])
    assert file_sha(path)==source['journal_sha']
    journal=read(path)
    assert all(a['frame_id']>=max(a['causal_frames']) for a in journal)
    assert len(journal)==source['calls']
    original=[(a['frame_id'],ids[a['query_id']],a['track_id'],a['view'],float(a['probability'])) for a in journal]
    assert original==sorted(original,key=lambda x:x[0])
    assert all(n<=4 for n in Counter(z[0] for z in original).values())
    last=md['videos'][v]['frame_count']
    assert last>=obs[:,0].max()
    fps=FPS[target]
    margins=native_scores(d,v,md)
    assert margins.shape==base.shape and np.isfinite(margins).all()
    cut=int((obs[:,0].max()+obs[:,0].min())//2)
    flag=obs[:,0]<=cut
    operations={}
    trail={}
    t0=perf_counter()
    for arm in METHODS:
        actions,log=plan(obs,base,margins,original,fps,last,arm)
        early,trace=plan(obs[flag],base[:,flag],margins[:,flag],[r for r in original if r[0]<=cut],fps,last,arm)
        assert early==[a for a in actions if a[2]<=cut]
        assert trace==[a for a in log if a[0]<=cut]
        assert len(actions)==len({(a[2],a[4],a[5]) for a in actions})
        assert all(a[1]<=a[2] for a in actions)
        assert len(actions)<=len(original)
        if arm in ('LOCKED','DONOR','FREE_QUERY'):
            assert len(actions)==len(original) and all(a[1]==a[2] for a in actions)
        operations[arm],trail[arm]=actions,log
    assert not guard
    dest=OUT/'plans'/d/(v+'.json')
    atomic_json(dest,dict(source=[filename,sha],GT_open_attempts=0,prefix=True,cut=cut,plan=operations,
                          nominal_last_frame=last,trail=trail,budget=len(original),queries=len(ids),wall=perf_counter()-t0))
    return str(dest),file_sha(dest),len(original),len(ids)


def prepare():
    guard=generation_guard()
    source=CLOCK/'before_GT.json'
    parent=read(source)
    geo=read(PHYSICAL/'before_GT.json')
    assert geo['clock']==file_sha(source) and not geo['GT_open_attempts'] and not parent['GT_open_attempts']
    for m in geo['margins'].values():
        assert file_sha(Path(m['path']))==m['sha']
    now=perf_counter()
    with ProcessPoolExecutor(12) as p:
        plans=list(p.map(prepare_unit,parent['units'].items()))
    assert len(plans)==148 and sum(r[2] for r in plans)==14038 and sum(r[3] for r in plans)==3506 and not guard
    atomic_json(OUT/'before_GT.json',dict(gt=0,plans={f:h for f,h,*_ in plans},
            source=file_sha(source),margins=geo['margins'],budget=14038,queries=3506,wall=perf_counter()-now))
    print('148 exact-prefix schedules sealed, all 14038 credits and 3506 queries',flush=True)


def oracle_unit(item):
    from scripts.a800_face_proxy_risk import truth

    name,digest=item
    p=Path(name)
    assert file_sha(p)==digest
    plan_seal=read(p)
    assert not plan_seal['GT_open_attempts'] and plan_seal['prefix']
    source,h=plan_seal['source']
    assert file_sha(Path(source))==h
    old=read(Path(source))
    d,v=old['direction'],old['video']
    model,target,metadata,ids,obs,base,_,_=load_unit(d,v,old['parent'])
    ttl=round(2.4*FPS[target])
    journal=Path(old['journal'])
    assert file_sha(journal)==old['journal_sha']
    evidence=defaultdict(list)
    for q in read(journal):
        evidence[q['frame_id']].append((ids[q['query_id']],q['track_id'],float(q['probability'])))
    center=plan_seal['cut']
    prefix=obs[:,0]<=center
    y=truth(metadata,target,v)
    addr={(int(f),int(k)):i for i,(f,k) in enumerate(obs)}
    stats={}
    tasks=[dict(old['parent'],method='BASE')]
    for a in METHODS:
        decided=plan_seal['plan'][a]
        answers=[bool(y[entry[4],addr[entry[2],entry[5]]]) for entry in decided]
        full=hold_edits(obs,base,decided,answers,evidence,ttl)
        keep=sum(r[2]<=center for r in decided)
        early=hold_edits(obs[prefix],base[:,prefix],decided[:keep],answers[:keep],evidence,ttl)
        np.testing.assert_array_equal(early,full[:,prefix])
        plus,minus=full&~base,base&~full
        stats[a]=dict(issued=len(decided),budget=old['calls'],delayed=sum(x[2]>x[1] for x in decided),
                retargeted=sum(x[4]!=x[3] for x in decided),add_offered=sum(x[6] for x in decided),
                matches_correct=sum(r[6]==t for r,t in zip(decided,answers,strict=True)),
                restored=int((plus&y).sum()),new_false=int((plus&~y).sum()),
                lost=int((minus&y).sum()),removed_false=int((minus&~y).sum()),
                age_frames=sum(x[2]-x[1] for x in decided),
                distinct_pairs=len({(r[4],r[5]) for r in decided}))
        folder=OUT/'oracle'/d/v/a
        tag=a+'_ORACLE'
        seal_mask(folder,metadata,full.ravel(),target=target,model=model,method=tag,
                  GT_open_attempts=len(metadata['episodes']),status='SEALED_ORACLE_AFTER_GT',
                  extra=dict(offline_oracle_uses_GT=True,schedule_sha256=digest))
        tasks.append(dict(pair=d,video=v,method=a,folder=str(folder)))
    receipt=OUT/'oracle'/d/v/'sealed.json'
    atomic_json(receipt,dict(d=d,v=v,source=digest,tasks=tasks,stats=stats,oracle=True))
    return str(receipt),file_sha(receipt)


def oracle():
    now=perf_counter()
    pin=OUT/'before_GT.json'
    p=read(pin)
    assert not p['gt'] and len(p['plans'])==148
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(oracle_unit,p['plans'].items()))
    atomic_json(OUT/'before_eval.json',dict(seal=file_sha(pin),units=units,wall=perf_counter()-now))
    print('740 perfect-answer diagnostic predictions sealed before TrackEval',flush=True)


def factorial(groups,target):
    units=np.array([[group[a] for a in FACTOR] for group in groups.values()])
    assert units.shape[1:]==(4,2,19)
    effect=np.array([[-1,1,0,0],[-1,0,1,0],[0,0,-1,1],[0,-1,0,1],[1,-1,-1,1]])
    keys=('query_at_old_time','time_with_old_query','query_at_new_time','time_with_new_query','interaction')
    center=effect@hota(units.sum(0))
    ci=[None]*len(keys)
    if target!='KITTI-V2':
        n=len(units)
        draws=np.random.RandomState(0).randint(n,size=(2000,n))
        delta=hota(units[draws].sum(1))@effect.T
        ci=np.quantile(delta,[.025,.975],axis=0).T.tolist()
    return {k:dict(delta=float(a),ci95=b) for k,a,b in zip(keys,center,ci,strict=True)}


def report():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    source=OUT/'before_GT.json'
    pin=OUT/'before_eval.json'
    root=read(pin)
    assert root['seal']==file_sha(source) and len(root['units'])==148
    units=[]
    for path,h in root['units'].items():
        f=Path(path)
        assert file_sha(f)==h
        units.append(read(f))
    tasks=[t for u in units for t in u['tasks'] if t['method']!='BASE']
    assert len(tasks)==740 and all(u['oracle'] for u in units)
    now=perf_counter()
    with ProcessPoolExecutor(14) as pool:
        receipts=list(pool.map(oracle_evaluate,tasks))
    official=OUT/'official.json'
    atomic_json(official,dict(source=file_sha(pin),receipts={p:file_sha(Path(p)/'official_completion.json') for p in receipts},
                 wall=perf_counter()-now))
    results={}
    error=0
    for d,(_,target) in PAIRS.items():
        group=[u for u in units if u['d']==d]
        values,stats={},{}
        clusters=defaultdict(dict)
        for a in ('BASE',*METHODS):
            select=[t for u in group for t in u['tasks'] if t['method']==a]
            y,n,delta=result(select)
            values[a]=y
            error=max(error,delta)
            for v,z in n.items():
                k=v.rsplit('_c',1)[0] if target=='SportsMOT' else v
                clusters[k][a]=clusters[k].get(a,np.zeros_like(z))+z
            if a!='BASE':
                total=Counter()
                for u in group:
                    total.update(u['stats'][a])
                stats[a]=total
        results[d]=dict(metrics=values,stats=stats,factor=factorial(clusters,target),
                 paired={a:intervals(clusters,'FREE_BOTH',a,target=='KITTI-V2') for a in ('BASE','DONOR',*FACTOR[:-1])})
    macro={a:float(np.mean([r['metrics'][a]['HOTA'] for r in results.values()])) for a in ('BASE',*METHODS)}
    pct=sum(r['stats']['FREE_BOTH']['issued'] for r in results.values())/14038
    gain=macro['FREE_BOTH']-macro['LOCKED']
    wins=sum(r['paired']['LOCKED']['delta']>0 for r in results.values())
    passed=gain>=.3 and wins>=4 and pct>=.99
    timings=dict(prepare=read(source)['wall'],oracle=root['wall'],official=read(official)['wall'])
    data=dict(macro=macro,results=results,units=units,gate=dict(gain=gain,spent_fraction=pct,wins=wins,passed=passed),
              seconds=timings,reproduction_error=error,gt_in_generation=0,new_gpu=0,new_calls=0,
              seal=file_sha(source),oracle=file_sha(pin),official=file_sha(official))
    atomic_json(PUBLIC/(NAME+'.json'),data)
    fields=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50')
    keys=('issued','budget','delayed','retargeted','add_offered','matches_correct','restored','new_false','lost','removed_false')
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 重新分配询问句子和时刻的同额度 ORACLE 诊断',
        '六方向、148 单元、3,506 表达，原时钟 14,038 枚额度，逐帧收入和支出按独立前缀复跑。'
        f'全部计划封存后读取 GT。真实实验准入 {passed}。GPU 与 VLM 新增为 0。',
        table(['方案','六向宏平均 HOTA'],list(macro.items())),
        table(['方向','方案',*fields],[[d,a,*[v[k] for k in fields]] for d,r in results.items()
                                        for a,v in r['metrics'].items()]),
        table(['方向','方案',*keys],[[d,a,*[v[k] for k in keys]] for d,r in results.items()
                                      for a,v in r['stats'].items()]),
        table(['方向','因子','HOTA 差','95% 视频聚类区间'],
              [[d,a,v['delta'],v['ci95']] for d,r in results.items() for a,v in r['factor'].items()]),
        table(['方向','FREE_BOTH 减去','HOTA 差','95% 视频聚类区间'],
              [[d,a,v['delta'],v['ci95']] for d,r in results.items() for a,v in r['paired'].items()]),
        f'选址、完美答案构造、官评分别 {timings["prepare"]:.2f} / {timings["oracle"]:.2f} / {timings["official"]:.2f} 秒。'
        f'独立官评复算最大误差 {error:.12g}。各方案共用父名单，结果只测编辑机会。'
        '没有向真实教师购买新位置，也未获得此设计的实际视觉 token 或同硬件端到端时间。',
        '[预登记](face_budget_retime_protocol_20261202.md) · [机器结果](face_budget_retime_20261202.json)',
    ])+'\n')
    print(macro,data['gate'],flush=True)


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('phase',choices=('contract','prepare','oracle','report'))
    globals()[arg.parse_args().phase]()
