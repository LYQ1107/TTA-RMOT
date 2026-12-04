"""Calibrate abstaining paid evidence using only already-arrived teacher confirmations."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_causal_occlusion_repair as audit

OUT=Path('/dev/shm/face_abstention_feedback_20261204')
read,write,pin,verify,sha=audit.read,audit.write,audit.pin,audit.verify,audit.sha
gaze,official=audit.gaze,audit.official
METHODS=('HALF','FIXED','FEEDBACK','FEEDBACK_AT_BASE','BASE_AT_FEEDBACK')


def uncert(p):
    return .1<p<.9 and p!=.5


def group(prob):
    d=abs(prob-.5)
    band=0 if d<.125 else 1 if d<.25 else 2
    return int(prob>.5),band


class Reliability:
    def __init__(self):
        self.total=defaultdict(Counter)
        self.by_owner=defaultdict(Counter)
        self.by_text=defaultdict(Counter)
        self.by_both=defaultdict(Counter)
        self.owners=defaultdict(set)
        self.texts_by_owner=defaultdict(set)
        self.stats=Counter()

    def update(self,owner,text,prior,answer):
        if text in self.texts_by_owner[owner]:
            self.stats['duplicate_track_query']+=1
            return
        self.texts_by_owner[owner].add(text)
        key=group(prior)
        agreement=int((prior>.5)==(answer>.5))
        for bank,idx in ((self.total,key),(self.by_owner,(key,owner)),(self.by_text,(key,text)),
                         (self.by_both,(key,owner,text))):
            bank[idx].update(total=1,correct=agreement)
        self.owners[key].add(owner)
        self.stats.update(confirmations=1,agreement=agreement)

    def admit(self,owner,text,prior):
        k=group(prior)
        cnt=Counter()
        for metric in ('total','correct'):
            cnt[metric]=self.total[k][metric]-self.by_owner[k,owner][metric] \
                        -self.by_text[k,text][metric]+self.by_both[k,owner,text][metric]
        if cnt['total']<12:
            return False
        if (cnt['correct']+1)/(cnt['total']+2)<.85:
            return False
        participants=0
        for other in self.owners[k]:
            if other!=owner and self.by_owner[k,other]['total']>self.by_both[k,other,text]['total']:
                participants+=1
                if participants==4:
                    return True
        return False


def reorder(b,new,source,did,ids,feedback_count):
    size=(new if feedback_count else b).sum(1)
    rank=(
        np.lexsort((ids,-source,~b),axis=1) if feedback_count else
        np.lexsort((ids,-source,~b,-did,~new),axis=1)
    )
    z=np.zeros_like(b)
    np.put_along_axis(z,rank,np.arange(b.shape[1])[None,:]<size[:,None],axis=1)
    return z


def replay(v,obs,b,raw,text,roots,paid,whole,fps,state):
    selected={m:b.copy() for m in METHODS}
    direct={k:defaultdict(dict) for k in ('roots','whole','pending')}
    previous=None
    last=set()
    stats=Counter()
    min_wait=max(2,int(np.ceil(.2*fps)))
    for t,cols in gaze.by_frame(obs).items():
        now={int(obs[j,1]):int(j) for j in cols}
        live=set(now)&last if previous==t-1 else set()
        for bank in direct.values():
            audit.current.expire(bank,live,t,10*fps)
        recent={}
        stamped={**roots.get(t,{}),**{(q,k):p for q,k,p in paid.get(t,())}}
        for (q,k),score in stamped.items():
            direct['roots'][k][q]=(t,score)
            direct['whole'][k].pop(q,None)
            recent[k,q]=score
        row=whole.get(t)
        if row is not None:
            k=row['k']
            for q,prob in zip(row['whole'],row['whole_scores'],strict=True):
                direct['whole'][k][q]=(t,prob)
                if q not in direct['roots'][k]:
                    recent[k,q]=prob
        local={int(j):i for i,j in enumerate(cols)}
        before=b[:,cols]
        masks={k:before.copy() for k in ('HALF','FIXED','FEEDBACK')}
        diff=np.zeros(before.shape,np.int8)
        for k in set(direct['roots'])|set(direct['whole']):
            chosen={**direct['whole'][k],**direct['roots'][k]}
            col=local[now[k]]
            for q,(_,prob) in chosen.items():
                if not uncert(prob):
                    continue
                stats['uncertain_rows']+=1
                positive=prob>.5
                masks['HALF'][q,col]=positive
                if abs(prob-.5)>=.25:
                    masks['FIXED'][q,col]=positive
                if state.admit((v,k),text[q],prob):
                    masks['FEEDBACK'][q,col]=positive
                    diff[q,col]=1 if positive else -1
                    stats['admitted_positive' if positive else 'admitted_negative']+=1
        for arm,result in masks.items():
            selected[arm][:,cols]=result
            stats[arm+'_insert']+=int((result&~before).sum())
            stats[arm+'_delete']+=int((before&~result).sum())
        after=masks['FEEDBACK']
        if np.any(after!=before):
            ids=np.broadcast_to(obs[cols,1],before.shape)
            one=reorder(before,after,raw[:,cols],diff,ids,True)
            other=reorder(before,after,raw[:,cols],diff,ids,False)
            np.testing.assert_array_equal(one.sum(1),after.sum(1))
            np.testing.assert_array_equal(other.sum(1),before.sum(1))
            selected['BASE_AT_FEEDBACK'][:,cols]=one
            selected['FEEDBACK_AT_BASE'][:,cols]=other
        for (k,q),p in recent.items():
            pending=direct['pending'][k]
            if uncert(p):
                pending[q]=(t,p)
            elif (p<=.1 or p>=.9) and q in pending:
                at,prior=pending[q]
                if t-at>=min_wait:
                    state.update((v,k),text[q],prior,p)
                    pending.pop(q)
        previous,last=t,set(now)
    return selected,stats


def test():
    f=Reliability()
    for i in range(14):
        f.update(('earlier',i//3),str(i),.8,.95)
    assert f.admit(('later',0),'unrelated',.8) and not f.admit(('earlier',1),'0',.8)
    assert not f.admit(('later',0),'unrelated',.62)
    f.update(('earlier',0),'0',.8,.95)
    assert f.stats['confirmations']==14 and f.stats['duplicate_track_query']==1
    b=np.array([[1,0,0],[0,1,0]],bool)
    after=np.array([[0,0,1],[1,1,0]],bool)
    old=np.array([[5.,2.,1.],[2.,1.,0.]])
    order=np.tile(np.arange(3),(2,1))
    hi=np.array([[-1,0,1],[1,0,0]])
    new=reorder(b,after,old,hi,order,False)
    assert new.tolist()==[[False,False,True],[True,False,False]]
    assert reorder(b,after,old,hi,order,True).tolist()==[[True,False,False],[True,True,False]]
    print('PASS leave-owner-and-text feedback, one vote per pair, and exact two-way count projections',flush=True)


def process(job,state):
    guard=gaze.generation_guard()
    k,source=job
    old_stats=Counter(state.stats)
    e,main,old,t,v,md,obs,raw,kind,roots,paid,fps,full=audit.inputs(source)
    task=main['tasks']['MIXED_RSI']
    base=official.fair.source_mask(task,main['pins']['MIXED_RSI'],md)
    text=[e['query_text'] for e in md['episodes']]
    c=deepcopy(state)
    selected,stats=replay(v,obs,base,raw,text,roots,paid,full,fps,state)
    trim=obs[:,0]<=(obs[:,0].min()+obs[:,0].max())//2
    subset,_=replay(v,obs[trim],base[:,trim],raw[:,trim],text,roots,paid,full,fps,c)
    for name,mask in selected.items():
        np.testing.assert_array_equal(subset[name],mask[:,trim])
    stats.update(state.stats-old_stats)
    work=OUT/'tracking'/'masks'/k
    tasks={'BASE':task}
    d=k[:2]
    mr=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=main['pins']['MIXED_RSI'])
    for name,mask in selected.items():
        tasks[name]=(task if np.array_equal(base,mask) else
                        official.compact.save_mask(work/name,md,mask.ravel(),mr,name,task))
    assert not guard
    return official.seal(work,dict(key=k,tasks=tasks,audit=dict(counts=stats,costs={},source=source,prefix=True)))


def direction(items):
    state=Reliability()
    rows=[process(q,state) for q in sorted(items)]
    return rows


def prepare():
    test()
    start=perf_counter()
    source=audit.gap.OUT/'before_GT.json'
    p=read(source)
    assert not p['GT_open_attempts']
    groups=defaultdict(list)
    for k,r in p['units'].items():
        groups[k[:2]].append((k,r))
    with ProcessPoolExecutor(6) as pool:
        units=dict(row for direction0 in pool.map(direction,groups.values()) for row in direction0)
    assert len(units)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,GT_open_attempts=0,seconds=perf_counter()-start,
      totals=dict(videos=148,queries=3506),sources=dict(map(pin,(source,OUT/'PROTOCOL.md')))))
    print('SEALED ABSTENTION READOUT',len(units),flush=True)


def evaluate():
    start=perf_counter()
    out=OUT/'tracking'
    p=read(out/'before_GT.json')
    assert not p['GT_open_attempts']
    res=official.evaluate(out,methods=METHODS,expected_units=148,comparisons=[
        *((a,'BASE') for a in METHODS),('FEEDBACK','FIXED'),('FEEDBACK','BASE_AT_FEEDBACK')],
        aggregate_existing=(out/'official_receipts.json').exists())
    tab=res['metrics']['native']
    hota={a:float(np.mean([z[a]['HOTA'] for z in tab.values()])) for a in ('BASE',*METHODS)}
    assert abs(hota['BASE']-48.173563384988476)<1e-10
    summary=defaultdict(Counter)
    for ptr in p['units'].items():
        s=verify(ptr)
        summary[s['key'][:2]].update(s['audit']['counts'])
    passes=(hota['FEEDBACK']-hota['BASE']>=.20
           and all(r['FEEDBACK']['HOTA']>r['BASE']['HOTA'] for r in tab.values())
           and hota['FEEDBACK_AT_BASE']>=hota['BASE'] and hota['FEEDBACK']>=hota['BASE_AT_FEEDBACK'])
    write(OUT/'RESULT.json',dict(result=res,means=hota,ledger=summary,passed=passes,
                  wall=perf_counter()-start,sources=dict(map(pin,(out/'before_GT.json',out/'official_receipts.json',OUT/'PROTOCOL.md')))))
    print('OFFICIAL ABSTENTION FEEDBACK',hota,passes,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('test','generate','evaluate'))
    dict(test=test,generate=prepare,evaluate=evaluate)[parser.parse_args().stage]()
