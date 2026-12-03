"""Use causal state witnesses to redirect an existing Dance F15 direct confirmation."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_dance_dual_pareto as curve
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_paid_witness_20261203'
OUT = curve.OUT.with_name(NAME)
ARMS = ('REAL_FIXED','REAL_RSI')
dual, gaze, read, sha, write = curve.dual,curve.gaze,curve.read,curve.sha,curve.write


def fixed_clock(meta, actions):
    ids = {q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    clock = defaultdict(list)
    for a in actions:
        f = a['frame_id']
        assert a['causal_frames']==[f] and not a['cache_hit']
        clock[f].append((ids[a['query_id']],a['track_id']))
    return clock


def shortlist(rows, cols, tracks, factored, history, state, threshold=.70):
    """Only change one coordinate of an address, with a measured same-track witness."""
    original = set(zip(rows,cols,strict=True))
    taken = set(cols)
    routes = []
    for s,(a,b) in enumerate(zip(rows,cols,strict=True)):
        for j,tr in enumerate(tracks):
            side = state.get(tr)
            if side is None:
                continue
            for q in (np.flatnonzero(factored==factored[a]) if j==b else (a,)):
                if (q,j) in original or (q,tr) in history or side[q]<threshold:
                    continue
                if j!=b and j in taken:
                    continue
                routes.append((s,int(q),j))
    return routes


def rank_change(routes, rows, cols, tracks, prediction, variance, history, frame):
    ordered = []
    for slot,q,j in routes:
        a,b = rows[slot],cols[slot]
        old = history.get((a,tracks[b]))
        if old is not None and old[1]>.5:
            continue
        age = 1. if old is None else min(1.,(frame-old[0])/20)
        gain = prediction[q,j]*variance[q,j] - age*prediction[a,b]*variance[a,b]
        if gain>=.10:
            ordered.append((-gain,slot,q,int(tracks[j]),j))
    if not ordered:
        return None
    gain,slot,q,_,j = min(ordered)
    return slot,q,j,float(-gain)


class WitnessGaze(dual.primary.BudgetGaze):
    def __init__(self,*args,arm,clock,tape,**options):
        super().__init__(*args,**options)
        self.arm,self.clock,self.tape = arm,clock,tape
        self.factored=np.array([dual.parts.description(s) is not None for s in args[0]])
        self.side,self.direct={},{}
        self.visible=set()
        self.frame=None
        self.cursor=0
        self.weight=dual.BrierMemory()
        self.witness_trace=[]

    def step(self,frame,tracks,*args):
        now=set(map(int,tracks))
        resident=now&self.visible if self.frame==frame-1 else set()
        self.side={k:x for k,x in self.side.items() if k in resident}
        self.direct={k:x for k,x in self.direct.items() if k[1] in resident}
        self.visible,self.frame=now,frame
        return super().step(frame,tracks,*args)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        scheduled=self.clock.get(frame)
        self.student=prediction
        self.witness_change=None
        if not scheduled:
            return np.empty(0,int),np.empty(0,int)
        natural_q,natural_k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,
                                          mix,batch,available,descriptors)
        assert len(scheduled)==len(natural_q)
        q=np.fromiter((a for a,_ in scheduled),int)
        k=np.fromiter((self.edge_ids[b] for _,b in scheduled),int)
        routes=shortlist(q,k,tracks,self.factored,self.direct,self.side)
        if routes:
            forecasts=prediction.copy()
            fit=self.weight.weight(tracks)[0] if self.arm=='REAL_RSI' else np.full(len(tracks),.5)
            for j,tr in enumerate(tracks):
                if tr in self.side:
                    forecasts[:,j]+=fit[j]*(self.side[tr]-forecasts[:,j])
            addresses=sorted(set(zip(q,k)) | {(a,j) for _,a,j in routes})
            aq,ak=np.asarray(addresses,dtype=int).T
            values=sum(w*s.variance(K,aq,ak) for w,s,K in zip(mix,self.streams,crosses,strict=True))
            uncertainty=np.zeros_like(forecasts)
            uncertainty[aq,ak]=np.sqrt(np.maximum(values,0.))
            change=rank_change(routes,q,k,tracks,forecasts,uncertainty,self.direct,frame)
            if change is not None:
                slot,row,j,gain=change
                old_q,old_id=int(q[slot]),int(tracks[k[slot]])
                new_id=int(tracks[j])
                self.witness_change=dict(frame=int(frame),slot=slot,old_q=old_q,old_track=old_id,
                                  query=row,track=new_id,gain=gain,weight=float(fit[j]),
                                  prior=float(prediction[row,j]),witness=float(self.side[new_id][row]))
                q[slot],k[slot]=row,j
        return self.fix(frame,tracks,natural_q,natural_k,q,k)

    def fix(self, frame, tracks, natural_q, natural_k, q, k):
        lost=set(np.flatnonzero((q!=natural_q)|(k!=natural_k)))
        if not lost:
            return q,k
        self.tested=[a for a in self.tested if not lost.intersection(a[1:3])]
        cells=set(zip(q,k,strict=True))
        self.selected_pairs=[(a,b,c) for a,b,c in self.selected_pairs if (a,b) in cells and (a,c) in cells]
        pending=self.comparisons.pending
        if pending is not None:
            row,u,v=pending['key']
            due={(row,self.edge_ids[i]) for i in (u,v) if i not in pending['measured'] and i in self.edge_ids}
            if not cells&due:
                self.comparisons.pending=None
                self.comparisons.cancelled+=1
        self.pending=[]
        for row,j in zip(q,k,strict=True):
            track=int(tracks[j])
            previous=self.parents.prev.get(track)
            self.pending.append(dict(frame=int(frame),q=int(row),track=track,
                proposed=bool(previous[row]) if previous is not None else False,
                fresh=(row,track) not in self.parents.checked,
                parent_mean=float(self.parents.num[row]/self.parents.den[row])))
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        batch=self.tape[self.cursor]
        self.cursor+=1
        assert batch['frame']==frame and len(batch['answers'])==len(q)
        new={}
        for row,col,reply,branch in zip(q,k,y,batch['answers'],strict=True):
            track=int(tracks[col])
            assert reply==branch['yes_probability']
            if track in self.side:
                self.weight.observe(int(row),track,0,float(self.student[row,col]),
                                    float(self.side[track][row]),float(reply))
            self.direct[int(row),track]=(frame,float(reply))
            if 'side_probability' in branch:
                new[track]=np.array(branch['side_probability'])
        self.side.update(new)
        if self.witness_change is not None:
            self.witness_trace.append(dict(self.witness_change,answer=float(y[self.witness_change['slot']])))
        return super().local_evidence(frame,tracks,q,k,y)


class PairedTeacher(dual.DualTeacher):
    def side_indices(self,spec,requests):
        slots=self.slots[requests[0]['frame_id']]
        assert len({requests[i]['track_id'] for i in slots})==len(slots)
        return slots


def contract():
    dual.contract()
    q,k,tracks=np.array([0]),np.array([0]),np.array([2,7,8])
    fact=np.array([True,True,False])
    state={2:np.array([.04,.75,.90]),7:np.array([.85,.1,.1]),8:np.array([.1,.92,.1])}
    routes=shortlist(q,k,tracks,fact,{},state)
    assert routes==[(0,1,0),(0,0,1)]
    p=np.array([[.15,.85,.1],[.8,.1,.85],[.9,.1,.1]])
    std=np.ones_like(p)
    assert rank_change(routes,q,k,tracks,p,std,{},9)==(0,0,1,.7)
    assert rank_change(routes,q,k,tracks,p,std,{(0,2):(8,.8)},9) is None
    assert shortlist(q,k,tracks,fact,{(1,2):(8,.9),(0,7):(8,.1)},state)==[]
    print('PASS same-route, one-coordinate, fresh targets and positive-address protection',flush=True)


def parent_receipt(d,v):
    folder=curve.OUT/'F15'/d/v
    seal=folder/'dual_sealed.json'
    original=read(seal)
    assert not original['GT_open_attempts']
    paths={name:folder/name for name in ('dual_actions.json','dual_batches.json')}
    assert all(sha(p)==original['files'][k] for k,p in paths.items())
    actions,batches=(read(p) for p in paths.values())
    return const_receipt(seal,original,actions,batches)


def const_receipt(seal,original,actions,batches):
    slots={b['frame']:[i for i,a in enumerate(b['answers']) if 'side_probability' in a] for b in batches}
    assert len(slots)==len(batches) and len(actions)==original['calls']
    assert sum(map(len,slots.values()))==original['cost'].get('side_calls',0)
    return seal,original,actions,slots


def one(u,arm,t):
    c=u['case']
    d,v=c['pair'],c['evaluated_video']
    parent,original,actions,slots=parent_receipt(d,v)
    root=OUT/arm
    t.slots=slots
    clock=fixed_clock(gaze.subset_metadata('Dance',v),actions)

    def replay(c, folder, teacher, md, *, journal=None, batches=None, cutoff=None, tag='F15'):
        received=teacher.batches if journal is None else batches
        agent=[]
        def factory(*args,**kw):
            g=WitnessGaze(*args,arm=arm,clock=clock,tape=received,**kw)
            agent.append(g)
            return g
        z=dual.consume(c,folder,teacher,md,journal=journal,batches=batches,cutoff=cutoff,
                       tag=tag,ranker_factory=factory)
        ranker,=agent
        if cutoff is None:
            trace=folder/'trace.json'
            write(trace,ranker.witness_trace)
            write(folder/'parent.json',dict(source=sha(parent),file=str(parent),trace=sha(trace)))
        else:
            full=read(folder/'trace.json')
            assert ranker.witness_trace==[row for row in full if 'old_q' in row and row['frame']<=cutoff]
        return z

    resume=(root/d/v/'dual_sealed.json').is_file()
    p,pin=dual.run_dual(u,t,tag='F15',run_root=root,methods=('RSI_ANY',),reference=False,replay=replay)
    folder=Path(p).parent
    book=read(folder/'dual_actions.json')
    check=read(Path(p))
    assert sha(folder/'dual_actions.json')==check['files']['dual_actions.json']
    assert len(book)==len(actions) and check['cost']['tokens']==original['cost']['tokens']
    assert check['cost'].get('side_calls',0)==original['cost'].get('side_calls',0)
    assert [(a['frame_id'],a['view']) for a in book]==[(a['frame_id'],a['view']) for a in actions]
    r=read(folder/'parent.json')
    assert r['source']==sha(parent) and r['trace']==sha(folder/'trace.json')
    if resume:
        md=gaze.subset_metadata('Dance',v)
        tape=read(folder/'dual_batches.json')
        assert sha(folder/'dual_batches.json')==check['files']['dual_batches.json']
        finish=max(f for f,_ in md['videos'][v]['observations'])
        baseline,outputs,*_=replay(c,folder,None,md,journal=book,batches=tape,cutoff=finish)
        assert dual.mask_digest(baseline)==check['direct_digest']
        np.testing.assert_array_equal(outputs['RSI_ANY'],gaze.mask_from_seal(folder/'RSI_ANY'/'predictions',md))
    return p,pin,str(folder/'parent.json'),sha(folder/'parent.json')


def worker(slot):
    guard=gaze.generation_guard()
    dual.parts.configure_worker()
    cases,source=dual.live.harness()
    plan=read(OUT/'admission.json')
    assert source==plan['source'] and not plan['GT_open_attempts']
    began=perf_counter()
    t=PairedTeacher(OUT/f'worker_{slot}.sqlite')
    pins,lineage={},{}
    for i in plan['shards'][slot]:
        for arm in (ARMS if i%2==0 else ARMS[::-1]):
            p,h,side,hh=one(cases[i],arm,t)
            pins[p]=h
            lineage[side]=hh
    t.hook.remove()
    proof=t.client.backend.seal_frozen()
    assert not guard and proof['frozen_parameters_unchanged'] and not t.client.stats['cache_hits']
    write(OUT/f'worker_{slot}.json',dict(units=pins,lineage=lineage,proof=proof,wall=perf_counter()-began,
                                        GT_open_attempts=0))


def launch():
    contract()
    guard=gaze.generation_guard()
    original=curve.OUT/'before_GT.json'
    saved=read(original)
    assert not saved['GT_open_attempts'] and saved['admission']==sha(curve.OUT/'admission.json')
    assert all(sha(Path(p))==h for p,h in saved['units'].items())
    gpus,snapshot=dual.parts.admit()
    prescribed=read(curve.OUT/'admission.json')
    p=OUT/'admission.json'
    if not p.exists():
        write(p,dict(prescribed,physical_snapshot=snapshot,prior=sha(original)))
    plan=read(p)
    assert plan['prior']==sha(original) and plan['gpus']==prescribed['gpus'] and plan['shards']==prescribed['shards']
    jobs=[(i,g) for i,g in enumerate(plan['gpus']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(g in gpus for _,g in jobs)
    began=perf_counter()

    def run(job):
        i,g=job
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_dance_paid_witness','worker',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=log,stderr=subprocess.STDOUT,check=True)

    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    pins,workers,lineage={},{},{}
    for i in range(len(plan['gpus'])):
        f=OUT/f'worker_{i}.json'
        w=read(f)
        assert not w['GT_open_attempts'] and w['proof']['frozen_parameters_unchanged']
        pins.update(w['units'])
        lineage.update(w['lineage'])
        workers[str(f)]=sha(f)
    assert not guard and len(pins)==len(lineage)==100
    write(OUT/'before_GT.json',dict(units=pins,workers=workers,lineage=lineage,admission=sha(p),
                                  wall=perf_counter()-began,GT_open_attempts=0))
    print('SEALED',len(pins),flush=True)


def member_audit(job):
    from scripts.a800_face_dance_scene_switch_report import label_presence

    d,v,folder=job
    meta=gaze.subset_metadata('Dance',v)
    obs=meta['videos'][v]['observations']
    ix={tuple(row):i for i,row in enumerate(obs)}
    present,_,truth=label_presence(meta,v)
    result=Counter()
    _,_,addresses,_=parent_receipt(d,v)
    edited=read(folder/'dual_actions.json')
    qids={q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    trace={(r['frame'],r['slot']):r for r in read(folder/'trace.json') if 'old_q' in r}
    seen=set()
    slots=Counter()
    for a,b in zip(addresses,edited,strict=True):
        frame=a['frame_id']
        position=frame,slots[frame]
        slots[frame]+=1
        before=(qids[a['query_id']],a['track_id'])
        after=(qids[b['query_id']],b['track_id'])
        if before==after:
            assert position not in trace
            continue
        r=trace[position]
        assert (r['old_q'],r['old_track'])==before and (r['query'],r['track'])==after
        assert r['answer']==b['probability']
        seen.add(position)
        src=truth[r['old_q'],ix[r['frame'],r['old_track']]]
        dst=truth[r['query'],ix[r['frame'],r['track']]]
        result.update(moves=1,old_true=int(src),new_true=int(dst),yes=int(r['answer']>.5),
                      true_yes=int(dst and r['answer']>.5),false_yes=int(not dst and r['answer']>.5),
                      into_empty=int(not present[r['query']]),change_query=int(r['query']!=r['old_q']))
    assert seen==trace.keys()
    return d,v,result


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    source=OUT/'before_GT.json'
    seal=read(source)
    assert not seal['GT_open_attempts'] and seal['admission']==sha(OUT/'admission.json')
    assert all(sha(Path(p))==h for p,h in (seal['units']|seal['workers']|seal['lineage']).items())
    fresh={}
    jobs=[]
    for key in seal['units']:
        path=Path(key)
        arm=path.relative_to(OUT).parts[0]
        receipt=read(path)
        assert not receipt['GT_open_attempts'] and all(sha(path.parent/k)==h for k,h in receipt['files'].items())
        orig=read(path.parent/'parent.json')
        assert orig['source']==sha(Path(orig['file'])) and orig['trace']==sha(path.parent/'trace.json')
        r,=receipt['tasks']
        gaze.verify_predictions(Path(r['folder']))
        d,v=r['pair'],r['video']
        fresh[d,v,arm]=dict(r,method=arm),receipt
        jobs.append((d,v,path.parent))
    tasks=[r for r,_ in fresh.values()]
    assert len(tasks)==100
    official=evaluate_many(tasks,max_workers=16,use_cache=False)
    pins={}
    for t in tasks:
        dest=Path(t['folder'])
        p=dest/'official_completion.json'
        z=read(p)
        assert z['status']=='PASS' and z['prediction_seal_sha256']==sha(dest/'predictions_seal.json')
        assert z['detailed_sha256']==sha(dest/'results/pedestrian_detailed.csv')
        pins[str(p)]=sha(p)
    write(OUT/'official_receipts.json',dict(source=sha(source),receipts=pins))
    refs={}
    for root in (curve.OUT,dual.OUT):
        a,b=(root/name for name in ('before_GT.json','official_receipts.json'))
        old=read(b)
        assert old['source']==sha(a) and all(sha(Path(p))==h for p,h in old['receipts'].items())
        refs.update(curve.collect(a))
    audit=defaultdict(Counter)
    with ProcessPoolExecutor(10) as pool:
        for (_,_,path),(d,v,counter) in zip(jobs,pool.map(member_audit,jobs),strict=True):
            arm=path.relative_to(OUT).parts[0]
            audit[d,arm].update(counter)
    scores,comparisons,costs,gates={}, {}, {}, {}
    for d in dual.parent.DIRECTIONS:
        videos=sorted({v for dd,v,_ in fresh if dd==d})
        assert len(videos)==25
        choices={arm:[fresh[d,v,arm] for v in videos] for arm in ARMS}
        choices.update({f'{tag}_{arm}':[refs[tag,d,v,arm] for v in videos]
                        for tag,arm in (('F15','RSI_ANY'),('F25','TEXT'))})
        by=defaultdict(dict)
        scores[d], costs[d]={},{}
        for arm,rows in choices.items():
            scores[d][arm],values,error=result([r for r,_ in rows])
            assert error==0. and len(values)==25
            for v,x in values.items():
                by[v][arm]=x
            cost=Counter()
            for _,u in rows:
                cost.update(u['cost'])
                cost.update(wall=u['wall'])
            costs[d][arm]=dict(cost)
        pairs=[(a,b) for a in ARMS for b in ('F15_RSI_ANY','F25_TEXT')]+[tuple(ARMS[::-1])]
        comparisons[d]={f'{a}-{b}':dual.parent.archive.intervals(by,a,b,False) for a,b in pairs}
        base=scores[d]['F15_RSI_ANY']
        gates[d]={a:dict(hota=scores[d][a]['HOTA']>base['HOTA'],
                         recall=scores[d][a]['DetRe']>=base['DetRe']-1,
                         cost=costs[d][a]['tokens']==costs[d]['F15_RSI_ANY']['tokens'],
                         wall=costs[d][a]['wall']<=costs[d]['F15_RSI_ANY']['wall']) for a in ARMS}
    p=dual.parts.PUBLIC/NAME
    matched={d:{a:dict(audit[d,a]) for a in ARMS} for d in dual.parent.DIRECTIONS}
    z=dict(scores=scores,costs=costs,comparisons=comparisons,gates=gates,matches=matched,
           passed={a:all(all(g[a].values()) for g in gates.values()) for a in ARMS},official=official,
           GT_open_attempts=0,official_pin=sha(OUT/'official_receipts.json'),source=sha(source),wall=seal['wall'])
    write(p.with_suffix('.json'),z)
    metrics=('HOTA','DetRe','DetA','AssA','IDF1','TP50','FP50','rows')
    fields=('calls','tokens','side_calls','language','side_language','side_lm_vision','forward','side_forward','wall')
    match=('moves','old_true','new_true','yes','true_yes','false_yes','into_empty','change_query')
    p.with_suffix('.md').write_text('\n\n'.join([
        '# Dance F15 用历史同轨状态选直接核验地址',
        '25 个完整 DEV 视频／方向。'+str(z['passed']),
        table(['方向','方法',*metrics],[[d,a,*[x[k] for k in metrics]] for d,row in scores.items() for a,x in row.items()]),
        table(['方向','比较','HOTA 差','95% 录像区间'],
              [[d,a,x['delta'],ci(x['ci95'])] for d,row in comparisons.items() for a,x in row.items()]),
        table(['方向','方法',*match],[[d,a,*[x.get(k,0) for k in match]] for d,row in matched.items() for a,x in row.items()]),
        table(['方向','方法',*fields],[[d,a,*[x.get(k,0) for k in fields]] for d,row in costs.items() for a,x in row.items()]),
        table(['方向','方法','HOTA 提升','保召回','同视觉费','墙钟不增'],
              [[d,a,*['通过' if v else '未过' for v in x.values()]] for d,row in gates.items() for a,x in row.items()]),
        f'100 套新预测先封存后独立官评。GT 打开、未来帧、预测复算差均为 0。运行墙钟 {seal["wall"]:.2f} 秒。'
        '原 F15/F25 同物理卡时钟从封存前端特征起算。实际物理费用按每录像配平，语言开销单列。',
        f'[原协议]({NAME}_PROTOCOL.md)'
    ])+'\n')
    print('RESULT',z['passed'],matched,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    ap.add_argument('slot',type=int,nargs='?')
    args=ap.parse_args()
    if args.phase=='worker':
        worker(args.slot)
    else:
        globals()[args.phase]()
