"""Use later physical identities to validate a single pending Schur update."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.special import expit, logit

from scripts import a800_face_reply_mediation as prior
from scripts.a800_face_measurement_tables import table

NAME='face_delayed_witness_release_20261203'
OUT=prior.OUT.with_name(NAME)
PUBLIC=prior.PUBLIC
gaze,read,sha,write=prior.gaze,prior.read,prior.sha,prior.write
MODES=('LOCAL','IMMEDIATE','WITNESS1','WITNESS2')


def strong(y):
    return y>=.8 or y<=.2


def conditional_shift(stream, feature, qa, ta, target, witness_features, witness_queries, witness_ids, cross):
    """Exact logit shift before inserting an uncommitted teacher reply."""
    ax=stream.tensor(np.asarray(feature)[None])
    a_ids=stream.ids([ta])
    q=stream.ids([qa])
    empty=stream.ids([0])
    anchor_cross=stream.track_cross([ta],ax)
    a=stream.joint_cross(anchor_cross,q,empty)[0]
    w_q=stream.ids(witness_queries)
    w_ids=stream.ids(witness_ids)
    w_cells=stream.ids(np.arange(len(witness_ids)))
    witness=stream.joint_cross(cross,w_q,w_cells)
    main=(stream.track_kernel(w_ids,stream.tensor(witness_features),a_ids,ax,ax.square().sum(1))[:,0]
          * stream.kernel[w_q,qa])
    transformed=stream.precision@a
    cov=main-witness@transformed
    variance=(stream.kernel[qa,qa]-a@transformed).clamp_min(0.)
    change=cov*((target-a@stream.alpha)/(variance+stream.regularization))
    return change.cpu().numpy()


def gain(old,new,answer):
    return (answer-old)**2-(answer-new)**2


def track_vote(anchor,frame,options,answers,minimum):
    """Choose the first available strong witness in this paid batch."""
    for j,qi,track,old,new in options:
        if track in anchor['used'] or not strong(answers[j]):
            continue
        assert track!=anchor['track'] and anchor['frame']<frame
        y=float(answers[j])
        w=float(gain(old,new,y))
        anchor['votes'].append(dict(frame=int(frame),query=int(qi),track=int(track),
            current=float(old),hypothetical=float(new),teacher=y,gain=w))
        anchor['used'].add(track)
        if w<=-.01:
            return 'rejected'
        anchor['support']+=int(w>=.01)
        return 'released' if anchor['support']>=minimum else 'pending'
    return 'pending'


def contract():
    from flex_uda.active.schur_fixation import SchurStream

    k=np.array([[1.,-.45,.33],[-.45,1.,-.26],[.33,-.26,1.]])
    model=SchurStream(k,'cpu')
    initial=np.array([[.5,.2],[-.2,.6],[.4,.8]])
    q=np.array([0,1,2])
    ids=np.array([5,6,5])
    t=np.array([.8,1.,-1.5])
    ax=np.array([.5,.2])
    witness_feature=np.array([[.7,.3],[.3,.4],[.6,.15]])
    witness_ids=np.array([1,5,8])
    for feed in (0,3):
        if feed:
            model=SchurStream(k,'cpu')
            model.append(q,ids,initial,t)
        cross=model.track_cross(witness_ids,witness_feature)
        base=model.residuals(cross)[q,np.arange(len(q))]
        estimate=conditional_shift(model,ax,0,5,2.,witness_feature,q,witness_ids,cross)
        model.append(np.array([0]),np.array([5]),ax[None],np.array([2.]))
        after=model.residuals(model.track_cross(witness_ids,witness_feature))[q,np.arange(len(q))]
        assert estimate[0]>0 and estimate[1]<0
        np.testing.assert_allclose(estimate,after-base,rtol=0,atol=1e-12)
    a=dict(frame=1,track=3,used=set(),votes=[],support=0)
    assert track_vote(a,2,[(0,0,6,.1,.6)],[.62],2)=='pending'
    assert track_vote(a,2,[(0,0,6,.1,.6)],[.95],2)=='pending'
    assert a['support']==1 and len(a['votes'])==1
    assert track_vote(a,3,[(0,2,6,.1,.6),(1,0,8,.2,.7)],[.96,.94],2)=='released'
    assert a['support']==2 and [v['track'] for v in a['votes']]==[6,8]
    b=dict(frame=1,track=7,used=set(),votes=[],support=0)
    assert track_vote(b,2,[(0,1,6,.2,.7)],[.05],1)=='rejected'
    print('PASS exact signed Schur update, delayed independent tracks and strong- and conflicting-witness gates',flush=True)


class Delayed(prior.Controlled):
    def __init__(self,*args,policy,**kwargs):
        assert kwargs['mode']=='ROUTE_ID'
        super().__init__(*args,**kwargs)
        self.policy=policy
        self.cap_witness=2 if policy=='WITNESS2' else 1
        self.window=5*self.memory.fps
        self.semantic=self.streams[0].kernel.cpu().numpy()
        self.waiting=[]
        self.receipts=[]
        self.pending_notes=[]
        self.promote=[]

    def step(self,frame,tracks,boxes,features,valid,margin,ask):
        expirations=[a for a in self.waiting if frame-a['frame']>self.window]
        self.waiting=[a for a in self.waiting if frame-a['frame']<=self.window]
        for a in expirations:
            a.update(status='expired',end=int(frame))
        outgoing=super().step(frame,tracks,boxes,features,valid,margin,ask)
        # Nothing that validates the latent proposal can affect this outgoing frame.
        for a in self.promote:
            for stream,x in zip(self.streams,a['features'],strict=True):
                stream.append([a['query']],[a['track']],x[None],np.array([a['target']]))
        self.promote=[]
        return outgoing

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        self.pending_notes=[]
        self.replaced=False
        if frame in self.packets.changed and self.traces[-1]['frame']==frame and self.traces[-1]['replaced']:
            self.replaced=True
            if self.policy!='IMMEDIATE':
                self.local.add((int(frame),int(q[0]),int(tracks[k[0]])))
        if self.policy not in ('WITNESS1','WITNESS2'):
            return q,k
        # Snapshot all eligible paired forecasts before receiving the present paid answers.
        self.descriptors=descriptors
        self.native=margin
        for a in self.waiting:
            good=(tracks[k]!=a['track'])&(np.abs(self.semantic[q,a['query']])>=.25)
            if self.replaced:
                good[0]=False
            positions=np.flatnonzero(good)
            if not len(positions):
                continue
            qs,ks=q[positions],k[positions]
            delta=np.stack([conditional_shift(s,x,a['query'],a['track'],a['target'],
                                features[ks],qs,tracks[ks],cached[ks])
                           for s,x,features,cached in zip(self.streams,a['features'],descriptors,crosses,strict=True)])
            start=prediction[qs,ks]
            alt=mix@expit(logits[:,qs,ks]+delta)
            offers=[(int(i),int(qi),int(tracks[j]),float(b),float(c)) for i,qi,j,b,c in
                    zip(positions,qs,ks,start,alt,strict=True) if abs(b-c)>=.02]
            if offers:
                self.pending_notes.append((a,offers))
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        if self.policy in ('WITNESS1','WITNESS2'):
            for a,options in self.pending_notes:
                status=track_vote(a,frame,options,y,self.cap_witness)
                if status!='pending':
                    a.update(status=status,end=int(frame))
                    if status=='released':
                        self.promote.append(a)
            self.waiting=[a for a in self.waiting if a['status']=='pending']
            if self.replaced and strong(y[0]):
                j=k[0]
                answer=float(y[0])
                a=dict(frame=int(frame),query=int(q[0]),track=int(tracks[j]),answer=answer,
                    target=float(logit(np.clip(answer,expit(-6),expit(6)))-self.native[q[0],j]),
                    features=tuple(x[j].copy() for x in self.descriptors),used=set(),
                    votes=[],support=0,status='pending')
                self.waiting.append(a)
                self.receipts.append(a)
        return super().local_evidence(frame,tracks,q,k,y)

    def readable(self):
        return [{k:v for k,v in a.items() if k not in ('features','used','target')} for a in self.receipts]


def prepare():
    guard=gaze.generation_guard()
    src=prior.OUT/'before_GT.json'
    seal=read(src)
    p=prior.OUT/'plan.json'
    assert sha(p)==seal['input'] and not seal['GT_open_attempts']
    given={(r['task']['pair'],r['task']['video']):[f,h] for f,h in seal['units'].items()
           if (r:=read(Path(f)))['task']['method']=='DONOR'}
    assert len(given)==12
    units=read(p)['units']
    for u in units:
        key=u['case']['pair'],u['case']['evaluated_video']
        f,h=given[key]
        assert sha(Path(f))==h
        donor=read(Path(f))
        assert not donor['GT_open_attempts']
        u['endpoint']=[f,h]
    assert not guard
    write(OUT/'plan.json',dict(source=sha(src),source_plan=sha(p),units=units,GT_open_attempts=0))
    print('12 units with independently measured DONOR and JOINT answers pinned',flush=True)


def one(plan,arm,device,*,output=OUT,registration=None,archived_reference=False):
    guard=gaze.generation_guard()
    c=plan['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    registration=registration or output/'plan.json'
    path=output/arm/d/v
    pin=path/'sealed.json'
    if pin.exists():
        r=read(pin)
        assert r['input']==sha(registration) and not r['GT_open_attempts']
        assert all(sha(path/f)==h for f,h in r['files'].items())
        return str(pin),sha(pin)
    donor,old=prior.validated(plan,'DONOR')
    _,new=prior.validated(plan,'JOINT')
    packets=prior.Packets(old,new,'ROUTE_ID',archived_reference=archived_reference)
    factory=lambda *args,**kw:Delayed(*args,policy=arm,**kw)
    t0=perf_counter()
    meta,values,actions,state,model=prior.stream(plan,'ROUTE_ID',device,path,packets,ranker=factory)
    elapsed=perf_counter()-t0
    assert len(old)==len(actions)==state['actual_calls']==plan['logical']
    assert all(a['frame_id']==b['frame_id'] and prior.route(a)==prior.route(b)
               for a,b in zip(old,actions,strict=True))
    assert all(max(x['causal_frames'])<=x['frame_id'] for x in actions)
    obs=np.asarray(meta['videos'][v]['observations'])
    cut=int((obs[0,0]+obs[-1,0])//2)
    _,prefix,_,_,history=prior.stream(plan,'ROUTE_ID',device,path/'prefix',packets,cutoff=cut,
                                    journal=actions,ranker=factory)
    np.testing.assert_array_equal(values[:,obs[:,0]<=cut],prefix)
    trace=model.readable()
    # A later witness must not change an earlier forecast, or commit a reply retroactively.
    def before(entries):
        records=[]
        for a in entries:
            if a['frame']>cut:
                continue
            r=dict(a,votes=[v for v in a['votes'] if v['frame']<=cut])
            r['support']=sum(v['gain']>=.01 for v in r['votes'])
            if r.get('end',cut)>cut:
                r.pop('end')
                r['status']='pending'
            records.append(r)
        return records
    assert history.readable()==before(trace)
    assert model.traces[:len(history.traces)]==history.traces
    assert not guard
    target=path/'predictions'
    gaze.seal_mask(target,meta,values.ravel(),target=t,model=gaze.PAIRS[d][0],method=arm,GT_open_attempts=0)
    gaze.verify_predictions(target)
    write(path/'witnesses.json',trace)
    write(path/'actions.json',actions)
    n=sum(a['replaced'] for a in model.traces)
    if arm in ('WITNESS1','WITNESS2'):
        assert all(a['frame']<a.get('end',a['frame']+1) for a in trace)
    receipt=dict(task=dict(pair=d,video=v,method=arm,folder=str(target)),input=sha(registration),
         files={k:sha(path/k) for k in ('actions.json','witnesses.json','predictions/predictions_seal.json')},
         GT_open_attempts=0,new_calls=0,rep=n,logical=len(actions),visual_tokens=donor['cost']['tokens'],device=device,
         clock=elapsed,track_status=Counter(a['status'] for a in trace),
         witness_stats=dict(pairs=sum(len(a['votes']) for a in trace),new_candidates=len(trace),support=sum(a['support'] for a in trace)),
         episodes=len(meta['episodes']))
    write(pin,receipt)
    print('SEALED',d,v,arm,n,dict(receipt['track_status']),round(elapsed,2),flush=True)
    return str(pin),sha(pin)


def worker(i):
    from scripts.a800_face_causal_pareto_kd import configure

    configure()
    guard=gaze.generation_guard()
    adm=read(OUT/'admission.json')
    source=OUT/'plan.json'
    assert adm['plan']==sha(source)
    units=read(source)['units']
    results={}
    for n,m in adm['shards'][i]:
        p=units[n]
        path,digest=one(p,m,'cuda' if p['logical']>=2000 else 'cpu')
        results[path]=digest
    assert not guard
    write(OUT/f'worker_{i}.json',dict(units=results,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    source=OUT/'plan.json'
    p=OUT/'admission.json'
    spec=read(source)
    assert spec['source']==sha(prior.OUT/'before_GT.json') and not spec['GT_open_attempts']
    n=spec['units']
    cards,snap=gaze.admit()
    assert cards
    if not p.exists():
        load=np.zeros(len(cards))
        jobs=[[] for _ in cards]
        todo=sorted(((i,m) for i in range(len(n)) for m in MODES),key=lambda a:-n[a[0]]['logical'])
        for i,m in todo:
            j=int(load.argmin())
            jobs[j].append([i,m])
            load[j]+=n[i]['logical']
        write(p,dict(plan=sha(source),physical=cards,shards=jobs,audit=snap))
    adm=read(p)
    assert adm['plan']==sha(source)
    todo=[(i,g) for i,g in enumerate(adm['physical']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(g in cards for _,g in todo)
    def run(task):
        i,g=task
        with (OUT/f'worker_{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_delayed_witness_release','worker','--slot',str(i)],
             env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stderr=subprocess.STDOUT,stdout=f,check=True)
    start=perf_counter()
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,todo))
    units={}
    for i,_ in enumerate(adm['physical']):
        r=read(OUT/f'worker_{i}.json')
        assert not r['GT_open_attempts']
        units.update(r['units'])
    assert len(units)==48 and not guard
    write(OUT/'before_GT.json',dict(input=sha(source),admission=sha(p),units=units,
        seconds=perf_counter()-start,GT_open_attempts=0,new_calls=0))
    print('SEALED 48 delayed-release and equal-route control predictions',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_proxy_risk import truth

    pin=OUT/'before_GT.json'
    seal=read(pin)
    source=OUT/'plan.json'
    assert seal['input']==sha(source) and not seal['GT_open_attempts']
    plan=read(source)
    rows=[]
    for f,h in seal['units'].items():
        path=Path(f)
        record=read(path)
        assert sha(path)==h and not record['GT_open_attempts'] and not record['new_calls']
        assert all(sha(path.parent/file)==digest for file,digest in record['files'].items())
        rows.append(record)
    jobs=OUT/'official.json'
    if not jobs.exists():
        official=evaluate_many([r['task'] for r in rows],max_workers=16,use_cache=False)
        assert official['evaluated_tasks']==48 and not official['cache_hits']
        write(jobs,dict(source=sha(pin),official=official))
    stored=read(jobs)
    assert stored['source']==sha(pin)
    archive={}
    for u in plan['units']:
        f,h=u['endpoint']
        assert sha(Path(f))==h
        base=read(Path(f))
        task=base['task']
        assert sha(Path(task['folder'])/'predictions_seal.json')==base['prediction']
        archive[task['pair'],task['video']]=task
    data,tally,by_met={},[],[]
    for d,(_,target) in gaze.PAIRS.items():
        selected=sorted(v for a,v in archive if a==d)
        data[d]={}
        base,_,err=result([archive[d,v] for v in selected])
        assert err==0
        data[d]['DONOR']=base
        for arm in MODES:
            cells=[r for r in rows if r['task']['pair']==d and r['task']['method']==arm]
            metrics,_,err=result([r['task'] for r in cells])
            assert err==0 and len(cells)==len(selected)
            data[d][arm]=metrics
            by_met.extend([d,r['task']['video'],arm,r['logical'],r['visual_tokens'],r['rep'],r['device'],r['clock']]
                          for r in cells)
        for v in selected:
            md=gaze.subset_metadata(target,v)
            where={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
            gt=truth(md,target,v)
            for r in rows:
                task=r['task']
                arm=task['method']
                if task['pair']!=d or task['video']!=v or arm not in ('WITNESS1','WITNESS2'):
                    continue
                log=read(Path(task['folder']).parent/'witnesses.json')
                counts=Counter()
                delays=[]
                for a in log:
                    counts[a['status']]+=1
                    if a['status']=='released':
                        delays.append((a['end']-a['frame'])/prior.archive.FPS[target])
                        truth_at_a=gt[a['query'],where[a['frame'],a['track']]]
                        counts['released_anchor_correct']+=int(truth_at_a==(a['answer']>=.5))
                    for w in a['votes']:
                        y=float(gt[w['query'],where[w['frame'],w['track']]])
                        g=gain(w['current'],w['hypothetical'],y)
                        counts['votes']+=1
                        counts['teacher_gain']+=w['gain']
                        counts['GT_gain']+=g
                        counts['support_votes']+=int(w['gain']>=.01)
                        counts['support_and_GT']+=int(w['gain']>=.01 and g>0)
                tally.append([d,v,arm,dict(counts),delays])
    macro={m:float(np.mean([r[m]['HOTA'] for r in data.values()])) for m in ('DONOR',*MODES)}
    diff={d:{m:x[m]['HOTA']-x['DONOR']['HOTA'] for m in MODES} for d,x in data.items()}
    def passed(arm):
        return bool(macro[arm]-macro['DONOR']>=.3 and macro[arm]>macro['LOCAL']
                    and sum(d[arm]>0 for d in diff.values())>=4 and min(d[arm] for d in diff.values())>=-1.)
    gates={m:passed(m) for m in ('WITNESS1','WITNESS2')}
    body=PUBLIC/NAME
    write(body.with_suffix('.json'),dict(seal=sha(pin),stats=data,macro=macro,increments=diff,timing=by_met,
                      gates=gates,witnesses=tally,official=stored['official'],GT_open_attempts=0,seconds=seal['seconds']))
    body.with_suffix('.md').write_text('\n\n'.join((
        '# 后到独立见证与跨轨传播',
        '12 个方向–视频，48 套新预测全部封存后独立官评，HOTA 复算差为 0.0。'
        '各臂实际语义路由匹配，未新增教师调用。生成 GT 打开次数为 0。'
        '见证来自历史实测答复。端点只描述同一登记面板。',
        table(['读出','HOTA','对原址增益'],
              [[m,h,h-macro['DONOR']] for m,h in macro.items()]),
        table(['方向','方案','HOTA','DetA','AssA','IDF1','对原址差'],
              [[d,m,*[a[k] for k in ('HOTA','DetA','AssA','IDF1')],a['HOTA']-x['DONOR']['HOTA']]
                for d,x in data.items() for m,a in x.items()]),
        table(['方向','视频','方案','逻辑槽','匹配视觉 token','替换槽','设备','重放秒'],by_met),
        table(['方向','视频','方案','放行','反对','过期','仍待','见证数','教师支持','GT 同向支持','被放行答复真值正确',
               '教师 Brier 总改善','真值 Brier 总改善','延时中位数秒'],
              [[d,v,a,*[r.get(k,0) for k in ('released','rejected','expired','pending','votes','support_votes',
                                             'support_and_GT','released_anchor_correct','teacher_gain','GT_gain')],
                         float(np.median(delay)) if delay else None] for d,v,a,r,delay in tally]),
        f'预登记晋级 WITNESS1 为 {gates["WITNESS1"]}，WITNESS2 为 {gates["WITNESS2"]}。'
        f'多卡重放墙钟 {seal["seconds"]:.1f} 秒。完整源组合和主指标仍按原正式验收。',
        f'[预登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(macro,gates,flush=True)


class Opportunity(Delayed):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.offers=[]

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        actual=set(zip(q,k,strict=True))
        for a in self.waiting:
            count=0
            strongest=0.
            in_original=next((len(r) for w,r in self.pending_notes if w is a),0)
            for pos,qi in enumerate(q):
                if (self.replaced and pos==0) or abs(self.semantic[qi,a['query']])<.25:
                    continue
                ks=np.asarray([j for j,t in enumerate(tracks) if (qi,j) not in actual and
                               t!=a['track'] and t not in a['used']],dtype=int)
                if not len(ks):
                    continue
                qs=np.full(len(ks),qi)
                delta=np.stack([conditional_shift(s,x,a['query'],a['track'],a['target'],
                                          f[ks],qs,tracks[ks],old[ks])
                                for s,x,f,old in zip(self.streams,a['features'],descriptors,crosses,strict=True)])
                alt=mix@expit(logits[:,qs,ks]+delta)
                d=np.abs(prediction[qs,ks]-alt)
                count+=int((d>=.02).sum())
                strongest=max(strongest,float(d.max()))
            self.offers.append([a['frame'],a['query'],a['track'],int(frame),in_original,count,strongest])
        return q,k


def availability_one(p):
    guard=gaze.generation_guard()
    d,v=(p['case'][k] for k in ('pair','evaluated_video'))
    r=OUT/'WITNESS1'/d/v
    receipt=read(r/'sealed.json')
    assert not receipt['GT_open_attempts'] and all(sha(r/f)==h for f,h in receipt['files'].items())
    _,old=prior.validated(p,'DONOR')
    _,new=prior.validated(p,'JOINT')
    packets=prior.Packets(old,new,'ROUTE_ID')
    root=OUT/'same_clock'/d/v
    factory=lambda *a,**kw:Opportunity(*a,policy='WITNESS1',**kw)
    md,mask,_,_,agent=prior.stream(p,'ROUTE_ID','cpu',root,packets,journal=read(r/'actions.json'),ranker=factory)
    np.testing.assert_array_equal(mask,gaze.mask_from_seal(r/'predictions',md))
    assert agent.readable()==read(r/'witnesses.json') and not guard
    counts=Counter()
    candidates=set()
    for t,q,tr,f,active,alt,_ in agent.offers:
        assert t<f
        counts['visible_paid_steps']+=1
        counts['original_sensitive']+=int(active>0)
        if alt>0:
            candidates.add((t,q,tr))
            counts['retarget_sensitive']+=1
            counts['retarget_positions']+=alt
    counts['candidates_with_any_retarget']=len(candidates)
    counts['candidates']=len(agent.readable())
    write(root/'seal.json',dict(source=sha(r/'sealed.json'),counts=counts,offers=agent.offers,GT_open_attempts=0))
    return d,str(root/'seal.json'),sha(root/'seal.json'),dict(counts)


def availability():
    import torch

    torch.set_num_threads(1)
    guard=gaze.generation_guard()
    plan=read(OUT/'plan.json')
    units=[p for p in plan['units'] if p['case']['target']!='KITTI-V2']
    with ThreadPoolExecutor(len(units)) as workers:
        rows=list(workers.map(availability_one,units))
    assert len(rows)==4 and not guard
    write(OUT/'same_clock.json',dict(seal=sha(OUT/'before_GT.json'),rows=rows,GT_open_attempts=0))
    print([(d,a) for d,_,_,a in rows],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','prepare','launch','evaluate','worker','availability'))
    p.add_argument('--slot',type=int)
    a=p.parse_args()
    if a.phase=='worker':
        worker(a.slot)
    else:
        globals()[a.phase]()
