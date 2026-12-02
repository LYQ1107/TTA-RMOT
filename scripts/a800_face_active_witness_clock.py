"""Spend already released teacher credits on genuine later Schur witnesses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.special import expit

from scripts import a800_face_delayed_witness_release as witness
from scripts.a800_face_measurement_tables import table

NAME='face_active_witness_clock_20261203'
OUT=witness.OUT.with_name(NAME)
PUBLIC=witness.PUBLIC
prior=witness.prior
gaze,read,sha,write=witness.gaze,witness.read,witness.sha,witness.write


def urgency(p,alt):
    return 4*p*(1-p)*np.abs(alt-p)


def compare_clocks(base,rewritten):
    credited=Counter(a['frame_id'] for a in base)
    spent=Counter(a['frame_id'] for a in rewritten)
    balance=0
    peak=0
    for f in sorted(credited.keys()|spent.keys()):
        balance+=credited[f]-spent[f]
        assert balance>=0 and spent[f]<=4
        peak=max(peak,balance)
    return balance,peak


class LivePackets(prior.Packets):
    def __init__(self,old,new,teacher,*,archived_reference=False):
        super().__init__(old,new,'ROUTE_ID',archived_reference=archived_reference)
        self.teacher=teacher
        self.reissued=set()
        self.fresh=[]

    def ask(self,spec,requests):
        f=requests[0]['frame_id']
        old={prior.measured.address(a):a for a in self.old.get(f,())}
        alt=self.changed.get(f)
        if alt is not None:
            old[prior.measured.address(alt)]=alt
        output=[]
        for req in requests:
            if prior.key(req) in self.reissued:
                reply,=self.teacher.ask(spec,[req])
                assert not reply['cache_hit'] and max(reply['clip']['causal_frames'])<=f
                assert reply['clip']['route']==prior.route(req)
                self.fresh.append(dict(request=req,key=reply['request_id'],probability=reply['yes_probability'],
                  yes=reply['yes_logit'],no=reply['no_logit'],tokens=reply['visual_tokens']))
            else:
                row=old[prior.measured.address(req)]
                assert max(row['causal_frames'])<=f
                reply=dict(yes_probability=row['probability'],request_id=row['key'],cache_hit=True,
                           clip={'causal_frames':row['causal_frames']})
            output.append(reply)
        return output


class ActiveClock(witness.Delayed):
    def __init__(self,*args,queries,**kwargs):
        super().__init__(*args,policy='WITNESS1',**kwargs)
        self.queries=queries
        self.routes_by_query=np.array([prior.route(x) for x in queries])
        self.queue=None
        self.used_anchors=set()
        self.history_clock=[]

    @staticmethod
    def anchor_id(a):
        return (a['frame'],a['query'],a['track'])

    def sensitivity(self,a,tracks,logits,pred,crosses,mix,desc,qs,ks):
        if not len(ks):
            return np.empty(0)
        delta=np.stack([witness.conditional_shift(s,x,a['query'],a['track'],a['target'],
                                     f[ks],qs,tracks[ks],old[ks])
                        for s,x,f,old in zip(self.streams,a['features'],desc,crosses,strict=True)])
        return mix@expit(logits[:,qs,ks]+delta)-pred[qs,ks]

    def has_original_witness(self,a,rows,where,tracks,logits,pred,crosses,mix,desc,frame):
        alt=self.packets.changed.get(frame)
        key=prior.key(alt) if alt else None
        pairs=[(self.ids[x['query_id']],where[x['track_id']]) for x in rows
               if prior.key(x)!=key and x['track_id']!=a['track'] and x['track_id'] not in a['used']
               and abs(self.semantic[self.ids[x['query_id']],a['query']])>=.25]
        if not pairs:
            return False
        q,k=np.array(pairs,int).T
        delta=self.sensitivity(a,tracks,logits,pred,crosses,mix,desc,q,k)
        return bool((np.abs(delta)>=.02).any())

    def choose_address(self,a,token,rows,tracks,logits,pred,crosses,mix,desc):
        related=(abs(self.semantic[:,a['query']])>=.25)&(self.routes_by_query==token['route'])
        classes=np.array([self.classes.get(int(tr),0) for tr in tracks])
        allowed=related[:,None] & (tracks[None,:]!=a['track'])
        allowed&=(self.kinds[:,None]==0)|(self.kinds[:,None]==classes)
        where={int(tr):j for j,tr in enumerate(tracks)}
        for j,tr in enumerate(tracks):
            if int(tr) in a['used']:
                allowed[:,j]=False
            for q in self.paid_queries.get(int(tr),()):
                allowed[q,j]=False
        for r in rows:
            allowed[self.ids[r['query_id']],where[r['track_id']]]=False
        q,k=np.nonzero(allowed)
        if not len(q):
            return None
        shift=self.sensitivity(a,tracks,logits,pred,crosses,mix,desc,q,k)
        score=urgency(pred[q,k],pred[q,k]+shift)
        okay=np.flatnonzero(np.abs(shift)>=.02)
        if not len(okay):
            return None
        selected=okay[np.lexsort((tracks[k[okay]],q[okay],-score[okay]))[0]]
        return int(q[selected]),int(k[selected]),float(shift[selected])

    def modify_clock(self,frame,tracks,logits,prediction,crosses,mix,batch,descriptors):
        default=list(self.clock.get(frame,()))
        where={int(tr):i for i,tr in enumerate(tracks)}
        if self.queue is not None:
            token,a=self.queue
            if not any(item is a for item in self.waiting):
                label='expired' if a['status']=='expired' else 'superseded'
                token.update(status=label,terminal=int(frame))
                self.queue=None
        if self.queue is not None:
            token,a=self.queue
            room=len(default)<batch
            if room and frame>token['released'] and not self.has_original_witness(
                    a,default,where,tracks,logits,prediction,crosses,mix,descriptors,frame):
                offer=self.choose_address(a,token,default,tracks,logits,prediction,crosses,mix,descriptors)
                if offer is not None:
                    q,k,delta=offer
                    row=dict(self.queries[q],frame_id=int(frame),target=token['request']['target'],
                             video_id=token['request']['video_id'],track_id=int(tracks[k]))
                    assert prior.route(row)==token['route'] and frame>a['frame']
                    token.update(status='issued',issued=row,estimated_change=delta)
                    self.packets.reissued.add(prior.key(row))
                    self.queue=None
                    self.clock[frame]=[*default,row]
                    return
            return
        if not self.waiting or len(default)<=int(frame in self.times):
            return
        a=next((r for r in self.waiting if self.anchor_id(r) not in self.used_anchors),None)
        if a is None or self.has_original_witness(a,default,where,tracks,logits,prediction,crosses,mix,descriptors,frame):
            return
        # Keep the first slot on an original changed frame: it carries the fixed local seed.
        lead=int(frame in self.times)
        choices=[(float(prediction[self.ids[r['query_id']],where[r['track_id']]]),i) for i,r in enumerate(default) if i>=lead]
        if not choices:
            return
        probability,idx=min(choices)
        if probability>.5:
            return
        removed=default.pop(idx)
        self.clock[frame]=default
        req={k:removed[k] for k in prior.measured.KEYS}
        self.used_anchors.add(self.anchor_id(a))
        token=dict(anchor=self.anchor_id(a),released=int(frame),request=req,route=prior.route(req),
                   donor_prior=probability,status='held')
        self.queue=(token,a)
        self.history_clock.append(token)


def contract():
    got=[dict(frame_id=f) for f in (0,0,1,2,2,4)]
    spent=[dict(frame_id=f) for f in (0,1,1,2,4)]
    assert compare_clocks(got,spent)==(1,1)
    assert compare_clocks(got[:5],spent[:4])==(1,1)
    np.testing.assert_allclose(urgency(np.array([.5,.1]),np.array([.6,.2])),[.1,.036])
    fake=ActiveClock.__new__(ActiveClock)
    fake.queue=None
    fake.waiting=[]
    fake.clock={1:[]}
    fake.modify_clock(1,np.array([3]),None,None,None,None,2,None)
    assert fake.queue is None
    print('PASS credit-prefix accounting, bounded batch and active witness utility',flush=True)


def register():
    guard=gaze.generation_guard()
    p=witness.OUT/'before_GT.json'
    q=witness.OUT/'plan.json'
    ref=read(p)
    assert not ref['GT_open_attempts'] and ref['input']==sha(q)
    by={}
    for f,h in ref['units'].items():
        path=Path(f)
        t=read(path)
        if t['task']['method']=='WITNESS1':
            assert sha(path)==h and not t['GT_open_attempts']
            d,v=t['task']['pair'],t['task']['video']
            by[d,v]=[f,h]
    units=read(q)['units']
    for r in units:
        d,v=(r['case'][k] for k in ('pair','evaluated_video'))
        r['fixed']=by[d,v]
    assert len(units)==12 and not guard
    write(OUT/'plan.json',dict(source=sha(p),units=units,GT_open_attempts=0))
    print('Pinned 12 fixed clocks and three original endpoints',flush=True)


def full_inventory():
    guard=gaze.generation_guard()
    module=prior.measured
    source=witness.prior.archive.full.independent.OUT/'before_GT.json'
    base=read(source)
    assert not base['GT_open_attempts'] and len(base['units'])==148
    samples=[]
    ledger=defaultdict(Counter)
    for case in gaze.cohort('full'):
        d,t,v=case['pair'],case['target'],case['evaluated_video']
        folder=source.parent/'units'/d/v
        f=folder/'sealed.json'
        stamp=read(f)
        assert sha(f)==base['units'][str(folder)] and not stamp['GT_open_attempts']
        path=Path(stamp['book'])
        assert sha(path)==stamp['answers_sha']
        old=read(path)
        assert len(old)==stamp['calls'] and all(max(a['causal_frames'])<=a['frame_id'] for a in old)
        bank=gaze.subset_metadata(t,v)
        obs=np.asarray(bank['videos'][v]['observations'])
        clocks=module.panel_times(obs,old,prior.archive.FPS[t])
        groups=module.batches(old)
        q=Path(case['temporal_queries'])
        assert sha(q)==case['temporal_queries_sha256']
        n=len(clocks)
        requested=sum(len(groups[i]) for i in clocks)
        stats=Counter(videos=1,episodes=len(bank['episodes']),original_slots=len(old),
                      seed_opportunities=n,seed_batch_samples=requested)
        ledger[d].update(stats)
        samples.append(dict(case=case,book=str(path),receipt=str(f),inputs={str(p):sha(p) for p in (path,f,q)},
                            times=clocks,expected_samples=requested,calls=len(old),episodes=len(bank['episodes'])))
    totals=sum(ledger.values(),Counter())
    assert totals['videos']==148 and totals['episodes']==3506 and totals['original_slots']==14038 and not guard
    write(OUT/'full_inventory.json',dict(source=sha(source),rows=samples,totals=totals,directions=ledger,GT_open_attempts=0))
    print(dict(totals),dict(ledger),flush=True)


def one(p,teacher,*,output=OUT,registration=None,archived_reference=False):
    guard=gaze.generation_guard()
    case=p['case']
    d,t,v=(case[k] for k in ('pair','target','evaluated_video'))
    registration=registration or output/'plan.json'
    root=output/d/v
    mark=root/'sealed.json'
    if mark.exists():
        prev=read(mark)
        assert not prev['GT_open_attempts'] and prev['input']==sha(registration)
        assert all(sha(root/f)==h for f,h in prev['files'].items())
        return str(mark),sha(mark)
    _,old=prior.validated(p,'DONOR')
    _,new=prior.validated(p,'JOINT')
    api=LivePackets(old,new,teacher,archived_reference=archived_reference)
    teacher.start()
    device='cuda' if p['logical']>=2000 else 'cpu'
    inputs=read(Path(case['temporal_queries']))['queries']
    make=lambda *a,**kw:ActiveClock(*a,queries=inputs,**kw)
    begin=perf_counter()
    meta,mask,rows,stats,agent=prior.stream(p,'ROUTE_ID',device,root,api,ranker=make)
    elapsed=perf_counter()-begin
    costs=dict(teacher.usage)
    unspent,peak=compare_clocks(old,rows)
    assert len(rows)==stats['actual_calls'] and len(rows)+unspent==len(old)
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in rows)
    issued=[a for a in agent.history_clock if a['status']=='issued']
    assert all(a['issued']['frame_id']>a['released'] and prior.route(a['issued'])==a['route'] for a in issued)
    assert len(issued)==len(api.fresh)==sum(not a['cache_hit'] for a in rows)
    assert len(issued)==costs.get('calls',0) and len(agent.history_clock)==len(issued)+unspent
    assert sum(a['tokens'] for a in api.fresh)==costs.get('tokens',0)
    obs=np.asarray(meta['videos'][v]['observations'])
    cutoff=int((obs[0,0]+obs[-1,0])//2)
    dummy=LivePackets(old,new,teacher,archived_reference=archived_reference)
    _,prefix,_,_,hist=prior.stream(p,'ROUTE_ID',device,root/'prefix',dummy,ranker=make,journal=rows,cutoff=cutoff)
    np.testing.assert_array_equal(prefix,mask[:,obs[:,0]<=cutoff])
    assert not dummy.fresh and not guard
    pred=root/'predictions'
    gaze.seal_mask(pred,meta,mask.ravel(),target=t,model=gaze.PAIRS[d][0],method='RETIME',GT_open_attempts=0)
    gaze.verify_predictions(pred)
    for f,x in [('actions.json',rows),('witnesses.json',agent.readable()),('tickets.json',agent.history_clock),
                ('fresh.json',api.fresh),('batches.json',teacher.batches)]:
        write(root/f,x)
    files=('predictions/predictions_seal.json','actions.json','witnesses.json','tickets.json','fresh.json','batches.json')
    write(mark,dict(task=dict(pair=d,video=v,method='RETIME',folder=str(pred)),input=sha(registration),
          files={f:sha(root/f) for f in files},GT_open_attempts=0,released=len(old),spent=len(rows),unspent=unspent,
          physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak_balance=peak,device=device,wall=elapsed,fresh_cost=costs,
          ticket_status=Counter(a['status'] for a in agent.history_clock),
          anchor_status=Counter(a['status'] for a in agent.readable())))
    print('SEALED',d,v,len(api.fresh),unspent,round(elapsed,2),flush=True)
    return str(mark),sha(mark)


def worker(n):
    from scripts.a800_face_causal_pareto_kd import configure
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

    configure()
    guard=gaze.generation_guard()
    scan=read(OUT/'admission.json')
    p=OUT/'plan.json'
    assert scan['plan']==sha(p)
    data=read(p)['units']
    teacher=gaze.MeteredTeacher(OUT/f'worker_{n}.sqlite')
    done={}
    for i in scan['shards'][n]:
        f,h=one(data[i],teacher)
        done[f]=h
    checkpoint=teacher.client.close() if teacher.client else None
    if checkpoint is not None:
        assert checkpoint['backend_unmodified'] and checkpoint['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
        assert not checkpoint['cache_hits']
    assert not guard
    write(OUT/f'worker_{n}.json',dict(GT_open_attempts=0,proof=checkpoint,units=done))


def launch():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    a=OUT/'admission.json'
    source=read(p)
    assert source['source']==sha(witness.OUT/'before_GT.json') and not source['GT_open_attempts']
    cards,snapshot=gaze.admit()
    assert cards
    if not a.exists():
        shards=[[] for _ in cards]
        costs=np.zeros(len(cards),int)
        for i in sorted(range(len(source['units'])),key=lambda i:-source['units'][i]['logical']):
            g=int(costs.argmin())
            costs[g]+=source['units'][i]['logical']
            shards[g].append(i)
        write(a,dict(cards=cards,shards=shards,plan=sha(p),audit=snapshot))
    log=read(a)
    assert log['plan']==sha(p)
    pending=[(i,g) for i,g in enumerate(log['cards']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(g in cards for _,g in pending)
    start=perf_counter()
    def go(job):
        i,g=job
        with (OUT/f'worker_{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_active_witness_clock','worker','--slot',str(i)],
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(go,pending))
    receipts={}
    proof={}
    for i in range(len(log['cards'])):
        path=OUT/f'worker_{i}.json'
        row=read(path)
        assert not row['GT_open_attempts']
        receipts.update(row['units'])
        proof[str(path)]=sha(path)
    assert len(receipts)==12 and not guard
    write(OUT/'before_GT.json',dict(units=receipts,plan=sha(p),admission=sha(a),proof=proof,
                                    GT_open_attempts=0,wall=perf_counter()-start))
    print('SEALED 12 real witness-clock predictions',flush=True)


def evaluate():
    from PIL import Image
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_proxy_risk import truth

    q=OUT/'before_GT.json'
    plan=OUT/'plan.json'
    sealed=read(q)
    assert sealed['plan']==sha(plan) and not sealed['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in sealed['proof'].items())
    rows={}
    for f,h in sealed['units'].items():
        path=Path(f)
        row=read(path)
        assert sha(path)==h and all(sha(path.parent/k)==digest for k,digest in row['files'].items())
        assert not row['GT_open_attempts']
        task=row['task']
        rows[task['pair'],task['video']]=row
    proof=OUT/'official.json'
    if not proof.exists():
        stats=evaluate_many([x['task'] for x in rows.values()],max_workers=12,use_cache=False)
        assert stats['evaluated_tasks']==len(rows)==12 and not stats['cache_hits']
        write(proof,dict(source=sha(q),official=stats))
    assert read(proof)['source']==sha(q)
    refs=read(witness.OUT/'before_GT.json')
    by_ref={}
    for f,h in refs['units'].items():
        path=Path(f)
        task=read(path)['task']
        if task['method'] in ('LOCAL','WITNESS1'):
            assert sha(path)==h
            by_ref[task['pair'],task['video'],task['method']]=task
    for p in read(plan)['units']:
        f,h=p['endpoint']
        assert sha(Path(f))==h
        item=read(Path(f))
        assert sha(Path(item['task']['folder'])/'predictions_seal.json')==item['prediction']
        d,v=(p['case'][k] for k in ('pair','evaluated_video'))
        by_ref[d,v,'DONOR']=item['task']
    scores,counts,checked={},[],[]
    for d,(_,target) in gaze.PAIRS.items():
        videos=sorted(v for k,v in rows if k==d)
        scores[d]={}
        for m in ('DONOR','LOCAL','WITNESS1','RETIME'):
            tasks=[(rows[d,v]['task'] if m=='RETIME' else by_ref[d,v,m]) for v in videos]
            scores[d][m],_,err=result(tasks)
            assert err==0
        for v in videos:
            row=rows[d,v]
            root=Path(row['task']['folder']).parent
            meta=gaze.subset_metadata(target,v)
            observed={tuple(x):i for i,x in enumerate(meta['videos'][v]['observations'])}
            qid={p['expression_id']:i for i,p in enumerate(meta['episodes'])}
            gt=truth(meta,target,v)
            support=Counter()
            votes={(r['frame'],r['query'],r['track']) for a in read(root/'witnesses.json') for r in a['votes']}
            visit=meta['videos'][v]
            suffix='.jpg' if target=='SportsMOT' else '.png'
            issued={prior.key(z['issued']):z for z in read(root/'tickets.json') if z['status']=='issued'}
            for h in read(root/'fresh.json'):
                r=h['request']
                credit=issued[prior.key(r)]
                first=credit['request']['frame_id']
                second=r['frame_id']
                assert first<second and prior.route(r)==prior.route(credit['request'])
                with Image.open(Path(visit['image_root'])/f'{first:06d}{suffix}') as a:
                    with Image.open(Path(visit['image_root'])/f'{second:06d}{suffix}') as b:
                        assert a.size==b.size
                support['used_as_witness']+=int((second,qid[r['query_id']],r['track_id']) in votes)
                g=bool(gt[qid[r['query_id']],observed[r['frame_id'],r['track_id']]])
                support['correct']+=int(g==(h['probability']>=.5))
                support['GT_positive']+=int(g)
            checked.append([d,v,len(issued),support['used_as_witness'],row['peak_balance'],row['ticket_status']])
            counts.append([d,v,row['released'],row['spent'],row['unspent'],row['fresh_cost'].get('calls',0),
                row['fresh_cost'].get('tokens',0),row['anchor_status'].get('released',0),support['GT_positive'],
                support['correct'],row['fresh_cost'].get('forward',0),row['wall'],row['physical_gpu']])
    macro={k:float(np.mean([s[k]['HOTA'] for s in scores.values()])) for k in ('DONOR','LOCAL','WITNESS1','RETIME')}
    deltas={d:s['RETIME']['HOTA']-s['WITNESS1']['HOTA'] for d,s in scores.items()}
    gate=bool(macro['RETIME']-macro['WITNESS1']>=.3 and sum(v>0 for v in deltas.values())>=4 and min(deltas.values())>=-1.)
    r=PUBLIC/NAME
    write(r.with_suffix('.json'),dict(seal=sha(q),official=read(proof)['official'],gates=gate,macro=macro,scores=scores,
                                    deltas=deltas,counts=counts,issuance_audit=checked,GT_open_attempts=0,queue_wall=sealed['wall']))
    r.with_suffix('.md').write_text('\n\n'.join((
        '# 见证时钟重排的真实冻结教师实验',
        f'12 个方向–视频全部封存后独立 TrackEval，HOTA 复算误差为 0.0。生成 GT 打开次数为 0。'
        f'重放阶段晋级为 {gate}，流水调度墙钟 {sealed["wall"]:.1f} 秒。',
        table(['方向','策略','HOTA','DetA','AssA','IDF1'],
              [[d,m,*[a[k] for k in ('HOTA','DetA','AssA','IDF1')]] for d,s in scores.items() for m,a in s.items()]),
        table(['策略','面板宏 HOTA','相对固定时钟'],[[m,a,a-macro['WITNESS1']] for m,a in macro.items()]),
        table(['方向','视频','已到账','实际使用','未花','新真前向','新视觉 token','放行数',
               '新址真匹配','新答案正确','真前向秒','流墙钟秒','GPU'],counts),
        table(['方向','视频','同路由且尺寸相同的新询问','进入见证评分的询问','最大暂存净额','额度状态'],checked),
        '新地址为实际当前帧冻结教师答复，普通原问题复用原槽答复。每次新询问与原暂存槽真实'
        '语义路由相同。前缀、额度、渲染帧和预测逐项核对。墙钟为已存答复重放加真实新询问。',
        f'[预登记]({NAME}_PROTOCOL.md) · [原时钟见证](face_delayed_witness_release_20261203.md)'
    ))+'\n',encoding='utf-8')
    print(macro,deltas,gate,flush=True)


class DebitedClock(witness.Delayed):
    def __init__(self,*args,debits,**kwargs):
        super().__init__(*args,policy='WITNESS1',**kwargs)
        self.debits=debits

    def modify_clock(self,frame,tracks,logits,prediction,crosses,mix,batch,descriptors):
        if frame in self.debits:
            old=self.clock[frame]
            self.clock[frame]=[a for a in old if prior.key(a)!=self.debits[frame]]
            assert len(self.clock[frame])+1==len(old)


def debit_unit(p):
    guard=gaze.generation_guard()
    d,t,v=(p['case'][k] for k in ('pair','target','evaluated_video'))
    root=OUT/d/v
    receipt=root/'sealed.json'
    assert read(OUT/'before_GT.json')['units'][str(receipt)]==sha(receipt)
    source=read(receipt)
    ticket=root/'tickets.json'
    assert sha(ticket)==source['files']['tickets.json'] and not source['GT_open_attempts']
    entries=read(ticket)
    drops={a['released']:prior.key(a['request']) for a in entries}
    assert len(drops)==len(entries)
    _,old=prior.validated(p,'DONOR')
    _,new=prior.validated(p,'JOINT')
    api=LivePackets(old,new,None)
    factory=lambda *a,**kw:DebitedClock(*a,debits=drops,**kw)
    out=OUT/'DEBIT'/d/v
    md,mask,rows,state,history=prior.stream(p,'ROUTE_ID','cpu',out,api,ranker=factory)
    assert len(rows)==len(old)-len(drops)==state['actual_calls']
    assert compare_clocks(old,rows)[0]==len(drops)
    assert not api.fresh
    obs=np.asarray(md['videos'][v]['observations'])
    cutoff=int((obs[0,0]+obs[-1,0])//2)
    _,short,_,_,_=prior.stream(p,'ROUTE_ID','cpu',out/'prefix',api,ranker=factory,journal=rows,cutoff=cutoff)
    np.testing.assert_array_equal(short,mask[:,obs[:,0]<=cutoff])
    if not source['fresh_cost'].get('calls',0):
        np.testing.assert_array_equal(mask,gaze.mask_from_seal(root/'predictions',md))
    assert not guard
    output=out/'predictions'
    gaze.seal_mask(output,md,mask.ravel(),target=t,model=gaze.PAIRS[d][0],method='DEBIT',GT_open_attempts=0)
    gaze.verify_predictions(output)
    r=out/'sealed.json'
    write(r,dict(input=sha(receipt),prediction=sha(output/'predictions_seal.json'),spent=len(rows),
        dropped=len(drops),task=dict(pair=d,video=v,method='DEBIT',folder=str(output)),GT_open_attempts=0))
    return str(r),sha(r)


def debit():
    import torch
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    torch.set_num_threads(1)
    inputs=read(OUT/'plan.json')['units']
    units=[p for p in inputs if p['case']['target']!='KITTI-V2']
    with ThreadPoolExecutor(len(units)) as pool:
        records=dict(pool.map(debit_unit,units))
    pin=OUT/'debit_before_GT.json'
    write(pin,dict(source=sha(OUT/'before_GT.json'),units=records,GT_open_attempts=0))
    all_units=[read(Path(f)) for f in records]
    official=evaluate_many([a['task'] for a in all_units],max_workers=4,use_cache=False)
    assert official['evaluated_tasks']==4 and not official['cache_hits']
    summary=read(PUBLIC/(NAME+'.json'))
    rows=[]
    for a in all_units:
        d=a['task']['pair']
        ctl,_,err=result([a['task']])
        assert err==0
        original=summary['scores'][d]['WITNESS1']['HOTA']
        adapted=summary['scores'][d]['RETIME']['HOTA']
        rows.append([d,a['dropped'],a['spent'],original,ctl['HOTA'],adapted,ctl['HOTA']-original,adapted-ctl['HOTA']])
    q=PUBLIC/(NAME+'_DEBIT')
    write(q.with_suffix('.json'),dict(seal=sha(pin),rows=rows,official=official,GT_open_attempts=0))
    q.with_suffix('.md').write_text('# 撤掉原付费问题的配对对照\n\n'
        '在同一个时钟移除 RETIME 中已经暂存的槽。其余条件复用原 WITNESS1。'
        '全部 4 个新预测先封存再独立官评，数值复算误差为 0.0。无改问卡或新教师调用。\n\n'
        +table(['方向','撤槽','余槽','WITNESS1','只撤槽','实际重排','只撤槽效应','重排相对只撤槽'],rows)+
        f'\n\n[主结果]({NAME}.md) · [登记]({NAME}_PROTOCOL.md)\n',encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','register','launch','worker','evaluate','debit','full_inventory'))
    cli.add_argument('--slot',type=int)
    arg=cli.parse_args()
    if arg.phase=='worker':
        worker(arg.slot)
    else:
        globals()[arg.phase]()
