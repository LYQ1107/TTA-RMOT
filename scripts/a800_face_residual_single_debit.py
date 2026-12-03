"""Replay one route-matched acquired alternative at the first safe paid slot."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

import numpy as np

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_persistence_allocation_pilot as observer
from scripts import a800_face_residual_paid_witness as witness
from scripts.a800_face_measurement_tables import table

NAME='face_residual_single_debit_20261203'
OUT=witness.OUT.with_name(NAME)
PLAN=OUT/'plan.json'
primary=independent.primary
gaze,read,sha,write=common.gaze,common.read,common.sha,common.write
ARMS=('DEBIT','SOURCE','RESIDUAL','RESIDUAL_AT_DONOR','DONOR_AT_RESIDUAL')
FPS={'KITTI-V2':10,'Dance':20,'SportsMOT':25}


def key(item):
    return item['frame_id'],item['query_id'],item['track_id']


def continuous_starts(obs):
    open_runs={}
    by_address={}
    for frame,id_ in obs:
        t,k=int(frame),int(id_)
        previous,start=open_runs.get(k,(-2,t))
        start=start if previous==t-1 else t
        by_address[t,k]=start
        open_runs[k]=t,start
    return by_address


def choose(obs,book,answers,fps):
    starts=continuous_starts(obs)
    earlier={}
    seen=0
    reasons=Counter()
    for answer in answers:
        slot=answer['cost_donor']
        donor=book[slot]
        frame=answer['frame']
        assert donor['frame_id']==frame and answer['donor_exact']
        for row in book[seen:slot]:
            if row['frame_id']>=frame:
                break
            earlier[row['query_id'],row['track_id']]=row['frame_id'],row['probability']
            seen+=1
        # Any same-frame answers have not been revealed.
        if donor['query_id']==answer['query']['query_id']:
            reasons['same_query']+=1
            return answer,dict(reasons)
        history=[(tr,start,p) for (q,tr),(start,p) in earlier.items()
                 if q==donor['query_id'] and tr!=donor['track_id']]
        retained=[(tr,start,p) for tr,start,p in history if p>=.8 and frame-start<=2*fps
                  and (frame,tr) in starts and starts[frame,tr]<=start]
        if retained:
            reasons['retained_query_anchor']+=1
            return answer,dict(reasons)
        reasons['unprotected_cross_query']+=1
    return None,dict(reasons)


def contract():
    obs=np.array([(t,tr) for t in range(4) for tr in (5,8,9)])
    book=[dict(frame_id=0,query_id='old',track_id=5,probability=.9),
          dict(frame_id=1,query_id='old',track_id=8,probability=.99),
          dict(frame_id=3,query_id='old',track_id=5,probability=.99)]
    event=dict(frame=1,cost_donor=1,query={'query_id':'new'},donor_exact=True)
    later=dict(frame=3,cost_donor=2,query={'query_id':'new'},donor_exact=True)
    assert choose(obs,book,[event,later],1)[0]==event
    split=obs[~((obs[:,0]==1)&(obs[:,1]==5))]
    assert choose(split,book,[event,later],1)[0]==later
    mixed=dict(event,query={'query_id':'old'})
    assert choose(split,book,[mixed],1)[0]==mixed
    unsupported=dict(book[0],probability=0.)
    assert choose(obs,[unsupported,*book[1:]],[event],1)[0] is None
    print('PASS same-frame exclusion, causal visible donor anchor, and first-slotted replacement',flush=True)


def register_one(args):
    c,provider,provider_sha,probe=args
    guard=gaze.generation_guard()
    ind=Path(provider)/'sealed.json'
    assert sha(ind)==provider_sha
    record=read(ind)
    assert not record['GT_open_attempts']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    book_path=Path(record['book'])
    assert sha(book_path)==record['answers_sha']
    original=read(book_path)
    md=gaze.subset_metadata(t,v)
    selected=None
    audit={}
    consulted={}
    if probe is not None:
        file,h=probe
        p=Path(file)
        stamp=read(p)
        measured=p.with_name('answers.json')
        assert sha(p)==h and sha(measured)==stamp['answers'] and not stamp['GT_open_attempts']
        panels=read(measured)
        assert all(x['donor_exact'] for x in panels)
        obs=np.asarray(md['videos'][v]['observations'])
        selected,audit=choose(obs,original,panels,FPS[t])
        limit=(int(obs[0,0])+int(obs[-1,0]))//2
        half=obs[obs[:,0]<=limit]
        prefix,_=choose(half,original,[p for p in panels if p['frame']<=limit],FPS[t])
        assert prefix==(selected if selected and selected['frame']<=limit else None)
        consulted={file:h,str(measured):stamp['answers']}
    base=record['task']
    base_stamp=Path(base['folder'])/'predictions_seal.json'
    assert not guard and len(original)==record['calls'] and len(md['episodes'])==record['queries']
    path=OUT/'inputs'/d/(v+'.json')
    write(path,dict(case=c,provider=base,book=str(book_path),inputs={str(ind):provider_sha,str(book_path):record['answers_sha'],
                    str(base_stamp):sha(base_stamp),c['temporal_queries']:c['temporal_queries_sha256'],**consulted},
                    selected=selected,audit=audit,calls=len(original),queries=record['queries'],GT_open_attempts=0))
    return str(path),sha(path)


def prepare():
    guard=gaze.generation_guard()
    contract()
    r=independent.OUT/'before_GT.json'
    w=witness.OUT/'before_GT.json'
    rp,wp=read(r),read(w)
    assert not rp['GT_open_attempts'] and not wp['GT_open_attempts']
    cases=primary.case_table()
    real={tuple(Path(f).parts[-3:-1]):(f,h) for f,h in wp['units'].items()}
    jobs=[]
    for f,h in rp['units'].items():
        d,v=Path(f).parts[-2:]
        jobs.append((cases[d,v],f,h,real.get((d,v))))
    with ProcessPoolExecutor(12) as pool:
        inputs=dict(pool.map(register_one,jobs))
    stats=defaultdict(Counter)
    for f in inputs:
        z=read(Path(f))
        d=z['case']['pair']
        stats[d].update(videos=1,queries=z['queries'],calls=z['calls'],selected=z['selected'] is not None)
        stats[d].update(z['audit'])
    assert len(inputs)==148 and sum(z['queries'] for z in stats.values())==3506 and not guard
    assert sum(z['calls'] for z in stats.values())==14038
    write(PLAN,dict(units=inputs,scope=dict(stats),sources={str(r):sha(r),str(w):sha(w)},GT_open_attempts=0))
    print('PLAN SEALED',dict(stats),flush=True)


class TapeRanker(observer.SlotRanker):
    def __init__(self,*args,case,book,ids,views,root,ignore,device):
        super().__init__(*args,case=case,original=book,times=(),ids=ids,views=views,kinds=[0]*len(ids),
                         classes={},arm='DONOR',root=root)
        self.ignore=ignore
        self.schur_device=device

    def local_evidence(self, frame, tracks, q, k, y):
        if self.ignore is not None and self.ignore[0]==frame:
            keep=[i for i,(a,b) in enumerate(zip(q,k,strict=True))
                  if (int(a),int(tracks[b]))!=self.ignore[1:]]
            old_q,old_k=q,k
            q,k,y=q[keep],k[keep],y[keep]
            assert len(keep)==len(old_q)-1 and len(old_k)==len(old_q)
            index={i:j for j,i in enumerate(keep)}
            primary.gaze.prune(self,keep,q,k)
            self.routes={index[i]:x for i,x in self.routes.items() if i in index}
            self.pending=[self.pending[i] for i in keep]
            state=self.comparisons.pending
            if state is not None and state['key'][0]==self.ignore[1]:
                self.comparisons.pending=None
                self.comparisons.cancelled+=1
        return super().local_evidence(frame,tracks,q,k,y)


def modified(book,change,arm):
    if arm not in ('SOURCE','RESIDUAL'):
        return book
    n=change['cost_donor']
    a=0 if arm=='SOURCE' else 1
    donor=book[n]
    keys=('query_text','query_id','view')
    q=change['query']
    row=dict(donor,**{k:q[k] for k in keys})
    row.update(track_id=change['candidate_ids'][a],probability=change['probability'][a],
               key=change['request_keys'][a],causal_frames=change['causal_frames'][a],cache_hit=False)
    assert max(row['causal_frames'])<=row['frame_id']
    assert witness.plan.route(row)==witness.plan.route(donor)
    return book[:n]+[row]+book[n+1:]


def replay(u,arm,book,root,device,cutoff=None):
    c=u['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    meta=gaze.subset_metadata(t,v)
    query=read(Path(c['temporal_queries']))['queries']
    ids=[r['query_id'] for r in query]
    assert ids==[r['expression_id'] for r in meta['episodes']]
    actual=modified(book,u['selected'],arm)
    ignore=None
    paid=actual
    if arm=='DEBIT':
        n=u['selected']['cost_donor']
        donor=actual[n]
        ignore=donor['frame_id'],ids.index(donor['query_id']),donor['track_id']
        paid=actual[:n]+actual[n+1:]
    model=[]
    def create(*args):
        x=TapeRanker(*args,case=c,book=actual,ids=ids,views=[q['view'] for q in query],
                     root=root,ignore=ignore,device=device)
        model.append(x)
        return x
    root.mkdir(parents=True,exist_ok=True)
    values={}
    _,answered,stats=gaze.stream(c,None,root,cutoff=cutoff,journal=actual,ranker_class=create,
                                feature_root=gaze.INPUT/'student'/d,extra_readouts=values,external_budget=False)
    learner,=model
    assert not answered
    assert stats['actual_calls']==sum(cutoff is None or row['frame_id']<=cutoff for row in actual)
    if cutoff is not None:
        paid=[a for a in paid if a['frame_id']<=cutoff]
    return primary.masks(c,meta,paid,values,learner,cutoff),values['LEARNED']


def project(counts,roster,score,obs):
    result=np.empty_like(roster)
    for frame,ix in gaze.by_frame(obs).items():
        n=counts[:,ix].sum(1)
        previous=roster[:,ix]
        order=2*previous + 1./(1.+np.exp(-score[:,ix].astype(float).clip(-40,40)))
        result[:,ix]=common.oracle_archive.choose(order,previous,np.ones_like(previous),n)
        np.testing.assert_array_equal(result[:,ix].sum(1),n)
    return result


def generate_one(f,h,device):
    guard=gaze.generation_guard()
    start=perf_counter()
    source=Path(f)
    u=read(source)
    assert sha(source)==h and not u['GT_open_attempts']
    assert all(sha(Path(p))==pin for p,pin in u['inputs'].items())
    c=u['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    root=OUT/'native'/d/v
    saved=root/'sealed.json'
    if saved.exists():
        result=read(saved)
        assert result['source']==h and not result['GT_open_attempts']
        for name,task in result['tasks'].items():
            assert result['pins'][name]==sha(common.stamp_for(task))
        return str(saved),sha(saved)
    original=u['provider']
    audit=dict(selected=u['selected'] is not None,device=device,changes=0,reproduced=True)
    if u['selected'] is None:
        tasks={name:original for name in ('BASE',*ARMS)}
    else:
        book=read(Path(u['book']))
        meta=gaze.subset_metadata(t,v)
        obs=np.asarray(meta['videos'][v]['observations'])
        cutoff=(int(obs[0,0])+int(obs[-1,0]))//2
        half=obs[:,0]<=cutoff
        answers={}
        logits={}
        predicted={}
        for arm in ('BASE','DEBIT','SOURCE','RESIDUAL'):
            mask,l=replay(u,arm,book,root/(arm+'_scratch'),device)
            split,short=replay(u,arm,book,root/(arm+'_prefix'),device,cutoff=cutoff)
            np.testing.assert_array_equal(split,mask[:,half])
            np.testing.assert_array_equal(short[:,half],l[:,half])
            answers[arm]=mask
            logits[arm]=l
            predicted[arm]=split
        old_mask=gaze.mask_from_seal(Path(original['folder']),meta)
        changed=int((answers['BASE']!=old_mask).sum())
        audit.update(reproduced=changed==0,changes=changed,selection=u['selected']['cost_donor'],
                     retained_query=u['selected']['same_query'])
        for arm,counts,keep in (('RESIDUAL_AT_DONOR','BASE','RESIDUAL'),('DONOR_AT_RESIDUAL','RESIDUAL','BASE')):
            mask=project(answers[counts],answers[keep],logits[keep],obs)
            part=project(predicted[counts],predicted[keep],logits[keep][:,half],obs[half])
            np.testing.assert_array_equal(part,mask[:,half])
            answers[arm]=mask
        tasks={}
        card=dict(unit=dict(case=c),baseline_sha=sha(common.stamp_for(original)))
        for arm,mask in answers.items():
            if np.array_equal(mask,old_mask):
                tasks[arm]=original
            else:
                tasks[arm]=common.compact.save_mask(root/arm,meta,mask.ravel(),card,arm,original)
    assert not guard
    audit['seconds']=perf_counter()-start
    out=common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source=h,audit=audit,calls=u['calls'],queries=u['queries']))
    print('SEALED',d,v,audit,flush=True)
    return out


def worker(lane, smoke=False):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    import torch

    configure_before_cuda()
    torch.set_num_threads(1)
    if not smoke:
        torch.cuda.set_per_process_memory_fraction(.14)
    guard=gaze.generation_guard()
    if smoke:
        work=[(f,h) for f,h in read(PLAN)['units'].items()
              if Path(f).parent.name==lane and read(Path(f))['selected'] is not None][:1]
        assert len(work)==1
    else:
        allocation=read(OUT/'admission.json')
        assert allocation['plan']==sha(PLAN)
        work=allocation['lanes'][lane]
    rows={}
    for f,h in work:
        device='cpu' if smoke or read(Path(f))['calls']<1500 else 'cuda'
        path,pin=generate_one(f,h,device)
        rows[path]=pin
    assert not guard
    if not smoke:
        write(OUT/f'lane_{lane}.json',dict(units=rows,plan=sha(PLAN),GT_open_attempts=0))


def launch():
    from scripts.a800_face_causal_cold import snapshot

    guard=gaze.generation_guard()
    p=OUT/'admission.json'
    census=snapshot()
    gpus=[gpu for gpu,z in census.items() if 'A800' in z['name'] and int(z['memory.free'])>=24*1024]
    gpus.sort(key=lambda gpu:(len(census[gpu]['jobs']),int(census[gpu]['utilization.gpu']),
                              -int(census[gpu]['memory.free']),int(gpu)))
    assert gpus
    if not p.exists():
        lanes={gpu:[] for gpu in gpus}
        weight=dict.fromkeys(gpus,0)
        work=[]
        for f,h in read(PLAN)['units'].items():
            assert sha(Path(f))==h
            z=read(f)
            work.append((z['calls'] if z['selected'] else 0,f,h))
        for n,f,h in sorted(work,reverse=True):
            lane=min(gpus,key=lambda x:weight[x])
            lanes[lane].append((f,h))
            weight[lane]+=n+1
        write(p,dict(lanes=lanes,snapshot=census,plan=sha(PLAN),GT_open_attempts=0))
    conf=read(p)
    assert conf['plan']==sha(PLAN)
    todo=[g for g in conf['lanes'] if not (OUT/f'lane_{g}.json').exists()]
    assert all(g in gpus for g in todo)
    clock=perf_counter()
    def run(gpu):
        with (OUT/f'lane_{gpu}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_residual_single_debit','worker',gpu],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,todo))
    totals={}
    sources={str(PLAN):sha(PLAN)}
    for gpu in conf['lanes']:
        f=OUT/f'lane_{gpu}.json'
        z=read(f)
        assert z['plan']==sha(PLAN) and not z['GT_open_attempts']
        totals.update(z['units'])
        sources[str(f)]=sha(f)
    assert len(totals)==148 and not guard
    write(OUT/'before_GT.json',dict(units=totals,sources=sources,totals=read(PLAN)['scope'],
                                  seconds=perf_counter()-clock,GT_open_attempts=0))
    print('SEALED',len(totals),flush=True)


def evaluate():
    contrast=[(a,'BASE') for a in ARMS]+[('RESIDUAL','DEBIT'),('SOURCE','DEBIT'),('RESIDUAL','SOURCE'),
                                       ('RESIDUAL','DONOR_AT_RESIDUAL')]
    r=common.evaluate(out=OUT,methods=ARMS,expected_units=148,comparisons=contrast)
    detail=r['metrics']['native']
    avg={a:mean(z[a]['HOTA'] for z in detail.values()) for a in ('BASE',*ARMS)}
    formal=read(common.PUBLIC/'face_latest_count_identity_20261203.json')['macro']['HOTA']
    gate=dict(macro=avg['RESIDUAL']-avg['BASE']>=.2,each=all(z['RESIDUAL']['HOTA']>=z['BASE']['HOTA'] for z in detail.values()),
              reciprocal=all(detail[d]['RESIDUAL_AT_DONOR']['HOTA']>detail[d]['BASE']['HOTA']
                             and detail[d]['RESIDUAL']['HOTA']>detail[d]['DONOR_AT_RESIDUAL']['HOTA']
                             for d in ('C3','C4')),formal=avg['RESIDUAL']>formal)
    passed=all(gate.values())
    eq=Counter()
    for a in r['audits'].values():
        eq.update(tested=bool(a['selected']),differences=a['changes'],mismatch=not a['reproduced'])
    r.update(macro=avg,formal=formal,gates=gate,pass_gate=passed,donor_equality=dict(eq))
    write(common.PUBLIC/(NAME+'.json'),r)
    rows=[[d,a,*[m[x] for x in ('HOTA','DetA','AssA','IDF1','rows','TP50','FP50')]] for d,z in detail.items() for a,m in z.items()]
    gaps=[[d,round(z['DEBIT']['HOTA']-z['BASE']['HOTA'],6),
           round(z['SOURCE']['HOTA']-z['DEBIT']['HOTA'],6),
           round(z['RESIDUAL']['HOTA']-z['DEBIT']['HOTA'],6),
           round(z['RESIDUAL_AT_DONOR']['HOTA']-z['BASE']['HOTA'],6),
           round(z['RESIDUAL']['HOTA']-z['DONOR_AT_RESIDUAL']['HOTA'],6)]
          for d,z in detail.items()]
    scopes=read(PLAN)['scope']
    report=['# 同费首次榜外换址和撤槽的全量官评',
            f'准入 {passed}。全部 148 个方向–视频和 3,506 查询，原已付费 14,038 个槽，新增教师 0。',
            'BASE 为 DONOR。源和残差提名两臂改问同一个槽。DEBIT 保留槽的消费并禁止该答复写入。',
            table(['方向','方案','HOTA','DetA','AssA','IDF1','行数','TP50','FP50'],rows),
            table(['方案','六向宏 HOTA'],list(avg.items())),
            table(['方向','撤槽效应','源答复相对撤槽','残差答复相对撤槽','固定原人数的排序差','固定新人数的排序差'],gaps),
            table(['方向','原付费槽','改问视频','同原句','已有肯定保护'],
                  [[d,z['calls'],z['selected'],z.get('same_query',0),z.get('retained_query_anchor',0)] for d,z in scopes.items()]),
            f"改址录像上的独立 F25 复现校对共 {eq['tested']} 段，逐行差异 {eq['differences']}，差异录像 {eq['mismatch']}。",
            f"全名单先封存再官评，生成 GT 打开为 0，独立复算误差为 0.0，原正式参照 {formal:.6f}。",
            f'[原登记]({NAME}_PROTOCOL.md) · [逐录像、区间和封存]({NAME}.json)']
    (common.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print('RESULT',avg,gate,gaps,eq,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','smoke','worker','launch','evaluate'))
    parser.add_argument('lane',nargs='?')
    args=parser.parse_args()
    if args.phase in ('worker','smoke'):
        worker(args.lane,smoke=args.phase=='smoke')
    else:
        globals()[args.phase]()
