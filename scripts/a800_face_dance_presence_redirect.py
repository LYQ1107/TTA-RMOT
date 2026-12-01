"""Reallocate a causal Dance question within the originally paid frame and render budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image

from flex_uda.active.team_evidence import ProperMixture
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts.a800_face_dance_early_presence import DIRECTIONS, OUT as GATED, gate
from scripts.a800_face_disagreement_gaze import LockedType, MeteredTeacher, address
from scripts.a800_face_generic_reassign import INPUT, Reader, admit, configure_worker, outputs, stream, student_features
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import (
    EDGE, PAIRS, atomic_json, cohort, file_sha, generation_guard, official_part, read,
    seal_mask, subset_metadata, verify_predictions,
)

NAME = 'face_dance_presence_redirect_20261202'
OUT = GATED.parent/NAME
ARMS = ('CLOCK','UNIFORM','COVER','FEEDBACK')
AUDIT = ('fit','test')
TARGET = 'Dance'


def cleanliness(boxes):
    center, span = boxes[:, :2], boxes[:, 2:]
    lo,hi = center-span/2,center+span/2
    common = np.maximum(0,np.minimum(hi[:,None],hi[None,:])-np.maximum(lo[:,None],lo[None,:]))
    overlap = common.prod(2)
    np.fill_diagonal(overlap,0.)
    return 1-np.divide(overlap.max(1),span.prod(1),out=np.ones(len(span)),where=span.prod(1)>0).clip(0,1)


def draw(video, frame, n):
    key = int(sha256(f'0/{video}/{frame}'.encode()).hexdigest()[:8],16)
    return int(np.random.RandomState(key).randint(n))


def audit_addresses(video, obs, original, ids):
    lookup={q:i for i,q in enumerate(ids)}
    by=defaultdict(list)
    for a in original:
        by[a['frame_id']].append(a)
    roster=defaultdict(list)
    for t,k in obs:
        roster[int(t)].append(int(k))
    spec={}
    for i,(f,batch) in enumerate(sorted(by.items())):
        if i%5 >= len(AUDIT):
            continue
        reserved={(lookup[a['query_id']],a['track_id']) for a in batch[1:]}
        legal=[(j,t) for j in range(len(ids)) for t in sorted(roster[f]) if (j,t) not in reserved]
        q,tr=legal[draw(video,f,len(legal))]
        spec[str(f)]=dict(kind=AUDIT[i%5],q=q,track=tr)
    return spec


def reallocations(oldq, oldk, tracks, open_queries, asked, nquery):
    donatable=[i for i,q in enumerate(oldq) if q in open_queries]
    if not donatable:
        return None,[]
    excluded=set(oldq)|open_queries
    options=[(q,j) for q in range(nquery) if q not in excluded
             for j,tr in enumerate(tracks) if (q,int(tr)) not in asked]
    if not options:
        return None,[]
    slot=min(donatable,key=lambda i:((int(oldq[i]),int(tracks[oldk[i]])) not in asked,i))
    return slot,options


def contract():
    boxes=np.array([[.4,.4,.2,.2],[.4,.4,.4,.4],[.9,.9,.1,.1]])
    np.testing.assert_allclose(cleanliness(boxes),[0,.75,1],atol=1e-12)
    obs=np.array([[1,1],[1,5],[2,1],[2,6],[3,7]])
    acts=[dict(frame_id=f,query_id='q',track_id=t) for f,t in ((1,1),(1,5),(2,6),(3,7))]
    a=audit_addresses('v',obs,acts,['q','r'])
    assert {x['kind'] for x in a.values()}==set(AUDIT)
    assert (a['1']['q'],a['1']['track'])!=(0,5)
    assert audit_addresses('v',obs[:2],acts[:2],['q','r'])=={'1':a['1']}
    got,opts=reallocations([0,0,1],[0,1,0],[5,7],{0},{(0,7),(2,5)},4)
    assert got==1 and opts==[(2,1),(3,0),(3,1)]
    assert reallocations([0],[0],[5],set(),set(),3)==(None,[])
    m=ProperMixture()
    m.observe(.8,.4,0.)
    assert m.weight>.5


def case_data(case):
    d,v=case['pair'],case['evaluated_video']
    md=subset_metadata(TARGET,v)
    video=md['videos'][v]
    obs=np.asarray(video['observations'])
    image=Path(video['image_root'])/f'{int(obs[:,0].min()):06d}.png'
    with Image.open(image) as sample:
        video['width']=sample.width
    queries=Path(case['temporal_queries'])
    assert file_sha(queries)==case['temporal_queries_sha256']
    records=read(queries)['queries']
    ids=[x['query_id'] for x in records]
    assert ids==[e['expression_id'] for e in md['episodes']] and len(ids)==17
    assert all(classify_semantic_cortical_route(x['query_text'],x['view'])[0]=='FOVEAL_CLEAN'
               for x in records)
    f=EDGE/'RSI'/d/v/'actions.json'
    s=read(f.with_name('sealed.json'))
    parent=read(GATED/d/v/'sealed.json')
    assert not s['GT_open_attempts'] and not parent['gt']
    assert file_sha(f)==s['files']['actions.json']==parent['source']
    old=read(f)
    assert old and len(old)==parent['calls']
    assert all(max(x['causal_frames'])<=x['frame_id'] for x in old)
    return md,obs,ids,old,file_sha(f),parent


def register(case):
    guard=generation_guard()
    _,obs,ids,old,source,_=case_data(case)
    video=case['evaluated_video']
    scheme=audit_addresses(video,obs,old,ids)
    cut=int((obs[:,0].max()+obs[:,0].min())//2)
    assert audit_addresses(video,obs[obs[:,0]<=cut],[x for x in old if x['frame_id']<=cut],ids)=={
        t:x for t,x in scheme.items() if int(t)<=cut}
    p=OUT/'audit'/case['pair']/(video+'.json')
    assert not guard
    atomic_json(p,dict(audit=scheme,source=source,n=len(old),cutoff=cut,gt=0))
    return str(p),file_sha(p),len(old)


def prepare():
    contract()
    cases=[x for x in cohort('full') if x['pair'] in DIRECTIONS]
    assert len(cases)==50
    with ProcessPoolExecutor(8) as p:
        pins=list(p.map(register,cases))
    costs=Counter()
    for case,(_,_,n) in zip(cases,pins,strict=True):
        costs[case['pair']]+=n
    assert costs=={d:883 for d in DIRECTIONS}
    atomic_json(OUT/'registered.json',dict(cases=cases,seals={p:h for p,h,_ in pins},calls=costs,gt=0))
    print('Four-arm teacher budget', sum(costs.values())*len(ARMS),flush=True)


class Redirect(LockedType):
    """Select one replacement using only feedback from earlier paid frames."""

    def __init__(self,*args,mode,events,**kw):
        super().__init__(*args,drop=set(),**kw)
        self.redirect_mode=mode
        self.events=events
        self.weight=ProperMixture()
        self.seen_physical=set()
        self.per_query=Counter()
        self.latest=defaultdict(dict)
        self.events_out=[]

    def descriptors_for_frame(self,frame,tracks,boxes,*extra):
        self.clean=cleanliness(boxes)
        return super().descriptors_for_frame(frame,tracks,boxes,*extra)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        self.record=None
        audit=self.events.get(str(frame))
        w=self.weight.weight if self.redirect_mode=='FEEDBACK' else .5
        if audit:
            slot=0
            a,b=audit['q'],int(np.flatnonzero(tracks==audit['track'])[0])
            info=dict(family=audit['kind'],p0=float(prediction[a,b]),clean=float(self.clean[b]))
            info.update(p1=info['p0']*info['clean'],options=0)
        else:
            slot,options=reallocations(q,k,tracks,{a for a,answers in self.latest.items()
                                                 if any(v>.5 for v in answers.values())},
                                       self.seen_physical,self.nq)
            if not options or self.redirect_mode not in ARMS:
                return q,k
            rows,cols=np.asarray(options,dtype=int).T
            p=prediction[rows,cols]
            c=self.clean[cols]
            estimates=(1-w)*p+w*p*c
            var=sum(z*s.variance(K,rows,cols) for z,s,K in zip(mix,self.streams,crosses,strict=True))
            val=estimates*np.sqrt(np.maximum(0,var))/np.asarray([1+self.per_query[i] for i in rows])
            assert np.isfinite(val).all()
            if self.redirect_mode=='CLOCK':
                j=None
                a,b=int(q[slot]),int(k[slot])
            else:
                j=draw(self.video,frame,len(options)) if self.redirect_mode=='UNIFORM' else int(
                    np.lexsort((tracks[cols],rows,-val))[0])
                a,b=options[j]
            v=float(prediction[a,b])
            info=dict(family='allocation',p0=v,p1=v*float(self.clean[b]),clean=float(self.clean[b]),
                      options=len(options),utility=float(val[j]) if j is not None else None)
        old=(int(q[slot]),int(tracks[k[slot]]))
        tr=int(tracks[b])
        if old!=(a,tr):
            q,k=q.copy(),k.copy()
            q[slot],k[slot]=a,b
            self.tested=[x for x in self.tested if slot not in x[1:3]]
            active=set(zip(q,k,strict=True))
            self.selected_pairs=[(i,j,l) for i,j,l in self.selected_pairs if (i,j) in active and (i,l) in active]
            past=self.parents.prev.get(tr)
            self.pending[slot]=dict(frame=int(frame),q=a,track=tr,proposed=bool(past[a]) if past is not None else False,
                fresh=(a,tr) not in self.parents.checked,parent_mean=float(self.parents.num[a]/self.parents.den[a]))
        if audit:
            self.drop.add((frame,a,tr))
        self.record=dict(info,frame=int(frame),slot=slot,q=a,track=tr,weight=w,old_q=old[0],old_track=old[1],
                         forecast=(1-w)*info['p0']+w*info['p1'])
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        rec=self.record
        if rec is not None:
            rec['answer']=float(y[rec['slot']])
            if rec['family']=='fit' and self.redirect_mode=='FEEDBACK':
                self.weight.observe(rec['p0'],rec['p1'],rec['answer'])
            rec['after']=self.weight.weight
            self.events_out.append(rec)
        self.seen_physical.update((int(a),int(tracks[b])) for a,b in zip(q,k,strict=True))
        result=super().local_evidence(frame,tracks,q,k,y)
        if rec and rec['family'] in AUDIT:
            assert len(result[0])==len(q)-1 and (frame,rec['answer']) not in self.calls.get((rec['q'],rec['track']),())
        for a,b,p in zip(*result,strict=True):
            row,tr=int(a),int(tracks[b])
            self.latest[row][tr]=float(p)
            self.per_query[row]+=1
        return result


class TrueTeacher:
    def __init__(self,teacher,original):
        self.teacher=teacher
        self.original=defaultdict(list)
        for x in original:
            self.original[x['frame_id']].append(x)
        self.render=[]

    def ask(self,spec,requests):
        f=requests[0]['frame_id']
        assert len(self.original[f])==len(requests)
        change=0
        for a,b in zip(self.original[f],requests,strict=True):
            assert (a['target'],a['video_id'],a['frame_id'])==(b['target'],b['video_id'],b['frame_id'])
            change+=address(a)!=address(b)
        assert change<=1
        result=self.teacher.ask(spec,requests)
        assert all(a['clip']['route']=='FOVEAL_CLEAN' and a['visual_tokens']==100 and not a['cache_hit'] for a in result)
        self.render.append(dict(frame=f,tokens=[a['visual_tokens'] for a in result]))
        return result


def decode(case,md,obs,agent,score,cut=None):
    held=outputs(case,score>0,agent,md,limit=cut)['HOLD']
    query_events=defaultdict(list)
    for (q,tr),events in agent.calls.items():
        for f,p in events:
            query_events[f].append((q,tr,p))
    prefix=obs if cut is None else obs[obs[:,0]<=cut]
    answers,certificate=gate(held,prefix,query_events)
    return answers['AFFIRMATIVE'],certificate


def run_stream(case,md,obs,ids,old,events,arm,dest,*,teacher=None,journal=None,cut=None):
    held=[]
    def build(*args):
        game=Redirect(*args,mode=arm,events=events,reader=Reader(case),dest=dest,video=case['evaluated_video'],
                      answers=old,ids=ids)
        held.append(game)
        return game
    result,dialogue,stats=stream(case,teacher,dest,cutoff=cut,journal=journal,ranker_class=build,
              feature_root=INPUT/'student'/case['pair'],external_budget=False)
    agent,=held
    predictions,status=decode(case,md,obs,agent,result,cut)
    return predictions,status,dialogue,stats,agent.events_out


def reproduce():
    """Use the historical no-audit action stream as an exact real-data CPU contract."""
    guard=generation_guard()
    md=read(OUT/'registered.json')
    for d in DIRECTIONS:
        case=next(x for x in md['cases'] if x['pair']==d and x['evaluated_video']=='dancetrack0004')
        data,obs,ids,old,_,parent=case_data(case)
        student_features(case)
        root=OUT/'contract'/d
        root.mkdir(parents=True,exist_ok=True)
        a,state,_,report,_=run_stream(case,data,obs,ids,old,{},'HISTORICAL',root,journal=old)
        target=Path(next(x['folder'] for x in parent['tasks'] if x['method']=='AFFIRMATIVE'))
        np.testing.assert_array_equal(a,mask_from_seal(target,data))
        assert state.tolist()==parent['status'] and report['actual_calls']==len(old)
    assert not guard
    atomic_json(OUT/'contract_ok.json',dict(units=2,gt=0,registration=file_sha(OUT/'registered.json')))
    print('Historical sealed predictions reproduced on C1/C6 dancetrack0004',flush=True)


def unit(case, arm, teacher, data):
    guard=generation_guard()
    d,v=case['pair'],case['evaluated_video']
    md,obs,ids,old,source,historical=data
    folder=OUT/arm/d/v
    p=folder/'sealed.json'
    if p.exists():
        s=read(p)
        assert not s['gt'] and all(file_sha(folder/k)==h for k,h in s['files'].items())
        return str(folder),file_sha(p)
    folder.mkdir(parents=True,exist_ok=True)
    registration=OUT/'audit'/d/(v+'.json')
    assert read(OUT/'registered.json')['seals'][str(registration)]==file_sha(registration)
    spec=read(registration)
    assert spec['source']==source and not spec['gt']
    events=spec['audit']
    umpire=TrueTeacher(teacher,old)
    meter=folder/'paid.json'
    if not meter.exists():
        teacher.start()
        started=perf_counter()
        pred,state,acts,stats,choices=run_stream(case,md,obs,ids,old,events,arm,folder,teacher=umpire)
        wall=perf_counter()-started
        assert len(acts)==len(old)==teacher.usage['calls']==stats['actual_calls']
        assert [a['frame_id'] for a in acts]==[a['frame_id'] for a in old]
        assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in acts)
        assert teacher.usage['tokens']==100*len(acts) and not guard
        for n,value in (('actions.json',acts),('choices.json',choices),('render.json',umpire.render),
                        ('batches.json',teacher.batches)):
            atomic_json(folder/n,value)
        atomic_json(meter,dict(source=source,registration=file_sha(registration),wall=wall,cost=dict(teacher.usage),
                               files={n:file_sha(folder/n) for n in ('actions.json','choices.json','render.json','batches.json')}))
    else:
        paid=read(meter)
        assert paid['source']==source and paid['registration']==file_sha(registration)
        assert all(file_sha(folder/n)==h for n,h in paid['files'].items())
        acts=read(folder/'actions.json')
        pred,state,_,_,choices=run_stream(case,md,obs,ids,old,events,arm,folder,journal=acts)
        assert choices==read(folder/'choices.json')
    paid=read(meter)
    cut=spec['cutoff']
    short,_,_,_,trace=run_stream(case,md,obs,ids,old,events,arm,folder,journal=acts,cut=cut)
    np.testing.assert_array_equal(pred[:,obs[:,0]<=cut],short)
    assert trace==[x for x in choices if x['frame']<=cut]
    assert sum(x['family'] in AUDIT for x in choices)==len(events)
    directory=folder/'predictions'
    assert not guard
    seal_mask(directory,md,pred.ravel(),target=TARGET,model=PAIRS[d][0],method=arm,GT_open_attempts=len(guard))
    verify_predictions(directory)
    atomic_json(p,dict(gt=0,files=paid['files']|{'paid.json':file_sha(meter)},wall=paid['wall'],cost=paid['cost'],
        historical=next(x for x in historical['tasks'] if x['method']=='AFFIRMATIVE'),source=source,
        task=dict(pair=d,video=v,method=arm,folder=str(directory)),status=state.tolist(),
        prediction_sha=file_sha(directory/'predictions_seal.json')))
    print(d,v,arm,len(acts),len(events),round(paid['wall'],3),flush=True)
    return str(folder),file_sha(p)


def worker(slot):
    configure_worker()
    plan=read(OUT/'gpu_plan.json')
    teacher=MeteredTeacher(OUT/f'worker{slot}.sqlite')
    done={}
    for i,case in plan['shards'][slot]:
        data=case_data(case)
        student_features(case)
        for j in range(len(ARMS)):
            name,h=unit(case,ARMS[(i+j)%len(ARMS)],teacher,data)
            done[name]=h
    frozen=teacher.client.backend.seal_frozen() if teacher.client else None
    if teacher.client:
        assert frozen['frozen_parameters_unchanged']
        teacher.client.close()
    atomic_json(OUT/f'worker{slot}.json',dict(units=done,frozen=frozen))


def launch():
    contract()
    guard=generation_guard()
    gen=OUT/'registered.json'
    c=read(gen)
    assert not c['gt'] and read(OUT/'contract_ok.json')['registration']==file_sha(gen)
    p=OUT/'gpu_plan.json'
    if not p.exists():
        cards,snapshot=admit()
        assert cards
        shards=[[] for _ in cards]
        loads=[0]*len(cards)
        work=[]
        for i,case in enumerate(c['cases']):
            n=read(OUT/'audit'/case['pair']/(case['evaluated_video']+'.json'))['n']
            work.append((n,i,case))
        for n,i,case in sorted(work,key=lambda x:-x[0]):
            slot=int(np.argmin(loads))
            loads[slot]+=n
            shards[slot].append((i,case))
        atomic_json(p,dict(gpus=cards,admission=snapshot,shards=shards,registered=file_sha(gen),loads=loads))
    plan=read(p)
    assert plan['registered']==file_sha(gen)
    out=OUT/'gpu_seconds.json'
    began=perf_counter()
    def start(pair):
        i,gpu=pair
        if (OUT/f'worker{i}.json').exists():
            return
        with (OUT/f'worker{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_dance_presence_redirect','worker','--slot',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(plan['gpus'])) as q:
        list(q.map(start,enumerate(plan['gpus'])))
    atomic_json(out,dict(this_launch_seconds=perf_counter()-began))
    units={p:h for i in range(len(plan['gpus'])) for p,h in read(OUT/f'worker{i}.json')['units'].items()}
    assert not guard and len(units)==200
    schedules=defaultdict(dict)
    costs=Counter()
    tasks=[]
    for name,h in units.items():
        dst=Path(name)
        assert file_sha(dst/'sealed.json')==h
        z=read(dst/'sealed.json')
        assert not z['gt'] and all(file_sha(dst/k)==s for k,s in z['files'].items())
        t=z['task']
        assert z['prediction_sha']==file_sha(Path(t['folder'])/'predictions_seal.json')
        events=read(dst/'choices.json')
        renders=read(dst/'render.json')
        audit=[(a['frame'],a['slot'],a['q'],a['track']) for a in events if a['family'] in AUDIT]
        schedules[t['pair'],t['video']][t['method']]=(audit,renders)
        costs[t['pair'],t['method']]+=z['cost']['calls']
        tasks.append(t)
    assert all(n==883 for n in costs.values()) and len(costs)==8
    for row in schedules.values():
        assert len(row)==len(ARMS) and all(x==row['CLOCK'] for x in row.values())
    atomic_json(OUT/'before_GT.json',dict(units=units,tasks=tasks,gt=0,exact_render=True,n=len(units),
                                         new_teacher_calls=sum(costs.values()),allocation=file_sha(p)))
    print('sealed',len(units),sum(costs.values()),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','prepare','reproduce','worker','launch','evaluate'))
    p.add_argument('--slot',type=int)
    args=p.parse_args()
    if args.phase=='worker':
        worker(args.slot)
    elif args.phase=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[args.phase]()
