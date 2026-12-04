"""Move one same-frame question across a causal membership boundary at equal cost."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from shutil import copytree
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_prefix_pilot import ROOT
from scripts import a800_face_persistence_allocation_pilot as tape_runner
import a800_face_pairwise_readout as pair

OUT = Path('/dev/shm/face_live_pair_boundary_20261204')
read, write, pin, verify, sha = pair.read,pair.write,pair.pin,pair.verify,pair.sha
gaze, old, main, official = pair.gaze,pair.previous,pair.main,pair.official
METHODS=('BASE','TARGET','RANDOM','BASE_FIXED','TARGET_FIXED','RANDOM_FIXED')
STATES=('CONTROL','TARGET','RANDOM')
INPUT=pair.OUT/'tracking'/'before_GT.json'


def address(row):
    return tuple(row[key] for key in tape_runner.KEYS)


def boundary(b, g, prediction, q, k, tracks, classes, recently_seen):
    paid=set(zip(q,k,strict=True))
    for remove,i in enumerate(q):
        candidates=np.flatnonzero(classes==classes[k[remove]])
        if len(candidates)<2:
            continue
        ordered=candidates[np.lexsort((tracks[candidates],-(b[i,candidates]+g[i,candidates])))]
        size=int(np.clip(np.count_nonzero(prediction[i,candidates]>.5),1,len(candidates)-1))
        rank={int(j):p for p,j in enumerate(ordered)}
        cut=size-.5
        side=rank[k[remove]]<size
        partners=[p for p,a in enumerate(q) if a==i and p!=remove and k[p] in rank and
                  ((rank[k[p]]<size)==side) and abs(rank[k[p]]-cut)<abs(rank[k[remove]]-cut)]
        if not partners:
            continue
        anchor=min(partners,key=lambda x: (abs(rank[k[x]]-cut),tracks[k[x]]))
        pool=[int(j) for j in ordered if (i,j) not in paid and (i,tracks[j]) not in recently_seen]
        bids=sorted((j for j in pool if (rank[j]<size)!=side),key=lambda j:(abs(rank[j]-cut),tracks[j]))
        if bids:
            yield remove,anchor,int(i),bids,pool,rank,size


def contract():
    q=np.array([0,0])
    k=np.array([1,0])
    t=np.array([29,27,31,59,70])
    raw=np.array([[4,3,2,1,0]],float)
    pred=np.array([[.8,.7,.4,.2,.1]])
    z=list(boundary(raw,raw*0,pred,q,k,t,np.ones(5),set()))
    assert len(z)==1 and z[0][:5]==(1,0,0,[2,3,4],[2,3,4])
    blocked={(0,31),(0,59),(0,70)}
    assert not list(boundary(raw,raw*0,pred,q,k,t,np.ones(5),blocked))
    assert not list(boundary(raw,raw*0,pred,q,np.array([1,2]),t,np.ones(5),set()))
    before=list(boundary(raw,raw*0,pred,q,k,t,np.array([1,1,2,1,1]),set()))
    assert before[0][3]==[3,4]
    print('PASS boundary sides, anchor preservation, recent exclusion, type and deterministic ordering',flush=True)


class Broker:
    def __init__(self, client, case, observations, boxes, source):
        target,video=case['target'],case['evaluated_video']
        bank=gaze.subset_metadata(target,video)['videos'][video]
        self.case=case
        self.client=client
        self.client.set_videos([dict(target=target,video_id=video,image_root=bank['image_root'],
            image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',
            delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target],
            observations=[dict(frame_id=int(t),track_id=int(k),bbox_xywh=b.tolist())
                          for (t,k),b in zip(observations,boxes,strict=True)])])
        self.clock=tape_runner.batches(source)
        self.prepared={}
        self.plans={}
        self.events={}
        self.random_book=[]
        self.stats=Counter()
        self.cost={m:Counter() for m in STATES}
        self.max_errors=[]

    def prepare(self, req):
        k=address(req)
        if k not in self.prepared:
            self.prepared[k]=self.client.prepare(req)
        value=self.prepared[k]
        assert max(value[3]['clip']['causal_frames'])<=req['frame_id']
        return value

    def propose(self,t,remove,anchor,query,bids,pool,rank,tracks,k,cutoff):
        self.stats['candidate_slots']+=1
        original=self.clock[t][remove]
        orig=self.prepare(original)
        if orig[0]!=original['key']:
            self.stats['old_digest_mismatch']+=1
            return None
        schema=tuple(x.size for x in orig[1])
        available={}
        for j in pool:
            replacement=dict(original,track_id=int(tracks[j]))
            req=self.prepare(replacement)
            if tuple(p.size for p in req[1])==schema:
                available[j]=replacement
        best=next((j for j in bids if j in available),None)
        if best is None:
            self.stats['no_same_price']+=1
            return None
        salt=f"{self.case['pair']}/{self.case['evaluated_video']}/{t}/{remove}/"
        random=min(available,key=lambda j:sha256((salt+str(tracks[j])).encode()).digest())
        self.plans[t]=dict(slot=remove,anchor=anchor,query=query,old=int(tracks[k[remove]]),
                  anchor_track=int(tracks[k[anchor]]), target=available[best],random=available[random],
                  pool=[int(tracks[j]) for j in available],old_rank=rank[k[remove]],anchor_rank=rank[k[anchor]],
                  target_rank=rank[best],random_rank=rank[random],rank_count=cutoff,shape=schema)
        return best

    def fresh(self, offered, name):
        start=perf_counter()
        staged=[self.prepare(x) for x in offered]
        images,prompts=[x[1] for x in staged],[x[2] for x in staged]
        results=self.client.backend.forward(images,prompts)
        cost=self.cost[name]
        cost.update(batches=1,calls=len(results),tokens=sum(x['visual_tokens'] for x in results),
                    language=sum(x['language_tokens'] for x in results),
                    forward=results[0]['batch_forward_seconds'],wall=perf_counter()-start)
        return [dict(zip(('key','causal_frames','probability','vision','language','weight'),
                           (item[0],item[3]['clip']['causal_frames'],x['yes_probability'],
                            x['visual_tokens'],x['language_tokens'],x['frozen_weight_sha256']),strict=True))
                for item,x in zip(staged,results,strict=True)]

    def ask(self,spec,requests):
        frame=requests[0]['frame_id']
        original=self.clock[frame]
        assert len(original)==len(requests)
        scheduled=self.plans.get(frame)
        answer=list(original)
        random=list(original)
        if scheduled:
            b=scheduled['slot']
            alt=list(original)
            alt[b]=scheduled['random']
            assert address(scheduled['target'])==address(requests[b])
            assert any(address(requests[b])!=address(x) for x in original)
            assert all(address(u)==address(v) for j,(u,v) in enumerate(zip(requests,original,strict=True)) if j!=b)
            setup=[('CONTROL',original),('TARGET',requests),('RANDOM',alt)]
            if len(self.events)%2:
                setup.reverse()
            for x in (self.prepare(a) for a in original):
                assert x[0] in {a['key'] for a in original}
            fresh={k:self.fresh(items,k) for k,items in setup}
            for name in STATES:
                assert [x['vision'] for x in fresh[name]]==[x['vision'] for x in fresh['CONTROL']]
                assert all(x['weight']==EXPECTED_WEIGHT_SHA and max(x['causal_frames'])<=frame for x in fresh[name])
            assert [x['key'] for x in fresh['CONTROL']]==[x['key'] for x in original]
            self.max_errors.extend(abs(a['probability']-b['probability']) for a,b in zip(original,fresh['CONTROL'],strict=True))
            def record(req, actual):
                fields={k:actual[k] for k in ('key','probability','causal_frames')}
                return dict(req,**fields,cache_hit=False)
            answer[b]=record(requests[b],fresh['TARGET'][b])
            random[b]=record(alt[b],fresh['RANDOM'][b])
            self.events[frame]=dict(frame=frame,**scheduled,measured=fresh,
                                    control_prob=original[b]['probability'],
                                    anchor_prob=original[scheduled['anchor']]['probability'])
        else:
            assert [address(x) for x in requests]==[address(x) for x in original]
        self.random_book.extend(random)
        self.prepared.clear()
        return [dict(yes_probability=x['probability'],request_id=x['key'],
                     clip={'causal_frames':x['causal_frames']},cache_hit=(not scheduled or i!=scheduled['slot']))
                for i,x in enumerate(answer)]


class Readout(tape_runner.SlotRanker):
    def __init__(self,*args,broker=None,obs=None,geometry=None,kind=None,**kw):
        super().__init__(*args,**kw)
        self.broker=broker
        self.obs=obs
        self.geometry=geometry
        self.kind=kind
        self.frame_columns=gaze.by_frame(obs)
        self.last_answer={}
        self.fps=old.FPS[kw['case']['target']]

    def record_before_questions(self,frame,tracks,margin,prediction):
        super().record_before_questions(frame,tracks,margin,prediction)
        self.before=old.Capture.describe(self,margin,prediction)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if self.broker is None or len(q)<2:
            return q,k
        cols=self.frame_columns[frame]
        recent={key for key,t in self.last_answer.items() if frame-t<=2*self.fps}
        candidates=boundary(self.before[0]+self.before[1],self.geometry[:,cols],prediction,q,k,
                            tracks,self.kind[cols],recent)
        self.broker.prepared.clear()
        for remove,anchor,a,bids,pool,rank,cut in candidates:
            replacement=self.broker.propose(frame,remove,anchor,a,bids,pool,rank,tracks,k,cut)
            if replacement is None:
                continue
            obsolete=k[remove]
            k[remove]=replacement
            self.tested=[(n,j,l,*x) for n,j,l,*x in self.tested if remove not in (j,l)]
            self.selected_pairs=[(a0,j,l) for a0,j,l in self.selected_pairs
                                 if a0!=a or obsolete not in (j,l)]
            self.routes.pop(remove,None)
            track=int(tracks[replacement])
            earlier=self.parents.prev.get(track)
            self.pending[remove]=dict(frame=int(frame),q=a,track=track,
                     proposed=bool(earlier[a]) if earlier is not None else False,
                     fresh=(a,track) not in self.parents.checked,parent_mean=float(self.parents.num[a]/self.parents.den[a]))
            break
        self.broker.prepared.clear()
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        for a,b in zip(q,k,strict=True):
            self.last_answer[int(a),int(tracks[b])]=frame
        return super().local_evidence(frame,tracks,q,k,y)

    def emit(self,margin,prediction):
        post=old.Capture.describe(self,margin,prediction)
        out=super().emit(margin,prediction)
        self.readouts.update(PRE_B=self.before[0],PRE_A=self.before[1],POST_B=post[0],POST_A=post[1])
        return out


def run_tape(case,book,md,obs,g,types,dst,broker=None,through=None):
    dst.mkdir(parents=True,exist_ok=True)
    doc=verify((case['temporal_queries'],case['temporal_queries_sha256']))
    queries=doc['queries']
    ids=[q['query_id'] for q in queries]
    views=[q['view'] for q in queries]
    nominal=dict(zip(ids,views,strict=True))
    journal=None if broker else [dict(x,view=nominal[x['query_id']],observed_view=x['view']) for x in book]
    learners=[]
    def factory(*args):
        agent=Readout(*args,case=case,original=book,times=(),ids=ids,views=views,
                      kinds=np.zeros(len(ids),int),classes={},arm='DONOR',root=dst,
                      broker=broker,obs=obs,geometry=g,kind=types)
        learners.append(agent)
        return agent

    pred={}
    _,fresh,st=gaze.stream(case,broker,dst,cutoff=through,journal=journal,ranker_class=factory,
                      extra_readouts=pred,external_budget=False,feature_root=gaze.INPUT/'student'/case['pair'])
    data=fresh if broker else book
    assert st['actual_calls']==sum(through is None or x['frame_id']<=through for x in data)
    ids={q:i for i,q in enumerate(ids)}
    natural=main.masks(case,md,data,pred,learners[0],through)
    a,b,c,d=(pred[k] for k in ('PRE_B','PRE_A','POST_B','POST_A'))
    score,_,_=pair.score(obs,((a,b),(c,d),g),main.events(data,ids),old.FPS[case['target']],through=through)
    assert len(data)==len(book)
    return natural,score[1],data,st


def pilot_scope():
    jobs,_=old.scope(True)
    return {old.identify(j):j for j in jobs}


def trial(job,client):
    guard=gaze.generation_guard()
    u,tape,control,_=job
    c=u['case']
    key=old.identify(job)
    d,v=key.split('/')
    target=c['target']
    Readout.schur_device='cuda' if target=='KITTI-V2' else 'cpu'
    folder=OUT/'runs'/key
    marker=folder/'trial.json'
    if marker.exists():
        f=verify(pin(marker))
        assert f['tape']==tape and not guard
        return pin(marker)
    folder.mkdir(parents=True,exist_ok=True)
    wall=perf_counter()
    book=verify(tuple(verify(tape)[k] for k in ('book','answers_sha')))
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    bank=md['videos'][v]
    boxes=np.asarray([l.split(',')[2:6] for l in bank['lines']],float)
    kinds=main.typed_candidates(bank)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    marker_old=verify((pair.OUT/'tracking'/'before_GT.json',sha(pair.OUT/'tracking'/'before_GT.json')))
    p=next(verify(x) for x in marker_old['units'].items() if '/'+key+'/sealed.json' in x[0])
    extract=verify(p['audit']['source'])
    assert extract['source']==tape and extract['control']==control
    f,h=extract['capture']
    assert sha(Path(f))==h
    g=np.asarray(np.load(f,mmap_mode='r')[-1])
    baseline={}
    for mode in ('P_NATIVE','LOCAL_AT_P'):
        baseline[mode]=official.fair.source_mask(p['tasks'][mode],p['pins'][mode],md)
    expected,base_score,_,stats=run_tape(c,book,md,obs,g,kinds,folder/'exact')
    np.testing.assert_array_equal(expected,baseline['P_NATIVE'])
    np.testing.assert_array_equal(pair.project(base_score,expected,obs),baseline['LOCAL_AT_P'])
    meter=Broker(client,c,obs,boxes,book)
    active,rank,target_book,live=run_tape(c,book,md,obs,g,kinds,folder/'live',broker=meter)
    new_book={'TARGET':target_book,'RANDOM':meter.random_book}
    random,random_rank,_,random_cost=run_tape(c,new_book['RANDOM'],md,obs,g,kinds,folder/'random')
    assert len(new_book['RANDOM'])==len(book)
    for n,t in enumerate(book):
        frame=int(t['frame_id'])
        edited=frame in meter.events and t['track_id']==meter.events[frame]['old'] and t['query_id']==meter.events[frame]['target']['query_id']
        for mode,arr in new_book.items():
            sample=arr[n]
            if edited:
                assert address(sample)==address(meter.events[frame][mode.lower()])
                assert sample['track_id']!=t['track_id']
            else:
                assert address(t)==address(sample) and t['probability']==sample['probability']
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    early=obs[:,0]<=cut
    for mode,mask,level in (('BASE',expected,base_score),('TARGET',active,rank),('RANDOM',random,random_rank)):
        short,short_rank,_,_=run_tape(c,new_book.get(mode,book),md,obs,g,kinds,folder/(mode+'_prefix'),through=cut)
        np.testing.assert_array_equal(mask[:,early],short)
        np.testing.assert_array_equal(level[:,early],short_rank[:,early])
    source_path=Path(pair.OUT/'tracking'/'masks'/key/'sealed.json')
    doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=p['pins']['P_NATIVE'])
    tasks={'BASE':p['tasks']['P_NATIVE'],'BASE_FIXED':p['tasks']['LOCAL_AT_P']}
    for name,payload,other in (('TARGET',active,expected),('RANDOM',random,expected),
            ('TARGET_FIXED',pair.project(rank,expected,obs),baseline['LOCAL_AT_P']),
            ('RANDOM_FIXED',pair.project(random_rank,expected,obs),baseline['LOCAL_AT_P'])):
        ref=tasks['BASE_FIXED' if name.endswith('FIXED') else 'BASE']
        tasks[name]=ref if np.array_equal(payload,other) else official.compact.save_mask(
                  folder/'masks'/name,md,payload.ravel(),doc,name,ref)
    write(folder/'events.json',meter.events)
    for mode,data in new_book.items():
        write(folder/(mode+'_book.json'),data)
    assert client.backend.weight_sha==EXPECTED_WEIGHT_SHA and not guard
    client.backend.check_versions()
    src=official.seal(folder/'tracking',dict(key=key,tasks=tasks, audit=dict(
         source=pin(source_path),tape=tape,queries=len(md['episodes']),calls=len(book),events=pin(folder/'events.json'),
         costs=meter.cost,counters=meter.stats,names=['original','active','matched_random'],
         fits=[stats,live,random_cost],wall=perf_counter()-wall,
         old_recompute_max_abs=max(meter.max_errors,default=0.),positions=len(meter.events),
         no_diff_random=sum(x['target']['track_id']==x['random']['track_id'] for x in meter.events.values()),
         prefix=True)))
    write(marker,dict(key=key,evaluated=src,tape=tape,GT_open_attempts=0,weights=EXPECTED_WEIGHT_SHA,
                      peak=torch.cuda.max_memory_allocated()/(1<<30)))
    print('MEASURED',key,len(meter.events),dict(meter.stats),flush=True)
    return pin(marker)


def worker(slot):
    from scripts.a800_face_causal_pareto_kd import configure

    configure()
    assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0] > 12*(1<<30)
    torch.cuda.set_per_process_memory_fraction(.20)
    manifest=read(OUT/'admission.json')
    jobs=pilot_scope()
    client=PeripheralFovealTeacher(ROOT,[],OUT/f'worker{slot}.sqlite',pf_mode='FACE_V6')
    output={key:trial(jobs[key],client) for key in manifest['jobs'][str(slot)]}
    finished=client.close()
    assert not finished['cache_hits'] and finished['backend_unmodified'] and finished['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
    write(OUT/f'worker{slot}.json',dict(units=output,model=finished,GT_open_attempts=0))


def launch():
    contract()
    source=read(INPUT)
    groups={k:[] for k in (0,2,3,4,5,6,7)}
    lengths=defaultdict(int)
    jobs=pilot_scope()
    workload={k:verify(q[1])['calls'] for k,q in jobs.items()}
    assert len(workload)==12 and not source['GT_open_attempts']
    for k in sorted(jobs,key=lambda a:(-workload[a],a)):
        slot=min(groups,key=lambda p:(lengths[p],p))
        groups[slot].append(k)
        lengths[slot]+=workload[k]
    write(OUT/'admission.json',dict(jobs=groups,pins=dict(map(pin,(INPUT,OUT/'PROTOCOL.md'))),GT_open_attempts=0))

    def go(slot):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(slot),CUDA_DEVICE_ORDER='PCI_BUS_ID')
        log=OUT/f'worker{slot}.log'
        with log.open('w') as handle:
            subprocess.run([sys.executable,__file__,'worker',str(slot)],env=env,stdout=handle,stderr=subprocess.STDOUT,check=True)
        return verify(pin(OUT/f'worker{slot}.json'))['units']

    start=perf_counter()
    with ThreadPoolExecutor(len(groups)) as pool:
        receipts=dict(x for m in pool.map(go,groups) for x in m.items())
    assert set(receipts)==set(jobs)
    write(OUT/'answers.json',dict(receipts=receipts,GT_open_attempts=0,wall=perf_counter()-start,
                sources=dict(map(pin,(INPUT,OUT/'admission.json',OUT/'PROTOCOL.md',Path(__file__))))))
    print('SEALED LIVE',len(receipts),flush=True)


def generate():
    guard=gaze.generation_guard()
    start=perf_counter()
    p=read(OUT/'answers.json')
    prior=read(INPUT)
    capture={f['key']:f for f in map(verify,prior['units'].items())}
    totals=Counter()
    tasks={}
    active=set(p['receipts'])
    for key, row in sorted(capture.items()):
        if key in active:
            a=verify(p['receipts'][key])
            response=tuple(a['evaluated'])
            q=verify(response)
            assert q['key']==key
            validated={}
            for name,task in q['tasks'].items():
                folder=Path(task['folder'])
                if folder.is_relative_to(OUT/'runs'/key/'masks'):
                    dest=OUT/'tracking'/'predictions'/key/name
                    if not dest.exists():
                        copytree(folder,dest)
                    assert sha(folder/'packed.json')==sha(dest/'packed.json')==q['pins'][name]
                    assert sha(folder/'mask.npz')==sha(dest/'mask.npz')
                    task=dict(task,folder=str(dest))
                validated[name]=task
            response=official.seal(OUT/'tracking'/'units'/key,
                    dict(key=key,tasks=validated,audit=q['audit']))
            q=verify(response)
            totals['live_units']+=1
            totals['positions']+=q['audit']['positions']
        else:
            prim,rank=row['tasks']['P_NATIVE'],row['tasks']['LOCAL_AT_P']
            arms={m:(rank if m.endswith('FIXED') else prim) for m in METHODS}
            response=official.seal(OUT/'runs'/key/'tracking',dict(key=key,tasks=arms,audit=dict(
                queries=row['audit']['queries'],calls=row['audit']['calls'],positions=0,costs={})))
            q=verify(response)
        tasks[response[0]]=response[1]
        totals['queries']+=q['audit']['queries']
        totals['calls']+=q['audit']['calls']
    totals['videos']=len(tasks)
    assert totals['videos']==148 and totals['queries']==3506 and totals['calls']==14038 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=tasks,totals=totals,GT_open_attempts=0,
             seconds=perf_counter()-start,sources=dict(map(pin,(OUT/'answers.json',INPUT,OUT/'PROTOCOL.md')))))


def evaluate():
    start=perf_counter()
    comparisons=[('TARGET','BASE'),('RANDOM','BASE'),('TARGET','RANDOM'),
                 ('TARGET_FIXED','BASE_FIXED'),('RANDOM_FIXED','BASE_FIXED'),('TARGET_FIXED','RANDOM_FIXED')]
    root=OUT/'tracking'
    r=official.evaluate(root,methods=METHODS,expected_units=148,comparisons=comparisons,
                        aggregate_existing=(root/'official_receipts.json').exists())
    native=r['metrics']['native']
    means={m:float(np.mean([x[m]['HOTA'] for x in native.values()])) for m in METHODS}
    assert abs(means['BASE']-43.650825252083045)<1e-9 and abs(means['BASE_FIXED']-42.672957692712004)<1e-9
    gate=(means['TARGET']-means['BASE']>=.10 and means['TARGET']>means['RANDOM'] and
          means['TARGET_FIXED']>means['BASE_FIXED'] and all(native[d]['TARGET']['HOTA']>native[d]['BASE']['HOTA']
          for d in ('C2','C5')))
    write(OUT/'RESULT.json',dict(means=means,gate=gate,official=r,use=read(OUT/'answers.json'),
                       elapsed=perf_counter()-start,source=pin(root/'before_GT.json')))
    print('OFFICIAL',means,gate,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('launch','worker','generate','evaluate','contract'))
    cli.add_argument('slot',type=int,nargs='?')
    args=cli.parse_args()
    if args.phase=='worker':
        worker(args.slot)
    else:
        globals()[args.phase]()
