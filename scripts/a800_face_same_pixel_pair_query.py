"""Create same-query pairs by changing only a paid slot's text."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from flex_uda.teacher.peripheral_foveal_views import (
    EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, classify_semantic_cortical_route,
)
import a800_face_live_pair_boundary as live

OUT=Path('/dev/shm/face_same_pixel_pair_query_20261204')
read,write,pin,verify,sha=live.read,live.write,live.pin,live.verify,live.sha
gaze,old,main,official,pair=live.gaze,live.old,live.main,live.official,live.pair
METHODS=(*live.METHODS,'BASE_AT_TARGET','TARGET_OWN_FIXED')
INVENTORY=live.OUT/'SLOT_INVENTORY.json'


def opportunities(b,g,pc,q,k,tracks,classes,views,recent):
    """Return each donor and compatible anchors; compute priority only from the prefix."""
    occupied=set(zip(q,k,strict=True))
    out=[]
    for source,x in enumerate(q):
        kx=k[source]
        candidates=[]
        for anchor,a in enumerate(q):
            ka=k[anchor]
            if a==x or ka==kx or classes[ka]!=classes[kx] or views[anchor]!=views[source]:
                continue
            if (a,kx) in occupied or (a,tracks[kx]) in recent:
                continue
            frame=np.flatnonzero(classes==classes[ka])
            order=frame[np.lexsort((tracks[frame],-(b[a,frame]+g[a,frame])))]
            ranks={j:m for m,j in enumerate(order)}
            size=int(np.clip(np.count_nonzero(pc[a,frame]>.5),1,len(frame)-1))
            r1,r2=ranks[ka],ranks[kx]
            crosses=(r1<size)!=(r2<size)
            gap=abs(r1+.5-size)+abs(r2+.5-size)
            confidence=4*pc[x,kx]*(1-pc[x,kx])
            candidates.append(dict(anchor=anchor,query=int(a),anchor_rank=r1,donor_rank=r2,
                                   cutoff=size,crosses=bool(crosses),priority=(gap,float(confidence),source,anchor)))
        if any(v['crosses'] for v in candidates):
            out.append((source,candidates))
    return sorted(out,key=lambda row:min(x['priority'] for x in row[1] if x['crosses']))


def contract():
    q=np.array([0,1])
    k=np.array([0,1])
    ids=np.array([8,11,24])
    b=np.array([[3.,1.,0.],[1.,0.,2.]])
    pc=np.array([[.6,.3,.1],[.2,.3,.8]])
    geo=np.zeros_like(b)
    kinds=np.ones(3,int)
    pick=opportunities(b,geo,pc,q,k,ids,kinds,['M','M'],set())
    assert len(pick)==1 and pick[0][0]==1 and pick[0][1][0]['query']==0
    assert not opportunities(b,geo,pc,q,k,ids,kinds,['M','N'],set())
    assert not opportunities(b,geo,pc,q,k,ids,kinds,['M','M'],{(0,11)})
    assert not opportunities(b,geo,pc,q,k,ids,np.array([1,2,2]),['M','M'],set())
    assert not opportunities(b,geo,pc,q,np.array([0,0]),ids,kinds,['M','M'],set())
    assert not opportunities(b,geo,pc,np.zeros(2,int),k,ids,kinds,['M','M'],set())
    print('PASS same-track price candidates, true paired boundary, no duplicates, route and recency',flush=True)


@lru_cache(maxsize=None)
def view_route(text,view):
    return classify_semantic_cortical_route(text,view)[0]


class Broker(live.Broker):
    def language(self, prepared):
        _,im,prompt,_=prepared
        processor=self.client.backend.processor
        dialogue=[dict(role='user',content=[*[dict(type='image',image=x) for x in im],
                                            dict(type='text',text=prompt)])]
        raw=processor.apply_chat_template(dialogue,tokenize=False,add_generation_prompt=True)
        return len(processor.tokenizer(raw,add_special_tokens=False)['input_ids'])

    def decide(self,t,options):
        existing=self.clock[t]
        all_valid=[]
        for slot,pool in options:
            request=existing[slot]
            self.stats['candidate_slots']+=1
            origin=self.prepare(request)
            if origin[0]!=request['key']:
                self.stats['old_digest_mismatch']+=1
                continue
            image=origin[3]['input']['visual']
            bound=self.language(origin)
            available=[]
            for candidate in pool:
                anchor=existing[candidate['anchor']]
                if view_route(request['query_text'],request['view'])!=view_route(anchor['query_text'],anchor['view']):
                    self.stats['route_rejected']+=1
                    continue
                new=dict(request,query_id=anchor['query_id'],query_text=anchor['query_text'],view=anchor['view'])
                built=self.prepare(new)
                if built[3]['input']['visual']!=image or built[3]['clip']['causal_frames']!=origin[3]['clip']['causal_frames']:
                    self.stats['image_rejected']+=1
                    continue
                cost=self.language(built)
                if cost>bound:
                    self.stats['language_rejected']+=1
                    continue
                available.append((candidate,new,cost))
            admissible=[x for x in available if x[0]['crosses']]
            if not admissible:
                self.stats['slot_without_replacement']+=1
                continue
            by_priority=min(admissible,key=lambda x:x[0]['priority'])
            all_valid.append((by_priority[0]['priority'],slot,request,image,bound,by_priority,available))
        if not all_valid:
            return None
        _,slot,original,digest,bound,target,pool=min(all_valid,key=lambda x:x[0])
        meta,new,n_languages=target
        key=f"{self.case['pair']}/{self.case['evaluated_video']}/{t}/{slot}/"
        alt,random,random_n=min(pool,key=lambda x:sha256((key+x[1]['query_id']).encode()).digest())
        self.plans[t]=dict(slot=slot,anchor=meta['anchor'],query=meta['query'],old=int(original['track_id']),
             old_query=original['query_id'],target=new,random=random,random_anchor=alt['anchor'],
             anchor_track=int(existing[meta['anchor']]['track_id']),random_anchor_track=int(existing[alt['anchor']]['track_id']),
             ranks=[meta['anchor_rank'],meta['donor_rank'],meta['cutoff']],vision_sha=digest,
             price_probe=dict(old=bound,target=n_languages,random=random_n),pool_size=len(pool),
             matching_random=bool(new['query_id']==random['query_id']))
        return slot,meta['query']

    def ask(self,spec,requests):
        frame=requests[0]['frame_id']
        answer=super().ask(spec,requests)
        if frame in self.events:
            seen=self.events[frame]
            slot=seen['slot']
            measured=seen['measured']
            assert measured['TARGET'][slot]['language']<=measured['CONTROL'][slot]['language']
            assert measured['RANDOM'][slot]['language']<=measured['CONTROL'][slot]['language']
            assert measured['CONTROL'][slot]['causal_frames']==measured['TARGET'][slot]['causal_frames']
            assert measured['CONTROL'][slot]['causal_frames']==measured['RANDOM'][slot]['causal_frames']
        return answer


class Ranker(live.Readout):
    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=live.tape_runner.SlotRanker.choose(
            self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if self.broker is None or len(q)<2:
            return q,k
        cols=self.frame_columns[frame]
        recent={key for key,t in self.last_answer.items() if frame-t<=2*self.fps}
        opts=opportunities(self.before[0]+self.before[1],self.geometry[:,cols],prediction,q,k,tracks,
                           self.kind[cols],[a['view'] for a in self.clock[frame]],recent)
        self.broker.prepared.clear()
        proposal=self.broker.decide(frame,opts)
        self.broker.prepared.clear()
        if proposal is None:
            return q,k
        slot,a=proposal
        withdrawn=q[slot]
        q[slot]=a
        self.tested=[(n,j,l,*x) for n,j,l,*x in self.tested if slot not in (j,l)]
        self.selected_pairs=[(a0,j,l) for a0,j,l in self.selected_pairs if a0!=withdrawn or k[slot] not in (j,l)]
        self.routes.pop(slot,None)
        track=int(tracks[k[slot]])
        earlier=self.parents.prev.get(track)
        self.pending[slot]=dict(frame=int(frame),q=a,track=track,
            proposed=bool(earlier[a]) if earlier is not None else False,
            fresh=(a,track) not in self.parents.checked,parent_mean=float(self.parents.num[a]/self.parents.den[a]))
        return q,k


@lru_cache(maxsize=1)
def jobs():
    rows,_=old.scope(False)
    paths=read(INVENTORY)
    assert not paths['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in paths['sources'].items())
    index={}
    for item in read(live.INPUT)['units'].items():
        u=verify(item)
        index[u['key']]=(item,u)
    return {old.identify(x):x for x in rows},paths['units'],index


def source_geometry(previous,tape,control):
    anchor=verify(previous['audit']['source'])
    assert anchor['source']==tape and anchor['control']==control
    f,h=anchor['capture']
    assert sha(Path(f))==h
    return np.asarray(np.load(f,mmap_mode='r')[-1])


def trial(job,client,engineering):
    guard=gaze.generation_guard()
    start=perf_counter()
    u,tape,control,_=job
    c=u['case']
    d,v,target=c['pair'],c['evaluated_video'],c['target']
    key=f'{d}/{v}'
    folder=OUT/'runs'/key
    end=folder/'trial.json'
    if end.exists():
        assert verify(pin(end))['tape']==tape and not guard
        return pin(end)
    folder.mkdir(parents=True,exist_ok=True)
    Ranker.schur_device='cuda' if target=='KITTI-V2' else 'cpu'
    live.Readout=Ranker
    p,prior=jobs()[2][key]
    action=verify(tape)
    book=verify((action['book'],action['answers_sha']))
    md=gaze.subset_metadata(target,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    types=main.typed_candidates(bank)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    boxes=np.asarray([x.split(',')[2:6] for x in bank['lines']],float)
    g=source_geometry(prior,tape,control)
    p_task=prior['tasks']['P_NATIVE']
    s_task=prior['tasks']['LOCAL_AT_P']
    B=official.fair.source_mask(p_task,prior['pins']['P_NATIVE'],md)
    F=official.fair.source_mask(s_task,prior['pins']['LOCAL_AT_P'],md)

    def fit(ledger,name,broker=None,through=None):
        return live.run_tape(c,ledger,md,obs,g,types,folder/name,broker=broker,through=through)

    broker=Broker(client,c,obs,boxes,book)
    targetbits,tscore,tbook,astat=fit(book,'live',broker)
    changes=broker.events
    assert len(tbook)==len(broker.random_book)==len(book)
    by_slot={}
    cursor=0
    for frame,rows in broker.clock.items():
        if frame in changes:
            by_slot[cursor+changes[frame]['slot']]=changes[frame]
        cursor+=len(rows)
    assert cursor==len(book) and len(by_slot)==len(changes)
    for i,b in enumerate(book):
        for method,t in (('target',tbook[i]),('random',broker.random_book[i])):
            if i in by_slot:
                assert live.address(t)==live.address(by_slot[i][method])
                assert t['track_id']==b['track_id'] and t['frame_id']==b['frame_id'] and t['view']==b['view']
                assert t['query_id']!=b['query_id']
            else:
                assert live.address(b)==live.address(t) and b['probability']==t['probability']
    basescore=None
    fit_costs=[]
    if engineering or changes:
        old_bits,basescore,_,t=fit(book,'base')
        np.testing.assert_array_equal(old_bits,B)
        np.testing.assert_array_equal(pair.project(basescore,B,obs),F)
        fit_costs.append(t)
    if changes:
        random,rscore,_,tr=fit(broker.random_book,'random')
        ft=pair.project(tscore,B,obs)
        fr=pair.project(rscore,B,obs)
        bf=pair.project(basescore,targetbits,obs)
        tn=pair.project(tscore,targetbits,obs)
        fit_costs.append(tr)
    else:
        np.testing.assert_array_equal(targetbits,B)
        np.testing.assert_array_equal(pair.project(tscore,B,obs),F)
        random,rscore,ft,fr,bf,tn=B,tscore,F,F,F,F

    # Real pilot and changed units retain independent truncated-prefix evidence.
    if engineering or changes:
        cut=int((obs[:,0].min()+obs[:,0].max())//2)
        keep=obs[:,0]<=cut
        rows=[(tbook,'target_prefix',targetbits,tscore)]
        if changes:
            rows.append((broker.random_book,'random_prefix',random,rscore))
        if engineering:
            rows.append((book,'base_prefix',B,basescore))
        for values,name,expected,order in rows:
            prefix,rank,_,_=fit(values,name,through=cut)
            np.testing.assert_array_equal(prefix,expected[:,keep])
            np.testing.assert_array_equal(rank[:,keep],order[:,keep])

    tasks={'BASE':p_task,'BASE_FIXED':s_task}
    doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=prior['pins']['P_NATIVE'])
    for label,mask,ref,original in (('TARGET',targetbits,p_task,B),('RANDOM',random,p_task,B),
             ('TARGET_FIXED',ft,s_task,F),('RANDOM_FIXED',fr,s_task,F),
             ('BASE_AT_TARGET',bf,s_task,F),('TARGET_OWN_FIXED',tn,s_task,F)):
        fit_folder=OUT/'tracking'/'predictions'/key/label
        tasks[label]=ref if np.array_equal(mask,original) else official.compact.save_mask(
                                              fit_folder,md,mask.ravel(),doc,label,ref)
    write(folder/'events.json',changes)
    records={}
    if changes:
        for mode,ledger in (('TARGET',tbook),('RANDOM',broker.random_book)):
            o=folder/(mode+'_book.json')
            write(o,ledger)
            records[mode]=pin(o)
    assert not guard and client.backend.weight_sha==EXPECTED_WEIGHT_SHA
    client.backend.check_versions()
    masks=official.seal(OUT/'tracking'/'units'/key,dict(key=key,tasks=tasks,audit=dict(
       source=p,tape=tape,queries=len(md['episodes']),calls=len(book),events=pin(folder/'events.json'),
       costs=broker.cost,checks=broker.stats,positions=len(changes),
       no_diff_random=sum(z['matching_random'] for z in changes.values()),
       replay=[astat,*fit_costs],wall=perf_counter()-start,peak=torch.cuda.max_memory_allocated()/(1<<30),
       control_drift=max(broker.max_errors,default=0.),prefix=bool(changes or engineering),
       engineering=engineering,replay_books=records)))
    write(end,dict(key=key,evaluated=masks,tape=tape,GT_open_attempts=0,expect_sha=EXPECTED_WEIGHT_SHA))
    print('MEASURED',key,len(changes),dict(broker.stats),flush=True)
    return pin(end)


def worker(slot,wave):
    from scripts.a800_face_causal_pareto_kd import configure

    configure()
    assert torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info()
    assert free>=total*.20+10*(1<<30), (slot,free,total)
    torch.cuda.set_per_process_memory_fraction(.20)
    admission=read(OUT/f'admission_{wave}.json')
    rows,_,_=jobs()
    client=PeripheralFovealTeacher(live.ROOT,[],OUT/f'worker_{wave}_{slot}.sqlite',pf_mode='FACE_V6')
    results={k:trial(rows[k],client,wave=='pilot') for k in admission['shards'][str(slot)]}
    model=client.close()
    assert not model['cache_hits'] and model['backend_unmodified'] and model['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{wave}_{slot}.json',dict(results=results,model=model,GT_open_attempts=0))


def launch(wave):
    contract()
    start=perf_counter()
    rows,inventory,_=jobs()
    smoke=set(live.pilot_scope())
    if wave=='pilot':
        requested=smoke
    else:
        assert set(read(OUT/'pilot_engineering.json')['units'])==smoke
        requested={k for k,x in inventory.items() if x.get('pairs_different_query',0)} - smoke
    gpu_rows=subprocess.check_output([
        'nvidia-smi','--query-gpu=index,memory.total,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits',
    ],text=True)
    memory={}
    cards=[]
    for row in gpu_rows.splitlines():
        card,total,free,busy=map(int,row.split(','))
        memory[card]=dict(total_mib=total,free_mib=free,utilization=busy)
        if free>=total*.20+10*1024:
            cards.append(card)
    assert cards
    shards={str(k):[] for k in cards}
    charges=Counter()
    weights={k:verify(rows[k][1])['calls'] for k in requested}
    for k in sorted(requested,key=lambda k:(-weights[k],k)):
        select=min(shards,key=lambda i:(charges[i],int(i)))
        shards[select].append(k)
        charges[select]+=weights[k]
    admission=OUT/f'admission_{wave}.json'
    write(admission,dict(shards=shards,memory=memory,worker_memory_fraction=.20,sources=dict(map(pin,(live.INPUT,INVENTORY,OUT/'PROTOCOL.md'))),GT_open_attempts=0))

    def call(gpu):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID')
        log=OUT/f'{wave}_{gpu}.log'
        with log.open('w') as s:
            subprocess.run([sys.executable,__file__,'worker',wave,gpu],env=env,stdout=s,stderr=subprocess.STDOUT,check=True)
        return verify(pin(OUT/f'worker_{wave}_{gpu}.json'))['results']

    with ThreadPoolExecutor(len(shards)) as pool:
        found=dict(x for batch in pool.map(call,[g for g,v in shards.items() if v]) for x in batch.items())
    assert set(found)==requested
    path=OUT/('pilot_engineering.json' if wave=='pilot' else 'full_engineering.json')
    write(path,dict(units=found,wall=perf_counter()-start,GT_open_attempts=0,source=pin(admission)))
    print('ENGINEERING SEALED',wave,len(found),flush=True)


def generate():
    start=perf_counter()
    guard=gaze.generation_guard()
    rows,_,index=jobs()
    pilot=OUT/'pilot_engineering.json'
    full=OUT/'full_engineering.json'
    measured={**read(pilot)['units'],**read(full)['units']}
    totals=Counter()
    units={}
    for key in sorted(rows):
        prior=verify(index[key][0])
        if key in measured:
            result=verify(measured[key])
            stamp=result['evaluated']
        else:
            b,s=prior['tasks']['P_NATIVE'],prior['tasks']['LOCAL_AT_P']
            tasks={name:(b if name in ('BASE','TARGET','RANDOM') else s) for name in METHODS}
            stamp=official.seal(OUT/'tracking'/'units'/key,dict(key=key,tasks=tasks,audit=dict(
                queries=prior['audit']['queries'],calls=prior['audit']['calls'],positions=0,costs={})))
        d=verify(stamp)
        units[stamp[0]]=stamp[1]
        totals.update(queries=d['audit']['queries'],calls=d['audit']['calls'],positions=d['audit']['positions'])
    totals.update(videos=len(units),live_units=len(measured))
    assert totals['videos']==148 and totals['queries']==3506 and totals['calls']==14038 and not guard
    before=OUT/'tracking'/'before_GT.json'
    write(before,dict(units=units,totals=totals,GT_open_attempts=0,seconds=perf_counter()-start,
                 sources=dict(map(pin,(pilot,full,live.INPUT,OUT/'PROTOCOL.md',Path(__file__))))))
    print('SEALED',dict(totals),flush=True)


def evaluate():
    out=OUT/'tracking'
    edges=[('TARGET','BASE'),('TARGET','RANDOM'),('TARGET_FIXED','BASE_FIXED'),
           ('TARGET_FIXED','RANDOM_FIXED'),('TARGET_OWN_FIXED','BASE_AT_TARGET')]
    result=official.evaluate(out,methods=METHODS,expected_units=148,comparisons=edges,
                             aggregate_existing=(out/'official_receipts.json').exists())
    by=result['metrics']['native']
    mean={m:float(np.mean([x[m]['HOTA'] for x in by.values()])) for m in METHODS}
    assert abs(mean['BASE']-43.650825252083045)<1e-9 and abs(mean['BASE_FIXED']-42.672957692712004)<1e-9
    flags=dict(macro_native=mean['TARGET']-mean['BASE']>=.10,
               sports=any(by[d]['TARGET']['HOTA']>by[d]['BASE']['HOTA'] for d in ('C3','C4')),
               dance=all(by[d]['TARGET']['HOTA']>=by[d]['BASE']['HOTA'] for d in ('C1','C6')),
               at_old=mean['TARGET_FIXED']>max(mean['BASE_FIXED'],mean['RANDOM_FIXED']),
               at_target=mean['TARGET_OWN_FIXED']>mean['BASE_AT_TARGET'])
    write(OUT/'RESULT.json',dict(means=mean,passes=flags,gate=all(flags.values()),official=result,
                    sources=dict(map(pin,(out/'before_GT.json',out/'official_receipts.json')))))
    print('OFFICIAL',mean,flags,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('contract','launch','worker','generate','evaluate'))
    p.add_argument('wave',nargs='?', choices=('pilot','full'))
    p.add_argument('gpu',nargs='?')
    a=p.parse_args()
    if a.stage=='worker':
        worker(a.gpu,a.wave)
    elif a.stage=='launch':
        launch(a.wave)
    else:
        globals()[a.stage]()
