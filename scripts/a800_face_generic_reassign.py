"""Test the value of redirecting already-budgeted generic SportsMOT calls."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.active.query_entailment import SPORTS, describe, project, relations
from flex_uda.active.survival_gaze import Contradiction
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts.a800_face_identity_edge import (
    OUT as EDGE, EdgeGaze, INPUT, Reader, stream, student_features, pre_visual, configure_worker, admit,
)
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_scene_alias import context, OUT as ALIAS
from scripts.a800_face_scene_tracker_null import OUT as SCOPE
from scripts.a800_face_spatial_factor import adjusted, parse, student_probability
from scripts.a800_face_stream25 import CurrentFrameTeacher
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, PAIRS, atomic_json, cohort, file_sha, generation_guard, live_masks, read,
    seal_mask, subset_metadata, verify_predictions,
)

OUT=ALIAS.parent/'face_generic_reassign_20261201'
MODES=('KEEP','DROP','FIXED','FEEDBACK')
DIRECTIONS=('C3','C4')


def qualification(texts):
    scene,groups=context(texts)
    generic={i for i,t in enumerate(texts) if scene and describe(t) and describe(t)-SPORTS=={'player'}}
    return generic,[[i for i,_ in g] for g in groups]


def seed(v,f,slot):
    return int(sha256(f'0/{v}/{f}/{slot}'.encode()).hexdigest()[:8],16)


def prune(agent, retained, q, k):
    """The base comparison stores indices relative to the original physical batch."""
    slots={int(old):int(new) for new,old in enumerate(retained)}
    agent.tested=[(name,slots[a],slots[b],*rest)
                  for name,a,b,*rest in agent.tested if a in slots and b in slots]
    active=set(zip(q,k))
    agent.selected_pairs=[(i,a,b) for i,a,b in agent.selected_pairs if (i,a) in active and (i,b) in active]


class ReallocatedGaze(EdgeGaze):
    def __init__(self,*args,mode,video,**kwargs):
        super().__init__(*args,policy='RSI',**kwargs)
        self.mode=mode
        self.video=video
        self.generic,_=qualification(args[0])
        self.calibrator=Contradiction()
        self.calls={}
        self.seen_specific=set()
        self.trace_new=[]
        self.opps=0

    def alternative_addresses(self, source, available):
        return np.nonzero(available)

    def project_addresses(self, frame, q, k, tracks, probs, prediction):
        return q, k

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        q,k=self.project_addresses(frame,q,k,tracks,probs,prediction)
        self.routes={}
        self.proposed_generic=[int(i) for i in np.flatnonzero(np.isin(q,list(self.generic)))]
        if not self.proposed_generic or self.mode not in ('FIXED','FEEDBACK'):
            return q,k
        selected=set(zip(q,k))
        alternatives=np.ones_like(margin,dtype=bool)
        alternatives[list(self.generic)] = False
        for a,b in selected:
            alternatives[a,b]=False
        q_new,k_new=q.copy(),k.copy()
        base,_=pre_visual(self,margin,prediction)
        chance=np.where(base,expit(-margin.astype(float)),expit(margin.astype(float)))
        for slot in self.proposed_generic:
            rr,cc=self.alternative_addresses(q[slot],alternatives)
            if not len(rr):
                continue
            fresh=np.fromiter(((int(a),int(tracks[b])) not in self.seen_specific for a,b in zip(rr,cc,strict=True)),
                              bool,count=len(rr))
            val=chance[rr,cc]
            audit=self.opps%4==0
            if audit:
                j=np.random.RandomState(seed(self.video,frame,slot)).randint(len(rr))
            else:
                if self.mode=='FEEDBACK':
                    val=self.calibrator.chance(base[rr,cc],val)
                variance=sum(w*s.variance(x,rr,cc) for w,s,x in zip(mix,self.streams,crosses,strict=True))
                merit=val*np.sqrt(np.maximum(0,variance))
                j=np.lexsort((tracks[cc],rr,-merit,~fresh))[0]
            a,b=int(rr[j]),int(cc[j])
            q_new[slot],k_new[slot]=a,b
            self.opps+=1
            alternatives[a,b]=False
            self.routes[slot]=dict(frame=int(frame),slot=slot,audit=audit,old_q=int(q[slot]),old_id=int(tracks[k[slot]]),
                                   q=a,track=int(tracks[b]),base=bool(base[a,b]),risk=float(chance[a,b]),
                                   forecast=float(self.calibrator.chance(base[a,b],chance[a,b])))
        if not self.routes:
            return q,k

        # Keep positional comparisons only for the two originally requested identities.
        retained=[i for i in range(len(q)) if i not in self.routes]
        self.tested=[(name,a,b,*rest) for name,a,b,*rest in self.tested if a in retained and b in retained]
        active=set(zip(q_new,k_new))
        self.selected_pairs=[(a,b,c) for a,b,c in self.selected_pairs if (a,b) in active and (a,c) in active]
        self.pending=[]
        for row,j in zip(q_new,k_new,strict=True):
            key=(int(row),int(tracks[j]))
            previous=self.parents.prev.get(key[1])
            self.pending.append(dict(frame=int(frame),q=key[0],track=key[1],
                proposed=bool(previous[row]) if previous is not None else False,
                fresh=key not in self.parents.checked,parent_mean=float(self.parents.num[row]/self.parents.den[row])))
        return q_new,k_new

    def local_evidence(self,frame,tracks,q,k,y):
        ignore=self.mode=='DROP'
        filtered=np.flatnonzero(~np.isin(q,list(self.generic))) if ignore else np.arange(len(q))
        if ignore:
            prune(self,filtered,q[filtered],k[filtered])
            self.pending=[self.pending[i] for i in filtered]
        state=self.comparisons
        if state.pending is not None and state.pending['key'][0] in self.generic:
            if ignore or any(self.routes[i]['old_q']==state.pending['key'][0] for i in self.routes):
                state.pending=None
                state.cancelled+=1
        for i,entry in self.routes.items():
            p=float(y[i])
            if entry['audit']:
                self.calibrator.observe(entry['base'],entry['risk'],p)
            self.trace_new.append(dict(entry,answer=p))
        for i in filtered:
            a,tr=int(q[i]),int(tracks[k[i]])
            self.calls.setdefault((a,tr),[]).append((int(frame),float(y[i])))
            if a not in self.generic:
                self.seen_specific.add((a,tr))
        return super().local_evidence(frame,tracks,q[filtered],k[filtered],y[filtered])


class MeteredTeacher(CurrentFrameTeacher):
    def start(self):
        self.batches=[]
        self.usage=Counter()

    def ask(self,spec,requests):
        t0=perf_counter()
        ans=super().ask(spec,requests)
        self.usage.update(wall=perf_counter()-t0,forward=ans[0]['batch_forward_seconds'],
                          tokens=sum(x['visual_tokens'] for x in ans),calls=len(ans),batches=1)
        self.usage['peak']=max(self.usage['peak'],ans[0]['allocated_peak_bytes'])
        return ans


def strict_mask(base,raw,obs,boxes,width,texts):
    """The registered spatial factor followed by STRICT from the same arguments."""
    parsed=[parse(t) for t in texts]
    ids=np.flatnonzero([a is not None for a in parsed])
    factored=base.copy()
    if len(ids):
        loc=[parsed[i] for i in ids]
        opposite={j:[i for i,(s,k,n) in enumerate(loc) if s!=side and n==neutral]
                  for j,(side,kind,neutral) in enumerate(loc)}
        opposite={j:p for j,p in opposite.items() if p}
        for ix in by_frame(obs).values():
            cell=np.ix_(ids,ix)
            x=np.clip((boxes[ix,0]+boxes[ix,2]/2)/width,.05,.95)
            z=np.where(np.array([a[0]=='right' for a in loc])[:,None],x[None,:],1-x[None,:])
            _,new=adjusted(student_probability(factored[cell],expit(raw[cell].astype(float))),z,opposite)
            factored[cell]=np.where(new==.5,factored[cell],new>.5)
    _,edges=relations(texts,strict=True)
    result=project(student_probability(factored,expit(raw.astype(float))),edges)
    return np.where(result==.5,factored,result>.5)


def outputs(c,learned,gaze,md,limit=None):
    target,v=c['target'],c['evaluated_video']
    group=md['videos'][v]
    o=np.asarray(group['observations'])
    rows=[q for q in metadata(target)['episodes'] if q['video_id']==v]
    raw=margin_bank(target,PAIRS[c['pair']][0])
    margin=np.stack([raw[q['start']:q['stop']] for q in rows])
    boxes=np.array([x.split(',')[2:6] for x in group['lines']],float)
    select=np.ones(len(o),bool) if limit is None else o[:,0]<=limit
    o,margin,boxes=o[select],margin[:,select],boxes[select]
    text_file=Path(c['temporal_queries'])
    assert file_sha(text_file)==c['temporal_queries_sha256']
    queries=read(text_file)['queries']
    assert [r['query_id'] for r in queries]==[r['expression_id'] for r in rows]
    texts=[q['query_text'] for q in queries]
    base=strict_mask(learned[:,select],margin,o,boxes,group['width'],texts)
    indices={}
    for tr in np.unique(o[:,1]):
        ix=np.flatnonzero(o[:,1]==tr)
        indices[tr]=ix[np.argsort(o[ix,0])]
    actual,protect=live_masks(base,o,gaze.calls,indices)
    hold=actual['LAST']
    scope=hold.copy()
    generic,groups=qualification(texts)
    for members in groups:
        m=np.asarray(members,int)
        scope[m]=np.where(protect[m],hold[m],hold[m].any(0))
    for q in generic:
        scope[q]=np.where(protect[q],hold[q],True)
    np.testing.assert_array_equal(scope[protect],hold[protect])
    return dict(STRICT=base,HOLD=hold,SCOPE=scope)


def run(c,mode,teacher,*,work_root=OUT,ranker=ReallocatedGaze,readout=None):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    root=work_root/mode/d/v
    save=root/'sealed.json'
    if save.exists():
        old=read(save)
        assert not old['gt'] and file_sha(root/'actions.json')==old['files']['actions.json']
        return str(root),file_sha(save)
    root.mkdir(parents=True,exist_ok=True)
    student_features(c)
    original=EDGE/'RSI'/d/v
    pin=read(original/'sealed.json')
    f=original/'actions.json'
    assert not pin['GT_open_attempts'] and file_sha(f)==pin['files']['actions.json']
    reference=read(f)
    clock=[a['frame_id'] for a in reference]
    paths=[]
    def factory(*args):
        g=ranker(*args,reader=Reader(c),dest=root,mode=mode,video=v)
        paths.append(g)
        return g
    def run_stream(active,extras,journal=None,cutoff=None):
        return stream(c,active,root,ranker_class=factory,journal=journal,cutoff=cutoff,
            feature_root=INPUT/'student'/d,extra_readouts=extras,external_budget=False)
    md=subset_metadata(c['target'],v)
    if mode=='KEEP':
        replay={}
        run_stream(None,replay,journal=reference)
        original_predictions=outputs(c,replay['LEARNED']>0,paths[-1],md)
        evidence=PRIOR/'live'/d/v
        np.testing.assert_array_equal(original_predictions['HOLD'],mask_from_seal(evidence/'LAST',md))
        candidate=SCOPE/'units'/d/v
        control=next(t for t in read(candidate/'sealed.json')['tasks'] if t['method']=='MOT_PROTECT')
        np.testing.assert_array_equal(original_predictions['SCOPE'],mask_from_seal(Path(control['folder']),md))
        assert not guard
    teacher.start()
    values={}
    t0=perf_counter()
    _,actions,stats=run_stream(teacher,values)
    assert [a['frame_id'] for a in actions]==clock and len(actions)==stats['actual_calls']==teacher.usage['calls']
    assert all(max(a['causal_frames'])<=a['frame_id'] and not a['cache_hit'] for a in actions)
    fresh=None
    if mode=='KEEP':
        keys=[i for i,(a,b) in enumerate(zip(actions,reference,strict=True)) if a['key']!=b['key']]
        view=('frame_id','query_id','track_id','view')
        address=[i for i,(a,b) in enumerate(zip(actions,reference,strict=True))
                 if any(a[k]!=b[k] for k in view)]
        equal=[abs(a['probability']-b['probability']) for a,b in zip(actions,reference,strict=True)
               if a['key']==b['key']]
        fresh=dict(key_differences=len(keys),address_differences=len(address),
                   first_key=keys[0] if keys else None,first_address=address[0] if address else None,
                   max_probability_delta_at_equal_key=max(equal,default=0.))
    g=paths[-1]
    results=outputs(c,values['LEARNED']>0,g,md) if readout is None else readout(c,values,g,md)
    if fresh is not None:
        fresh['changes']={m:int((results[m]!=original_predictions[m]).sum()) for m in ('HOLD','SCOPE')}
    wall=perf_counter()-t0
    o=np.asarray(md['videos'][v]['observations'])
    cut=(int(o[:,0].min())+int(o[:,0].max()))//2
    short={}
    run_stream(None,short,journal=actions,cutoff=cut)
    shortened=(outputs(c,short['LEARNED']>0,paths[-1],md,limit=cut) if readout is None else
               readout(c,short,paths[-1],md,limit=cut))
    for bit in results:
        np.testing.assert_array_equal(results[bit][:,o[:,0]<=cut],shortened[bit])
    assert paths[-1].trace_new==[r for r in g.trace_new if r['frame']<=cut]
    tasks=[]
    for name in results:
        if name=='STRICT':
            continue
        dst=root/name
        m=mode+'_'+name
        seal_mask(dst,md,results[name].ravel(),target=c['target'],model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dst)
        tasks.append(dict(pair=d,video=v,method=m,folder=str(dst)))
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    paid_generic=sum(ids[a['query_id']] in g.generic for a in actions)
    for name,data in [('actions.json',actions),('routes.json',g.trace_new),('batches.json',teacher.batches)]:
        atomic_json(root/name,data)
    assert not guard
    atomic_json(save,dict(gt=len(guard),wall=wall,cost=teacher.usage,old=file_sha(f),fresh=fresh,
              retained=sum(map(len,g.calls.values())),generic=paid_generic,replaced=len(g.trace_new),
              virtual=getattr(g,'virtual_count',0),
              files={n:file_sha(root/n) for n in ('actions.json','routes.json','batches.json')},tasks=tasks,
              pins={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    print(mode,d,v,len(actions),paid_generic,len(g.trace_new),round(wall,3),flush=True)
    return str(root),file_sha(save)


def work(args):
    import torch
    configure_worker()
    torch.cuda.set_per_process_memory_fraction(.16)
    p=read(args.plan)
    records={}
    teacher=MeteredTeacher(OUT/f'{args.stage}_{args.slot}.sqlite')
    for c,m in p['shards'][args.slot]:
        loc,sha=run(c,m,teacher)
        records[loc]=sha
    status=teacher.client.backend.seal_frozen() if teacher.client is not None else None
    if teacher.client:
        teacher.client.close()
    if status is not None:
        assert status['frozen_parameters_unchanged']
    atomic_json(OUT/f'{args.stage}_{args.slot}.json',dict(records=records,weight=status))


def contract():
    texts=['basketball player','player','basketball player wearing blue','blue basketball player',
           'person','goalie']
    generic,group=qualification(texts)
    assert generic=={0,1} and group==[[0,1]]
    assert qualification(['player','football player','basketball'])[0]==set()
    class Stub:
        tested=[((0,4,3),1,2,.25,.5),((2,4,3),0,1,.25,.5)]
        selected_pairs=[(0,3,4),(2,3,4)]
    st=Stub()
    prune(st,np.array([1,2]),[0,0],[4,3])
    assert st.tested==[((0,4,3),0,1,.25,.5)] and st.selected_pairs==[(0,3,4)]
    print('generic scope, incompatible scenes and deletion-safe comparison indices: PASS',flush=True)


def launch():
    guard=generation_guard()
    contract()
    OUT.mkdir(parents=True,exist_ok=True)
    panel=[c for c in cohort('full') if c['pair'] in DIRECTIONS]
    smoke=[min((c for c in panel if c['pair']==p),key=lambda c:c['evaluated_video']) for p in DIRECTIONS]
    all_units={}
    for stage,group in (('smoke',smoke),('remaining',[c for c in panel if c not in smoke])):
        plan=OUT/(stage+'_plan.json')
        if plan.exists():
            p=read(plan)
        else:
            cards,snapshot=admit()
            assert cards
            shards=[[] for g in cards]
            cost=np.zeros(len(shards))
            for c,m in sorted(((c,m) for c in group for m in MODES),key=lambda x:-x[0]['logical_budget']):
                k=int(cost.argmin())
                shards[k].append((c,m))
                cost[k]+=c['logical_budget']
            p=dict(gpus=cards,shards=shards,snapshot=snapshot)
            atomic_json(plan,p)
        slots=[i for i,g in enumerate(p['shards']) if g]
        def worker(i):
            if (OUT/f'{stage}_{i}.json').exists():
                return
            with (OUT/f'{stage}_{i}.log').open('a') as log:
                subprocess.run([sys.executable,'-m','scripts.a800_face_generic_reassign','worker','--stage',stage,
                                '--slot',str(i),'--plan',str(plan)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=p['gpus'][i]),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(slots)) as ex:
            list(ex.map(worker,slots))
        for i in slots:
            rec=read(OUT/f'{stage}_{i}.json')
            all_units.update(rec['records'])
        print(stage,len(all_units),flush=True)
    assert len(all_units)==360 and not guard
    tasks=[]
    book=defaultdict(dict)
    for f,h in all_units.items():
        loc=Path(f)
        assert file_sha(loc/'sealed.json')==h
        v=read(loc/'sealed.json')
        assert not v['gt'] and all(file_sha(loc/n)==h for n,h in v['files'].items())
        actions=read(loc/'actions.json')
        book[(loc.parent.name,loc.name)][loc.parent.parent.name]=[a['frame_id'] for a in actions]
        tasks+=v['tasks']
    assert all(len(v)==4 and all(x==v['KEEP'] for x in v.values()) for v in book.values())
    assert sum(len(v['KEEP']) for v in book.values())==1816
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=all_units,tasks=tasks,panel=90,total_calls=7264))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('contract','launch','official','worker'))
    p.add_argument('--plan',type=Path)
    p.add_argument('--stage')
    p.add_argument('--slot',type=int)
    a=p.parse_args()
    if a.mode=='worker':
        work(a)
    elif a.mode=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[a.mode]()
