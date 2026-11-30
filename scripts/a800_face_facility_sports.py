"""Test cross-expression coverage with genuinely interactive current-frame observations."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse
import json
import time
import numpy as np
from scipy.special import expit
from flex_uda.active.conditional_query_transfer import VerifiedGaze
from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from flex_uda.active.foveated_closed_form_core import build_v4_signed_query_kernel
from scripts.a800_face_expression_facility import Coverage
from scripts.a800_face_identity_witness import source,cohort
from scripts.a800_face_conditional_transfer import (PAIRS,KD,FEATURES,V6,PUBLIC,cases,atomic_json,file_sha,read,
    generation_guard,CurrentFrameTeacher,configure_worker,subset_metadata,stream,seal_mask,verify_predictions)
from scripts.a800_face_stream25_counts import CONTROLS

ROOT=V6.parent/'face_facility_sports_20261201'
ARMS=('NO_TRANSFER','FACILITY','RECURSIVE')


def sample():
    items=[c for c in cases() if c['target']=='SportsMOT']
    v0={c['evaluated_video'] for c in cohort() if c['target']=='SportsMOT'}
    parents={v.rsplit('_c',1)[0] for v in v0}
    assert len(v0)==2 and len(parents)==1
    others=defaultdict(set)
    for c in items:
        v=c['evaluated_video']; parent=v.rsplit('_c',1)[0]
        if parent not in parents:others[parent].add(v)
    ordered=sorted(others)
    extra={min(others[ordered[i]]) for i in np.linspace(0,len(ordered)-1,4).round().astype(int)}
    assert len(extra)==4
    return [c for c in items if c['evaluated_video'] in v0|extra],v0


class FacilityGaze(VerifiedGaze):
    appearance_for_frame=FastBalancedGaze.appearance_for_frame

    def __init__(self,texts,pcd,cap,arm):
        super().__init__(texts,pcd,cap,device='cpu')
        self.cover=Coverage(build_v4_signed_query_kernel(texts,pcd)[0])
        self.arm=arm
        self.switched=0

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        proposed=self.cover.nominate(expit(margin),tracks,list(zip(q[:-1],k[:-1])))[self.arm]
        chosen=(proposed[0],int(np.flatnonzero(tracks==proposed[1])[0]))
        if chosen!=(q[-1],k[-1]):
            self.switched+=1
            q,k=q.copy(),k.copy()
            q[-1],k[-1]=chosen
            retained=set(zip(q,k))
            self.selected_pairs=[(i,j,l) for i,j,l in self.selected_pairs if (i,j) in retained and (i,l) in retained]
        return q,k

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        super().check_evidence(frame,tracks,q,k,margin,prediction,y)
        self.cover.update(expit(margin),tracks,list(zip(q,k,y)))


def contract():
    def run(n,arm):
        rng=np.random.RandomState(7)
        r=FacilityGaze(['a player','blue player','a red player'],rng.rand(3,6,8),None,arm)
        out=[]
        req=[]
        for t in range(n):
            ids=np.arange(5)+2*t
            def observe(q,k):
                assert len(set(zip(q,k)))==len(q)
                req.append([t,list(q),list(k)])
                return ((q+k+t)%4)/3
            out.append(r.step(t+1,ids,rng.rand(5,4),rng.rand(5,768),np.ones(5,bool),rng.randn(3,5),observe))
        return out,req
    for arm in ARMS:
        full,req=run(16,arm); cut,short=run(9,arm)
        assert short==[row for row in req if row[0]<9]
        assert all(np.array_equal(a,b) for a,b in zip(cut,full))
    print('PASS all policies invariant to future, no repeated questions in a batch')


def one(c,arm,teacher,guard):
    p,v=c['pair'],c['evaluated_video']
    dest=ROOT/arm/p/v
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'sealed.json').is_file():
        verify_predictions(dest)
        return
    prior=read(source(c)/'sealed.json')
    holder=[]
    def new(*args):
        r=FacilityGaze(*args,arm)
        holder.append(r)
        return r
    teacher.batches=[]
    start=time.perf_counter()
    s,answers,stats=stream(c,teacher,dest,ranker_class=new,external_budget=False,feature_root=FEATURES)
    elapsed=time.perf_counter()-start
    assert len(answers)==prior['calls']==stats['actual_calls']
    assert [r['key'] for r in answers]==[k for a in teacher.batches for k in a['keys']]
    assert all(not r['cache_hit'] and max(r['causal_frames'])<=r['frame_id'] for r in answers) and not guard
    (dest/'answers.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in answers))
    atomic_json(dest/'batches.json',teacher.batches)
    seal_mask(dest,subset_metadata('SportsMOT',v),(s>0).ravel(),target='SportsMOT',model=PAIRS[p][0],
              method=arm,GT_open_attempts=len(guard))
    atomic_json(dest/'sealed.json',dict(task=dict(pair=p,video=v,method=arm,folder=str(dest)),calls=len(answers),
        switched=holder[0].switched,weight=holder[0].cover.weight,stats=stats,wall=elapsed,
        journal_sha=file_sha(dest/'answers.jsonl'),batches_sha=file_sha(dest/'batches.json'),GT_open_attempts=0))
    print(arm,p,v,round(elapsed,1),flush=True)


def seal():
    units=[ROOT/arm/c['pair']/c['evaluated_video'] for c in sample()[0] for arm in ARMS]
    tasks=[]
    for path in units:
        s=read(path/'sealed.json')
        assert s['journal_sha']==file_sha(path/'answers.jsonl') and s['batches_sha']==file_sha(path/'batches.json')
        verify_predictions(path)
        tasks.append(s['task'])
    assert len(tasks)==36
    atomic_json(ROOT/'all_sealed_before_GT.json',dict(tasks=tasks,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,overlaps,matched_pairs
    master=ROOT/'all_sealed_before_GT.json'
    tasks=read(master)['tasks']
    evaluate_many(tasks,max_workers=8)
    details={}
    items,pilot=sample()
    for c in items:
        p,v=c['pair'],c['evaluated_video']
        prev=source(c)
        old=read(prev/'sealed.json')
        dirs={'PRIOR':prev,**{arm:ROOT/arm/p/v for arm in ARMS}}
        unit_tasks={k:read(d/'sealed.json')['task'] if k!='PRIOR' else next(t for t in old['tasks'] if t['method']=='VERIFIED') for k,d in dirs.items()}
        kd=read(KD/'units'/p/v/'sealed.json')
        for tag,kind in CONTROLS.items():
            unit_tasks[tag]=next(t for t in kd['tasks'] if t['method']=='FIXED4800_'+kind+'_MATCH25')
        md=subset_metadata('SportsMOT',v)
        bank=md['videos'][v];obs=np.asarray(bank['observations'])
        boxes=np.array([row.split(',')[2:6] for row in bank['lines']],float)
        boxes[:,2:]+=boxes[:,:2]
        cache={};gt={};metrics={};keys={}
        for name,d in dirs.items():
            rows=[json.loads(row) for row in (d/'answers.jsonl').read_text().splitlines()]
            positive=set();yes=set();hit=0
            times=[]
            for a in rows:
                q,t,tr=a['query_id'],a['frame_id'],a['track_id']
                if q not in gt: gt[q]=load_eval_gt(gt_root('SportsMOT'),v,q)
                if (q,t) not in cache:
                    ix=np.flatnonzero(obs[:,0]==t)
                    tf=int(float(bank['lines'][ix[0]].split(',')[0]))
                    gs=gt[q].get(tf,[])
                    matches=matched_pairs(overlaps(boxes[ix],[b for _,b in gs]),list(range(len(ix))))
                    cache[q,t]=set(obs[np.array([ix[j] for j in matches],int),1])
                if tr in cache[q,t]:
                    hit+=1
                    if q not in positive: times.append(t)
                    positive.add(q)
                    if a['probability']>=.5:yes.add(q)
            keys[name]=[r['key'] for r in rows]
            metrics[name]=dict(questions=len(rows),query_ever_hit=len(positive),query_true_yes=len(yes),candidate_hits=hit,
                first_hit_frames=times)
            if name!='PRIOR':
                metrics[name]['wall']=read(d/'sealed.json')['wall']
        for name in ARMS:
            metrics[name]['same_with_facility']=sum(i==j for i,j in zip(keys[name],keys['FACILITY'],strict=True))
        details[p+'/'+v]=dict(pair=p,video=v,legacy_pilot=v in pilot,metrics=metrics,
            official={k:official([t]).tolist() for k,t in unit_tasks.items()})
    report={}
    for p in ('C3','C4'):
        for split in ('all','original_clips','other_parents'):
            group=[v for v in details.values() if v['pair']==p and (split=='all' or (split=='original_clips')==v['legacy_pilot'])]
            values={k:float(hota(np.sum([v['official'][k] for v in group],axis=0))) for k in group[0]['official']}
            paid={k:{field:sum(v['metrics'][k][field] for v in group) for field in ('questions','query_ever_hit','query_true_yes','candidate_hits')} for k in ('PRIOR',*ARMS)}
            report[p+'/'+split]=dict(HOTA=values,paid=paid,videos=len(group),recursive_facility_identical_keys=sum(
                v['metrics']['RECURSIVE']['same_with_facility'] for v in group))
    atomic_json(PUBLIC/'face_facility_sports_20261201.json',dict(results=report,videos=details,master_sha=file_sha(master)))
    print(json.dumps(report))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('phase',choices=['contract','live','seal','evaluate'])
    a.add_argument('--shard',type=int,default=0)
    a.add_argument('--workers',type=int,default=1)
    args=a.parse_args()
    if args.phase=='live':
        configure_worker()
        guard=generation_guard()
        ROOT.mkdir(exist_ok=True,parents=True)
        worker=CurrentFrameTeacher(ROOT/f'worker{args.shard}.sqlite')
        jobs=[(c,m) for c in sorted(sample()[0],key=lambda j:-j['logical_budget']) for m in ARMS]
        for c,arm in jobs[args.shard::args.workers]:
            one(c,arm,worker,guard)
        if worker.client:worker.client.close()
    else:globals()[args.phase]()

