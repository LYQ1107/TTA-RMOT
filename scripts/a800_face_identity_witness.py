"""Exact fixed-action or fresh paired pilot with identity-disjoint online regressors."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

from flex_uda.active import observation_learning_inputs as inputs
from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from flex_uda.active.identity_witness import IdentityWitness, OnlineRidge
from flex_uda.active.joint_observation_inputs import use_verified_local_features
from flex_uda.active.conditional_query_transfer import VerifiedGaze
from flex_uda.active.contrast_fixation import score_with_count
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts.a800_face_balanced_gaze import cohort
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_conditional_transfer import (V6, PUBLIC, FEATURES, CurrentFrameTeacher, all_units,
    PAIRS, read, file_sha, atomic_json, generation_guard, subset_metadata, seal_mask, verify_predictions, stream)

ROOT = V6.parent/'face_identity_witness_20261201'


class CurrentPCD:
    def __init__(self, pair, video, ordered_queries):
        use_verified_local_features()
        model,target = PAIRS[pair]
        directory = inputs.HISTORY/'features'/target/model/'videos'/video
        ids = np.load(directory/'observations.npy')
        self.rows = defaultdict(dict)
        for i,(frame,track) in enumerate(ids):
            self.rows[int(frame)][int(track)] = i
        order = {r['expression_id']:i for i,r in enumerate(read(directory/'metadata.json')['queries'])}
        self.q = np.array([order[q] for q in ordered_queries])
        self.offset = self.q * len(ids)
        self.features = np.load(directory/'pcd.npy',mmap_mode='r')
        self.index = np.load(directory/'index.npy',mmap_mode='r')
        self.prev = None

    def frame(self, frame, tracks):
        assert self.prev is None or frame > self.prev
        self.prev = frame
        rows = self.offset[:,None] + [self.rows[frame][int(j)] for j in tracks]
        index = self.index[rows]
        assert (index[:,:,0]==self.q[:,None]).all() and (index[:,:,1]==frame).all() and (index[:,:,2]==tracks).all()
        return self.features[rows]


class WitnessGaze(VerifiedGaze):
    appearance_for_frame = FastBalancedGaze.appearance_for_frame

    def __init__(self, texts, first_pcd, cap, reader, batches):
        super().__init__(texts, first_pcd, cap, device='cpu')
        self.witness = IdentityWitness(first_pcd)
        self.reader = reader
        self.batches = batches
        self.switches = 0

    def record_before_questions(self, frame, tracks, margin, prediction):
        self.tracks = tracks
        self.features = self.witness.encode(self.reader.frame(frame,tracks))

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        if self.batches is not None:
            selected = self.batches.get(frame,[])
            col = {int(track):i for i,track in enumerate(tracks)}
            assert len(selected) <= batch
            return np.array([q for q,_ in selected],int), np.array([col[t] for _,t in selected],int)
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        qi, original = int(q[-1]), int(k[-1])
        _,_,_,dispute = self.witness.forecasts(self.features,tracks,margin)
        occupied = set(zip(q[:-1],k[:-1]))
        eligible = []
        for j,tid in enumerate(tracks):
            g = tid%3
            if (qi,j) not in occupied and (qi,int(tid)) not in self.witness.local and all(
                    self.witness.folds[(g+d)%3].answers for d in (1,2)):
                eligible.append(j)
        if eligible:
            best = max(eligible,key=lambda j:dispute[qi,j])
            if dispute[qi,best] > dispute[qi,original]:
                k=k.copy()
                k[-1]=best
                kept=set(zip(q,k))
                self.selected_pairs=[(i,j,l) for i,j,l in self.selected_pairs if (i,j) in kept and (i,l) in kept]
                self.switches+=1
        return q,k

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        if self.batches is None:
            super().check_evidence(frame,tracks,q,k,margin,prediction,y)
        else:
            self.transfer.observe(frame,tracks,margin,q,k,y)
        self.witness.observe(self.features,tracks,margin,q,k,y)

    def emit(self,margin,prediction):
        direct = PrefixRanker.emit(self,margin,prediction)
        base_count = self.transfer.counts(margin,direct)['VERIFIED']
        base = score_with_count(direct,base_count)
        learned,fixed,_,_ = self.witness.forecasts(self.features,self.tracks,margin)
        personal,mask = self.witness.personal(self.features,self.tracks,margin)
        ranks = dict(LOCAL=personal,BASE_LOCAL=np.where(mask,personal,direct),
                     FIXED=np.where(mask,personal,fixed),WITNESS=np.where(mask,personal,learned))
        self.readouts = {'BASE':base}
        for name,rank in ranks.items():
            count = self.transfer.counts(margin,rank)['VERIFIED']
            bits = score_with_count(rank,count)
            if name=='WITNESS':
                self.readouts['WITNESS_AT_BASE'] = score_with_count(rank,base_count)
                self.readouts['BASE_AT_WITNESS'] = score_with_count(direct,count)
                primary = bits
            else:
                self.readouts[name] = bits
        return primary


def contract():
    from scipy.special import expit
    rng=np.random.RandomState(19)
    first=rng.normal(size=(3,4,21))
    st=IdentityWitness(first)
    x=st.encode(first)
    ids=np.array([0,3,6,8])
    m=np.zeros((3,4))
    q=np.array([0,1])
    k=np.array([0,1])
    y=np.array([.9,.85])
    st.observe(x,ids,m,q,k,y)
    pre=st.forecasts(x,ids,m)
    assert not pre[2].any() and np.all(pre[0]==m)
    personal,covered=st.personal(x,ids,m)
    assert covered.sum()==2 and personal[0,0]>0 and not covered[0,1]
    st.observe(x,ids,m,q,k,y)
    assert st.checked==2 and st.folds[0].answers==4
    reg=OnlineRidge(6)
    X=rng.randn(11,6)
    targets=rng.randn(11)
    for ix in (slice(0,3),slice(3,11)):
        reg.update(X[ix],targets[ix])
    np.testing.assert_allclose(reg.coef,np.linalg.solve(X.T@X+.15*np.eye(6),X.T@targets),atol=1e-11)
    ids=np.array([1,2,3,4])
    x=np.ones_like(x)/np.sqrt(x.shape[-1])
    other=IdentityWitness(first)
    for j in (0,1):
        other.observe(x,ids,m,np.array([0]),np.array([j]),np.array([.95]))
    learned,fixed,agree,_=other.forecasts(x,ids,m)
    assert agree[0,2] and not agree[0,0] and learned[0,2]>0 and fixed[0,2]>learned[0,2]
    np.testing.assert_allclose(expit(learned[0,2]),.5*expit(fixed[0,2])+.25)
    print('PASS exact ridge; fold exclusion; repeated-ID isolation; local scope; prospective shrinkage')


def source(case):
    return next(p for p in all_units('full') if p.parent.name==case['pair'] and p.name==case['evaluated_video'])


def run_case(case,mode,teacher=None):
    torch.set_num_threads(1)
    guard=generation_guard()
    pair,v=case['pair'],case['evaluated_video']
    model,target=PAIRS[pair]
    dest=ROOT/mode/pair/v
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'sealed.json').exists():
        saved=read(dest/'sealed.json')
        for t in saved['tasks']:
            verify_predictions(Path(t['folder']))
        return
    src=source(case)
    old=read(src/'sealed.json')
    assert old['answers_sha']==file_sha(src/'answers.jsonl') and old['batches_sha']==file_sha(src/'batches.json')
    assert old['weight_sha']==EXPECTED_WEIGHT_SHA and old['GT_open_attempts']==0
    assert file_sha(Path(case['temporal_queries']))==case['temporal_queries_sha256']
    md=subset_metadata(target,v)
    qid={ep['expression_id']:i for i,ep in enumerate(md['episodes'])}
    reader=CurrentPCD(pair,v,qid)
    events=defaultdict(list) if mode=='replay' else None
    journal=None
    if events is not None:
        journal=[json.loads(s) for s in (src/'answers.jsonl').read_text().splitlines()]
        for r in journal:
            assert max(r['causal_frames'])<=r['frame_id']
            events[r['frame_id']].append((qid[r['query_id']],r['track_id']))
    holder=[]
    def factory(*args):
        ranker=WitnessGaze(*args,reader,events)
        holder.append(ranker)
        return ranker
    outputs={}
    started=time.perf_counter()
    main,answers,stats=stream(case,teacher,dest,journal=journal,ranker_class=factory,
                              extra_readouts=outputs,external_budget=False,feature_root=FEATURES)
    wall=time.perf_counter()-started
    outputs.pop('diagnostic')
    if events is not None:
        ref=next(t for t in old['tasks'] if t['method']=='VERIFIED')
        np.testing.assert_array_equal(outputs['BASE']>0,mask_from_seal(Path(ref['folder']),md))
    else:
        assert len(answers)==stats['actual_calls'] and all(not a['cache_hit'] for a in answers)
        (dest/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
        atomic_json(dest/'batches.json',teacher.batches)
    assert not guard and stats['actual_calls']==old['calls']
    outputs['WITNESS']=main
    tasks=[]
    for name,pred in outputs.items():
        assert np.isfinite(pred).all()
        path=dest/name
        path.mkdir(exist_ok=True)
        seal_mask(path,md,pred.ravel()>0,target=target,model=model,method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=v,method=name,folder=str(path)))
    ranker,=holder
    atomic_json(dest/'sealed.json',dict(tasks=tasks,GT_open_attempts=len(guard),calls=stats['actual_calls'],
        new_calls=len(answers),journal_sha=old['answers_sha'] if journal is not None else file_sha(dest/'answers.jsonl'),
        strong_journal_sha=old['answers_sha'],wall_seconds=wall,stats=stats,distinct_pairs=ranker.witness.checked,
        witnessed_before_new_answers=ranker.witness.eligible,final_trust=ranker.witness.trust,switched=ranker.switches))
    print(pair,v,mode,'sealed',round(wall,2),flush=True)


def seal(mode):
    units=[ROOT/mode/c['pair']/c['evaluated_video']/'sealed.json' for c in cohort()]
    tasks=[t for u in units for t in read(u)['tasks']]
    assert len(tasks)==84
    for t in tasks:
        verify_predictions(Path(t['folder']))
    atomic_json(ROOT/mode/'all_sealed_before_GT.json',dict(tasks=tasks,units=list(map(str,units)),GT_open_attempts=0))


def evaluate(mode):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    from scripts.a800_face_stream25_counts import CONTROLS,KD
    master=ROOT/mode/'all_sealed_before_GT.json'
    manifest=read(master)
    evaluate_many(manifest['tasks'],max_workers=10)
    rows=[]
    for c,unit in zip(cohort(),manifest['units']):
        s=read(Path(unit))
        ref=read(source(c)/'sealed.json')
        prior=next(t for t in ref['tasks'] if t['method']=='VERIFIED')
        tasks={'PRIOR':prior,**{t['method']:t for t in s['tasks']}}
        kd=read(KD/'units'/c['pair']/c['evaluated_video']/'sealed.json')
        assert kd['calls']==s['calls']
        for tag,kind in CONTROLS.items():
            tasks[tag]=next(t for t in kd['tasks'] if t['method']=='FIXED4800_'+kind+'_MATCH25')
        data={m:official([t]) for m,t in tasks.items()}
        rows.append(dict(pair=c['pair'],video=c['evaluated_video'],scores={m:float(hota(a)) for m,a in data.items()},
                         official={m:a.tolist() for m,a in data.items()},receipt=str(unit),
                         **{k:v for k,v in s.items() if k not in ('tasks','stats')}))
    points={}
    for pair in sorted(PAIRS):
        members=[r for r in rows if r['pair']==pair]
        points[pair]={m:float(hota(np.sum([r['official'][m] for r in members],axis=0))) for m in members[0]['official']}
    atomic_json(PUBLIC/f'face_identity_witness_{mode}_20261201.json',dict(mode=mode,seal=str(master),
        seal_sha=file_sha(master),results=points,videos=rows))
    print(json.dumps(points,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['contract','generate','seal','evaluate'])
    p.add_argument('--mode',choices=['live','replay'],default='replay')
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    if args.phase=='contract':
        contract()
    elif args.phase=='generate':
        work=sorted(cohort(),key=lambda c:-c['logical_budget'])
        if args.mode=='replay':
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(run_case,work,['replay']*len(work)))
        else:
            from scripts.a800_face_conditional_transfer import configure_worker
            configure_worker()
            path=ROOT/'live'
            path.mkdir(parents=True,exist_ok=True)
            teacher=CurrentFrameTeacher(path/f'w{args.shard}.sqlite')
            for c in work[args.shard::args.workers]:
                teacher.batches=[]
                run_case(c,'live',teacher)
            if teacher.client:
                teacher.client.close()
    else:
        globals()[args.phase](args.mode)

