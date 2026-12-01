"""A paired audit of displaced questions and a single causal intervention per video."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.a800_face_directed_revisit import (
    Gaze, Reader, Teacher, OUT as ORIGINAL, INPUT, READS, PAIRS, sample, stream,
    generation_guard, read, file_sha, atomic_json, subset_metadata, seal_mask,
    verify_predictions, admit, configure_worker)
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_pair_decision import EXPECTED_WEIGHT_SHA

OUT = ORIGINAL.parent / 'face_displaced_gaze_20261201'
MODES = ('AUDIT', 'FORK')


def key(req):
    return req['query_id'], req['track_id']


def common_draws(old, requests, measured):
    """Share the original physical answer if exactly the same stimulus was bought."""
    lookup = {key(r): (r, a) for r, a in zip(old['reqs'], old['answers'], strict=True)}
    out = []
    for req, answer in zip(requests, measured, strict=True):
        prev = lookup.get(key(req))
        if prev is not None and prev[0] == req:
            assert prev[1]['request_id'] == answer['request_id']
            answer = prev[1]
        out.append(answer)
    return out


def contract():
    from flex_uda.active.revisit_disagreement import contract as review_contract
    review_contract()
    def request(q):
        return dict(query_id=q, track_id=1, frame_id=12)
    def answer(q, prob):
        return dict(request_id=q, yes_probability=prob)
    a,b,c=map(request,'abc')
    original=dict(reqs=[a,b],answers=[answer('a',.1),answer('b',.2)])
    changed=common_draws(original,[c,a],[answer('c',.3),answer('a',.12)])
    assert [x['yes_probability'] for x in changed] == [.3,.1]


class Intervention(Gaze):
    def __init__(self, *args, reader, mode):
        super().__init__(*args, reader=reader, arm='PARENT')
        self.mode = mode
        self.fork_frame = None
        self.bought = set()

    def choose(self, *args):
        self.arm = 'RSI' if self.mode == 'FORK' and self.fork_frame is None else 'PARENT'
        q,k = super().choose(*args)
        frame = int(args[0])
        if self.event['selected'] != self.event['parent']:
            assert self.mode == 'FORK' and self.fork_frame is None
            self.fork_frame = frame
        self.options = {}
        for role in ('parent','rsi'):
            item = self.event[role]
            if item is None:
                continue
            qi,track = item
            prob = float(self.review.source[qi,self.review.col[track]])
            prev = self.review.records.get(item)
            self.options[role] = dict(q=qi, track=track, source=prob,
                carry=float(prev[0]) if prev is not None else prob, bought=item in self.bought)
        return q,k

    def local_evidence(self, frame, tracks, q, k, y):
        self.bought.update((int(i),int(tracks[j])) for i,j in zip(q,k,strict=True))
        return super().local_evidence(frame,tracks,q,k,y)


class ControlledMeasurements:
    def __init__(self, case, mode, folder, teacher, upstream, held):
        self.mode = mode
        self.teacher = teacher
        self.folder = folder
        self.upstream = upstream
        self.gaze = held
        self.queries = read(Path(case['temporal_queries']))['queries']
        self.cost = Counter()
        self.paired = []
        self.consumed = []
        self.teacher.begin(folder/'fresh')

    def draw(self, spec, reqs, original, use):
        frame = reqs[0]['frame_id']
        name = str(frame)+'.json'
        source = None
        for arm, (folder, seal) in self.upstream.items():
            archived = folder/'batches'/name
            assert file_sha(archived) == seal['batches'][name]
            data = read(archived)
            if data['reqs'] == reqs:
                assert data['weight'] == EXPECTED_WEIGHT_SHA
                measured = data['answers']
                source = arm
                break
        if source is None:
            # The two runs share one exact-batch audit receipt only at the initial fork.
            shadow = OUT/'AUDIT'/self.folder.parent.name/self.folder.name
            if self.mode == 'FORK' and (shadow/'sealed.json').is_file():
                candidate = shadow/'fresh/batches'/name
                h = read(shadow/'sealed.json')['files'].get('fresh/batches/'+name)
                if h and file_sha(candidate)==h:
                    data=read(candidate)
                    if data['reqs']==reqs and data['weight']==EXPECTED_WEIGHT_SHA:
                        measured=data['answers']
                        source='AUDIT'
        if source is None:
            measured = self.teacher.ask(spec,reqs)
            restored=sum(a['cache_hit'] for a in measured)
            self.cost['physical_fresh'] += len(reqs)-restored
            self.cost['physical_restored'] += restored
            self.cost['physical_seconds'] += self.teacher.logs[-1][1]['seconds']
            source='own_batch'
        self.cost[use+'_'+source] += len(reqs)
        answers=common_draws(original,reqs,measured)
        assert all(max(a['clip']['causal_frames'])<=frame for a in answers)
        return [dict(a,cache_hit=(source!='own_batch' or bool(a['cache_hit']))) for a in answers]

    def ask(self,spec,reqs):
        frame=reqs[0]['frame_id']
        learner=self.gaze[0]
        original_folder, seal=self.upstream['PARENT']
        name=str(frame)+'.json'
        assert file_sha(original_folder/'batches'/name)==seal['batches'][name]
        old=read(original_folder/'batches'/name)
        assert old['frame']==frame and old['weight']==EXPECTED_WEIGHT_SHA
        item=dict(frame=frame,options=learner.options)
        self.cost['logical']+=len(reqs)
        if self.mode=='AUDIT':
            assert reqs==old['reqs']
            original=old['answers']
            chosen=learner.event['rsi']
            if chosen is not None and chosen!=learner.event['parent']:
                qi,track=chosen
                query=self.queries[qi]
                alt=dict(reqs[-1],query_id=query['query_id'],query_text=query['query_text'],
                         view=query['view'],track_id=track)
                swapped=[*reqs[:-1],alt]
                assert len(set(map(key,swapped)))==len(swapped)
                atomic_json(self.folder/'forecasts'/name,item)
                other=self.draw(spec,swapped,old,'shadow')
                self.paired.append(dict(item,parent_answer=original[-1]['yes_probability'],
                                        rsi_answer=other[-1]['yes_probability'],rsi_key=other[-1]['request_id']))
                self.cost['shadow_extra_questions']+=1
            out=original
        else:
            if learner.fork_frame==frame:
                atomic_json(self.folder/'forecasts'/name,item)
            out=self.draw(spec,reqs,old,'stream')
        self.consumed.append(dict(frame=frame,requests=reqs,p=[a['yes_probability'] for a in out],
                                  keys=[a['request_id'] for a in out]))
        return out


def run_unit(c,mode,teacher,guard):
    pair,v=c['pair'],c['evaluated_video']
    d=OUT/mode/pair/v
    d.mkdir(parents=True,exist_ok=True)
    (d/'forecasts').mkdir(exist_ok=True)
    if (d/'sealed.json').exists():
        verify_unit(d)
        return
    upstream={}
    for arm in ('PARENT','RSI','FIXED'):
        path=ORIGINAL/arm/pair/v
        s=read(path/'sealed.json')
        assert not s['GT_open_attempts'] and file_sha(path/'actions.json')==s['actions']
        upstream[arm]=path,s
    held=[]
    def build(*args):
        g=Intervention(*args,reader=Reader(c),mode=mode)
        held.append(g)
        return g
    control=ControlledMeasurements(c,mode,d,teacher,upstream,held)
    before=time.perf_counter()
    reads={}
    _,actions,stats=stream(c,control,d,ranker_class=build,extra_readouts=reads,external_budget=False,
                           feature_root=INPUT/'student'/pair)
    wall=time.perf_counter()-before
    md=subset_metadata(c['target'],v)
    obs=np.asarray(md['videos'][v]['observations'])
    reference, s=upstream['PARENT']
    ref_actions=read(reference/'actions.json')
    fork=held[0].fork_frame
    assert [r['frame_id'] for r in actions]==[r['frame_id'] for r in ref_actions]
    pre=lambda x: fork is None or x<fork
    for a,b in zip(actions,ref_actions,strict=True):
        if pre(a['frame_id']):
            assert a['key']==b['key'] and a['probability']==b['probability']
    tasks=[]
    for name in READS:
        mask=reads[name]>0
        baseline=mask_from_seal(reference/name,md)
        idx=np.ones(len(obs),bool) if fork is None else obs[:,0]<fork
        np.testing.assert_array_equal(mask[:,idx],baseline[:,idx])
        dest=d/name
        dest.mkdir(exist_ok=True)
        seal_mask(dest,md,mask.ravel(),target=c['target'],model=PAIRS[pair][0],method=name,GT_open_attempts=len(guard))
        tasks.append(dict(pair=pair,video=v,method=name,folder=str(dest)))
    atomic_json(d/'pairs.json',control.paired)
    atomic_json(d/'measurements.json',control.consumed)
    if mode=='FORK':
        audit=OUT/'AUDIT'/pair/v
        assert (audit/'sealed.json').exists()
        opportunities=read(audit/'pairs.json')
        assert fork==(opportunities[0]['frame'] if opportunities else None)
        if fork is not None:
            event=next(a for a in actions if a['frame_id']==fork and a['key']==opportunities[0]['rsi_key'])
            assert event['probability']==opportunities[0]['rsi_answer']
    assert not guard and stats['actual_calls']==len(actions)==control.cost['logical']
    files={str(f.relative_to(d)):file_sha(f) for f in [d/'pairs.json',d/'measurements.json',*sorted((d/'forecasts').glob('*.json')),*[f for f,_ in teacher.logs]]}
    atomic_json(d/'sealed.json',dict(tasks=tasks,files=files,cost=dict(control.cost),GT_open_attempts=0,
        prefix_fork=fork,wall=wall,post_rows=int((~idx).sum()),calls=len(actions),common_prefix_rows=int(idx.sum())*len(md['episodes']),
        upstream={a:file_sha(src/'sealed.json') for a,(src,_) in upstream.items()}))


def verify_unit(d):
    s=read(d/'sealed.json')
    assert not s['GT_open_attempts'] and all(file_sha(d/f)==h for f,h in s['files'].items())
    for t in s['tasks']:
        verify_predictions(Path(t['folder']))
    return s


def work(gpu,shard):
    configure_worker()
    guard=generation_guard()
    teacher=Teacher(OUT/'logs'/('worker'+gpu+'.sqlite'))
    for c in shard:
        for mode in MODES:
            run_unit(c,mode,teacher,guard)
    if teacher.client:
        teacher.client.close()


def launch():
    contract()
    cases=sample()
    cards,snapshot=admit()
    assert cards
    loads=Counter({d:0 for d in cards})
    assignment={d:[] for d in cards}
    for c in sorted(cases,key=lambda c:-c['logical_budget']):
        gpu=min(cards,key=lambda d:loads[d])
        assignment[gpu].append(c)
        loads[gpu]+=c['logical_budget']
    log=OUT/'logs'
    log.mkdir(parents=True,exist_ok=True)
    atomic_json(log/'admission.json',dict(snapshot=snapshot,allocation=assignment,memory_fraction=.16))
    def start(g):
        with (log/(g+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_displaced_gaze','worker','--gpu',g],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(start,[d for d in cards if assignment[d]]))
    seals={}
    tasks=[]
    for c in cases:
        for mode in MODES:
            d=OUT/mode/c['pair']/c['evaluated_video']
            s=verify_unit(d)
            tasks.extend(s['tasks'])
            seals[str(d)]=file_sha(d/'sealed.json')
    assert (len(seals),len(tasks))==(24,72)
    atomic_json(OUT/'before_eval.json',dict(units=seals,tasks=tasks))
    subprocess.run([sys.executable,'-m','scripts.a800_face_displaced_report'],check=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['launch','worker','contract'])
    ap.add_argument('--gpu')
    args=ap.parse_args()
    if args.mode=='contract':
        contract()
    elif args.mode=='launch':
        launch()
    else:
        shard=read(OUT/'logs/admission.json')['allocation'][args.gpu]
        work(args.gpu,shard)
