"""Acquire and cross-check the two identities straddling the strong student's cutoff."""
import argparse
import fcntl
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from flex_uda.active.identity_edge import Comparisons, contract, purchase_slots, student_probability
from scripts.a800_face_boundary_witness import (OUT as PRIOR, INPUT, Reader, Teacher, PairedTeacher, PAIRS,
    read, file_sha, atomic_json, verify as verify_prior, teacher_files, student_features,
    stream, subset_metadata, seal_mask, verify_predictions, generation_guard, configure_worker, admit, sample, study, cases, pre_visual)
from scripts.a800_face_set_online import OrderedPair

OUT = INPUT.parent/'face_identity_edge_20261201'
MODES = ('BASE','RANK','MEMBERS','FIXED','LEARNED','LEARNED_RANK')


def sports_cases():
    first = {}
    for c in sorted(cases(),key=lambda x:x['evaluated_video']):
        if c['pair'] in ('C3','C4'):
            first.setdefault((c['pair'],c['evaluated_video'].rsplit('_c',1)[0]),c)
    return list(first.values())


def panel():
    return list({(c['pair'],c['evaluated_video']):c for c in study()+sports_cases()}.values())


class EdgeGaze(OrderedPair):
    def __init__(self,*args,reader,policy,dest,record_order=False):
        super().__init__(*args,reader=reader,paired=False,batches=None)
        self.policy = policy
        self.dest = dest
        self.record_order = record_order
        self.comparisons = Comparisons()
        self.rerouted = 0
        self.before_frames = []

    def descriptors_for_frame(self,frame,tracks,*args):
        self.edge_ids = {int(t):j for j,t in enumerate(tracks)}
        self.comparisons.advance(frame,self.edge_ids)
        return super().descriptors_for_frame(frame,tracks,*args)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        state = self.comparisons
        ids = self.edge_ids
        if state.pending is None:
            base,order = pre_visual(self,margin,prediction)
            def acquire(options):
                if not options:
                    return None
                rows = np.array([key[0] for key,scale in options])
                left = np.array([ids[key[1]] for key,scale in options])
                right = np.array([ids[key[2]] for key,scale in options])
                values = np.zeros(len(rows))
                for w,s,x in zip(mix,self.streams,crosses):
                    values += w*(s.variance(x,rows,left)+s.variance(x,rows,right))
                values *= np.array([scale for key,scale in options])
                assert np.isfinite(values).all()
                return min(zip(values,(key for key,sc in options)),key=lambda pair:(-pair[0],pair[1]))[1]
            revisit = []
            if self.policy=='RSI' and state.starts%2==1:
                for key,rec in state.live.items():
                    row,a,b = key
                    left,right = ids[a],ids[b]
                    diff = rec['answers'][0]-rec['answers'][1]
                    if not rec['repeat'] and (int(base[row,left])-int(base[row,right]))*diff<0:
                        revisit.append((key,abs(diff)))
            key = acquire(revisit)
            if key is None:
                counts = base.sum(axis=1)
                slots = np.argsort(-order,axis=1,kind='stable')
                options = []
                for i in np.flatnonzero((counts>0)&(counts<len(tracks))):
                    a,b = sorted(map(int,tracks[slots[i,counts[i]-1:counts[i]+1]]))
                    cand = (int(i),a,b)
                    if cand not in state.live:
                        options.append((cand,1.))
                key = acquire(options)
            if key is not None:
                row,a,b = key
                cols = [ids[a],ids[b]]
                state.begin(key,frame,student_probability(base[row,cols],prediction[row,cols]))
        if state.pending is None:
            return q,k
        row,a,b = state.pending['key']
        desired = [(row,ids[tr]) for tr in (a,b) if tr not in state.pending['measured']]
        # With one slot, retain a planned original question whenever it lands on either side.
        desired.sort(key=lambda x:x not in set(zip(q,k)))
        q2,k2 = purchase_slots(q,k,desired[:len(q)])
        changed = set(np.flatnonzero((q!=q2)|(k!=k2)))
        self.rerouted += len(changed)
        self.tested = [r for r in self.tested if not changed.intersection(r[1:3])]
        paid = set(zip(q2,k2))
        self.selected_pairs = [(i,u,v) for i,u,v in self.selected_pairs if (i,u) in paid and (i,v) in paid]
        self.pending = []
        for i,j in zip(q2,k2):
            tr = int(tracks[j])
            previous = self.parents.prev.get(tr)
            self.pending.append(dict(frame=int(frame),q=int(i),track=tr,proposed=bool(previous[i]) if previous is not None else False,
                                     fresh=(i,tr) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i])))
        if state.pending['start']==frame and state.pending['previous'] is not None:
            self.before_frames.append(dict(frame=int(frame),key=list(state.pending['key']),student=state.pending['student'],
                                           previous=state.pending['previous']))
            path = self.dest/'forecasts'/(str(frame)+'.json')
            path.parent.mkdir(exist_ok=True)
            atomic_json(path,self.before_frames[-1])
        return q2,k2

    def local_evidence(self,frame,tracks,q,k,y):
        self.comparisons.receive(frame,{(i,int(tracks[j])):v for i,j,v in zip(q,k,y)})
        return q,k,y

    def emit(self,margin,pred):
        base = super().emit(margin,pred)>0
        stored_order = self.readouts['ORDER'] if self.record_order else None
        masks = self.comparisons.decode(self.edge_ids,base,pred)
        assert np.array_equal(masks['RANK'].sum(1),base.sum(1))
        self.readouts = {k:np.where(m,1.,-1.) for k,m in dict(BASE=base,**masks).items()}
        if self.record_order:
            rank = np.argsort(np.argsort(-stored_order,axis=1,kind='stable'),axis=1)
            self.readouts['DEPLOY_ORDER'] = -rank-len(self.tids)*(~masks['LEARNED'])
        return self.readouts['LEARNED']


def verify(folder):
    s = read(folder/'sealed.json')
    assert s['GT_open_attempts']==0
    for f,h in s['files'].items():
        assert file_sha(folder/f)==h
    for name,h in s['fresh_files'].items():
        assert file_sha(folder/'fresh/batches'/name)==h
    for t in s['tasks']:
        verify_predictions(Path(t['folder']))
    return s


def one(c,arm,teacher,guard):
    p,v = c['pair'],c['evaluated_video']
    d = OUT/arm/p/v
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        verify(d)
        return
    src = PRIOR/'ORIGINAL'/p/v
    has_prior = (src/'sealed.json').exists()
    if has_prior:
        prior = verify_prior(src)
    if arm=='PARENT' and has_prior:
        task = next(t for t in prior['tasks'] if t['method']=='BASE')
        atomic_json(d/'sealed.json',dict(tasks=[task],reference=str(src),reference_sha=file_sha(src/'sealed.json'),
                    calls=prior['calls'],episodes=prior['episodes'],GT_open_attempts=0,cost={'journal_replay':prior['calls']},wall=0,
                    files={},fresh_files={}))
        return
    student_features(c)
    parent = OUT/'PARENT'/p/v
    baseline = None
    if arm!='PARENT':
        stored = verify(parent)
        baseline = teacher_files(src) if has_prior else (parent/'fresh/batches',stored['fresh_files'])
    client = PairedTeacher(teacher,d,baseline)
    held = []
    def build(*args):
        if arm=='PARENT':
            return OrderedPair(*args,reader=Reader(c),batches=None,paired=False)
        ranker = EdgeGaze(*args,reader=Reader(c),policy=arm,dest=d)
        held.append(ranker)
        return ranker
    reads = {}
    start = time.perf_counter()
    _,actions,stats = stream(c,client,d,ranker_class=build,extra_readouts=reads,external_budget=False,feature_root=INPUT/'student'/p)
    wall = time.perf_counter()-start
    assert not guard and stats['actual_calls']==len(actions) and all(max(a['causal_frames'])<=a['frame_id'] for a in actions)
    if arm!='PARENT':
        before = read((src if has_prior else parent)/'actions.json')
        assert [a['frame_id'] for a in before]==[a['frame_id'] for a in actions]
    md = subset_metadata(c['target'],v)
    tasks = []
    for m in (('BASE',) if arm=='PARENT' else MODES):
        folder = d/m
        folder.mkdir(exist_ok=True)
        mask = reads['VISUAL' if arm=='PARENT' else m]>0
        seal_mask(folder,md,mask.ravel(),target=c['target'],model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=p,video=v,method=m,folder=str(folder)))
    names = ['actions.json']
    atomic_json(d/'actions.json',actions)
    counters = {}
    if held:
        agent, = held
        state = agent.comparisons
        for n,records in [('events.json',state.events),('repeat_forecasts.json',agent.before_frames)]:
            atomic_json(d/n,records)
            names.append(n)
        names.extend(str(f.relative_to(d)) for f in sorted((d/'forecasts').glob('*.json')))
        assert len(state.events)+state.cancelled+int(state.pending is not None)==state.starts
        counters = dict(starts=state.starts,complete=len(state.events),repeat=sum(e['repeat'] for e in state.events),
                        cancelled=state.cancelled,unfinished=int(state.pending is not None),rerouted=agent.rerouted,weight=state.weight)
    atomic_json(d/'sealed.json',dict(tasks=tasks,calls=len(actions),GT_open_attempts=0,episodes=len(md['episodes']),
                wall=wall,fit=stats['adapt_and_emit_sec'],cost=dict(client.n),counts=counters,
                files={n:file_sha(d/n) for n in names},fresh_files={f.name:file_sha(f) for f,_ in teacher.logs}))


def launch(mode):
    smoke = mode=='smoke'
    reference = mode=='reference'
    contract()
    guard = generation_guard()
    full = mode=='full'
    data = cases() if reference or full else panel()
    if smoke:
        data = [next(c for c in sample() if c['pair']=='C3')]
    cards,snapshot = admit()
    if reference:
        listing = subprocess.check_output(['ps','-eo','args='],text=True)
        busy = set(re.findall(r'^\S+ -m scripts\.a800_face_identity_edge worker --plan \S+/panel_active\.json --gpu (\d+)$', listing,re.M))
        cards = [card for card in cards if card not in busy]
    assert cards
    folder = OUT/'logs'
    folder.mkdir(parents=True,exist_ok=True)
    stages = [('baseline',['PARENT'])]
    if full:
        stages = [('active',['RSI'])]
    elif not reference:
        stages.append(('active',['EDGE','RSI']))
    for stage,arms in stages:
        tasks = [(c,a) for c in data for a in arms if not (OUT/a/c['pair']/c['evaluated_video']/'sealed.json').exists()]
        load = Counter()
        assign = {g:[] for g in cards}
        for c,a in sorted(tasks,key=lambda x:-x[0]['logical_budget']):
            g = min(cards,key=lambda card:load[card])
            load[g] += c['logical_budget']
            assign[g].append([c,a])
        file = folder/(mode+'_'+stage+'.json')
        atomic_json(file,dict(allocation=assign,devices=snapshot,cap=.16))
        def run(g):
            with (folder/(file.stem+'_'+g+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-m','scripts.a800_face_identity_edge','worker','--plan',str(file),'--gpu',g],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(cards)) as pool:
            list(pool.map(run,[g for g in cards if assign[g]]))
    tasks,units = [],{}
    for c in data:
        for a in (('PARENT',) if reference else ('RSI',) if full else ('PARENT','EDGE','RSI')):
            d = OUT/a/c['pair']/c['evaluated_video']
            tasks.extend(verify(d)['tasks'])
            units[str(d)] = file_sha(d/'sealed.json')
    assert not guard
    name = {'smoke':'smoke_seal','panel':'before_eval','reference':'parent_before_eval','full':'full_before_eval'}[mode]
    atomic_json(OUT/(name+'.json'),dict(tasks=tasks,units=units))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','panel','reference','full','worker'])
    parser.add_argument('--gpu')
    parser.add_argument('--plan',type=Path)
    args = parser.parse_args()
    if args.mode=='worker':
        configure_worker()
        guard = generation_guard()
        teacher = Teacher(OUT/'logs'/('worker'+args.gpu+'.sqlite'))
        for c,a in read(args.plan)['allocation'][args.gpu]:
            one(c,a,teacher,guard)
        if teacher.client:
            teacher.client.close()
    elif args.mode=='reference':
        (OUT/'logs').mkdir(parents=True,exist_ok=True)
        with (OUT/'logs/reference.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (OUT/'parent_before_eval.json').exists():
                launch(args.mode)
    else:
        launch(args.mode)
