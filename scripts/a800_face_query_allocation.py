"""Prospective equal-clock randomized allocation, with delayed paid visual feedback."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from flex_uda.active.identity_edge import purchase_slots
from flex_uda.active.query_allocation import Allocator, contract, nominate, shadow_predict, snapshot, uniform
from scripts.a800_face_identity_edge import (OUT as EDGE, PRIOR, INPUT, OrderedPair, Reader, Teacher, PairedTeacher,
    PAIRS, teacher_files, verify, pre_visual, stream, sample, study, cases, student_features, subset_metadata,
    seal_mask, verify_predictions, read, atomic_json, file_sha, admit, generation_guard, configure_worker)

OUT = INPUT.parent/'face_query_allocation_20261201'
ARMS = ('LEARN','FIXED','NO_AUDIT')


class Meter(PairedTeacher):
    def ask(self,spec,reqs):
        answers = super().ask(spec,reqs)
        name = str(reqs[0]['frame_id'])+'.json'
        directory, hashes = self.baseline
        old = read(directory/name)
        if old['reqs'] == reqs:
            batch = old
        else:
            path, batch = self.teacher.logs[-1]
            assert path.name == name and batch['reqs'] == reqs
        assert len(batch['tokens'])==len(reqs)
        self.batch_tokens = sum(batch['tokens'])
        self.n['tokens'] += self.batch_tokens
        return answers


class QueryGaze(OrderedPair):
    def __init__(self,*args,reader,arm,unit,meter,folder):
        super().__init__(*args,reader=reader,batches=None,paired=False)
        self.arm, self.unit, self.meter, self.folder = arm,unit,meter,folder
        self.allocator = Allocator(arm=='LEARN')
        self.trial = None
        self.events = []
        self.last_seen_frame = None
        self.invoice_pending = False
        self.audit_index = None
        self.counts = Counter()

    def descriptors_for_frame(self,frame,tracks,*args):
        r = self.trial
        if r and (frame!=self.last_seen_frame+1 or r['track'] not in tracks):
            self.close('departed')
        self.last_seen_frame = int(frame)
        return super().descriptors_for_frame(frame,tracks,*args)

    def close(self,status):
        self.trial['status'] = status
        self.events.append(self.trial)
        self.trial = None
        self.frozen_student = None

    def alternate(self,q,k,tracks,margin,prediction,crosses,mix):
        base,order = pre_visual(self,margin,prediction)
        counts = base.sum(1)
        rows = np.flatnonzero((counts>0)&(counts<len(tracks)))
        rows = rows[~np.isin(rows,q)]
        if not len(rows):
            return None
        ranks = np.argsort(-order[rows],axis=1,kind='stable')
        left,right = [ranks[np.arange(len(rows)),counts[rows]-shift] for shift in (1,0)]
        score = sum(w*(s.variance(x,rows,left)+s.variance(x,rows,right)) for s,x,w in zip(self.streams,crosses,mix))
        index = int(np.argmax(score))
        row = int(rows[index])
        return purchase_slots(q,k,[(row,int(j)) for j in (left[index],right[index])][:len(q)])

    def replace(self,frame,tracks,q,k,qq,kk):
        changed = set(np.flatnonzero((q!=qq)|(k!=kk)))
        self.counts['slots_changed'] += len(changed)
        if changed:
            self.tested = [r for r in self.tested if not changed.intersection(r[1:3])]
            paid = set(zip(qq,kk))
            self.selected_pairs = [(i,a,b) for i,a,b in self.selected_pairs if (i,a) in paid and (i,b) in paid]
            self.pending = []
            for i,j in zip(qq,kk):
                tr = int(tracks[j])
                last = self.parents.prev.get(tr)
                self.pending.append(dict(frame=int(frame),q=int(i),track=tr,proposed=bool(last[i]) if last is not None else False,
                                    fresh=(i,tr) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i])))
        return qq,kk

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if not len(q):
            return q,k
        r = self.trial
        self.audit_index = None
        if r:
            assert r['frame']<frame
            r['audit_frame'] = int(frame)
            if self.arm=='NO_AUDIT':
                self.close('original_slot')
                return q,k
            col, = np.flatnonzero(tracks==r['track'])
            row = r['q']
            qq,kk = purchase_slots(q,k,[(row,int(col))])
            self.audit_index, = np.flatnonzero((qq==row)&(kk==col))
            r['displaced'] = not np.array_equal(q,qq) or not np.array_equal(k,kk)
            r['before'] = shadow_predict(self.frozen_student,self.streams,crosses,row,col,margin[row,col])
            r['after'] = float(prediction[row,col])
            atomic_json(self.folder/'forecasts'/f'{frame}.json',r)
            return self.replace(frame,tracks,q,k,qq,kk)
        alt = self.alternate(q,k,tracks,margin,prediction,crosses,mix)
        if alt is None:
            return q,k
        aq,ak = alt
        proposed = {(int(i),int(tracks[j])) for i,j in [*zip(q,k),*zip(aq,ak)]}
        key = f'{self.unit}/{frame}'
        audit = nominate({i for i,_ in proposed},tracks,proposed,key)
        if not audit:
            return q,k
        row,tr,distinct = audit
        prob = self.allocator.probability()
        draw = uniform(key+'/action')
        edge = draw < prob
        self.trial = dict(frame=int(frame),q=row,track=tr,distinct=distinct,edge=edge,draw=draw,p_edge=prob,
                          propensity=prob if edge else 1-prob)
        atomic_json(self.folder/'nominations'/f'{frame}.json',self.trial)
        self.frozen_student = snapshot(self.streams,mix)
        self.invoice_pending = True
        return self.replace(frame,tracks,q,k,aq,ak) if edge else (q,k)

    def local_evidence(self,frame,tracks,q,k,y):
        if self.invoice_pending:
            self.trial['tokens_per_question'] = self.meter.batch_tokens / len(q)
            self.invoice_pending = False
        elif self.audit_index is not None:
            r = self.trial
            assert q[self.audit_index]==r['q'] and tracks[k[self.audit_index]]==r['track']
            r['answer'] = float(y[self.audit_index])
            r['gain'],r['reward'] = self.allocator.observe(r['edge'],r['propensity'],r['before'],r['after'],r['answer'],r['tokens_per_question'])
            r['next_p'] = self.allocator.probability()
            self.close('observed')
        return q,k,y


def run(c,arm,teacher,guard):
    p,v = c['pair'],c['evaluated_video']
    d = OUT/arm/p/v
    if (d/'sealed.json').exists():
        verify(d)
        return
    for name in ('forecasts','nominations'):
        (d/name).mkdir(exist_ok=True,parents=True)
    parent = EDGE/'PARENT'/p/v
    ref = verify(parent)
    src = Path(ref.get('reference',parent))
    baseline = teacher_files(src) if src!=parent else (parent/'fresh/batches',ref['fresh_files'])
    old = read(src/'actions.json')
    assert file_sha(src/'actions.json') == read(src/'sealed.json')['files']['actions.json']
    client = Meter(teacher,d,baseline)
    student_features(c)
    held = []
    def make(*args):
        agent = QueryGaze(*args,reader=Reader(c),arm=arm,unit=p+'/'+v,meter=client,folder=d)
        held.append(agent)
        return agent
    start = time.perf_counter()
    reads = {}
    _,actions,stats = stream(c,client,d,ranker_class=make,extra_readouts=reads,external_budget=False,feature_root=INPUT/'student'/p)
    wall = time.perf_counter()-start
    assert stats['actual_calls']==len(actions) and not guard
    assert [r['frame_id'] for r in old]==[r['frame_id'] for r in actions]
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in actions)
    agent, = held
    if agent.trial:
        agent.close('end')
    md = subset_metadata(c['target'],v)
    folder = d/'VISUAL'
    folder.mkdir(exist_ok=True)
    seal_mask(folder,md,(reads['VISUAL']>0).ravel(),target=c['target'],model=PAIRS[p][0],method=arm,GT_open_attempts=len(guard))
    verify_predictions(folder)
    atomic_json(d/'actions.json',actions)
    atomic_json(d/'events.json',agent.events)
    files = [d/'actions.json',d/'events.json',*sorted((d/'forecasts').glob('*.json')),*sorted((d/'nominations').glob('*.json'))]
    atomic_json(d/'sealed.json',dict(tasks=[dict(pair=p,video=v,method=arm,folder=str(folder))],GT_open_attempts=0,
                files={str(f.relative_to(d)):file_sha(f) for f in files},fresh_files={f.name:file_sha(f) for f,_ in teacher.logs},
                parent=file_sha(src/'sealed.json'),cost=dict(client.n),counts=dict(agent.counts),episodes=len(md['episodes']),
                calls=len(actions),fit=stats['adapt_and_emit_sec'],wall=wall))


def launch(mode):
    data = study() if mode=='panel' else cases() if mode=='full' else [next(c for c in sample() if c['pair']=='C3')]
    arms = ('LEARN','FIXED') if mode=='full' else ARMS
    contract()
    guard = generation_guard()
    cards,snap = admit()
    assert cards
    plan = {g:[] for g in cards}
    load = Counter()
    for c in sorted(data,key=lambda c:-c['logical_budget']):
        for a in arms:
            if not (OUT/a/c['pair']/c['evaluated_video']/'sealed.json').exists():
                g = min(cards,key=lambda j:load[j])
                plan[g].append([c,a])
                load[g] += c['logical_budget']
    logs = OUT/'logs'
    logs.mkdir(exist_ok=True,parents=True)
    manifest = logs/(mode+'.json')
    atomic_json(manifest,dict(cards=snap,plan=plan,cap=.16))
    def work(g):
        with (logs/(mode+'_'+g+'.log')).open('a') as fp:
            subprocess.run([sys.executable,'-m','scripts.a800_face_query_allocation','worker','--plan',str(manifest),'--gpu',g],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=fp,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(work,[g for g in cards if plan[g]]))
    tasks = []
    units = {}
    for c in data:
        for a in arms:
            d = OUT/a/c['pair']/c['evaluated_video']
            tasks.extend(verify(d)['tasks'])
            units[str(d)] = file_sha(d/'sealed.json')
    assert not guard
    atomic_json(OUT/(mode+'_seal.json'),dict(units=units,tasks=tasks))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['contract','smoke','panel','full','worker'])
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--gpu')
    args = parser.parse_args()
    if args.mode=='contract':
        contract()
        print('query allocation CPU contracts passed')
    elif args.mode=='worker':
        configure_worker()
        guard = generation_guard()
        t = Teacher(OUT/'logs'/('worker'+args.gpu+'.sqlite'))
        for c,a in read(args.plan)['plan'][args.gpu]:
            run(c,a,t,guard)
        if t.client:
            t.client.close()
    else:
        launch(args.mode)
