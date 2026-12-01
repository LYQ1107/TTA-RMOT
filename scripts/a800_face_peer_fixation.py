"""Spend an existing gaze on a new person's disputed membership before broadcasting it."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from scripts.a800_face_foveal_transfer import extract,ranked
from scripts.a800_face_identity_edge import (OUT as EDGE,PRIOR,INPUT,EdgeGaze,Reader,Teacher,teacher_files,verify,PAIRS,
    read,atomic_json,file_sha,subset_metadata,student_features,stream,seal_mask,verify_predictions,
    generation_guard,configure_worker,admit,sports_cases,cases)
from scripts.a800_face_query_allocation import QueryGaze
from scripts.a800_face_shared_scene import CORE
from flex_uda.active.identity_edge import purchase_slots
from scripts.a800_face_boundary_witness import EXPECTED_WEIGHT_SHA

DEST = INPUT.parent/'face_peer_fixation_20261201'
MODES = ('FLOW','NOW','HOLD','BLIND','SAFE')


def cohort():
    return [c for c in cases() if c['pair']=='C2' or (c['pair'] in ('C1','C5','C6') and c['evaluated_video']==CORE[c['target']])]+sports_cases()


class ReferenceTeacher:
    def __init__(self,teacher,folder,reference,prior,saved,rows):
        self.teacher,self.reference,self.prior,self.saved = teacher,reference,prior,saved
        self.observations = {f:list(items) for f,items in groupby(rows,key=lambda r:r['frame_id'])}
        self.cost = Counter()
        self.diverged = False
        teacher.begin(folder/'fresh')

    def ask(self,spec,reqs):
        f = reqs[0]['frame_id']
        fname = str(f)+'.json'
        source = self.reference/'fresh/batches'/fname
        if fname in self.saved['fresh_files']:
            assert file_sha(source)==self.saved['fresh_files'][fname]
        else:
            directory,hashes = self.prior
            source = directory/fname
            assert file_sha(source)==hashes[fname]
        ref = read(source)
        assert ref['weight']==EXPECTED_WEIGHT_SHA
        rows = self.observations[f]
        assert len(ref['reqs'])==len(reqs)==len(rows)
        canonical = {}
        for r,a,x in zip(ref['reqs'],ref['answers'],rows,strict=True):
            assert (r['query_id'],r['track_id'],a['request_id'])==(x['query_id'],x['track_id'],x['key'])
            canonical[(r['query_id'],r['track_id'])] = (r,dict(a,yes_probability=x['probability'],cache_hit=True))
        self.diverged |= reqs!=ref['reqs']
        if reqs==ref['reqs']:
            out = [canonical[r['query_id'],r['track_id']][1] for r in reqs]
            self.cost.update(borrowed=len(reqs),tokens=sum(ref['tokens']))
        else:
            out = self.teacher.ask(spec,reqs)
            path,batch = self.teacher.logs[-1]
            self.cost.update(tokens=sum(batch['tokens']),fresh=sum(not a['cache_hit'] for a in out),
                             restored=sum(a['cache_hit'] for a in out),forward_s=batch['seconds'])
            for i,r in enumerate(reqs):
                item = canonical.get((r['query_id'],r['track_id']))
                if item and item[0]==r:
                    assert out[i]['request_id']==item[1]['request_id']
                    out[i] = item[1]
                    self.cost['common']+=1
        return out


class ConfirmGaze(EdgeGaze):
    def __init__(self,*args,c,d,md):
        super().__init__(*args,reader=Reader(c),dest=d,policy='RSI')
        self.tgt = c['target']
        self.bank = md['videos'][c['evaluated_video']]
        self.obs = np.asarray(self.bank['observations'])
        self.boxes = np.array([l.split(',')[2:6] for l in self.bank['lines']],float)
        self.history = defaultdict(dict)
        self.previous = {}
        self.seen_disputes = set()
        self.held = {}
        self.events = []
        self.counts = Counter()
        self.validation = np.zeros(2)
        self.last_frame = None
        self.nomination = None

    def descriptors_for_frame(self,frame,tracks,*args):
        if self.last_frame is not None and frame!=self.last_frame+1:
            self.previous = {}
        now = set(tracks)
        self.held = {k:v for k,v in self.held.items() if k[1] in self.previous and k[1] in now}
        self.last_frame,self.current = int(frame),tracks
        self.nomination,self.descriptor = None,None
        return super().descriptors_for_frame(frame,tracks,*args)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if not len(q) or len(self.seen_disputes)>=8:
            return q,k
        ix = np.flatnonzero(self.obs[:,0]==frame)
        np.testing.assert_array_equal(self.obs[ix,1],tracks)
        ext = '.jpg' if self.tgt=='SportsMOT' else '.png'
        with Image.open(Path(self.bank['image_root'])/(f'{frame:06d}'+ext)) as im:
            self.descriptor = extract(im.convert('RGB'),self.boxes[ix])
        paid = set(zip(q,k))
        proposals = []
        for row in np.unique(q):
            hist = self.history[row]
            if len(hist)<2:
                continue
            sh = np.arange(len(tracks))
            scores = ranked(hist,tracks,self.descriptor,sh)[:,1:3].mean(1)
            for col,tr in enumerate(tracks):
                if tr not in self.previous or (row,col) in paid or (row,tr) in self.seen_disputes or len(hist)-int(tr in hist)<2:
                    continue
                prob = float(scores[col])
                prev = bool(self.previous[tr][row])
                if (prob>.5)!=prev:
                    proposals.append((-abs(prob-.5),int(row),int(tr),col,prev,prob))
        if not proposals:
            return q,k
        _,row,tr,col,prev,prob = min(proposals)
        self.seen_disputes.add((row,tr))
        self.nomination = dict(frame=int(frame),q=row,track=tr,previous=prev,opinion=prob,
            allow=bool(self.validation[int(prob>.5)]>0),original=[(int(i),int(tracks[j])) for i,j in zip(q,k)])
        atomic_json(self.dest/'nominations'/f'{frame}.json',self.nomination)
        qq,kk = purchase_slots(q,k,[(row,col)])
        return QueryGaze.replace(self,frame,tracks,q,k,qq,kk)

    def local_evidence(self,frame,tracks,q,k,y):
        super().local_evidence(frame,tracks,q,k,y)
        for row,col,ans in zip(q,k,y,strict=True):
            tr = int(tracks[col])
            self.held.pop((row,tr),None)
            if self.descriptor is not None:
                self.history[row][tr] = (float(ans),self.descriptor[0][col],self.descriptor[1][col])
            r = self.nomination
            if r and (r['q'],r['track'])==(row,tr):
                sign = r['opinion']>.5
                accepted = bool((ans>.5)==sign)
                gain = (.25+.5*r['previous']-ans)**2-(.25+.5*sign-ans)**2
                self.validation[int(sign)] += gain
                self.events.append(dict(r,answer=float(ans),accepted=accepted,gain=float(gain)))
                self.held[row,tr] = (int(frame),sign,accepted,r['allow'])
        return q,k,y

    def emit(self,margin,pred):
        flow = super().emit(margin,pred)>0
        self.previous = {int(tr):flow[:,j].copy() for j,tr in enumerate(self.current)}
        masks = {m:flow.copy() for m in MODES}
        for (q,tr),(f,sign,confirmed,safe) in self.held.items():
            j = self.edge_ids[tr]
            masks['BLIND'][q,j] = sign
            if confirmed:
                masks['HOLD'][q,j] = sign
                if f==self.last_frame:
                    masks['NOW'][q,j] = sign
                if safe:
                    masks['SAFE'][q,j] = sign
        self.readouts = {m:np.where(mask,1.,-1.) for m,mask in masks.items()}
        return self.readouts['SAFE']


def unit(c,teacher,guard):
    p,v = c['pair'],c['evaluated_video']
    d = DEST/p/v
    (d/'nominations').mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():
        verify(d)
        return
    ref = EDGE/'RSI'/p/v
    saved = verify(ref)
    actions = read(ref/'actions.json')
    original = PRIOR/'ORIGINAL'/p/v
    parent = EDGE/'PARENT'/p/v
    fallback = teacher_files(original) if (original/'sealed.json').exists() else (parent/'fresh/batches',read(parent/'sealed.json')['fresh_files'])
    teacher_ = ReferenceTeacher(teacher,d,ref,fallback,saved,actions)
    md = subset_metadata(c['target'],v)
    student_features(c)
    held = []
    def make(*args):
        g = ConfirmGaze(*args,c=c,d=d,md=md)
        held.append(g)
        return g
    reads = {}
    start = time.perf_counter()
    _,actual,stats = stream(c,teacher_,d,ranker_class=make,extra_readouts=reads,external_budget=False,feature_root=INPUT/'student'/p)
    wall = time.perf_counter()-start
    assert not guard and [z['frame_id'] for z in actual]==[z['frame_id'] for z in actions] and all(max(a['causal_frames'])<=a['frame_id'] for a in actual)
    g, = held
    assert len(g.events)==len(g.seen_disputes)<=8 and bool(g.events)==teacher_.diverged
    first = g.events[0]['frame'] if g.events else np.inf
    from scripts.a800_face_set_online import mask_from_seal
    common = np.array(md['videos'][v]['observations'])[:,0]<first
    np.testing.assert_array_equal((reads['FLOW']>0)[:,common],mask_from_seal(ref/'LEARNED',md)[:,common])
    tasks = []
    for m in MODES:
        dest = d/m
        dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(reads[m]>0).ravel(),target=c['target'],model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=p,video=v,method=m,folder=str(dest)))
    atomic_json(d/'actions.json',actual)
    atomic_json(d/'events.json',g.events)
    files = [d/'events.json',d/'actions.json',*(d/'nominations').glob('*.json')]
    atomic_json(d/'sealed.json',dict(tasks=tasks,calls=len(actions),new_checks=len(g.events),cost=dict(teacher_.cost),
        files={str(f.relative_to(d)):file_sha(f) for f in files},fresh_files={path.name:file_sha(path) for path,_ in teacher.logs},
        GT_open_attempts=0,source=file_sha(ref/'sealed.json'),wall=wall,fit=stats['adapt_and_emit_sec']))


def launch(mode):
    cards,snap = admit()
    assert cards
    data = cohort() if mode=='panel' else cases() if mode=='full' else [next(c for c in cohort() if c['pair']=='C4')]
    if mode=='panel':
        assert len(data)==33
    log = DEST/'logs'
    log.mkdir(exist_ok=True,parents=True)
    plan = {g:[] for g in cards}
    load = Counter()
    for c in sorted(data,key=lambda c:-c['logical_budget']):
        if not (DEST/c['pair']/c['evaluated_video']/'sealed.json').exists():
            g = min(cards,key=lambda g:load[g])
            plan[g].append(c)
            load[g] += c['logical_budget']
    f = log/(mode+'.json')
    atomic_json(f,dict(cards=snap,plan=plan,cap=.16))
    def worker(g):
        with (log/(mode+'_'+g+'.log')).open('a') as fp:
            subprocess.run([sys.executable,'-m','scripts.a800_face_peer_fixation','worker',g,str(f)],
                           stdout=fp,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(worker,[g for g in cards if plan[g]]))
    units,tasks = {},[]
    for c in data:
        d = DEST/c['pair']/c['evaluated_video']
        tasks.extend(verify(d)['tasks'])
        units[str(d)] = file_sha(d/'sealed.json')
    atomic_json(DEST/(mode+'_seal.json'),dict(units=units,tasks=tasks))


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='worker':
        configure_worker()
        guard=generation_guard()
        g=sys.argv[2]
        teacher=Teacher(DEST/'logs'/(g+'.sqlite'))
        for c in read(Path(sys.argv[3]))['plan'][g]:
            unit(c,teacher,guard)
        if teacher.client:
            teacher.client.close()
    else:
        launch(mode)
