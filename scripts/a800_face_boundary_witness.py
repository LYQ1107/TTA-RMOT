"""Move the existing foveal slot to a distinct identity that separates two count hypotheses."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from scripts.a800_face_count_witness import WitnessGaze,pre_visual,MODES,contract
from scripts.a800_face_displaced_gaze import (ORIGINAL, INPUT, Teacher, Reader, sample, stream,
    subset_metadata, mask_from_seal, generation_guard, file_sha, atomic_json, read,
    seal_mask, verify_predictions, admit,configure_worker,common_draws,EXPECTED_WEIGHT_SHA)
from scripts.a800_face_set_online import cases, PAIRS
from scripts.a800_face_set_checks import student_features

OUT=INPUT.parent/'face_boundary_witness_corrected_20261201'
ARMS=('ORIGINAL','BOUNDARY')


def study():
    pilot={(c['pair'],c['evaluated_video']) for c in sample()}
    return [c for c in cases() if (c['pair'],c['evaluated_video']) in pilot or c['pair'] in ('C2','C5')]


class Boundary(WitnessGaze):
    def __init__(self,*args,active,**kwargs):
        super().__init__(*args,**kwargs)
        self.direct_boundary=active
        assert self.active
        self.routes=[]

    def route(self,frame,tracks,margin,pred,crosses,mix,q,k):
        if len(q)==0:return q,k
        i=int(q[-1]);old=int(k[-1]);w=self.count_trials
        current=len(tracks)
        if i not in w.pending:return q,k
        start,support,answers=w.pending[i]
        assert start<frame
        base,order=pre_visual(self,margin,pred)
        ranks=np.argsort(np.argsort(-order[i],kind='stable'))
        n=int(base[i].sum());state=w.rates['VALIDATED']
        previous=state.proposed(i,n,current,[])
        alternate=state.proposed(i,n,current,answers)
        eligible=np.array([int(tr) not in w.seen[i] for tr in tracks]) & ((ranks<previous)!=(ranks<alternate))
        covered=bool(np.any(eligible[k[q==i]]))
        selected=old
        ids=np.flatnonzero(eligible)
        if self.direct_boundary and len(ids) and not covered:
            qi=np.full(len(ids),i)
            value=sum(a*s.variance(x,qi,ids) for a,s,x in zip(mix,self.streams,crosses))
            assert np.isfinite(value).all()
            selected=int(ids[np.lexsort((tracks[ids],-value))[0]])
            k=k.copy();k[-1]=selected
            assert len(set(zip(q,k)))==len(k)
            paid=set(zip(q,k))
            self.tested=[x for x in self.tested if len(k)-1 not in x[1:3]]
            self.selected_pairs=[(r,a,b) for r,a,b in self.selected_pairs if (r,a) in paid and (r,b) in paid]
            tr=int(tracks[selected]);prior=self.parents.prev.get(tr)
            self.pending[-1]=dict(frame=int(frame),q=i,track=tr,proposed=bool(prior[i]) if prior is not None else False,
                fresh=(i,tr) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i]))
        row=dict(frame=int(frame),q=i,support_frame=start,support=support,original=int(tracks[old]),selected=int(tracks[selected]),
            new_global=int(tracks[selected]) not in w.paid_tracks,base=previous,candidate=alternate,
            eligible=int(len(ids)),already_covered=covered,replaced=selected!=old)
        assert not row['replaced'] or (row['selected'] not in support and row['eligible'] and previous!=alternate)
        atomic_json(self.dest/'quotes'/(str(frame)+'.json'),row)
        self.routes.append(row)
        return q,k


def teacher_files(d):
    s=read(d/'sealed.json')
    if s.get('borrowed'):
        source=Path(s['borrowed']);prior=read(source/'sealed.json')
        assert file_sha(source/'sealed.json')==s['borrowed_seal']
        return source/'batches',prior['batches']
    return d/'fresh'/'batches',s['fresh_files']


class PairedTeacher:
    def __init__(self,teacher,root,baseline):
        self.teacher=teacher
        self.baseline=baseline
        self.n=Counter()
        self.teacher.begin(root/'fresh')

    def ask(self,spec,reqs):
        old=None
        if self.baseline is not None:
            directory,hashes=self.baseline
            name=str(reqs[0]['frame_id'])+'.json'
            assert file_sha(directory/name)==hashes[name]
            old=read(directory/name)
            assert old['weight']==EXPECTED_WEIGHT_SHA and len(reqs)==len(old['reqs'])
            if old['reqs']==reqs:
                self.n['borrowed_full_batch']+=len(reqs)
                return [dict(a,cache_hit=True) for a in old['answers']]
        measured=self.teacher.ask(spec,reqs)
        self.n['restored']+=sum(a['cache_hit'] for a in measured)
        self.n['new_physical']+=sum(not a['cache_hit'] for a in measured)
        self.n['forward_s']+=self.teacher.logs[-1][1]['seconds']
        if old is not None:
            same=[r in old['reqs'] for r in reqs]
            self.n['common_fixed']+=sum(same)
            measured=common_draws(old,reqs,measured)
        return measured


def run(c,arm,teacher,guard):
    p,v=c['pair'],c['evaluated_video'];d=OUT/arm/p/v
    if (d/'sealed.json').exists():verify(d);return
    for folder in ('forecasts','quotes'):(d/folder).mkdir(parents=True,exist_ok=True)
    src=ORIGINAL/'PARENT'/p/v
    journal=None;borrowed=None;baseline=None
    if arm=='ORIGINAL' and (src/'sealed.json').exists():
        old=read(src/'sealed.json')
        assert file_sha(src/'actions.json')==old['actions']
        journal=read(src/'actions.json');borrowed=str(src)
    if arm=='BOUNDARY':baseline=teacher_files(OUT/'ORIGINAL'/p/v)
    client=PairedTeacher(teacher,d,baseline)
    held=[]
    def make(*args):
        g=Boundary(*args,reader=Reader(c),dest=d,active=arm=='BOUNDARY')
        held.append(g);return g
    reads={};start=time.perf_counter()
    _,actions,stats=stream(c,client,d,journal=journal,ranker_class=make,extra_readouts=reads,
                         external_budget=False,feature_root=INPUT/'student'/p)
    wall=time.perf_counter()-start
    paid=actions if journal is None else journal
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in paid)
    if arm=='BOUNDARY':
        paid0=read(OUT/'ORIGINAL'/p/v/'actions.json')
        assert [r['frame_id'] for r in paid]==[r['frame_id'] for r in paid0]
    md=subset_metadata(c['target'],v)
    if borrowed:np.testing.assert_array_equal(reads['BASE']>0,mask_from_seal(src/'VISUAL',md))
    tasks=[]
    for m in MODES:
        dest=d/m;dest.mkdir(exist_ok=True)
        seal_mask(dest,md,(reads[m]>0).ravel(),target=c['target'],model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=p,video=v,method=m,folder=str(dest)))
    g,=held;w=g.count_trials
    for name,data in [('routes',g.routes),('validations',w.events),('actions',paid)]:
        atomic_json(d/(name+'.json'),data)
    assert not guard and stats['actual_calls']==len(paid)
    atomic_json(d/'sealed.json',dict(tasks=tasks,GT_open_attempts=0,calls=len(paid),cost=dict(client.n),
        wall=wall,fit=stats['adapt_and_emit_sec'],episodes=len(md['episodes']),borrowed=borrowed,
        borrowed_seal=file_sha(src/'sealed.json') if borrowed else None,forecasts=g.forecast_hashes,
        quotes={f.name:file_sha(f) for f in (d/'quotes').glob('*.json')},fresh_files={f.name:file_sha(f) for f,_ in teacher.logs},
        files={f:file_sha(d/f) for f in ('actions.json','validations.json','routes.json')},
        supports=w.support_batches,unwitnessed=len(w.pending),witnessed=len(w.events),admits=sum(e['admit'] for e in w.events),
        informative=sum(e['gain']!=0 for e in w.events),replaced=sum(r['replaced'] for r in g.routes)))


def verify(d):
    z=read(d/'sealed.json')
    assert not z['GT_open_attempts']
    for key,root in [('files',d),('forecasts',d/'forecasts'),('quotes',d/'quotes'),('fresh_files',d/'fresh'/'batches')]:
        assert all(file_sha(root/n)==h for n,h in z[key].items())
    for t in z['tasks']:verify_predictions(Path(t['folder']))
    return z


def launch():
    contract();guard=generation_guard()
    data=study();assert len(data)==16
    gpus,snap=admit();assert gpus
    load=Counter({g:0 for g in gpus});assignment={g:[] for g in gpus}
    for c in sorted(data,key=lambda c:-c['logical_budget']):
        g=min(gpus,key=lambda i:load[i])
        assignment[g].append(c);load[g]+=c['logical_budget']*(1 if (ORIGINAL/'PARENT'/c['pair']/c['evaluated_video']).exists() else 2)
    log=OUT/'logs';log.mkdir(parents=True,exist_ok=True)
    atomic_json(log/'admit.json',dict(cards=snap,allocation=assignment,cap=.16))
    def work(g):
        with (log/('worker'+g+'.log')).open('a') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_boundary_witness','worker','--gpu',g],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(gpus)) as pool:list(pool.map(work,[g for g in gpus if assignment[g]]))
    tasks=[];units={}
    for c in data:
        for a in ARMS:
            d=OUT/a/c['pair']/c['evaluated_video'];s=verify(d);units[str(d)]=file_sha(d/'sealed.json');tasks.extend(s['tasks'])
    assert not guard and (len(units),len(tasks))==(32,128)
    atomic_json(OUT/'before_eval.json',dict(units=units,tasks=tasks))
    subprocess.run([sys.executable,'-m','scripts.a800_face_boundary_report'],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['launch','worker']);parser.add_argument('--gpu')
    args=parser.parse_args()
    if args.mode=='launch':launch()
    else:
        configure_worker();guard=generation_guard()
        teacher=Teacher(OUT/'logs'/('worker'+args.gpu+'.sqlite'))
        for c in read(OUT/'logs/admit.json')['allocation'][args.gpu]:
            student_features(c)
            for a in ARMS:run(c,a,teacher,guard)
        if teacher.client:teacher.client.close()
