"""Replay genuine active acquisitions and transfer earlier signed student residuals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

from flex_uda.active.cross_binding import contract,decode,offsets,update
from flex_uda.active.identity_edge import student_probability
from scripts.a800_face_cross_binding import text_kernel
from scripts.a800_face_foveal_transfer import extract
from scripts.a800_face_identity_edge import (OUT as EDGE,INPUT,EdgeGaze,Reader,pre_visual,stream,PAIRS,cases,panel,
    read,verify,file_sha,atomic_json,generation_guard,subset_metadata,seal_mask,verify_predictions)
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_shared_scene import CORE

ROOT = INPUT.parent/'face_binding_tracking_20261201'
MODES = ('FLAT','JOINT','SHAM','HALF','CONTENT','SHRUNK_FLAT','RECURSIVE')


class Transfer(EdgeGaze):
    def __init__(self,*args,c,d,bank):
        super().__init__(*args,reader=Reader(c),policy='RSI',dest=d)
        self.sim = text_kernel(args[0])
        self.obs = np.array(bank['observations'])
        self.box = np.array([line.split(',')[2:6] for line in bank['lines']],float)
        self.img = Path(bank['image_root'])
        self.ext = '.jpg' if c['target']=='SportsMOT' else '.png'
        self.mem = {}
        self.foveal_pixels = {}
        self.memory_version = 0
        self.last_key = None
        self.theta = np.array([.5,1.])
        self.binding_trust = np.array([0.,1.])
        self.stats = Counter()
        self.batch_scores = []
        self.prepared = False
        self.last = None

    def descriptors_for_frame(self,frame,tracks,*args):
        if self.last!=frame-1:
            self.foveal_pixels.clear()
        self.foveal_pixels = {tr:vec for tr,vec in self.foveal_pixels.items() if tr in tracks}
        self.last,self.current = int(frame),tracks
        self.prepared = False
        return super().descriptors_for_frame(frame,tracks,*args)

    def prepare(self,refresh):
        tracks = self.current
        wanted = np.ones(len(tracks),bool) if refresh else np.array([tr not in self.foveal_pixels for tr in tracks])
        if wanted.any():
            ix = np.flatnonzero(self.obs[:,0]==self.last)
            np.testing.assert_array_equal(self.obs[ix,1],tracks)
            with Image.open(self.img/(f'{self.last:06d}'+self.ext)) as image:
                desc = extract(image.convert('RGB'),self.box[ix[wanted]])[0]
            self.foveal_pixels.update(zip(tracks[wanted],desc,strict=True))
            self.stats.update(rgb_frames=1,crops=int(wanted.sum()))
        key = self.memory_version,tuple(tracks)
        if self.last_key!=key or wanted.any():
            self.shift = np.zeros((3,self.nq,len(tracks)))
            if self.mem:
                keys = sorted(self.mem)
                qs,ids = np.array(keys,dtype=int).T
                residuals = np.array([self.mem[k][0] for k in keys])
                pix = np.stack([self.mem[k][1] for k in keys])
                current = np.stack([self.foveal_pixels[tr] for tr in tracks])
                order = np.argsort(-(current@pix.T),axis=1,kind='stable')
                perm = np.argsort(tracks)
                sham = np.empty_like(perm)
                sham[perm] = np.roll(perm,-1)
                for j,tr in enumerate(tracks):
                    self.shift[:2,:,j] = offsets(qs,ids,residuals,order[j],tr,self.sim)
                    self.shift[2,:,j] = offsets(qs,ids,residuals,order[sham[j]],tr,self.sim)[1] if sham[j]!=j else self.shift[1,:,j]
                self.stats.update(kernel_refresh=1)
            self.last_key = key
        self.weights = [float(np.clip(z[0]/z[1],0,1)) for z in (self.theta,self.binding_trust)]
        self.prepared = True

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if len(q):
            self.prepare(True)
            base,_ = pre_visual(self,margin,prediction)
            selected = self.comparisons.decode(self.edge_ids,base,prediction)['LEARNED']
            self.before = student_probability(selected[q,k],prediction[q,k])
            self.announced = decode(self.before,self.shift[:,q,k],*self.weights)
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        z = self.announced
        self.batch_scores.extend([int(frame),int(row),int(tracks[col]),float(b),float(f),float(j),float(s),float(ct),float(pred),float(ans)]
                                 for row,col,b,f,j,s,ct,pred,ans in zip(q,k,self.before,z['FLAT'],z['JOINT'],z['SHAM'],z['CONTENT'],z['RECURSIVE'],y,strict=True))
        update(self.theta,z['FLAT'],z['JOINT'],y)
        update(self.binding_trust,self.before,z['CONTENT'],y)
        for row,col,prob,ans in zip(q,k,self.before,y,strict=True):
            tr = int(tracks[col])
            self.mem[int(row),tr] = (ans-prob,self.foveal_pixels[tr])
        self.memory_version += 1
        return super().local_evidence(frame,tracks,q,k,y)

    def emit(self,margin,pred):
        if not self.prepared:
            self.prepare(False)
        base = super().emit(margin,pred)>0
        b = student_probability(base,pred)
        preds = decode(b,self.shift,*self.weights)
        self.readouts = {m:np.where(np.where(v==.5,base,v>.5),1.,-1.) for m,v in preds.items()}
        self.readouts['PARENT'] = np.where(base,1.,-1.)
        return self.readouts['PARENT']


def unit(c):
    torch.set_num_threads(1)
    guard = generation_guard()
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    d = ROOT/p/v
    d.mkdir(exist_ok=True,parents=True)
    src = EDGE/'RSI'/p/v
    s = verify(src)
    digest = file_sha(src/'sealed.json')
    if (d/'sealed.json').exists():
        receipt = read(d/'sealed.json')
        assert receipt['source']==digest and file_sha(d/'prequential.npy')==receipt['log_sha']
        for a in receipt['tasks']:
            verify_predictions(Path(a['folder']))
        return str(d),file_sha(d/'sealed.json')
    paid = read(src/'actions.json')
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in paid)
    md = subset_metadata(t,v)
    held,rs = [],{}
    def make(*args):
        g = Transfer(*args,c=c,d=d,bank=md['videos'][v])
        held.append(g)
        return g
    start = time.perf_counter()
    _,_,stats = stream(c,None,d,journal=paid,ranker_class=make,extra_readouts=rs,external_budget=False,feature_root=INPUT/'student'/p)
    wall = time.perf_counter()-start
    agent, = held
    np.testing.assert_array_equal(rs['PARENT']>0,mask_from_seal(src/'LEARNED',md))
    assert agent.comparisons.events==read(src/'events.json') and not guard and len(agent.batch_scores)==s['calls']==stats['actual_calls']
    np.save(d/'prequential.npy',np.array(agent.batch_scores,float))
    tasks = []
    for m in MODES:
        folder = d/m
        folder.mkdir(exist_ok=True)
        seal_mask(folder,md,(rs[m]>0).ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=p,video=v,folder=str(folder),method=m))
    receipt = dict(source=digest,log_sha=file_sha(d/'prequential.npy'),tasks=tasks,calls=s['calls'],extra_VLM=0,
                   GT_open_attempts=len(guard),counts=dict(agent.stats),wall=wall,
                   weights=[float(np.clip(x[0]/x[1],0,1)) for x in (agent.theta,agent.binding_trust)])
    atomic_json(d/'sealed.json',receipt)
    return str(d),file_sha(d/'sealed.json')


def cohort(scope):
    if scope=='full':
        return cases()
    if scope=='smoke':
        return [c for c in panel() if c['pair'] in ('C1','C2','C3') and c['evaluated_video']==CORE[c['target']]]
    return panel()


def run(scope):
    contract()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,cohort(scope)))
    tasks = [r for d in units for r in read(Path(d)/'sealed.json')['tasks']]
    atomic_json(ROOT/(scope+'_seal.json'),dict(units=units,tasks=tasks))
    print(scope,len(units),len(tasks),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
