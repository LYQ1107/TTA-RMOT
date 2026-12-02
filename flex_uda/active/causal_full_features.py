"""9352-D KD inputs assembled from a frame and already observed track history."""
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from flex_uda.a100.mechanism import PAIRS, metadata
from flex_uda.active import observation_learning_inputs as inputs
from flex_uda.active.causal_appearance import PrefixAppearance
from flex_uda.active.joint_observation_inputs import midranks, use_verified_local_features
from flex_uda.active.native_binary_inputs import coarse_context
from flex_uda.active.relational_features import normalize_boxes
from scripts.a100_dense_rgb_collect import OUT as RGB
from scripts.a100_dino_fullsix_collect import OUT as DINO


class CausalFullFeatures:
    """Only ingest() extends visibility. rows() can address queries in the current frame."""
    def __init__(self, pair,video, *, pcd_folder=None, appearance_folder=None):
        model,self.target=PAIRS[pair]
        md=metadata(self.target)
        self.bank=md['videos'][video]
        self.obs=np.asarray(self.bank['observations'],dtype=int)
        self.query_ids=[q['expression_id'] for q in md['episodes'] if q['video_id']==video]
        if pcd_folder is None:
            use_verified_local_features()
            pcd_folder=inputs.HISTORY/'features'/self.target/model/'videos'/video
        folder=pcd_folder
        source_obs=np.load(folder/'observations.npy')
        addresses={tuple(o):i for i,o in enumerate(source_obs)}
        self.rows_in_bank=np.array([addresses[tuple(o)] for o in self.obs])
        queries={q['expression_id']:i for i,q in enumerate(json.loads((folder/'metadata.json').read_text())['queries'])}
        self.query_offsets=np.array([queries[q] for q in self.query_ids])*len(source_obs)
        self.pcd=np.load(folder/'pcd.npy',mmap_mode='r')
        rgb = appearance_folder if appearance_folder is not None else RGB/self.target/video
        dino = appearance_folder if appearance_folder is not None else DINO/self.target/video
        for root in (rgb,dino):
            assert np.array_equal(np.load(root/'observations.npy'),self.obs)
        self.rgb=np.load(rgb/'histograms.npy',mmap_mode='r')
        self.rgb_flags=np.load(rgb/'valid_parts.npy',mmap_mode='r')
        self.dino=np.load(dino/'features.npy',mmap_mode='r')
        self.dino_valid=np.load(dino/'valid.npy',mmap_mode='r')
        self.stride={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[self.target]
        self.fps={'KITTI-V2':10,'Dance':20,'SportsMOT':25}[self.target]
        self.first_frame=None
        self.times=defaultdict(list)
        self.track_rows=defaultdict(list)
        self.kinematics=np.empty((len(self.obs),18),dtype=np.float32)
        self.appearance=PrefixAppearance()

    def ingest(self,frame,rows):
        rows=np.asarray(rows,dtype=int)
        assert len(rows) and np.all(self.obs[rows,0]==frame)
        if self.first_frame is None:
            self.first_frame=frame
            suffix='.jpg' if self.target=='SportsMOT' else '.png'
            with Image.open(Path(self.bank['image_root'])/f'{frame:06d}{suffix}') as image:
                self.width,self.height=image.size
        elif frame<=self.frame:
            raise ValueError('The stream must advance chronologically')
        self.frame=frame
        self.current=rows
        self.tracks=self.obs[rows,1]
        xywh=np.asarray([self.bank['lines'][i].split(',')[2:6] for i in rows],dtype=float)
        coords=normalize_boxes(np.c_[xywh[:,:2],xywh[:,:2]+xywh[:,2:]],self.width,self.height).astype(np.float32).astype(np.float64)
        size=np.log(coords[:,2:].clip(min=1e-6))
        kinematic=np.zeros((len(rows),12))
        kinematic[:,0]=midranks(coords[:,0])
        kinematic[:,1]=midranks(coords[:,1])
        kinematic[:,2:4]=size-np.median(size,axis=0)
        age=np.zeros(len(rows))
        aligned=[]
        velocity=np.zeros((len(rows),4))
        self.anchors=np.zeros((len(rows),3),dtype=int)
        self.present=np.zeros((len(rows),3),dtype=bool)
        for i,(track,row) in enumerate(zip(self.tracks,rows)):
            times=self.times[track]
            history=self.track_rows[track]
            prior=bisect_right(times,frame-self.stride)-1
            if prior>=0:
                gap=frame-times[prior]
                previous=self.kinematics[history[prior],12:16]
                velocity[i,:2]=(coords[i,:2]-previous[:2])/gap
                velocity[i,2:]=(size[i]-np.log(previous[2:].clip(min=1e-6)))/gap
                kinematic[i,8:10]=velocity[i,:2]
                kinematic[i,10]=1
                if gap==self.stride:
                    aligned.append(i)
            times.append(frame)
            history.append(row)
            age[i]=(frame-times[0])/self.fps
            ix=np.linspace(0,len(history)-1,min(3,len(history))).round().astype(int)
            self.anchors[i,:len(ix)]=[history[j] for j in ix]
            self.present[i,:len(ix)]=True
        if len(aligned)>=2:
            kinematic[aligned,4:8]=velocity[aligned]-np.median(velocity[aligned],axis=0)
            kinematic[aligned,11]=1
        self.kinematics[rows]=np.c_[kinematic,coords,np.full(len(rows),(frame-self.first_frame)/self.fps),age]
        self.appearance_frame=self.appearance.update(frame,self.tracks,self.dino[rows],self.dino_valid[rows])
        if frame==self.first_frame:
            # The first observable frame is available in full to every method.
            q,r=np.indices((len(self.query_ids),len(rows)))
            initial=self.dense(q.ravel(),rows[r.ravel()]).astype(np.float64)
            self.mean=initial.mean(0)
            self.std=initial.std(0).clip(min=.01)

    def dense(self,q,rows):
        return np.column_stack((self.pcd[self.query_offsets[q]+self.rows_in_bank[rows]],
            np.sqrt(np.asarray(self.rgb[rows]).clip(min=0)).reshape(len(rows),312), self.rgb_flags[rows],
            self.kinematics[rows])).astype(np.float32)

    def rows(self,query,track_columns):
        q=np.asarray(query,dtype=int)
        k=np.asarray(track_columns,dtype=int)
        mask=self.present[k]
        raw=np.zeros((len(k),3,1101),dtype=np.float32)
        sample,slot=np.nonzero(mask)
        raw[sample,slot]=self.dense(q[sample],self.anchors[k[sample],slot])
        current=self.dense(q,self.current[k])
        coarse=coarse_context(raw,mask)
        bags=((raw-self.mean)/self.std).astype(np.float32)
        bags[~mask]=0
        out=np.column_stack((bags.reshape(len(q),-1),mask,(current-self.mean)/self.std,
                         (coarse-self.mean)/self.std,self.appearance_frame[k])).astype(np.float32)
        assert out.shape==(len(q),9352)
        return out
