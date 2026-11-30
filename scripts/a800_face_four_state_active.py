"""Run matched two-person observations in the normal prefix-ranker entry point."""
import sys
import hashlib
import numpy as np
import torch
from scripts.a800_face_four_state import OUT as PROBE,forecast,panel,question,contract as joint_contract
from scripts.a800_face_attribute_probe import digest
from scripts.a800_face_dual_question import DualTeacher,execute
from scripts.a800_face_shared_scene import CORE,cases,read,atomic_json,EXPECTED_WEIGHT_SHA,OrderedPair
from flex_uda.active.four_state import marginals
from flex_uda.active.four_state_gaze import FourStateMemory

OUT=PROBE.parent/'face_four_state_active_20261201'
READOUTS=('LOCAL','MARGINAL','CONDITIONAL','RSI')
POLICIES=('UNIFORM','FIXED','FEEDBACK')


class Gaze(OrderedPair):
    def __init__(self,*args,qids,teacher,policy,**kwargs):
        super().__init__(*args,paired=False,batches=None,**kwargs)
        self.teacher=teacher;self.policy=policy
        self.memory=FourStateMemory(qids,str(teacher.folder.relative_to(OUT)).split('/',1)[1])

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        a,b,partners=self.memory.choose(self.policy,self.count,frame,tracks,margin,q,k)
        self.teacher.partners=partners
        if not (np.array_equal(a,q) and np.array_equal(b,k)):
            selected=set(zip(a,b));self.tested=[]
            self.selected_pairs=[(i,j,l) for i,j,l in self.selected_pairs if (i,j) in selected and (i,l) in selected]
            self.pending=[dict(frame=int(frame),q=int(i),track=int(tracks[j]),proposed=bool(self.parents.prev.get(tracks[j],np.zeros(len(margin),bool))[i]),
                fresh=(i,tracks[j]) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i])) for i,j in zip(a,b)]
        return a,b

    def local_evidence(self,frame,tracks,q,k,y):
        people,joints=self.teacher.last
        assert np.array_equal(people,tracks)
        self.memory.observe(frame,tracks,q,k,y,self.teacher.partners,joints)
        return q,k,y

    def step(self,frame,*args):
        self.current=frame
        return super().step(frame,*args)

    def emit(self,margin,pred):
        base=super().emit(margin,pred)>0
        masks=self.memory.outputs(self.current,self.tids,base,pred)
        self.readouts={k:np.where(a,1.,-1.) for k,a in masks.items()}
        return self.readouts['RSI']


class Teacher(DualTeacher):
    def ask(self,spec,requests):
        self.client.set_videos([spec]);t=requests[0]['frame_id'];assert all(r['frame_id']==t for r in requests)
        latest={}
        for obs in reversed(spec['observations']):
            if obs['frame_id']!=t:break
            latest[obs['track_id']]=obs['bbox_xywh']
        tracks=list(reversed(latest))
        paired={};local={};clips=[];keys=[];images=[]
        for s,(r,j) in enumerate(zip(requests,self.partners,strict=True)):
            if j<0:
                key,ims,cap,info=self.client.prepare(r);local[s]=(ims,cap)
                keys.append(key);clips.append(info['clip']);images.append(len(ims))
            else:
                full=self.client.views.frame((spec['target'],spec['video_id']),t)[0]
                ids=[r['track_id'],tracks[j]];assert ids[0]!=ids[1]
                boxes=[latest[tr] for tr in ids]
                crops=[self.backend.upstream['crop_with_margin'](full,b,.2,None,8).resize((320,320)) for b in boxes]
                im=panel(full,boxes,crops);cap=question(r['query_text']);paired[s]=(im,cap)
                key='/'.join(map(str,(spec['target'],spec['video_id'],t,*ids,r['query_id'],digest(im.tobytes()),digest(cap.encode()),EXPECTED_WEIGHT_SHA)))
                keys.append(digest(key.encode()));clips.append(dict(scope='paired',causal_frames=[t]));images.append(1)
        path=self.folder/'batches'/f'{t}.json';cached=path.is_file()
        if not cached:
            vals=[None]*len(requests);scores=vals.copy();logits=vals.copy();tokens=vals.copy();secs=0.
            if local:
                ans=self.backend.forward([im for im,c in local.values()],[c for im,c in local.values()])
                secs+=ans[0]['batch_forward_seconds']
                for s,r in zip(local,ans):
                    vals[s]=r['yes_probability'];logits[s]=[r['yes_logit'],r['no_logit']];tokens[s]=r['visual_tokens']
            if paired:
                ans,sec=forecast(self.client,[im for im,c in paired.values()],[c for im,c in paired.values()]);secs+=sec
                for s,r in zip(paired,ans):
                    scores[s]=r['p'];vals[s]=float(marginals(r['p'])[0]);logits[s]=r['logits'];tokens[s]=r['visual']
            val=dict(frame=t,keys=keys,tracks=tracks,partners=self.partners.tolist(),scores=scores,prob=vals,logits=logits,visual_tokens=tokens,images=images,
                     seconds=secs,peak=torch.cuda.max_memory_allocated(),weight=EXPECTED_WEIGHT_SHA)
            atomic_json(path,val);self.physical_calls+=len(keys)
        else:
            val=read(path);assert val['keys']==keys and val['partners']==self.partners.tolist() and val['tracks']==tracks and val['weight']==EXPECTED_WEIGHT_SHA
        self.timings.append(val);self.last=(tracks,val['scores'])
        return [dict(yes_probability=p,request_id=k,cache_hit=cached,clip=c) for p,k,c in zip(val['prob'],keys,clips)]


def jobs():
    return [(a,c) for c in cases() if c['target']=='KITTI-V2' or c['evaluated_video']==CORE[c['target']] for a in POLICIES]


def contract():
    joint_contract()
    m=FourStateMemory(['q'],'a');q=np.array([0]);ids=[5,6];k=np.array([0]);p=np.array([.01,.01,.97,.01]);base=np.zeros((1,2),bool)
    m.observe(1,ids,q,k,np.array([marginals(p)[0]]),np.array([1]),[p])
    a=m.outputs(1,ids,base,np.zeros((1,2)))
    assert a['CONDITIONAL'].tolist()==[[False,True]] and not a['RSI'].any()
    q,k,partner=m.choose('FEEDBACK',1,2,ids,np.zeros((1,2)),q,k);assert k[0]==1 and partner[0]==-1
    m.observe(2,ids,q,k,np.ones(1),partner,[None]);assert m.trust>.5 and len(m.receipts)==1
    assert not m.outputs(2,ids,base,np.zeros((1,2)))['CONDITIONAL'].any()
    assert len(jobs())==36


if __name__=='__main__':
    if sys.argv[1:]==['launch']:
        from scripts.a800_face_dual_question_launch import main
        main(OUT,'scripts.a800_face_four_state_active',max_cards=6)
    else:execute(OUT,jobs,Gaze,READOUTS,contract,fixed_quota=False,teacher_class=Teacher)

