"""Compare fixed and verified attribute fixations on a common 25 percent causal clock."""
import sys
from pathlib import Path
import torch
import numpy as np
from flex_uda.active.attribute_policy import AttributePolicy
from flex_uda.active.attribute_fixation import prompt,contract as color_contract
from scripts.a800_face_attribute_probe import ask as read_attribute,digest
from scripts.a800_face_dual_question import DualGaze,DualTeacher,execute
from scripts.a800_face_shared_scene import CORE,cases,read,atomic_json,EXPECTED_WEIGHT_SHA,OUT as JOINT

OUT=JOINT.parent/'face_attribute_active_20261201'
POLICIES=('FIXED','FEEDBACK')
READOUTS=('LOCAL','VETO','RSI')


class Gaze(DualGaze):
    def __init__(self,*args,qids,teacher,**kwargs):
        super().__init__(*args,qids=qids,teacher=teacher,**kwargs)
        self.memory=AttributePolicy(args[0],qids)

    def choose(self,*args):
        q,k=super().choose(*args)
        self.teacher.fields=self.memory.selected_fields
        return q,k


class Teacher(DualTeacher):
    def ask(self,spec,requests):
        self.client.set_videos([spec])
        t=requests[0]['frame_id'];assert all(r['frame_id']==t for r in requests)
        current={}
        for obs in reversed(spec['observations']):
            if obs['frame_id']!=t:break
            current[obs['track_id']]=obs['bbox_xywh']
        tracks=list(reversed(current))
        path=self.folder/'batches'/f'{t}.json';cached=path.is_file();images=[];keys=[];clips=[]
        prepared={};attrs={}
        for j,(req,field) in enumerate(zip(requests,self.fields,strict=True)):
            if field is None:
                key,ims,caption,info=self.client.prepare(req)
                prepared[j]=(ims,caption);keys.append(key);images.append(len(ims));clips.append(info['clip'])
            else:
                full=self.client.views.frame((spec['target'],spec['video_id']),t)[0]
                im=self.backend.upstream['crop_with_margin'](full,current[req['track_id']],.2,None,8).resize((320,320))
                attrs[j]=im
                key='/'.join(map(str,(spec['target'],spec['video_id'],t,req['track_id'],field,digest(im.tobytes()),prompt(field)[0],EXPECTED_WEIGHT_SHA)))
                keys.append(digest(key.encode()));images.append(1);clips.append(dict(scope='attribute',causal_frames=[t]))
        if not cached:
            probs=[None]*len(keys);tokens=[None]*len(keys);raw=[None]*len(keys);payload=[None]*len(keys);seconds=0.
            if prepared:
                local=self.backend.forward([images for images,_ in prepared.values()],[text for _,text in prepared.values()])
                seconds+=local[0]['batch_forward_seconds']
                for j,r in zip(prepared,local,strict=True):
                    probs[j]=r['yes_probability'];tokens[j]=r['visual_tokens'];raw[j]=[r['yes_logit'],r['no_logit']]
            for j,im in attrs.items():
                r,sec=read_attribute(self.client,[im],self.fields[j],False);seconds+=sec
                payload[j]=r[0]['probability'];raw[j]=r[0]['logits'];tokens[j]=r[0]['visual']
                # The shared accounting API consumes one scalar per paid question. Attribute
                # slots are filtered before updating the binary learner; the full vector drives inference.
                probs[j]=1-payload[j][-1]
            val=dict(frame=t,keys=keys,tracks=tracks,fields=self.fields,scores=payload,logits=raw,prob=probs,visual_tokens=tokens,images=images,
                     seconds=seconds,peak=torch.cuda.max_memory_allocated(),weight=EXPECTED_WEIGHT_SHA)
            atomic_json(path,val);self.physical_calls+=len(keys)
        else:
            val=read(path)
            assert val['keys']==keys and val['tracks']==tracks and val['weight']==EXPECTED_WEIGHT_SHA and val['fields']==self.fields
        self.timings.append(val);self.last=(tracks,val['scores'])
        return [dict(yes_probability=p,request_id=k,cache_hit=cached,clip=c) for p,k,c in zip(val['prob'],keys,clips)]


def jobs():
    return [(a,c) for c in cases() if c['evaluated_video']==CORE[c['target']] for a in POLICIES]


def contract():
    color_contract()
    names=['person with white shirt','person with black shirt']
    mem=AttributePolicy(names,names);q=np.array([1]);k=np.array([0]);ids=np.array([11,12]);m=np.zeros((2,2))
    q,k,w=mem.choose('FIXED',0,ids,m,q,k);assert w.all() and mem.selected_fields==['upper']
    patch=np.zeros(10);patch[0]=1
    mem.observe(0,ids,q,k,np.ones(1),w,[patch])
    base=np.ones((2,2),bool);a=mem.emit(base,m,ids)
    assert a['VETO'].tolist()==[[True,True],[False,True]] and a['RSI'].all()
    q,k,w=mem.choose('FEEDBACK',1,ids,m,q,k)
    assert not w.any() and q.tolist()==[1] and k.tolist()==[0]
    mem.observe(1,ids,q,k,np.array([.1]),w,[None])
    assert len(mem.receipts)==1 and np.array_equal(mem.emit(base,m,ids)['RSI'],a['VETO'])
    assert mem.emit(base,m,np.array([13,14]))['RSI'].all()


if __name__=='__main__':
    if sys.argv[1:]==['launch']:
        from scripts.a800_face_dual_question_launch import main
        main(OUT,'scripts.a800_face_attribute_active')
    else:execute(OUT,jobs,Gaze,READOUTS,contract,fixed_quota=False,teacher_class=Teacher)

