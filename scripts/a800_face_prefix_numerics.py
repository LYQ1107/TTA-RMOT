"""Compare BF16 grouping effects and rotary positions on the same paid image and text."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from flex_uda.teacher.structure_prompts import chat_inputs
from flex_uda.teacher.visual_prefix import evaluate_view
from flex_uda.teacher.shared_visual_features import visual_answers
from scripts.a800_face_visual_prefix import (ROOT as BASE,DOMAINS,REPO,frames,render,prompt,admit,atomic_json,read,
    file_sha,configure_worker,generation_guard,PeripheralFovealTeacher,EXPECTED_WEIGHT_SHA)

ROOT=BASE.parent/'face_prefix_numerics_pixels_20261201'


def check(b,img,ps):
    reg=chat_inputs(b,[img]*len(ps),ps)
    pos,_=b.model.model.get_rope_index(reg['input_ids'],reg['image_grid_thw'],attention_mask=reg['attention_mask'])
    one=chat_inputs(b,[img],ps[:1])
    end=one['input_ids'][0].tolist().index(b.model.config.vision_end_token_id)+1
    _,delta=b.model.model.get_rope_index(one['input_ids'][:,:end],one['image_grid_thw'])
    exact=True
    for j in range(len(ps)):
        active=pos[:,j,reg['attention_mask'][j].bool()][:,end:]
        expected=torch.arange(active.shape[-1],device=b.device)+end+int(delta.item())
        exact &= bool(torch.equal(active,expected[None,:].expand_as(active)))
    modes={}
    modes['direct']=evaluate_view(b,img,ps,False)[0]
    modes['single']=[evaluate_view(b,img,[p],False)[0][0] for p in ps]
    modes['language_kv']=evaluate_view(b,img,ps,True)[0]
    modes['vision']=visual_answers(b,img,ps)[0]
    for rows in modes.values():
        assert [r['tokens_sha'] for r in rows]==[r['tokens_sha'] for r in modes['direct']]
    return dict(positions_exact=exact,modes=modes)


def acquire():
    configure_worker();guard=generation_guard();fs,_=frames()
    tr=PeripheralFovealTeacher(REPO,[],ROOT/'q.sqlite',pf_mode='FACE_V6');b=tr.backend
    assert b.weight_sha==EXPECTED_WEIGHT_SHA
    tests=[]
    for t in DOMAINS:
        f=next(x for x in fs if x['target']==t);path=Path(f['image']);assert file_sha(path)==f['image_sha']
        with Image.open(path) as raw:im=raw.convert('RGB')
        order=np.argsort(f['track_ids'],kind='stable')[:3];boxes=[f['boxes_xywh'][i] for i in order]
        (x,y,w,h)=boxes[0];coord=f'{(x+w/2)/im.width:.3f} {(y+h/2)/im.height:.3f}'
        qs=sorted(f['queries'],key=lambda q:q['query'])
        qs=qs[:4]+qs[-3:]
        crop=b.upstream['crop_with_margin'](im,boxes[0],.2,None,8).resize((320,320))
        for view,img,ps in [('crop',crop,[tr.prompts['official_single'].format(coord=coord,sentence=q['text']) for q in qs]),
                            ('panel',render(im,boxes,False),[prompt(q['text'],'A') for q in qs])]:
            for j in (0,4):
                tests.append(dict(target=t,view=view,group=j,**check(b,img,ps[j:j+4])))
    weight=b.seal_frozen();tr.close();assert not guard
    atomic_json(ROOT/'checks.json',dict(tests=tests,weight=weight,gt=len(guard)))


if __name__=='__main__':
    if len(sys.argv)>1:acquire()
    else:
        ROOT.mkdir(exist_ok=True)
        cards,receipt=admit();assert cards
        atomic_json(ROOT/'admission.json',dict(card=cards[0],snapshot=receipt))
        subprocess.run([sys.executable,'-m','scripts.a800_face_prefix_numerics','worker'],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[0]),check=True)
