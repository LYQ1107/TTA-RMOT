"""Ground explicit scene points and independently recheck a disputed physical identity."""
from collections import defaultdict
import json
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image,ImageOps
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
import torch

from flex_uda.teacher.structure_prompts import chat_inputs
from scripts.a800_face_mirror_teacher import (ROOT as PREVIOUS,WORD,REPO,PUBLIC,EXPECTED_WEIGHT_SHA,PeripheralFovealTeacher,
        inputs,configure_worker,admit,generation_guard,read,file_sha,atomic_json)
from scripts.a800_face_predicate_ceiling import GROUPS,predicate,PAIRS

ROOT=PREVIOUS.parent/'face_point_glance_20261201'
PROMPT=('Point to the center of every distinct object matching the description "{expression}". '
        'Give coordinates relative to this entire image in the range 0 to 1000. '
        'Return only a JSON array of [x,y] pairs. If none match, return [].')


def unpack(text,ended):
    if not ended:return None,'truncated'
    value=text.strip()
    if value.startswith('```') and value.endswith('```'):
        value=value.split('\n',1)[-1].rsplit('```',1)[0].strip()
    try:
        arr=json.loads(value)
    except ValueError:
        return None,'invalid_json'
    if not isinstance(arr,list) or any(not isinstance(point,list) or len(point)!=2 or any(type(x) not in (int,float)
              or not np.isfinite(x) or not 0<=x<=1000 for x in point) for point in arr):
        return None,'invalid_coordinates'
    return np.array(arr,float).reshape(-1,2),('empty' if not arr else 'points')


def assign(points,boxes,size):
    b=np.array(boxes,float)
    answer=np.zeros(len(b),bool)
    if not len(points):return answer,[]
    p=points*np.array(size)/1000
    wh=b[:,2:]
    delta=(p[:,None,:]-(b[:,:2]+wh/2))/wh
    d=(delta**2).sum(2); inside=(abs(delta)<=.5+1e-12).all(2)
    penalty=len(points)+len(b)+1.
    matrix=np.hstack((np.where(inside,d,2*penalty),np.full((len(points),len(points)),penalty)))
    i,j=linear_sum_assignment(matrix)
    match=j<len(b)
    assert np.all(inside[i[match],j[match]])
    answer[j[match]]=True
    return answer,np.column_stack((i[match],j[match])).tolist()


def contract():
    boxes=[[0,0,50,40],[30,0,40,40]]
    a,ij=assign(np.array([[400,100],[200,100],[990,990]]),boxes,(100,100))
    assert a.all() and ij==[[0,1],[1,0]]
    assert unpack('[]',True)[1]=='empty' and unpack('[[1001,3]]',True)[0] is None
    assert unpack('[]',False)[0] is None


def point(b,im,msg):
    torch.cuda.synchronize();start=time.perf_counter()
    image=ImageOps.contain(im,(672,672))
    ins=chat_inputs(b,[image],[PROMPT.format(expression=msg)])
    n=ins['input_ids'].shape[1]
    b.pre_hook.remove();b.post_hook.remove()
    try:
        with torch.inference_mode():
            out=b.model.generate(**ins,do_sample=False,use_cache=True,max_new_tokens=96)
    finally:
        b.pre_hook=b.model.register_forward_pre_hook(b._before,with_kwargs=True)
        b.post_hook=b.model.register_forward_hook(b._after,with_kwargs=True)
    tail=out[0,n:].cpu().tolist()
    text=b.processor.tokenizer.decode(tail,skip_special_tokens=True)
    tok=b.model.generation_config.eos_token_id
    eos=[tok] if isinstance(tok,int) else list(tok)
    ended=bool(tail and tail[-1] in eos)
    val,status=unpack(text,ended)
    return dict(text=text,tokens=tail,ended=ended,status=status,points=val.tolist() if val is not None else None,
                visual_tokens=int((ins['input_ids']==b.model.config.image_token_id).sum()),wall=time.perf_counter()-start)


def binary(b,im,boxes,text,indices,template):
    torch.cuda.synchronize();start=time.perf_counter()
    rows=[];sec=0.
    for i in range(0,len(indices),4):
        ims=[];prompts=[]
        for j in indices[i:i+4]:
            x,y,w,h=boxes[j]
            pixel=b.upstream['crop_with_margin'](im,boxes[j],.2,None,8).resize((320,320))
            ims.append([pixel])
            coord=f'{(x+w/2)/im.width:.3f} {(y+h/2)/im.height:.3f}'
            prompts.append(template.format(coord=coord,sentence=text))
        aa=b.forward(ims,prompts);sec+=aa[0]['batch_forward_seconds']
        rows.extend([dict(p=a['yes_probability'],yes=a['yes_logit'],no=a['no_logit'],visual=a['visual_tokens']) for a in aa])
    return dict(rows=rows,wall=time.perf_counter()-start,forward=sec)


def acquire():
    contract();configure_worker();guard=generation_guard()
    fs,bank=inputs();donor=read(WORD/'count_seal.json')
    vids={}
    for f in fs:
        k=f['target'],f['video']
        if k not in vids or f['frame']<vids[k]['frame']:vids[k]=f
    tr=PeripheralFovealTeacher(REPO,[],ROOT/'teacher.sqlite',pf_mode='FACE_V6')
    b=tr.backend;assert b.weight_sha==EXPECTED_WEIGHT_SHA
    num=0;hashes={}
    for (t,v),f in sorted(vids.items()):
        path=Path(f['image']);assert file_sha(path)==f['image_sha']
        with Image.open(path) as opened:im=opened.convert('RGB')
        choices={}
        for q in sorted(f['queries'],key=lambda x:x['query']):
            choices.setdefault(predicate(q['text']),q)
        parents={}
        for direction,(model,target) in PAIRS.items():
            if target==t:
                src=WORD/'count'/direction/(v+'.json')
                assert file_sha(src)==donor['seals'][direction+'/'+v]
                parents[direction]={r['key']:r['indices'][0] for r in read(src) if r['view']=='CROP'}
        out=[]
        for group in GROUPS:
            if group not in choices:continue
            q=choices[group];r=bank[q['id']]
            boxes=r['boxes'];ids=np.array(r['track_ids']);text=q['text']
            def dense():return binary(b,im,boxes,text,list(range(len(ids))),tr.prompts['official_single'])
            if num%2==0:
                loc=point(b,im,text);crop=dense()
            else:
                crop=dense();loc=point(b,im,text)
            num+=1
            selection,pairs=assign(np.array(loc['points']),boxes,im.size) if loc['points'] is not None else (None,[])
            verify={};dirs={}
            for direction,perquery in parents.items():
                held=np.isin(np.arange(len(ids)),perquery[q['id']])
                selected=selection if selection is not None else held
                priority=np.lexsort((ids,abs(expit(np.array(r['margins'][PAIRS[direction][0]],float))-.5),~(selected!=held)))
                j=int(priority[0])
                if j not in verify:
                    verify[j]=binary(b,im,boxes,text,[j],tr.prompts['official_single'])
                checked=selected.copy();control=held.copy()
                checked[j]=control[j]=verify[j]['rows'][0]['p']>.5
                dirs[direction]=dict(j=j,parent=held.tolist(),point=selected.tolist(),review=checked.tolist(),control=control.tolist())
            out.append(dict(key=q['id'],group=group,text=text,loc=loc,assignment=pairs,dense=crop,checks=verify,directions=dirs))
        dst=ROOT/'sealed'/t/(v+'.json');dst.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(dst,dict(items=out,source=f['image_sha'],size=im.size,t=f['t'],frame=f['frame'],gt=len(guard)))
        hashes[str(dst)]=file_sha(dst)
    final=b.seal_frozen();tr.close();assert not guard
    atomic_json(ROOT/'forecast_seal.json',dict(units=hashes,queries=num,weight=final,gt=0,peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    if len(sys.argv)>1:
        acquire()
    else:
        cards,snapshot=admit();assert cards
        ROOT.mkdir(exist_ok=True);atomic_json(ROOT/'admission.json',dict(card=cards[0],snapshot=snapshot,cap=.16))
        subprocess.run([sys.executable,'-m','scripts.a800_face_point_glance','worker'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[0]),check=True)
