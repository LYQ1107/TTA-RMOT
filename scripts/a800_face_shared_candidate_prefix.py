"""Measure candidate isolation and exact sharing of a causal scene in three domains."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image,ImageDraw,ImageOps
import torch

from flex_uda.a100.mechanism import metadata
from flex_uda.teacher.branch_foveal_views import contract,measure
from flex_uda.teacher.structure_prompts import chat_inputs
from flex_uda.teacher.visual_prefix import synchronized,readout,token_sha
from scripts.a800_face_point_glance import ROOT as PREV, REPO, PUBLIC, EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_point_glance import configure_worker,generation_guard,inputs,admit,atomic_json,file_sha,read
from scripts.a800_face_group_glance import FONT
from scripts.a800_face_chromatic import FPS

OUT=PREV.parent/'face_shared_candidate_prefix_20261201'
ARMS=('CROP','PACK','BRANCH','SWAP')
DOMAINS=('Dance','KITTI-V2','SportsMOT')
LETTERS='ABCD'


def digest(s):
    return sha256(s.encode()).hexdigest()


def choose():
    frames,bank=inputs();totals=Counter();chosen=[]
    for row in sorted(frames,key=lambda f:(f['target'],f['video'],f['t'])):
        t,v=row['target'],row['video']
        if len(row['track_ids'])<3 or totals[t,v]>=4:continue
        totals[t,v]+=1
        qs=sorted(row['queries'],key=lambda q:digest(f"{v}/{row['t']}/{q['query']}"))[:4]
        for j,q in enumerate(qs):
            src=bank[q['id']]
            assert src['track_ids']==row['track_ids'] and len(src['boxes'])==len(row['track_ids'])
            n=min(3+j%2,len(src['track_ids']))
            seed=int(digest(f"0/{t}/{v}/{row['t']}/{q['query']}")[:8],16)
            idx=np.random.RandomState(seed).choice(len(src['track_ids']),n,replace=False)
            indexes=sorted(idx.tolist(),key=lambda k:src['track_ids'][k])
            chosen.append(dict(target=t,video=v,frame=row['frame'],t=row['t'],query=q['query'],key=q['id'],text=q['text'],
              image=row['image'],image_sha=row['image_sha'],tracks=[src['track_ids'][k] for k in indexes],
              boxes=[src['boxes'][k] for k in indexes],index=indexes))
    return chosen


@lru_cache(maxsize=2)
def track_geometry(target,video):
    b=metadata(target)['videos'][video]
    pairs=np.asarray(b['observations']);boxes=np.array([r.split(',')[2:6] for r in b['lines']],float)
    return {int(tr):(pairs[pairs[:,1]==tr,0],boxes[pairs[:,1]==tr]) for tr in np.unique(pairs[:,1])}


def history(item):
    f=item['t'];delta=max(1,round(.16*FPS[item['target']]))
    bank=track_geometry(item['target'],item['video'])
    points=[];times=[]
    for tr,box in zip(item['tracks'],item['boxes'],strict=True):
        time,loc=bank[tr]
        lookup=dict(zip(time,loc,strict=True))
        assert f in lookup
        np.testing.assert_allclose(lookup[f],box,atol=1e-8)
        eligible=[j for j in (f-3*delta,f-2*delta,f-delta,f) if j in lookup]
        points.append([(float(lookup[j][0]+lookup[j][2]*.5),float(lookup[j][1]+lookup[j][3]*.5)) for j in eligible])
        times.append(eligible)
    return points,times


def render(im,boxes,trail,code):
    scene=ImageOps.contain(im,(672,448))
    sx,sy=scene.width/im.width,scene.height/im.height
    assert sx>0 and sy>0
    draw=ImageDraw.Draw(scene)
    for box,path,letter in zip(boxes,trail,code,strict=True):
        x,y,w,h=box
        rect=(x*sx,y*sy,(x+w)*sx,(y+h)*sy)
        draw.rectangle(rect,outline='#ff2828',width=2)
        points=[(a*sx,b*sy) for a,b in path]
        if len(points)>1:draw.line(points,fill='#2ceace',width=2)
        for cx,cy in points:draw.ellipse((cx-2,cy-2,cx+2,cy+2),fill='#2ceace')
        draw.text((max(0,min(x*sx,scene.width-22)),max(0,y*sy-16)),letter,font=FONT,fill='white',stroke_width=2,stroke_fill='black')
    return scene


def prompts(text,letters):
    guide='Image 1 is one marked scene. Every red box identifies a different candidate; the cyan marks show only past movement. '
    return [f'{guide}Image 2 shows only the close-up of candidate {letter}. '
            f'Does candidate {letter} match the referring expression "{text}"? Judge only candidate {letter}. Answer Yes or No.'
            for letter in letters]


@torch.inference_mode()
def crop(backend,crops,q):
    start=synchronized();data=chat_inputs(backend,crops,q)
    seq=[x[m.bool()].tolist() for x,m in zip(data['input_ids'],data['attention_mask'],strict=True)]
    before=synchronized();hidden=backend.model.model(**data,use_cache=False).last_hidden_state[:,-1,:]
    rows=readout(backend,hidden);end=synchronized()
    for row,raw in zip(rows,seq,strict=True):row.update(tokens_sha=token_sha(raw),total_tokens=len(raw))
    n=len(seq)
    return rows,dict(wall=end-start,model=end-before,prep=before-start,encoded_images=n,
                     visual_tokens=sum(s.count(backend.model.config.image_token_id) for s in seq),questions=n)


def one(teacher,item,ordinal):
    start=time.perf_counter();b=teacher.backend
    path=Path(item['image']);assert file_sha(path)==item['image_sha']
    with Image.open(path) as opened:im=opened.convert('RGB')
    open_seconds=time.perf_counter()-start
    start=time.perf_counter()
    crops=[b.upstream['crop_with_margin'](im,box,.2,None,8).resize((320,320)) for box in item['boxes']]
    crop_seconds=time.perf_counter()-start
    coord=[f'{(x+w/2)/im.width:.3f} {(y+h/2)/im.height:.3f}' for x,y,w,h in item['boxes']]
    ref=[teacher.prompts['official_single'].format(coord=c,sentence=item['text']) for c in coord]
    n=len(crops);letters=LETTERS[:n]
    scene={}
    for code in (letters,letters[::-1]):
        begin=time.perf_counter()
        traj,times=history(item)
        assert all(x and max(x)<=item['t'] for x in times)
        pic=render(im,item['boxes'],traj,code)
        scene[code]=(pic,time.perf_counter()-begin,sha256(pic.tobytes()).hexdigest())
    by={}
    offset=ordinal%len(ARMS)
    for arm in ARMS[offset:]+ARMS[:offset]:
        torch.cuda.reset_peak_memory_stats()
        if arm=='CROP':
            scores,cost=crop(b,crops,ref)
            cost.update(total=cost['wall']+crop_seconds+open_seconds)
            mark=None;cmd=ref
        else:
            code=letters[::-1] if arm=='SWAP' else letters
            pic,sec,mark=scene[code];cmd=prompts(item['text'],code)
            scores,cost=measure(b,pic,crops,cmd,arm!='PACK')
            cost.update(total=cost['wall']+crop_seconds+open_seconds+sec)
        b.check_versions()
        cost['peak']=torch.cuda.max_memory_allocated()
        by[arm]=dict(rows=scores,cost=cost,scene=mark,prompt_sha=[digest(q) for q in cmd])
    a=by['PACK'];b1=by['BRANCH']
    assert a['scene']==b1['scene'] and a['prompt_sha']==b1['prompt_sha']
    assert [x['tokens_sha'] for x in a['rows']]==[x['tokens_sha'] for x in b1['rows']]
    panel=scene[letters][0]
    if ordinal==0:
        # Confirm both processed token streams against the original processor on real images.
        msgs=[[dict(role='user',content=[dict(type='image',image=panel),dict(type='image',image=f),
                   dict(type='text',text=p)])] for f,p in zip(crops,prompts(item['text'],letters),strict=True)]
        teacher.backend.processor.tokenizer.padding_side='left'
        std=teacher.backend.processor.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True,
                                                          return_tensors='pt',padding=True)
        assert [token_sha(ids[mask.bool()].tolist()) for ids,mask in zip(std['input_ids'],std['attention_mask'])]==[x['tokens_sha'] for x in a['rows']]
    return dict(item=item,arms=by,causal_frames=times,images_crop=[sha256(im.tobytes()).hexdigest() for im in crops])


def worker(shard,phase):
    configure_worker();guard=generation_guard()
    items=read(OUT/'plan.json')['data'][str(shard)]
    n=1 if phase=='pilot' else len(items)
    prefix=items[:n] if phase=='pilot' else items[1:]
    teacher=PeripheralFovealTeacher(REPO,[],OUT/f'{phase}_{shard}.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    files={}
    for i,item in enumerate(prefix):
        path=OUT/'raw'/item['target']/item['video']/(digest(item['key'])+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            packet=one(teacher,item,i);assert not guard
            atomic_json(path,packet)
        else:
            assert read(path)['item']==item
        files[str(path)]=file_sha(path)
    frozen=teacher.backend.seal_frozen()
    teacher.close();assert not guard
    atomic_json(OUT/f'{phase}_{shard}.json',dict(gt=len(guard),frozen=frozen,files=files))


def launch():
    contract()
    OUT.mkdir(parents=True,exist_ok=True);items=choose()
    cards,snap=admit();cards=cards[:6];assert cards
    groups={i:[] for i in range(len(cards))}
    for j,x in enumerate(items):groups[j%len(cards)].append(x)
    atomic_json(OUT/'plan.json',dict(data=groups,items=len(items),cards=cards,admission=snap,cap=.16))
    manifests={}
    def stage(phase):
        def job(i):
            with (OUT/f'{phase}_{i}.log').open('a') as log:
                subprocess.run([sys.executable,'-m','scripts.a800_face_shared_candidate_prefix','worker',str(i),phase],
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(job,groups))
        for i in groups:
            s=read(OUT/f'{phase}_{i}.json')
            assert not s['gt'] and s['frozen']['frozen_parameters_unchanged']
            manifests.update(s['files'])
    stage('pilot')
    scores=[]
    for f in manifests:
        rows=read(Path(f))['arms'];p=np.array([x['p'] for x in rows['PACK']['rows']]);q=np.array([x['p'] for x in rows['BRANCH']['rows']])
        scores.extend(zip(p,q,strict=True))
    p,q=np.array(scores).T
    validation=dict(n=len(p),mae=float(abs(p-q).mean()),maximum=float(abs(p-q).max()),flips=int(((p>.5)!=(q>.5)).sum()))
    atomic_json(OUT/'pilot_check.json',validation)
    assert validation['mae']<.025 and validation['flips']<=max(1,len(p)*.02),validation
    stage('rest')
    assert len(manifests)==len(items) and all(file_sha(Path(f))==h for f,h in manifests.items())
    atomic_json(OUT/'before_GT.json',dict(files=manifests,gt=0,plan=file_sha(OUT/'plan.json'),pilot=validation))


if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3])
    else:launch()
