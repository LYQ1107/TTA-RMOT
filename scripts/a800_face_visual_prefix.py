"""Test exact image-prefix sharing on official candidate lists and source questions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from flex_uda.teacher.visual_prefix import evaluate_view, synchronized
from flex_uda.teacher.shared_visual_features import visual_answers
from scripts.a800_face_group_glance import render, prompt
from scripts.a800_face_point_glance import (ROOT as PREV, REPO, PUBLIC, EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher,
    configure_worker, generation_guard, inputs, admit, atomic_json, file_sha, read)

VISION_ONLY=os.environ.get('FACE_SHARE_VISION_ONLY')=='1'
ROOT=PREV.parent/('face_shared_vision_pixels_20261201' if VISION_ONLY else 'face_visual_prefix_pixels_20261201')
DOMAINS=('Dance','KITTI-V2','SportsMOT')


def frames():
    source,bank=inputs()
    chosen={}
    for f in sorted(source,key=lambda v:(v['target'],v['video'],v['frame'])):
        chosen.setdefault((f['target'],f['video']),f)
    for f in chosen.values():
        row=bank[f['queries'][0]['id']]
        assert np.array_equal(f['track_ids'],row['track_ids'])
        with Image.open(f['image']) as img:
            width,height=img.size
        xyxy=np.asarray(row['boxes'],float).copy()
        xyxy[:,2:]+=xyxy[:,:2]
        np.testing.assert_allclose(xyxy/[width,height,width,height],f['boxes'],rtol=1e-8,atol=1e-8)
        assert all(bank[q['id']]['boxes']==row['boxes'] for q in f['queries'])
        f['boxes_xywh']=row['boxes']
    return list(chosen.values()),bank


def measure(f, teacher, ordinal):
    original=Path(f['image'])
    assert file_sha(original)==f['image_sha']
    with Image.open(original) as im:
        image=im.convert('RGB')
    ids=f['track_ids']; order=np.argsort(ids,kind='stable').tolist()
    qs=sorted(f['queries'],key=lambda q:q['query'])
    views=[('crop',False),('crop',True),('panel',False),('panel',True)]
    arms={}
    for view,share in views[ordinal%4:]+views[:ordinal%4]:
        costs=Counter(); answers={}
        channel=view+('_shared' if share else '_direct')
        torch.cuda.reset_peak_memory_stats()
        started=synchronized()
        width=1 if view=='crop' else 3
        for start in range(0,len(order),width):
            group=order[start:start+width]; boxes=[f['boxes_xywh'][idx] for idx in group]
            if view=='crop':
                (x,y,w,h),=boxes
                img=teacher.backend.upstream['crop_with_margin'](image,boxes[0],.2,None,8).resize((320,320))
                coord=f'{(x+w/2)/image.width:.3f} {(y+h/2)/image.height:.3f}'
                prompts=[teacher.prompts['official_single'].format(coord=coord,sentence=q['text']) for q in qs]
            else:
                img=render(image,boxes,False)
                prompts=[prompt(q['text'],'ABC'[j]) for j in range(len(group)) for q in qs]
            if share and VISION_ONLY:
                rows,receipt=visual_answers(teacher.backend,img,prompts)
            else:
                rows,receipt=evaluate_view(teacher.backend,img,prompts,share)
            costs.update(receipt)
            pixels=hashlib.sha256(img.tobytes()).hexdigest()
            for j,idx in enumerate(group):
                for k,q in enumerate(qs):
                    answers.setdefault(q['id'],{})[str(ids[idx])]=dict(**rows[j*len(qs)+k],image=pixels)
        costs['wall']=synchronized()-started
        costs['peak_bytes']=torch.cuda.max_memory_allocated()
        arms[channel]=dict(costs=costs,answers=answers)
    return dict(target=f['target'], video=f['video'],frame=f['frame'],image_sha=f['image_sha'],ids=ids,arms=arms)


def agreement(unit):
    outcomes=[]
    for view in ('crop','panel'):
        a=unit['arms'][view+'_direct']['answers'];b=unit['arms'][view+'_shared']['answers']
        for k in a:
            assert a[k].keys()==b[k].keys()
            for identity,raw in a[k].items():
                other=b[k][identity]
                assert raw['tokens_sha']==other['tokens_sha'] and raw['image']==other['image']
                outcomes.append((int((raw['p']>.5)!=(other['p']>.5)),abs(raw['p']-other['p'])))
    return outcomes


def worker(domain,phase):
    configure_worker()
    guard=generation_guard()
    selected,_=frames(); units=[f for f in selected if f['target']==domain]
    if phase=='pilot': units=units[:1]
    else: units=units[1:]
    dest=ROOT/'raw'/domain
    dest.mkdir(parents=True,exist_ok=True)
    teacher=PeripheralFovealTeacher(REPO,[],ROOT/(domain+'_'+phase+'.sqlite'),pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    for n,f in enumerate(units):
        existing=dest/(f['video']+'.json')
        if existing.exists():
            agreement(read(existing))
            continue
        row=measure(f,teacher,DOMAINS.index(domain)+n+(phase=='rest'))
        agreement(row)
        assert not guard
        atomic_json(dest/(f['video']+'.json'),row)
        print(domain,f['video'],row['arms']['panel_shared']['costs']['questions'],flush=True)
    weight=teacher.backend.seal_frozen();teacher.close();assert not guard
    atomic_json(ROOT/(domain+'_'+phase+'_complete.json'),dict(weight=weight,gt=len(guard),units=len(units)))


def run():
    ROOT.mkdir(exist_ok=True)
    cards,receipt=admit()
    assert cards
    cards=cards[:3]
    atomic_json(ROOT/'admission.json',dict(cards=cards,snapshot=receipt,cap=.16))
    def launch(item):
        domain,phase=item
        card=cards[DOMAINS.index(domain)%len(cards)]
        with (ROOT/(domain+'_'+phase+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_visual_prefix','worker',domain,phase],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=card),stdout=log,stderr=subprocess.STDOUT,check=True)
    def stage(phase):
        # Keep each admitted card on a single worker when fewer than three are available.
        def lane(i):
            for domain in DOMAINS[i::len(cards)]:
                receipt=ROOT/(domain+'_'+phase+'_complete.json')
                if not receipt.exists():launch((domain,phase))
        with ThreadPoolExecutor(len(cards)) as executor:list(executor.map(lane,range(len(cards))))
    stage('pilot')
    samples=[]
    for domain in DOMAINS:
        for f in sorted((ROOT/'raw'/domain).glob('*.json'))[:1]:
            samples+=agreement(read(f))
    flip,mae=np.mean(samples,axis=0)
    atomic_json(ROOT/'pilot_check.json',dict(decisions=len(samples),flip=float(flip),mae=float(mae)))
    if flip>.01 or mae>.005:
        raise RuntimeError(f'Pilot numerical check: flip {flip}, MAE {mae}')
    stage('rest')
    paths=sorted((ROOT/'raw').glob('*/*.json'))
    assert len(paths)==24
    receipt={str(p):file_sha(p) for p in paths}
    atomic_json(ROOT/'forecast_seal.json',dict(sha=receipt,worker_receipts={str(p):file_sha(p) for p in ROOT.glob('*_complete.json')},
                                              pilot=read(ROOT/'pilot_check.json')))


if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:worker(sys.argv[2],sys.argv[3])
