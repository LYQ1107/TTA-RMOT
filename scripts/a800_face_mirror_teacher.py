"""Measure reflection and lateral-word interventions on the same frozen teacher."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image,ImageOps
from flex_uda.teacher.peripheral_foveal_views import PF_DUAL_PROMPT
from scripts.a800_face_spatial_factor import PATTERN,parse
from scripts.a800_face_word_sensor import (ROOT as WORD,REPO,PUBLIC,EXPECTED_WEIGHT_SHA,PeripheralFovealTeacher,
        generation_guard,configure_worker,admit,atomic_json,file_sha,read,inputs,groups)

ROOT=WORD.parent/'face_mirror_teacher_20261201'
ARMS=('O','S','M','E','N')
IGNORE=('Image 1 shows the full scene with the marked target and its causal trail when available. '
        'Image 2 shows a close-up of the same target. In this description, ignore only the left/right '
        'location or the side of the team. Does this target satisfy the remaining description: '
        '"{expression}"? Answer Yes or No.')


def swap(text):
    match=PATTERN.search(text)
    key='loc' if match['loc'] else 'team'
    start,end=match.span(key)
    word=match[key]
    replacement='right' if word.lower()=='left' else 'left'
    if word.isupper():
        replacement=replacement.upper()
    elif word.istitle():
        replacement=replacement.title()
    return text[:start]+replacement+text[end:]


def contract():
    for s in ('on the Left-hand side','players in the right-side team','a car located to the LEFT'):
        assert swap(swap(s))==s and parse(s)[0]!=parse(swap(s))[0]
    pixels=np.arange(3*5*3,dtype='uint8').reshape(3,5,3)
    np.testing.assert_array_equal(np.asarray(ImageOps.mirror(Image.fromarray(pixels))),pixels[:,::-1])


def pixels(images):
    return [sha256(im.tobytes()).hexdigest() for im in images]


def process(i,f,bank,backend):
    clock=time.perf_counter()
    folder=ROOT/'frames'/str(i)
    folder.mkdir(parents=True,exist_ok=True)
    qs=[q for q in f['queries'] if parse(q['text'])]
    boxes=bank[qs[0]['id']]['boxes']
    assert all(bank[q['id']]['boxes']==boxes and bank[q['id']]['track_ids']==f['track_ids'] for q in qs)
    images,histories=groups(f,boxes,backend)
    with Image.open(Path(f['image'])) as src:
        width=src.width
    rendered={}
    hashes={}
    for j,items in enumerate(images['DUAL']):
        rendered[j,False]=items
        rendered[j,True]=[ImageOps.mirror(im) for im in items]
        hashes[j]=[pixels(rendered[j,flip]) for flip in (False,True)]
        assert max(histories[j]['frames'])<=f['t']
    requests={}
    plan=[]
    for q in qs:
        side,kind,_=parse(q['text'])
        for j,box in enumerate(boxes):
            addr=[]
            for arm in ARMS:
                sentence=swap(q['text']) if arm in ('S','E') else q['text']
                prompt=(IGNORE if arm=='N' else PF_DUAL_PROMPT).format(expression=sentence,trail_note=' with its past trail when available')
                key=(j,arm in ('M','E'),prompt)
                if key not in requests:
                    requests[key]=len(requests)
                addr.append(requests[key])
            x=np.clip((box[0]+box[2]/2)/width,.05,.95)
            plan.append(dict(key=q['id'],kind=kind,index=j,track=f['track_ids'][j],z=(x if side=='right' else 1-x),measure=addr))
    ordered=list(requests)
    records=[]
    cost=Counter()
    for start in range(0,len(ordered),4):
        keys=ordered[start:start+4]
        out=backend.forward([rendered[j,flip] for j,flip,_ in keys],[s for _,_,s in keys])
        cost['batches']+=1
        elapsed=out[0]['batch_forward_seconds']
        cost['forward_seconds']+=elapsed
        for (j,flip,s),a in zip(keys,out,strict=True):
            records.append(dict(track=f['track_ids'][j],mirror=flip,prompt=s,yes=a['yes_logit'],no=a['no_logit'],
                         prob=a['yes_probability'],tokens=a['visual_tokens'],batch_seconds=elapsed,batch_size=len(keys),
                         prompt_sha=sha256(s.encode()).hexdigest()))
            cost['tokens']+=a['visual_tokens']
    cost.update(actual=len(records),logical=len(plan)*5,wall_seconds=time.perf_counter()-clock)
    atomic_json(folder/'responses.json',dict(records=records,links=plan))
    atomic_json(folder/'seal.json',dict(target=f['target'],video=f['video'],t=f['t'],image=f['image_sha'],width=width,
                weight=backend.weight_sha,history=histories,image_groups=hashes,cost=cost,sha=file_sha(folder/'responses.json'),gt=0))


def check_frame(i,f):
    d=ROOT/'frames'/str(i)
    r=read(d/'seal.json')
    assert r['sha']==file_sha(d/'responses.json') and r['image']==f['image_sha'] and r['weight']==EXPECTED_WEIGHT_SHA and r['gt']==0
    return file_sha(d/'seal.json')


def worker(plan,card):
    configure_worker()
    guard=generation_guard()
    frames,bank=inputs()
    teacher=PeripheralFovealTeacher(REPO,[],ROOT/('worker_'+card+'.sqlite'),pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    for i in read(plan)['shards'][card]:
        process(i,frames[i],bank,teacher.backend)
    frozen=teacher.backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(ROOT/'logs'/(plan.stem+'_'+card+'_receipt.json'),dict(frozen=frozen,gt=len(guard)))


def launch(scope):
    contract()
    frames,_=inputs()
    ids=[i for i,f in enumerate(frames) if any(parse(q['text']) for q in f['queries'])]
    if scope=='smoke':
        ids=[next(i for i in ids if frames[i]['target']==target) for target in ('KITTI-V2','SportsMOT')]
    logs=ROOT/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    cards,snapshot=admit()
    assert cards
    shards=defaultdict(list)
    load=Counter()
    for i in sorted(ids,key=lambda i:-sum(bool(parse(q['text'])) for q in frames[i]['queries'])*len(frames[i]['track_ids'])):
        if (ROOT/'frames'/str(i)/'seal.json').exists():
            check_frame(i,frames[i])
            continue
        g=min(cards,key=lambda g:load[g])
        shards[g].append(i)
        load[g]+=sum(bool(parse(q['text'])) for q in frames[i]['queries'])*len(frames[i]['track_ids'])
    plan=logs/(scope+'.json')
    atomic_json(plan,dict(shards=shards,snapshot=snapshot,cap=.16))
    def run(g):
        with (logs/(scope+'_'+g+'.log')).open('a') as out:
            subprocess.run([sys.executable,'-m','scripts.a800_face_mirror_teacher','worker',str(plan),g],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=out,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        list(pool.map(run,shards))
    atomic_json(ROOT/(scope+'_seal.json'),dict(units={i:check_frame(i,frames[i]) for i in ids},arms=ARMS))


if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(Path(sys.argv[2]),sys.argv[3])
    else:
        launch(sys.argv[1])
