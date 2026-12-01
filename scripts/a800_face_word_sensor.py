"""Read first-token word probabilities using one frozen forward per subject and view."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import os
import re
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from scipy.special import logsumexp
import torch

from flex_uda.teacher.peripheral_foveal_views import _causal_history, _draw_peripheral_frame
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_region_memory_sensor import (
    REPO, PUBLIC, EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, configure_worker,
    INPUT, generation_guard, admit, atomic_json, file_sha, read, inputs)
from scripts.a800_face_stream25 import cases

ROOT = INPUT.parent/'face_word_evidence_20261201'
PROMPT = 'Give one English word for the most visually distinctive trait of the tracked subject in the close-up. Answer with the word only.'
VIEWS = ('CROP','DUAL')


def words(text):
    return re.findall('[a-z0-9]+',text.lower())


def official_queries():
    result = {}
    for c in cases():
        key = c['target'],c['evaluated_video']
        if key not in result:
            path = Path(c['temporal_queries'])
            assert file_sha(path)==c['temporal_queries_sha256']
            result[key] = [r['query_text'] for r in read(path)['queries']]
    return result


def token_sets(texts,tokenizer):
    output = {}
    for w in sorted({w for t in texts for w in words(t)}):
        spellings = {s+x for s in ('',' ') for x in (w,w.capitalize())}
        enc = [tokenizer.encode(s,add_special_tokens=False) for s in spellings]
        output[w] = sorted({int(seq[0]) for seq in enc if len(seq)==1})
    return output


@lru_cache(maxsize=2)
def video_bank(target,video):
    v = subset_metadata(target,video)['videos'][video]
    return np.array(v['observations']),v['lines']


def groups(f,boxes,b):
    image = Path(f['image'])
    assert file_sha(image)==f['image_sha']
    with Image.open(image) as opened:
        src = opened.convert('RGB')
    t = f['t']
    target = f['target']
    obs,lines = video_bank(target,f['video'])
    by_track = defaultdict(list)
    for i in np.flatnonzero(obs[:,0]<=t):
        tr = int(obs[i,1])
        if tr in f['track_ids']:
            x,y,w,h = map(float,lines[i].split(',')[2:6])
            by_track[tr].append(SimpleNamespace(frame_id=int(obs[i,0]),bbox_xyxy=(x,y,x+w,y+h)))
    all_groups,used = {k:[] for k in VIEWS},[]
    for tr,box in zip(f['track_ids'],boxes,strict=True):
        history = _causal_history(by_track[tr],t,{'Dance':2,'KITTI-V2':1,'SportsMOT':3}[target])
        x,y,w,h = box
        assert history[-1].frame_id==t
        np.testing.assert_allclose(history[-1].bbox_xyxy,(x,y,x+w,y+h),atol=1e-4)
        periph,trail = _draw_peripheral_frame(src,history[-1],history,max_side=672,draw_trail=True)
        crop = b.upstream['crop_with_margin'](src,box,.2,None,8).resize((320,320))
        all_groups['CROP'].append([crop])
        all_groups['DUAL'].append([periph,crop])
        used.append(dict(frames=[o.frame_id for o in history],trail=trail))
    return all_groups,used


def forward(b,images):
    messages = [[dict(role='user',content=[*[dict(type='image',image=im) for im in g],
                                            dict(type='text',text=PROMPT)])] for g in images]
    b.processor.tokenizer.padding_side='left'
    ins = b.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                return_tensors='pt',return_dict=True,padding=True).to(b.device)
    b.capture=[]
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        scores = b.model(**ins,logits_to_keep=1).logits[:,-1].float().log_softmax(-1).cpu().numpy()
    elapsed = time.perf_counter()-start
    assert np.isfinite(scores).all() and len(b.capture)==len(images)
    for i,r in enumerate(b.capture):
        np.testing.assert_allclose(scores[i,b.yes_id]-scores[i,b.no_id],r['yes_logit']-r['no_logit'],atol=4e-5)
    return scores,elapsed,sum(r['visual_tokens'] for r in b.capture)


def collapse(raw,mapping):
    return np.stack([logsumexp(raw[:,ids],axis=1) for ids in mapping.values() if ids],axis=1)


def gray(b,group):
    ident = '_'.join('%dx%d'%im.size for im in group)
    root = ROOT/'gray'/ident
    root.mkdir(exist_ok=True,parents=True)
    if not (root/'seal.json').exists():
        arr,sec,tok = forward(b,[[Image.new('RGB',im.size,(127,127,127)) for im in group]])
        np.save(root/'logp.npy',arr)
        atomic_json(root/'seal.json',dict(sha=file_sha(root/'logp.npy'),seconds=sec,tokens=tok,prompt=PROMPT,weight=b.weight_sha))
    saved = read(root/'seal.json')
    assert file_sha(root/'logp.npy')==saved['sha'] and saved['weight']==b.weight_sha and saved['prompt']==PROMPT
    return np.load(root/'logp.npy'),ident


def process(i,f,bank,b,mapping):
    root = ROOT/'frames'/str(i)
    root.mkdir(parents=True,exist_ok=True)
    if (root/'seal.json').exists():
        rec = read(root/'seal.json')
        assert rec['image']==f['image_sha'] and rec['mapping']==mapping and rec['sha']==file_sha(root/'words.npz')
        return
    groups_,hist = groups(f,bank[f['queries'][0]['id']]['boxes'],b)
    arrs,cost = {},{}
    for view in VIEWS:
        images = groups_[view]
        prior,key = gray(b,images[0])
        arrs[view+'_gray'] = collapse(prior,mapping)[0]
        values = []
        seconds,tokens = 0.,0
        for j in range(0,len(images),4):
            raw,sec,tok = forward(b,images[j:j+4])
            values.append(collapse(raw,mapping))
            seconds+=sec
            tokens+=tok
        arrs[view]=np.concatenate(values)
        cost[view]=dict(samples=len(images),seconds=seconds,tokens=tokens,gray=key)
    np.savez_compressed(root/'words.npz',**arrs)
    atomic_json(root/'seal.json',dict(sha=file_sha(root/'words.npz'),image=f['image_sha'],weight=b.weight_sha,
                mapping=mapping,prompt=PROMPT,cost=cost,history=hist,track_ids=f['track_ids'],t=f['t'],gt=0))


def worker(scope):
    configure_worker()
    guard = generation_guard()
    frames,bank = inputs()
    texts = official_queries()
    ids = list(range(len(frames))) if scope=='full' else sorted(next(i for i,f in enumerate(frames) if f['target']==t) for t in set(f['target'] for f in frames))
    teacher = PeripheralFovealTeacher(REPO,[],ROOT/'teacher.sqlite',pf_mode='FACE_V6')
    b = teacher.backend
    assert b.weight_sha==EXPECTED_WEIGHT_SHA
    vocabs = {}
    for i in ids:
        f = frames[i]
        key = f['target'],f['video']
        if key not in vocabs:
            vocabs[key]=token_sets(texts[key],b.processor.tokenizer)
        process(i,f,bank,b,vocabs[key])
    frozen = b.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(ROOT/(scope+'_seal.json'),dict(seals={i:file_sha(ROOT/'frames'/str(i)/'seal.json') for i in ids},
                frozen=frozen,GT_open_attempts=len(guard)))
    print(scope,len(ids),flush=True)


if __name__=='__main__':
    scope=sys.argv[1]
    if len(sys.argv)>2:
        worker(scope)
    else:
        ROOT.mkdir(exist_ok=True,parents=True)
        cards,snapshot=admit()
        assert cards
        atomic_json(ROOT/('admission_'+scope+'.json'),dict(device=cards[0],snapshot=snapshot))
        subprocess.run([sys.executable,'-m','scripts.a800_face_word_sensor',scope,'worker'],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[0]),check=True)
