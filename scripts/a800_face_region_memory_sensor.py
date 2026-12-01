"""Read contextual region descriptors from the original frozen teacher visual tower."""
from collections import Counter
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image,ImageOps
import torch

from flex_uda.teacher.structure_prompts import chat_inputs
from flex_uda.active.frozen_spatial_attention import region_weights
from scripts.a800_face_foveal_transfer import extract
from scripts.a800_face_attribute_probe import inputs
from scripts.a800_face_token_attention import REPO,PUBLIC,EXPECTED_WEIGHT_SHA,PeripheralFovealTeacher,configure_worker
from scripts.a800_face_query_allocation import INPUT,generation_guard,admit,atomic_json,file_sha,read

ROOT = INPUT.parent/'face_region_memory_20261201'
PROMPT = 'Is there a visible object in this image? Answer Yes or No.'


def normalize(x):
    return x/np.maximum(1e-12,np.linalg.norm(x,axis=1,keepdims=True))


def encode(b,images,test=False):
    ins = chat_inputs(b,images,[PROMPT]*len(images))
    visual = b.model.model.visual
    grids = ins['image_grid_thw']
    merge = b.model.config.vision_config.spatial_merge_size
    shape = grids.cpu().numpy().astype(int)
    assert (shape[:,0]==1).all() and not (shape[:,1:]%merge).any()
    dims = shape[:,1:]//merge
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        emb,_ = visual(ins['pixel_values'].to(visual.dtype),grid_thw=grids)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    if test:
        records = []
        def get(_mod,_args,out):
            records.append(out[0].detach())
        with torch.inference_mode():
            ref = b.model(**ins,logits_to_keep=1).logits[:,-1,[b.yes_id,b.no_id]]
            hook = visual.register_forward_hook(get)
            try:
                replay = b.model(**ins,logits_to_keep=1).logits[:,-1,[b.yes_id,b.no_id]]
            finally:
                hook.remove()
        assert len(records)==1 and torch.equal(records[0],emb) and torch.equal(ref,replay)
    cuts = np.cumsum(np.prod(dims,axis=1))[:-1]
    result = np.split(emb.float().cpu().numpy(),cuts)
    return result,dims,elapsed


def one(i,f,bank,b,test):
    d = ROOT/'frames'/str(i)
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():
        old = read(d/'sealed.json')
        assert old['image']==f['image_sha'] and old['features']==file_sha(d/'features.npz')
        return
    image = Path(f['image'])
    assert file_sha(image)==f['image_sha'] and EXPECTED_WEIGHT_SHA==b.weight_sha
    with Image.open(image) as opened:
        src = opened.convert('RGB')
    boxes = bank[f['queries'][0]['id']]['boxes']
    t0 = time.perf_counter()
    scene = ImageOps.contain(src,(672,672))
    full,dims,seconds = encode(b,[scene],test)
    h,w = dims[0]
    periph = normalize(region_weights(f['boxes'],h,w)@full[0])
    crops = [b.upstream['crop_with_margin'](src,box,.2,None,8).resize((320,320)) for box in boxes]
    whole = []
    crop_tokens = 0
    crop_sec = 0.
    for start in range(0,len(crops),4):
        v,hw,sec = encode(b,crops[start:start+4],test and start==0)
        whole.extend(x.mean(0) for x in v)
        crop_tokens += sum(len(x) for x in v)
        crop_sec += sec
    local = normalize(np.stack(whole))
    rgb = extract(src,boxes)[0]
    assert len(local)==len(periph)==len(rgb)==len(f['track_ids']) and np.isfinite(local).all() and np.isfinite(periph).all()
    np.savez_compressed(d/'features.npz',periph=periph,crop=local,rgb=rgb,ids=f['track_ids'])
    atomic_json(d/'sealed.json',dict(image=f['image_sha'],features=file_sha(d/'features.npz'),weight=b.weight_sha,
                target=f['target'],video=f['video'],frame=f['frame'],periph_tokens=int(h*w),crop_tokens=int(crop_tokens),
                field_encodings=1,crop_encodings=len(local),seconds_field=seconds,seconds_crop=crop_sec,wall=time.perf_counter()-t0,
                parity_language_forwards=(2*(1+min(4,len(crops))) if test else 0),parity=test,gt=0))


def worker(scope):
    configure_worker()
    guard = generation_guard()
    frames,bank = inputs()
    special = {next(i for i,f in enumerate(frames) if f['target']==t) for t in set(f['target'] for f in frames)}
    t = PeripheralFovealTeacher(REPO,[],ROOT/'teacher.sqlite',pf_mode='FACE_V6')
    for i,f in enumerate(frames):
        if scope=='full' or i in special:
            one(i,f,bank,t.backend,i in special)
    t.close()
    assert not guard
    ids = list(range(len(frames))) if scope=='full' else sorted(special)
    stamps = {i:file_sha(ROOT/'frames'/str(i)/'sealed.json') for i in ids}
    atomic_json(ROOT/(scope+'_seal.json'),dict(frames=stamps,GT_open_attempts=len(guard)))
    print(scope,len(stamps),flush=True)


if __name__=='__main__':
    scope = sys.argv[1]
    if len(sys.argv)>2:
        worker(scope)
    else:
        ROOT.mkdir(exist_ok=True)
        cards,resources = admit()
        assert cards
        device = cards[0]
        atomic_json(ROOT/('admission_'+scope+'.json'),dict(card=device,snapshot=resources))
        subprocess.run([sys.executable,'-m','scripts.a800_face_region_memory_sensor',scope,'worker'],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),check=True)
