"""Branch the language suffix from one immutable Qwen multimodal prefix."""
from copy import copy
from pathlib import Path
import numpy as np
from scipy.special import expit
import torch

import a800_face_crop_intervention as original

packed=original.packed


def split(tokens, image_end):
    middle=[i+1 for i,t in enumerate(tokens) if t==image_end]
    assert len(middle)==5 and middle[-1]<len(tokens)
    return middle[-1]


def price(token_bank, ids, image_end):
    rows=[token_bank[q] for q in ids]
    common=packed.joint.ref.common(rows)
    tree=packed.trie.tree(rows,common)[0]
    boundary=split(tree,image_end)
    assert boundary<=common
    return boundary-96+5*(len(tree)-boundary)


def fork_cache(cache, branches):
    out=copy(cache)
    out.layers=[]
    for layer in cache.layers:
        item=copy(layer)
        keys=layer.keys
        values=layer.values
        assert keys.shape[0]==values.shape[0]==1
        item.keys=keys.expand(branches,*keys.shape[1:])
        item.values=values.expand(branches,*values.shape[1:])
        assert item.keys.data_ptr()==keys.data_ptr()==layer.keys.data_ptr()
        out.layers.append(item)
    return out


def branch_masks(mask, boundary, groups):
    frozen=mask[:,:,boundary:,:]
    counterfactual=frozen.expand(5,*frozen.shape[1:]).clone()
    invalid=torch.finfo(mask.dtype).min
    for i,loc in enumerate(groups,start=1):
        assert (counterfactual[i,0,:,loc]==0).all()
        counterfactual[i,0,:,loc]=invalid
    return frozen,counterfactual


def contract():
    from transformers.cache_utils import DynamicCache
    ids=[1,11,12,13,11,12,13,11,12,13,11,12,13,11,12,13,5,6]
    assert split(ids,13)==16
    x=torch.arange(16).float().view(1,2,4,2)
    cache=DynamicCache()
    cache.update(x,x,0)
    branch=fork_cache(cache,5)
    assert branch.get_seq_length()==cache.get_seq_length()==4
    branch.update(torch.zeros(5,2,1,2),torch.ones(5,2,1,2),0)
    assert branch.get_seq_length()==5 and cache.get_seq_length()==4
    torch.testing.assert_close(cache.layers[0].keys,x,atol=0,rtol=0)
    mask=torch.zeros((1,1,10,10),dtype=torch.float32)
    start=6
    groups=[torch.tensor([i]) for i in range(1,5)]
    base,early=branch_masks(mask,start,groups)
    assert early.shape==(5,1,4,10)
    assert (base==0).all() and torch.equal(early[0],base[0])
    assert [(early[i]!=0).sum().item() for i in range(1,5)]==[4]*4
    for i in range(1,5):
        assert (early[i,0,:,i]!=0).all()
    print('PASS branch-specific early masks, prefix immutability and retained causal keys',flush=True)


def layer_mask(mask):
    def set_mask(_module,args,kwargs):
        return args,dict(kwargs,attention_mask=mask)
    return set_mask


@torch.inference_mode()
def score(backend, record, leaves, groups):
    from time import perf_counter
    torch.cuda.synchronize()
    start=perf_counter()
    model=backend.model.model
    layerbank=model.language_model.layers
    boundary=split(record['input_ids'][0].tolist(),backend.model.config.vision_end_token_id)
    assert int(groups[-1][-1])+2==boundary and int(leaves.min())>=boundary
    pre={k:v for k,v in record.items() if k in ('pixel_values','image_grid_thw')}
    for k in ('input_ids','position_ids','mm_token_type_ids'):
        if k in record:
            pre[k]=record[k][...,:boundary]
    pre['attention_mask']=record['attention_mask'][:,:,:boundary,:boundary]
    preserved=model(**pre,use_cache=True).past_key_values
    assert preserved.get_seq_length()==boundary
    torch.cuda.synchronize()
    prefill=perf_counter()-start
    start=perf_counter()
    base,early=branch_masks(record['attention_mask'],boundary,groups)
    branch=fork_cache(preserved,len(groups)+1)
    mask_hooks=[layer.self_attn.register_forward_pre_hook(layer_mask(early),with_kwargs=True)
                for layer in layerbank[:len(layerbank)//2]]
    ids=record['input_ids'][:,boundary:].expand(5,-1)
    positions=record['position_ids'][...,boundary:].expand(-1,5,-1)
    cache_positions=torch.arange(boundary,record['input_ids'].shape[-1],device=ids.device)
    try:
        hidden=model.language_model(input_ids=ids,position_ids=positions,
                attention_mask=base.expand(5,-1,-1,-1),past_key_values=branch,
                cache_position=cache_positions,use_cache=True).last_hidden_state
        raw=original.logits(backend,hidden[:,leaves-boundary]).T.contiguous().cpu().numpy()
    finally:
        for hook in mask_hooks:
            hook.remove()
    assert preserved.get_seq_length()==boundary and np.all(np.isfinite(raw))
    torch.cuda.synchronize()
    suffix_seconds=perf_counter()-start
    return raw,dict(visual=96,language=boundary-96+5*ids.shape[-1],prefix_text=boundary-96,
                    suffix_text=5*ids.shape[-1],prefill_seconds=prefill,suffix_seconds=suffix_seconds)


@torch.inference_mode()
def audit(backend,record,leaves,groups,chosen,measured):
    from time import perf_counter
    torch.cuda.synchronize()
    started=perf_counter()
    lm=backend.model.model
    boundary=int(groups[-1][-1])+2
    mask=record['attention_mask'].clone()
    mask[0,0,boundary:,groups[chosen]]=torch.finfo(mask.dtype).min
    ordinary=lm(**record,use_cache=False).last_hidden_state[0,leaves]
    layers=lm.language_model.layers
    handles=[x.self_attn.register_forward_pre_hook(layer_mask(mask),with_kwargs=True)
             for x in layers[:len(layers)//2]]
    try:
        counter=lm(**record,use_cache=False).last_hidden_state[0,leaves]
        actual=original.logits(backend,torch.stack((ordinary,counter))).T.contiguous().cpu().numpy()
    finally:
        for hook in handles:
            hook.remove()
    dist=np.abs(expit(actual)-expit(measured[:,[0,chosen+1]]))
    torch.cuda.synchronize()
    return dict(errors=dist.ravel().tolist(),choice=chosen,time=perf_counter()-started,
                visual=192,language=2*(record['input_ids'].shape[-1]-96))
