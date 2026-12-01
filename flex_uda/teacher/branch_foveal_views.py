"""Share only exact scene tokens and retain an independent cropped image per question."""
import torch
from transformers.cache_utils import DynamicCache

from flex_uda.teacher.visual_prefix import readout, synchronized, token_sha


def expand_placeholders(tokens, marker, repeats):
    """Expand exactly one scene placeholder and one candidate placeholder."""
    n = iter(repeats)
    result=[]
    for token in tokens:
        result.extend([token]*next(n) if token==marker else [token])
    assert next(n,None) is None
    return result


def assemble(backend,scene,crops,prompts,share_scene):
    processor=backend.processor
    images=[scene,*crops] if share_scene else [im for crop in crops for im in (scene,crop)]
    vision=processor.image_processor(images,return_tensors='pt')
    messages=[[dict(role='user',content=[dict(type='image',image=scene),dict(type='image',image=crop),
                                        dict(type='text',text=p)])] for crop,p in zip(crops,prompts,strict=True)]
    texts=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    raw=processor.tokenizer(texts,add_special_tokens=False)['input_ids']
    grid=vision['image_grid_thw'];marker=backend.model.config.image_token_id
    amount=(grid.prod(1)//processor.image_processor.merge_size**2).tolist()
    if share_scene:
        shape=torch.stack([g for gi in grid[1:] for g in (grid[0],gi)])
        repeats=[[amount[0],q] for q in amount[1:]]
    else:
        shape=grid
        repeats=list(zip(amount[::2],amount[1::2],strict=True))
    ids=[expand_placeholders(s,marker,reps) for s,reps in zip(raw,repeats,strict=True)]
    lengths=[len(s) for s in ids]
    width=max(lengths);pad=processor.tokenizer.pad_token_id
    tensor=torch.tensor([s+[pad]*(width-len(s)) for s in ids],dtype=torch.long,device=backend.device)
    mask=torch.arange(width,device=backend.device)[None,:]<torch.as_tensor(lengths,device=backend.device)[:,None]
    arrays=dict(input_ids=tensor,attention_mask=mask,image_grid_thw=shape.to(backend.device),
                pixel_values=vision['pixel_values'].to(backend.device))
    return arrays,ids,grid.to(backend.device),torch.tensor(lengths,device=backend.device)


@torch.inference_mode()
def measure(backend,scene,crops,prompts,shared):
    start=synchronized()
    model=backend.model.model
    data,seq,grids,length=assemble(backend,scene,crops,prompts,shared)
    tick=synchronized()
    batch=torch.arange(len(seq),device=backend.device)
    if not shared:
        logits=model(**data,use_cache=False).last_hidden_state[batch,length-1,:]
        applied=sum(s.count(backend.model.config.image_token_id) for s in seq)
    else:
        end_id=backend.model.config.vision_end_token_id
        end=seq[0].index(end_id)+1
        assert all(s[:end]==seq[0][:end] and s.count(end_id)==2 for s in seq)
        cuts=int(grids[0].prod())
        pos,_=model.get_rope_index(data['input_ids'],data['image_grid_thw'],attention_mask=data['attention_mask'])
        assert torch.equal(pos[:,:,:end],pos[:,:1,:end].expand_as(pos[:,:,:end]))
        pref=model(input_ids=data['input_ids'][:1,:end],attention_mask=data['attention_mask'][:1,:end],
            position_ids=pos[:,:1,:end],pixel_values=data['pixel_values'][:cuts],image_grid_thw=grids[:1],use_cache=True)
        kv=DynamicCache.from_legacy_cache(tuple((k.expand(len(seq),-1,-1,-1),v.expand(len(seq),-1,-1,-1))
                                                for k,v in pref.past_key_values.to_legacy_cache()))
        post=model(input_ids=data['input_ids'][:,end:],attention_mask=data['attention_mask'],position_ids=pos[:,:,end:],
            pixel_values=data['pixel_values'][cuts:],image_grid_thw=grids[1:],past_key_values=kv,use_cache=True)
        logits=post.last_hidden_state[batch,length-end-1,:]
        marker=backend.model.config.image_token_id
        applied=sum(s.count(marker) for s in seq)-(len(seq)-1)*seq[0][:end].count(marker)
    rows=readout(backend,logits);elapsed=synchronized()
    for row,tokens in zip(rows,seq,strict=True):
        row.update(tokens_sha=token_sha(tokens),total_tokens=len(tokens))
    return rows,dict(wall=elapsed-start,model=elapsed-tick,prep=tick-start,encoded_images=1+len(seq) if shared else 2*len(seq),
                      visual_tokens=applied,questions=len(seq))


def contract():
    assert expand_placeholders([1,2,3,2,4],2,[3,2])==[1,2,2,2,3,2,2,4]
    assert expand_placeholders([2,2],2,[2,1])==[2,2,2]
