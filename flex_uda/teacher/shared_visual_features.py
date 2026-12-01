"""Share identical-frame vision features while preserving reference language batch shapes."""
import torch

from flex_uda.teacher.structure_prompts import chat_inputs
from flex_uda.teacher.visual_prefix import question_tail, readout, synchronized, token_sha


@torch.inference_mode()
def visual_answers(backend, image, prompts):
    started = synchronized()
    model = backend.model.model
    tokenizer = backend.processor.tokenizer
    suffixes = question_tail(backend.processor, image, prompts)
    results = []
    bundles = {}
    visual_tokens = encoded_images = 0
    model_seconds = 0.
    for start in range(0, len(prompts), 4):
        tails = suffixes[start:start+4]
        n = len(tails)
        if n not in bundles:
            first = chat_inputs(backend, [image]*n, prompts[start:start+n])
            tokens = first['input_ids'][0,first['attention_mask'][0].bool()].tolist()
            prefix = tokens[:tokens.index(backend.model.config.vision_end_token_id)+1]
            assert tokens == prefix+tails[0]
            tick = synchronized()
            features, deep = model.get_image_features(first['pixel_values'],first['image_grid_thw'])
            features = torch.cat(features, dim=0)
            model_seconds += synchronized()-tick
            bundles[n] = prefix,first['image_grid_thw'],features,deep
            visual_tokens += n*prefix.count(backend.model.config.image_token_id)
            encoded_images += n
        prefix,grid,features,deep = bundles[n]
        sequences = [prefix+t for t in tails]
        length = max(map(len,sequences))
        ids = torch.tensor([[tokenizer.pad_token_id]*(length-len(s))+s for s in sequences], device=backend.device)
        mask = torch.tensor([[0]*(length-len(s))+[1]*len(s) for s in sequences], device=backend.device)
        tick = synchronized()
        emb = model.get_input_embeddings()(ids)
        image_mask, _ = model.get_placeholder_mask(ids, emb, image_features=features)
        emb = emb.masked_scatter(image_mask,features.to(emb))
        pos, _ = model.get_rope_index(ids,grid,attention_mask=mask)
        hidden = model.language_model(inputs_embeds=emb,position_ids=pos,attention_mask=mask,use_cache=False,
                                      visual_pos_masks=image_mask[...,0],deepstack_visual_embeds=deep).last_hidden_state
        rows = readout(backend,hidden[:,-1,:])
        model_seconds += synchronized()-tick
        for s,row in zip(sequences,rows):
            results.append(dict(**row,tokens_sha=token_sha(s)))
    return results,dict(wall=synchronized()-started,model_s=model_seconds,visual_tokens=visual_tokens,
                        prefixes=encoded_images,questions=len(prompts))
