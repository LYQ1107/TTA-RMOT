"""Evaluate independent binary questions that share pixels in a single video frame."""
import hashlib
import time

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from flex_uda.teacher.structure_prompts import chat_inputs


def token_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i4').tobytes()).hexdigest()


def synchronized():
    torch.cuda.synchronize()
    return time.perf_counter()


def readout(backend, hidden):
    scores = backend.model.lm_head(hidden)[:, [backend.yes_id, backend.no_id]]
    raw = scores.float().cpu().tolist()
    prob = scores.softmax(-1)[:, 0].float().cpu().tolist()
    return [dict(yes=u, no=v, p=p) for (u, v), p in zip(raw, prob)]


def question_tail(processor, image, prompts):
    messages = [[{'role':'user','content':[{'type':'image','image':image}, {'type':'text','text':p}]}] for p in prompts]
    texts = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor.tokenizer([s.split('<|vision_end|>', 1)[1] for s in texts],
                               add_special_tokens=False)['input_ids']


@torch.inference_mode()
def evaluate_view(backend, image, prompts, share):
    started = synchronized()
    model = backend.model.model
    results = []
    model_sec = 0.
    visual = 0
    prefixes = 0
    if share:
        encoded = chat_inputs(backend, [image], [prompts[0]])
        ids = encoded['input_ids'][0].tolist()
        end = ids.index(backend.model.config.vision_end_token_id) + 1
        prefix = ids[:end]
        tails = question_tail(backend.processor, image, prompts)
        assert tails[0] == ids[end:]
        visual = prefix.count(backend.model.config.image_token_id)
        encoded['input_ids'] = encoded['input_ids'][:, :end]
        encoded['attention_mask'] = encoded['attention_mask'][:, :end]
        tick = synchronized()
        state = model(**encoded, use_cache=True)
        layers = state.past_key_values.to_legacy_cache()
        offset = end + int(state.rope_deltas.item())
        prefixes = 1
        model_sec += synchronized() - tick
    for i in range(0, len(prompts), 4):
        batch = prompts[i:i+4]
        n = len(batch)
        if share:
            suffix = tails[i:i+n]
            lengths = torch.tensor([len(s) for s in suffix], device=backend.device)
            width = max(map(len, suffix))
            ids = torch.tensor([s + [backend.processor.tokenizer.pad_token_id] * (width-len(s)) for s in suffix],
                               device=backend.device)
            positions = torch.arange(width, device=backend.device)
            mask = torch.cat([torch.ones((n, end), dtype=torch.bool, device=backend.device),
                              positions[None, :] < lengths[:, None]], dim=1)
            pos = (positions + offset)[None, None, :].expand(3, n, width)
            identities = [token_sha(prefix+s) for s in suffix]
            tick = synchronized()
            kv = DynamicCache.from_legacy_cache(tuple((k.expand(n,-1,-1,-1),v.expand(n,-1,-1,-1)) for k,v in layers))
            hidden = model(input_ids=ids, past_key_values=kv, attention_mask=mask, position_ids=pos,
                           cache_position=positions+end, use_cache=True).last_hidden_state
            last = hidden[torch.arange(n,device=backend.device), lengths-1, :]
        else:
            data = chat_inputs(backend, [image]*n, batch)
            seq = [ids[mask.bool()].tolist() for ids,mask in zip(data['input_ids'],data['attention_mask'])]
            identities = [token_sha(s) for s in seq]
            visual += sum(s.count(backend.model.config.image_token_id) for s in seq)
            prefixes += n
            tick = synchronized()
            last = model(**data,use_cache=False).last_hidden_state[:, -1, :]
        rows = readout(backend,last)
        model_sec += synchronized() - tick
        for row,digest in zip(rows,identities):
            row['tokens_sha'] = digest
        results.extend(rows)
    return results, dict(wall=synchronized()-started,model_s=model_sec,visual_tokens=visual,prefixes=prefixes,
                         questions=len(prompts))
