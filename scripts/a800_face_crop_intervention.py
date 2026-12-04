"""Exact-budget scene scoring and last-layer visual edge interventions."""
from unittest.mock import patch

import numpy as np
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

from scripts import a800_face_visual_dividend as packed
from scripts import a800_face_multifocal as prior

PREFACE = ('The first image shows four marked objects, followed by close-ups A, B, C and D. '
           'Do any of the four objects match this description? ')
END = ' Answer Yes or No.'
NEUTRAL = 'a visible object'
SIZES = ((256,128), *((128,128),)*4)


def prompt(text):
    return PREFACE + text.rstrip() + END


def synthetic_tokens(proc, images, texts):
    rows = []
    counts = [32, 16, 16, 16, 16]
    for text in texts:
        chat = packed.joint.ref.chat(proc, images, prompt(text))
        parts = chat.split(proc.image_token)
        assert len(parts) == len(SIZES) + 1
        sentence = parts[0] + ''.join(proc.image_token * count + tail
                                      for count, tail in zip(counts, parts[1:], strict=True))
        rows.append(proc.tokenizer.encode(sentence, add_special_tokens=False))
    return rows


def price(tokens, indices):
    rows = [tokens[q] for q in indices]
    common = packed.joint.ref.common(rows)
    return len(packed.trie.tree(rows, common)[0]) - 96


def batch(backend, images, texts):
    image_processor = backend.processor.image_processor
    with patch.object(image_processor, 'size', dict(image_processor.size, shortest_edge=32**2)):
        group = packed.branch_data(backend, images, [prompt(text) for text in texts])
    record, ends, leaves, count = group
    ids = record['input_ids'][0]
    pos = torch.arange(len(ends), device=ids.device)
    permit = (pos[None,:] <= pos[:,None]) & (pos[:,None] < ids.new_tensor(ends)[None,:])
    mask = torch.zeros_like(permit,dtype=backend.model.dtype)
    mask.masked_fill_(~permit, torch.finfo(backend.model.dtype).min)
    record['attention_mask'] = mask[None,None]
    locations = torch.where(ids == backend.model.config.image_token_id)[0]
    grid = [int(n) for n in (record['image_grid_thw'].prod(-1)//4).cpu()]
    assert grid == [32,16,16,16,16] and int(count)==96 and len(locations)==96
    segments = tuple(locations[32+i*16:48+i*16] for i in range(4))
    output_at = ids.new_tensor(leaves)
    assert int(output_at.min()) > int(locations.max()) and permit[output_at][:, locations].all()
    return record, output_at, segments, dict(visual=96,language=int(ids.numel())-96)


def logits(backend, hidden):
    head = backend.model.get_output_embeddings()
    tokens = [backend.yes_id, backend.no_id]
    bias = None if head.bias is None else head.bias[tokens].float()
    s = torch.nn.functional.linear(hidden.float(),head.weight[tokens].float(),bias)
    return s[...,0]-s[...,1]


def contexts(scores, values, regions):
    weights = scores.softmax(-1)
    original = weights @ values
    counters = []
    for cells in regions:
        counter = scores.clone()
        counter[...,cells] = -torch.inf
        counters.append(counter.softmax(-1) @ values)
    return original, torch.stack(counters), torch.stack([weights[...,pos].sum(-1).mean(0) for pos in regions], -1)


class Reader:
    def __init__(self, backend):
        self.backend = backend
        core = backend.model.model.language_model
        self.layer = core.layers[-1]
        self.final_norm = core.norm
        a = self.layer.self_attn
        self.out = None
        self.data = None
        self.parts = {}
        self.handles = [
            self.layer.register_forward_pre_hook(self.get_residual),
            a.q_norm.register_forward_hook(self.keep('q')),
            a.k_norm.register_forward_hook(self.keep('k')),
            a.v_proj.register_forward_hook(self.keep('v')),
            a.register_forward_hook(self.finish_attention, with_kwargs=True),
        ]

    def get_residual(self, _layer, args):
        if self.data is not None:
            leaves, _ = self.data
            self.parts['residual'] = args[0][0,leaves]

    def keep(self, name):
        def capture(_layer, _args, value):
            if self.data is not None:
                self.parts[name] = value
        return capture

    def finish_attention(self, module, _, kwargs, result):
        if self.data is None:
            return
        leaves, groups = self.data
        q,k = apply_rotary_pos_emb(self.parts['q'].transpose(1,2), self.parts['k'].transpose(1,2),
                                   *kwargs['position_embeddings'])
        q = q[0,:,leaves].float()
        k = repeat_kv(k, module.num_key_value_groups)[0].float()
        value = self.parts['v'].view(1,-1,k.shape[0]//module.num_key_value_groups,module.head_dim).transpose(1,2)
        value = repeat_kv(value, module.num_key_value_groups)[0].float()
        scores = q @ k.transpose(-1,-2) * module.scaling
        allowed = kwargs['attention_mask'][0,0,leaves] == 0
        scores.masked_fill_(~allowed[None,:,:], -torch.inf)
        original, alternatives, weights = contexts(scores, value, groups)
        shift = (alternatives-original).transpose(1,2).flatten(2).contiguous()
        # Anchor the untouched context to its real model output to avoid rounding drift.
        delta = torch.nn.functional.linear(shift.to(result[0].dtype), module.o_proj.weight)
        old = result[0][0,leaves]
        residual = self.parts['residual']
        before_mlp = residual[None,:,:] + (old[None,:,:] + delta)
        normed = self.layer.post_attention_layernorm(before_mlp)
        candidate = self.final_norm(before_mlp + self.layer.mlp(normed))
        self.out = (logits(self.backend,candidate).T.contiguous(), weights)
        self.parts.clear()

    @torch.inference_mode()
    def score(self, record, leaves, groups):
        self.data = leaves,groups
        output = self.backend.model.model(**record,use_cache=False).last_hidden_state[0,leaves]
        self.data = None
        assert self.out is not None and not self.parts
        candidate, weights = self.out
        self.out = None
        native = logits(self.backend, output)
        return native.cpu().numpy(), candidate.cpu().numpy(), weights.cpu().numpy()

    @torch.inference_mode()
    def audit(self, record, leaves, cells=None):
        def delete(_module,args,kwargs):
            mask=kwargs['attention_mask'].clone()
            mask[0,0,leaves[:,None],cells] = torch.finfo(mask.dtype).min
            return args, dict(kwargs, attention_mask=mask)
        hook = self.layer.self_attn.register_forward_pre_hook(delete, with_kwargs=True) if cells is not None else None
        try:
            encoded = self.backend.model.model(**record,use_cache=False).last_hidden_state[0,leaves]
            return logits(self.backend,encoded).cpu().numpy()
        finally:
            if hook is not None:
                hook.remove()

    def close(self):
        for h in self.handles:
            h.remove()


def k4_common_scores(row, query):
    answers=row['arms']['K4']['answers']
    by_slot=[[p for j,q,p in answers if j==i and q==query] for i in range(4)]
    assert all(by_slot)
    return np.array([np.mean(values) for values in by_slot]), sum(len(r)-1 for r in by_slot)


def contract():
    s=torch.tensor([[[0.,1.,2.,-torch.inf]]])
    val=torch.tensor([[[1.,0.],[0.,1.],[4.,0.],[99.,99.]]])
    reference, ablated, maps = contexts(s,val,(torch.tensor([2]),torch.tensor([3])))
    torch.testing.assert_close(ablated[1],reference,rtol=0,atol=0)
    torch.testing.assert_close(ablated[0,0,0],torch.softmax(s[0,0,:2],dim=0))
    torch.testing.assert_close(maps[0,1],torch.tensor(0.))
    print('PASS causal masking, normalized visual ablation, no-op equality',flush=True)
