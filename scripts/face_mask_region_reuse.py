"""Frozen FlexHook LRE decode with exact boolean attention masks."""
import math
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
from einops import rearrange


def query_blocks(text_mask, conditions):
    """Text and condition tokens are visible only to their own query."""
    batch, queries, length = text_mask.shape
    same_query = torch.eye(queries, dtype=torch.bool, device=text_mask.device)
    visible_text = same_query[None, :, :, None] & text_mask[:, None, :, :].bool()
    visible_conditions = same_query[None, :, :, None].expand(batch, queries, queries, conditions)
    return torch.cat((visible_text.reshape(batch, 1, queries, queries * length),
                      visible_conditions.reshape(batch, 1, queries, queries * conditions)), dim=-1)


def visibility(query_visible, candidates):
    shared = query_visible.new_ones((*query_visible.shape[:-1], candidates))
    return torch.cat((query_visible, shared), dim=-1)


def visual_state(model, boxes):
    scale = 1 / math.sqrt(model.init_embeds.shape[-1])
    prior = boxes[:, :model.frame_num]
    return torch.einsum('bx,xqc->bqc', prior.flatten(1), model.init_embeds) * scale


def visual_region(model, level, output, positions, down):
    batch, frames = positions.shape[:2]
    grid = model.pos_avg_pool[level](positions)
    speed = grid[:, 1:] - grid[:, :-1]
    speed = torch.cat([speed, grid[:, -1:]], dim=1).flatten(0, 1)
    region = F.grid_sample(output, grid.flatten(0, 1).permute(0, 2, 3, 1),
                           padding_mode='zeros', align_corners=False)
    region = rearrange(torch.cat([region, speed], dim=1), '(B T) C H W-> B (H W) (T C)',
                       B=batch, T=frames)
    region = model.output_proj_ped[level](model.output_obj_norm_ped[level](region))
    if level > 0:
        region = region + down
    if level < len(model.output_proj_ped) - 1:
        down = rearrange(region, 'B (H W) C->B C H W', B=batch, H=model.ptHlist[level],
                         W=model.ptHlist[level] * 3, C=model.text_dim)
        down = rearrange(model.objf_resid_down[level](down), 'B C H W->B (H W) C')
    return region, down


class FrameVisualCache:
    """Hold at most one eager prepared batch, and exclude captured graph inputs."""

    def __init__(self):
        self.eager_positions = None
        self.batch = None
        self.hits = 0
        self.misses = 0
        self.graph_bypasses = 0

    def batch_for(self, model, outputs, positions, boxes):
        if positions is not self.eager_positions:
            self.graph_bypasses += 1
            return None
        if self.batch is not None:
            self.hits += 1
            return self.batch
        self.misses += 1
        regions = []
        down = None
        for level, output in enumerate(outputs):
            region, down = visual_region(model, level, output, positions, down)
            regions.append(region)
        self.batch = visual_state(model, boxes), tuple(regions)
        return self.batch

    def prepare(self, positions):
        if positions is not self.eager_positions:
            self.eager_positions = positions
            self.batch = None


def decode(model, outputs, text, text_mask, positions, boxes, region_cache=None):
    # Use the vendor LRE layers, tensor layouts and operation order. The
    # discarded training-only dispersion penalty equals zero in this export.
    b, t = positions.shape[:2]
    n = model.sample_expression_num
    fixed = region_cache.batch_for(model, outputs, positions, boxes) if region_cache is not None else None
    state = (fixed[0] if fixed is not None else visual_state(model, boxes)).repeat(1, n, 1)
    text_positions = model.absolute_lang_pos_embed.unsqueeze(1).repeat(b,n,1,1)
    language = text.flatten(0,1)
    language_positions = text_positions.flatten(0,1)
    condition = (model.conditional_pos_embed / model.conditional_pos_embed.norm().detach()).repeat(b*n,1,1)
    conditional_mask = text_mask.flatten(0,1).unsqueeze(1).unsqueeze(1).repeat(1,1,model.condition_num,1).bool()
    query_visible = query_blocks(text_mask,model.condition_num)
    scores = []
    down = None
    for i, output in enumerate(outputs):
        if fixed is None:
            region, down = visual_region(model, i, output, positions, down)
        else:
            region = fixed[1][i]

        condition = model.conditional_pos_decoder[i](condition,language,None,language_positions,conditional_mask)
        reference = model.conditional_pos_projector[i](condition).sigmoid()*2-1
        reference = rearrange(reference.unsqueeze(0).repeat(t,1,1,1),
                              'T (B N) D C->(B T) N D C',B=b,N=n)
        world = F.grid_sample(output,reference,padding_mode='zeros',align_corners=True).permute(0,2,3,1)
        world = model.conditional_f_proj[i](model.conditional_f_norm[i](world))
        world = rearrange(world,'(B T) N D C -> B (N D) C T',B=b,T=t).mean(-1)
        values = torch.cat([text.flatten(1,2),world,region],dim=1)
        token_positions = torch.cat([text_positions.flatten(1,2),torch.zeros_like(world),
                                     torch.zeros_like(region)],dim=1)
        state = model.output_ca_qkv[i](state,values,None,token_positions,
                                       visibility(query_visible,region.shape[1]))
        scores.append(model.head[i](state))
    return torch.stack(scores,dim=1),0.0


@contextmanager
def broadcast_decode(model, region_cache=None):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Exact mask broadcast requires a frozen evaluation model')
    with patch.object(model, 'decode', lambda *args, **kwargs: decode(model, *args, region_cache=region_cache, **kwargs)):
        yield


def check():
    rng=torch.Generator().manual_seed(0)
    for batch in (1,3,8):
        for queries in (1,5,17,64):
            for region in (42,178):
                conditions,length=10,25
                text=torch.randint(0,2,(batch,queries,length),generator=rng)
                original=torch.zeros((batch,1,queries,queries*(length+conditions)+region))
                for j in range(queries):
                    offset=j*length
                    original[:,0,j,offset:offset+length]=text[:,j]
                    offset=length*queries+j*conditions
                    original[:,0,j,offset:offset+conditions]=1
                original[:,:,:,-region:]=1
                actual=visibility(query_blocks(text,conditions),region)
                torch.testing.assert_close(actual,original.bool(),rtol=0,atol=0,check_stride=True)
    print('PASS 24 native attention mask bitwise contracts',flush=True)
