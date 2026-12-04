"""Replay the original single-sentence frozen text module with a fixed CUDA graph."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json

import a800_face_checkpoint_direct as direct

OUT=Path('/dev/shm/face_checkpoint_text_graph_20261204')
base_extract=direct.extract


@contextmanager
def graph_text(stats):
    import torch
    from transformers import masking_utils
    from flex_uda.presence import runtime
    from flex_uda.presence.graph_visual_backbone import GraphVisualBackbone

    original = runtime.cache_for

    class TextEncoder(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward_features(self, inputs):
            return [self.encoder(inputs[:1],inputs[1:]).last_hidden_state]

    def install(*args, **kwargs):
        cache = original(*args, **kwargs)
        encoder = cache.model.text_encoder
        setup = TextEncoder(encoder).eval()
        graph = GraphVisualBackbone(setup)
        eager = cache._text

        def frozen_text(sentence):
            if sentence in cache.text:
                return cache.text[sentence]
            enc = cache.tokenizer([sentence],padding='max_length',truncation=True,
                                  max_length=25,return_tensors='pt')
            mask=enc['attention_mask']
            if bool(mask.all()):
                stats['unpadded_eager'] += 1
                return eager(sentence)
            assert mask.shape==(1,25)
            with torch.no_grad():
                stacked = torch.cat((enc['input_ids'],mask),dim=0).to(cache.device)
                if graph.signature is None:
                    # All graph calls use a mask with at least one padding token.
                    # Avoid the host shape decision in the original mask helper.
                    with patch.object(masking_utils,'_ignore_bidirectional_mask_sdpa',
                                      lambda *args,**kwargs: False):
                        output=graph(stacked)[0]
                else:
                    output=graph(stacked)[0]
                cache.text[sentence]=(output.detach().unsqueeze(1),stacked[1:].unsqueeze(1))
            cache.stats['text_encoder_calls']+=1
            stats['replays']=graph.replays
            stats['capture_seconds']=graph.capture_seconds
            stats['attention']=encoder.config._attn_implementation
            return cache.text[sentence]

        cache._text=frozen_text
        return cache

    with patch.object(runtime,'cache_for',install):
        yield


def extract(mode,direction,video,dest):
    if mode=='CONTROL':
        direct.extract(mode,direction,video,dest)
        return
    assert mode=='DIRECT_GRAPH'
    stats=Counter()
    with graph_text(stats):
        base_extract('DIRECT',direction,video,dest)
    if direction=='C2':
        assert stats['replays']>0
    path=dest/'initialization.json'
    data=json.loads(path.read_text())
    data.update(policy=mode,text_graph=stats)
    from flex_tta.runtime.pf_receipts import atomic_json
    atomic_json(path,data)
    print('TEXT GRAPH',dict(stats),flush=True)


def prefix(dest, reference):
    def graph_extract(mode,direction,video,folder):
        extract('DIRECT_GRAPH',direction,video,folder)
    with patch.object(direct,'extract',graph_extract):
        direct.prefix(dest,reference)


def component():
    direct.component(output=OUT,script=Path(__file__).resolve(),variant='DIRECT_GRAPH',threshold=2.)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('extract','prefix','component'))
    p.add_argument('options',nargs='*')
    args=p.parse_args()
    if args.stage=='extract':
        mode,direction,video,dest=args.options
        extract(mode,direction,video,Path(dest))
    elif args.stage=='prefix':
        prefix(*map(Path,args.options))
    else:
        component()
