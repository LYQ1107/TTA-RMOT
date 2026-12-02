"""Replay fixed-shape frozen FlexHook decode without changing its arithmetic."""
from collections import Counter

import torch

from flex_uda.presence.frozen_language_decode import FrozenLanguageDecode


def input_signature(prepared, texts):
    arrays = (*prepared['outputs'], prepared['positions'], prepared['boxes'])
    payload = tuple((tuple(x.shape), tuple(x.stride()), x.dtype, x.device) for x in arrays)
    return (len(prepared['track_ids']), tuple(id(hidden) for hidden, _ in texts)), payload


class CapturedDecode:
    def __init__(self, run, prepared, texts, *, pool=None, stream=None):
        self.tpl = dict(prepared)
        inputs = self.tensors(prepared)
        static = tuple(x.clone(memory_format=torch.preserve_format) for x in inputs)
        assert all(a.stride() == b.stride() for a, b in zip(inputs, static, strict=True))
        self.tpl['outputs'] = list(static[:-2])
        self.tpl['positions'], self.tpl['boxes'] = static[-2:]
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream()
        side = torch.cuda.Stream() if stream is None else stream
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(2):
                run(self.tpl, texts)
        current.wait_stream(side)
        with torch.cuda.graph(self.graph, pool=pool, stream=side):
            self.out = run(self.tpl, texts)
        current.wait_stream(side)

    @staticmethod
    def tensors(prepared):
        return (*prepared['outputs'], prepared['positions'], prepared['boxes'])

    def __call__(self, prepared):
        for dest, value in zip(self.tensors(self.tpl), self.tensors(prepared), strict=True):
            dest.copy_(value)
        self.graph.replay()
        # The caller may replace a near-zero column by a second, isolated
        # decode. Preserve the normal result lifetime across that call.
        return tuple(x.clone(memory_format=torch.preserve_format) for x in self.out)


class GraphLanguageDecode(FrozenLanguageDecode):
    GRAPH_LIMIT = 2
    MIN_VISITS = 12

    def __init__(self, model, *, shared_graph_pool=False):
        super().__init__(model)
        self.captures = {}
        self.visits = Counter()
        self.replays = 0
        self.eager = 0
        self.limit = 12 if shared_graph_pool else self.GRAPH_LIMIT
        self.pool = torch.cuda.graph_pool_handle() if shared_graph_pool else None
        self.capture_stream = torch.cuda.Stream() if shared_graph_pool else None

    def __exit__(self, *exc):
        self.captures.clear()
        super().__exit__(*exc)

    def __call__(self, model, prepared, texts):
        assert model is self.model and not torch.is_grad_enabled()
        key = input_signature(prepared, texts)
        # Single-query near-zero corrections keep the original eager path.
        if len(texts) > 1:
            self.visits[key] += 1
            if key not in self.captures and len(self.captures) < self.limit and self.visits[key] == self.MIN_VISITS:
                eager = super().__call__
                captured = CapturedDecode(lambda state, prompts: eager(model, state, prompts), prepared, texts,
                                          pool=self.pool, stream=self.capture_stream)
                language_key, _ = key
                # A graph may read these tensors after the ordinary LRU evicts
                # them. Keep their storage alive for the graph's lifetime.
                captured.language = tuple(self.outputs[layer, language_key]
                                          for layer in self.model.conditional_pos_decoder)
                self.captures[key] = captured
            if key in self.captures:
                self.replays += 1
                return self.captures[key](prepared)
        self.eager += 1
        return super().__call__(model, prepared, texts)
