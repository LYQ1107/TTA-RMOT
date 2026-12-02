"""Reuse a frozen decoder graph across equal shapes with different query text."""
import torch

from flex_uda.presence.frozen_language_decode import FrozenLanguageDecode
from flex_uda.presence.graph_language_decode import CapturedDecode, GraphLanguageDecode, input_signature


def layout(tensor):
    return tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device


def graph_signature(prepared,texts):
    group,shapes = input_signature(prepared,texts)
    return group,(shapes,tuple((layout(h),layout(m)) for h,m in texts))


class QueryShapeDecode(GraphLanguageDecode):
    def __init__(self, model):
        super().__init__(model)
        self.static_language = None
        self.reused_across_queries = 0

    def cached_forward(self, layer):
        native = super().cached_forward(layer)

        def with_static_language(*args, **kwargs):
            if self.static_language is not None:
                return self.static_language[layer]
            return native(*args, **kwargs)

        return with_static_language

    def active_language(self, language_key):
        return {layer:self.outputs[layer,language_key] for layer in self.model.conditional_pos_decoder}

    def eager_call(self, model, prepared, texts):
        # Bypass the single-query-group graph implementation.
        return FrozenLanguageDecode.__call__(self,model,prepared,texts)

    def __call__(self, model, prepared, texts):
        assert self.model is model and not torch.is_grad_enabled()
        if len(texts)==1:
            self.eager += 1
            return self.eager_call(model,prepared,texts)
        # Tensor contents change in the same-shaped graph. Layout does not.
        group,key = graph_signature(prepared,texts)
        self.visits[key] += 1
        layers = tuple(self.model.conditional_pos_decoder)
        graph = self.captures.get(key)
        taking = graph is None and len(self.captures)<self.GRAPH_LIMIT and self.visits[key]>=self.MIN_VISITS
        if not taking and graph is None:
            self.eager += 1
            return self.eager_call(model,prepared,texts)
        if not all((layer,group) in self.outputs for layer in layers):
            self.eager += 1
            return self.eager_call(model,prepared,texts)
        live = self.active_language(group)
        if taking:
            fixed_text = [(h.clone(memory_format=torch.preserve_format),m.clone(memory_format=torch.preserve_format))
                          for h,m in texts]
            fixed_layers = {layer:t.clone(memory_format=torch.preserve_format) for layer,t in live.items()}
            self.static_language = fixed_layers
            try:
                graph = CapturedDecode(lambda state,prompts:self.eager_call(model,state,prompts),
                                       prepared,fixed_text)
            finally:
                self.static_language = None
            graph.fixed_text = fixed_text
            graph.fixed_layers = fixed_layers
            graph.original_group = group
            self.captures[key] = graph
        else:
            for (fh,fm),(h,m) in zip(graph.fixed_text,texts,strict=True):
                fh.copy_(h)
                fm.copy_(m)
            for layer,dst in graph.fixed_layers.items():
                src = live[layer]
                assert layout(dst)==layout(src)
                dst.copy_(src)
        self.replays += 1
        self.reused_across_queries += group!=graph.original_group
        return graph(prepared)
