"""Exact shape-preserving reuse of FlexHook's text-only intermediates."""
from collections import OrderedDict
from contextlib import ExitStack
import inspect
from unittest.mock import patch

import torch

from flex_uda.presence.features import margins_and_features


class FrozenLanguageDecode:
    def __init__(self, model):
        self.model = model
        self.key = None
        self.outputs = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.bytes = 0
        self.peak_bytes = 0
        self.capacity = 256 * (1 << 20)
        self.stack = ExitStack()

    def __enter__(self):
        assert not self.model.training
        assert not any(p.requires_grad for p in self.model.parameters())
        vendor = inspect.getmodule(self.model.decode)
        with self.stack as stack:
            # The frozen margin export discards regularization. It never
            # contributes to logits or to the captured PCD representation.
            stack.enter_context(patch.object(vendor, 'point_dispersion_loss', lambda _: 0.0))
            for layer in self.model.conditional_pos_decoder:
                stack.enter_context(patch.object(layer, 'forward', self.cached_forward(layer)))
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.outputs.clear()
        self.stack.close()

    def cached_forward(self, layer):
        forward = layer.forward

        def compute_or_reuse(*args, **kwargs):
            if self.key is None:
                return forward(*args, **kwargs)
            key = (layer, self.key)
            if key in self.outputs:
                self.hits += 1
                self.outputs.move_to_end(key)
                return self.outputs[key]
            self.misses += 1
            output = forward(*args, **kwargs)
            size = output.numel() * output.element_size()
            while self.outputs and self.bytes + size > self.capacity:
                _, old = self.outputs.popitem(last=False)
                self.bytes -= old.numel() * old.element_size()
            if size <= self.capacity:
                self.outputs[key] = output
                self.bytes += size
                self.peak_bytes = max(self.peak_bytes, self.bytes)
            return output

        return compute_or_reuse

    def __call__(self, model, prepared, texts):
        assert model is self.model and not torch.is_grad_enabled()
        # Keep the original candidate batch size. Projection kernels can
        # choose different algorithms for different FP32 batch shapes.
        self.key = (len(prepared['track_ids']), tuple(id(hidden) for hidden, _ in texts))
        try:
            return margins_and_features(model, prepared, texts)
        finally:
            self.key = None
