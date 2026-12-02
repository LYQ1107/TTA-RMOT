"""Replay the exact frozen FlexHook visual forward for each requested frame."""
from time import perf_counter
from unittest.mock import patch

import torch


class GraphVisualBackbone:
    def __init__(self, backbone):
        if backbone.training or any(p.requires_grad for p in backbone.parameters()):
            raise ValueError('visual graph requires a frozen evaluation backbone')
        self.backbone = backbone
        self.forward = backbone.forward_features
        self.signature = None
        self.capture_seconds = 0.
        self.eager_count = 0
        self.replays = 0

    def __enter__(self):
        self.patch = patch.object(self.backbone,'forward_features',self)
        self.patch.start()
        return self

    def __exit__(self,*exc):
        self.patch.stop()

    @staticmethod
    def key(x):
        return tuple(x.shape),tuple(x.stride()),x.dtype,x.device

    def __call__(self, image):
        if not image.is_cuda or torch.is_grad_enabled():
            raise ValueError('visual graph requires CUDA inference inputs')
        signature = self.key(image)
        if self.signature is None:
            self.capture(image)
            self.signature = signature
        if signature != self.signature:
            self.eager_count += 1
            return self.forward(image)
        self.fixed.copy_(image)
        self.graph.replay()
        self.replays += 1
        # The cache retains past-frame features across future visual queries.
        return [x.clone(memory_format=torch.preserve_format) for x in self.result]

    def capture(self, image):
        start = perf_counter()
        self.fixed = image.clone(memory_format=torch.preserve_format)
        assert self.key(self.fixed)==self.key(image)
        main = torch.cuda.current_stream()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(main)
        with torch.cuda.stream(warmup):
            for _ in range(2):
                self.forward(self.fixed)
        main.wait_stream(warmup)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=warmup):
            self.result = self.forward(self.fixed)
        main.wait_stream(warmup)
        assert isinstance(self.result,list) and all(isinstance(x,torch.Tensor) for x in self.result)
        self.capture_seconds = perf_counter()-start

    def stats(self):
        return dict(replays=self.replays,eager=self.eager_count,capture_seconds=self.capture_seconds)
