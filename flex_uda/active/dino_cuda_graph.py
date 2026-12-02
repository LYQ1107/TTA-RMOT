"""Replay frozen DINO forwards at the exact current-frame batch shape."""
from time import perf_counter

import torch


class DinoCudaGraph:
    def __init__(self, model):
        if model.training or any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError('DINO graph capture requires a frozen eval model')
        self.model = model
        self.graphs = {}
        self.captures_seconds = 0.
        self.replays = 0
        self.eager = 0

    def __call__(self, inputs):
        size = len(inputs)
        if size > 16:
            self.eager += 1
            return self.model(inputs)
        if size not in self.graphs:
            self.capture(inputs)
        graph, static, output = self.graphs[size]
        static.copy_(inputs)
        graph.replay()
        self.replays += 1
        return output

    def capture(self, inputs):
        start = perf_counter()
        static = inputs.clone()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                self.model(static)
        torch.cuda.current_stream().wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self.model(static)
        self.graphs[len(inputs)] = (graph, static, output)
        self.captures_seconds += perf_counter() - start

    def stats(self):
        return dict(shapes=sorted(self.graphs), seconds=self.captures_seconds,
                    replays=self.replays, eager=self.eager)
